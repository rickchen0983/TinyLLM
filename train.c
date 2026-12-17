#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tinyllm.h"

// 訓練超參數：可依語料與效果調整
#define LEARNING_RATE 0.001f
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.999f
#define ADAM_EPSILON 1e-8f
#define GRAD_CLIP_NORM 1.0f
#define MAX_CORPUS_BYTES (16 * 1024 * 1024)
#define REPORT_EVERY 100

// Adam 的一階與二階動量，只供訓練使用
static float mom[NP], vel[NP];

// Adam：裁剪梯度，再以一階與二階動量更新權重
static int update_model(int step)
{
    double norm2 = 0.0;
    for (int i = 0; i < NP; ++i)
    {
        norm2 += (double)grad[i] * grad[i];
    }
    double norm = sqrt(norm2);
    if (!isfinite(norm))
    {
        return 0;
    }
    float scale = norm > GRAD_CLIP_NORM ? (float)(GRAD_CLIP_NORM / norm) : 1.0f;
    float correction1 = 1.0f - powf(ADAM_BETA1, (float)step);
    float correction2 = 1.0f - powf(ADAM_BETA2, (float)step);
    for (int i = 0; i < NP; ++i)
    {
        float g = grad[i] * scale;
        mom[i] = ADAM_BETA1 * mom[i] + (1.0f - ADAM_BETA1) * g;
        vel[i] = ADAM_BETA2 * vel[i] + (1.0f - ADAM_BETA2) * g * g;
        p[i] -= LEARNING_RATE * (mom[i] / correction1) /
                (sqrtf(vel[i] / correction2) + ADAM_EPSILON);
    }
    return 1;
}

// 讀取語料：以位元組為單位，至少要有 T + 1 個位元組
static unsigned char *read_corpus(const char *path, size_t *length)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL)
    {
        perror("open corpus");
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0)
    {
        fclose(file);
        return NULL;
    }
    long size = ftell(file);
    if (size <= T || size > MAX_CORPUS_BYTES || fseek(file, 0, SEEK_SET) != 0)
    {
        fprintf(stderr, "Corpus must contain %d to %d bytes.\n", T + 1, MAX_CORPUS_BYTES);
        fclose(file);
        return NULL;
    }
    unsigned char *data = malloc((size_t)size);
    if (data == NULL)
    {
        fclose(file);
        return NULL;
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size)
    {
        fprintf(stderr, "Could not read corpus.\n");
        free(data);
        fclose(file);
        return NULL;
    }
    fclose(file);
    *length = (size_t)size;
    return data;
}

// 每一步抽取一段語料，預測下一個位元組並更新參數
static int train_model(const char *corpus_path, const char *model_path, int steps, const char *initial_path)
{
    if (strcmp(corpus_path, model_path) == 0)
    {
        fprintf(stderr, "Corpus and model paths must differ.\n");
        return 0;
    }
    if (initial_path != NULL && strcmp(initial_path, model_path) == 0)
    {
        fprintf(stderr, "Initial and output model paths must differ.\n");
        return 0;
    }

    size_t length = 0;
    unsigned char *data = read_corpus(corpus_path, &length);
    if (data == NULL)
    {
        return 0;
    }
    init_model();
    // 從既有權重暖啟；Adam 狀態與抽樣順序重新開始。
    if (initial_path != NULL && !load_model(initial_path))
    {
        free(data);
        return 0;
    }
    memset(mom, 0, sizeof mom);
    memset(vel, 0, sizeof vel);
    for (int step = 1; step <= steps; ++step)
    {
        size_t start = random_u32() % (length - T);
        float loss = forward(data + start, data + start + 1, T);
        if (!isfinite(loss))
        {
            fprintf(stderr, "Non-finite loss; training stopped.\n");
            free(data);
            return 0;
        }
        backward(data + start, data + start + 1, T);
        if (!update_model(step))
        {
            fprintf(stderr, "Non-finite gradient; training stopped.\n");
            free(data);
            return 0;
        }
        if (step == 1 || step % REPORT_EVERY == 0 || step == steps)
        {
            printf("step %d/%d loss %.4f\n", step, steps, loss);
            fflush(stdout);
        }
    }
    free(data);
    return save_model(model_path);
}

// 命令列入口：語料、輸出模型與可選訓練步數
#define DEFAULT_STEPS 1000
#define MAX_STEPS 1000000

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5)
    {
        fprintf(stderr, "Usage: %s corpus.txt model.bin [steps [initial.bin]]\n", argv[0]);
        return 1;
    }
    int steps = DEFAULT_STEPS;
    if (argc >= 4)
    {
        char *end = NULL;
        long value = strtol(argv[3], &end, 10);
        if (end == argv[3] || *end != '\0' || value < 1 || value > MAX_STEPS)
        {
            fprintf(stderr, "Steps must be between 1 and %d.\n", MAX_STEPS);
            return 1;
        }
        steps = (int)value;
    }
    return train_model(argv[1], argv[2], steps, argc == 5 ? argv[4] : NULL) ? 0 : 1;
}

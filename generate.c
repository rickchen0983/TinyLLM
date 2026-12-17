#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tinyllm.h"

// 生成長度以位元組計算，而不是中文字數
#define DEFAULT_BYTES 200
#define MAX_BYTES 4096

// 依機率抽取下一個位元組；無效機率回傳 -1
static int sample_byte(const float *prob)
{
    double total = 0.0;
    for (int i = 0; i < V; ++i)
    {
        if (!isfinite(prob[i]) || prob[i] < 0.0f)
        {
            return -1;
        }
        total += prob[i];
    }
    if (!isfinite(total) || total <= 0.0)
    {
        return -1;
    }
    double draw = uniform() * total;
    double sum = 0.0;
    for (int i = 0; i < V; ++i)
    {
        sum += prob[i];
        if (draw < sum)
        {
            return i;
        }
    }
    return V - 1;
}

// 只載入權重做推論，不進行反向傳播或更新
int main(int argc, char **argv)
{
    if (argc != 3 && argc != 4)
    {
        fprintf(stderr, "Usage: %s model.bin seed [bytes]\n", argv[0]);
        return 1;
    }
    size_t seed_len = strlen(argv[2]);
    if (seed_len == 0)
    {
        fprintf(stderr, "Seed must not be empty.\n");
        return 1;
    }
    int count = DEFAULT_BYTES;
    if (argc == 4)
    {
        char *end = NULL;
        long value = strtol(argv[3], &end, 10);
        if (end == argv[3] || *end != '\0' || value < 1 || value > MAX_BYTES)
        {
            fprintf(stderr, "Bytes must be between 1 and %d.\n", MAX_BYTES);
            return 1;
        }
        count = (int)value;
    }
    if (!load_model(argv[1]))
    {
        return 1;
    }

    // 只保留最近 T 個位元組作為上下文
    unsigned char context[T];
    size_t length = seed_len < T ? seed_len : T;
    memcpy(context, argv[2] + seed_len - length, length);
    if (fwrite(argv[2], 1, seed_len, stdout) != seed_len)
    {
        fprintf(stderr, "Could not write output.\n");
        return 1;
    }

    // 逐步預測、抽樣，再把新位元組放入上下文
    for (int step = 0; step < count; ++step)
    {
        forward(context, NULL, (int)length);
        const float *prob = model_prob((int)length - 1);
        int next = sample_byte(prob);
        if (next < 0)
        {
            fprintf(stderr, "Invalid probabilities; generation stopped.\n");
            return 1;
        }
        if (putchar(next) == EOF)
        {
            fprintf(stderr, "Could not write output.\n");
            return 1;
        }
        if (length < T)
        {
            context[length++] = (unsigned char)next;
        }
        else
        {
            memmove(context, context + 1, T - 1);
            context[T - 1] = (unsigned char)next;
        }
    }
    if (fflush(stdout) == EOF)
    {
        fprintf(stderr, "Could not flush output.\n");
        return 1;
    }
    return 0;
}

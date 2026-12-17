/* TinyLLM: a small byte-level, single-head causal transformer. */
/* Educational CPU prototype, not a general-purpose assistant. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tinyllm.h"

// 初始化範圍、機率下限、亂數種子與無偏差標記
#define INITIAL_WEIGHT_SCALE 0.08f
#define MIN_PROBABILITY 1e-30f
#define RNG_SEED 123456789u
#define NO_BIAS (-1)

float p[NP], grad[NP];
#define P(o, i, j, n) p[(o) + (i) * (n) + (j)]
#define G(o, i, j, n) grad[(o) + (i) * (n) + (j)]

typedef struct 
{
    float x[T][D], q[T][D], k[T][D], v[T][D];
    float att[T][T], a[T][D], r[T][D], h[T][F], z[T][D];
    float prob[T][V];
} Cache;
static Cache c;

static uint32_t rng = RNG_SEED;
uint32_t random_u32(void) 
{
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
float uniform(void) 
{
    return (random_u32() + 0.5f) / 4294967296.0f;
}
// 權重初始化為小隨機值，偏差初始化為零。
void init_model(void)
{
    for (int i = 0; i < NP; ++i)
    {
        p[i] = (uniform() * 2.0f - 1.0f) * INITIAL_WEIGHT_SCALE;
    }
    memset(p + B1, 0, (W2 - B1) * sizeof *p);
    memset(p + B2, 0, (OUT - B2) * sizeof *p);
    memset(p + BOUT, 0, (NP - BOUT) * sizeof *p);
}

// 線性層：out = in × W + b；b < 0 表示不使用偏差。
static void linear(const float *in, float *out, int ni, int no, int w, int b)
{
    for (int j = 0; j < no; ++j)
    {
        float sum = b >= 0 ? p[b + j] : 0.0f;
        for (int i = 0; i < ni; ++i)
        {
            sum += in[i] * P(w, i, j, no);
        }
        out[j] = sum;
    }
}

// 將線性層的梯度累加到參數與輸入。
static void linear_back(const float *in, const float *dout, float *din,
        int ni, int no, int w, int b)
{
    for (int j = 0; j < no; ++j)
    {
        if (b >= 0)
        {
            grad[b + j] += dout[j];
        }
        for (int i = 0; i < ni; ++i)
        {
            G(w, i, j, no) += in[i] * dout[j];
            din[i] += P(w, i, j, no) * dout[j];
        }
    }
}

// 減去最大值可避免指數運算溢位。
static void softmax(float *a, int n)
{
    float max = a[0], sum = 0.0f;
    for (int i = 1; i < n; ++i)
    {
        if (a[i] > max)
        {
            max = a[i];
        }
    }
    for (int i = 0; i < n; ++i)
    {
        a[i] = expf(a[i] - max);
        sum += a[i];
    }
    for (int i = 0; i < n; ++i)
    {
        a[i] /= sum;
    }
}

// 前向傳播：每個位置僅關注自己與更早的位元組。
float forward(const unsigned char *input, const unsigned char *target, int n)
{
    float loss = 0.0f;
    memset(&c, 0, sizeof c);
    for (int t = 0; t < n; ++t)
    {
        for (int i = 0; i < D; ++i)
        {
            c.x[t][i] = P(EMB, input[t], i, D) + P(POS, t, i, D);
        }
        linear(c.x[t], c.q[t], D, D, WQ, NO_BIAS);
        linear(c.x[t], c.k[t], D, D, WK, NO_BIAS);
        linear(c.x[t], c.v[t], D, D, WV, NO_BIAS);
    }
    for (int t = 0; t < n; ++t)
    {
        for (int s = 0; s <= t; ++s)
        {
            float dot = 0.0f;
            for (int i = 0; i < D; ++i)
            {
                dot += c.q[t][i] * c.k[s][i];
            }
            c.att[t][s] = dot / sqrtf((float)D);
        }
        softmax(c.att[t], t + 1);
        for (int s = 0; s <= t; ++s)
        {
            for (int i = 0; i < D; ++i)
            {
                c.a[t][i] += c.att[t][s] * c.v[s][i];
            }
        }
        linear(c.a[t], c.r[t], D, D, WO, NO_BIAS);
        for (int i = 0; i < D; ++i)
        {
            c.r[t][i] += c.x[t][i];
        }
        linear(c.r[t], c.h[t], D, F, W1, B1);
        for (int i = 0; i < F; ++i)
        {
            c.h[t][i] = tanhf(c.h[t][i]);
        }
        linear(c.h[t], c.z[t], F, D, W2, B2);
        for (int i = 0; i < D; ++i)
        {
            c.z[t][i] += c.r[t][i];
        }
        linear(c.z[t], c.prob[t], D, V, OUT, BOUT);
        softmax(c.prob[t], V);
        if (target != NULL)
        {
            loss -= logf(fmaxf(c.prob[t][target[t]], MIN_PROBABILITY));
        }
    }
    return target != NULL ? loss / n : 0.0f;
}

// 反向傳播：交叉熵 → 殘差層 → 注意力 → 嵌入。
void backward(const unsigned char *input, const unsigned char *target, int n)
{
    float dx[T][D] = {{0}}, dq[T][D] = {{0}}, dk[T][D] = {{0}};
    float dv[T][D] = {{0}}, da[T][D] = {{0}};
    memset(grad, 0, sizeof grad);
    for (int t = 0; t < n; ++t)
    {
        float dl[V], dz[D] = {0}, dr[D] = {0}, dh[F] = {0};
        for (int j = 0; j < V; ++j)
        {
            dl[j] = (c.prob[t][j] - (j == target[t] ? 1.0f : 0.0f)) / n;
        }
        linear_back(c.z[t], dl, dz, D, V, OUT, BOUT);
        linear_back(c.h[t], dz, dh, F, D, W2, B2);
        for (int i = 0; i < D; ++i)
        {
            dr[i] = dz[i];
        }
        for (int i = 0; i < F; ++i)
        {
            dh[i] *= 1.0f - c.h[t][i] * c.h[t][i];
        }
        linear_back(c.r[t], dh, dr, D, F, W1, B1);
        linear_back(c.a[t], dr, da[t], D, D, WO, NO_BIAS);
        for (int i = 0; i < D; ++i)
        {
            dx[t][i] += dr[i];
        }
    }
    // 注意力反向：先經過加權和，再經過 softmax
    for (int t = 0; t < n; ++t)
    {
        float ds[T] = {0}, weighted = 0.0f;
        for (int s = 0; s <= t; ++s)
        {
            for (int i = 0; i < D; ++i)
            {
                dv[s][i] += c.att[t][s] * da[t][i];
                ds[s] += da[t][i] * c.v[s][i];
            }
            weighted += ds[s] * c.att[t][s];
        }
        for (int s = 0; s <= t; ++s)
        {
            float dscore = c.att[t][s] * (ds[s] - weighted) / sqrtf((float)D);
            for (int i = 0; i < D; ++i)
            {
                dq[t][i] += dscore * c.k[s][i];
                dk[s][i] += dscore * c.q[t][i];
            }
        }
    }
    // 把 Q、K、V 梯度送回輸入及詞元／位置嵌入
    for (int t = 0; t < n; ++t)
    {
        linear_back(c.x[t], dq[t], dx[t], D, D, WQ, NO_BIAS);
        linear_back(c.x[t], dk[t], dx[t], D, D, WK, NO_BIAS);
        linear_back(c.x[t], dv[t], dx[t], D, D, WV, NO_BIAS);
        for (int i = 0; i < D; ++i)
        {
            G(EMB, input[t], i, D) += dx[t][i];
            G(POS, t, i, D) += dx[t][i];
        }
    }
}
// 簡易權重檔：標記、維度、浮點權重（同平台使用）
static const char model_magic[8] = "TLLMv1";

int save_model(const char *path)
{
    FILE *file = fopen(path, "wbx");
    if (file == NULL)
    {
        perror("save model");
        return 0;
    }
    const uint32_t dims[5] = {V, T, D, F, NP};
    int ok = fwrite(model_magic, 1, sizeof model_magic, file) == sizeof model_magic &&
             fwrite(dims, sizeof dims[0], 5, file) == 5 &&
             fwrite(p, sizeof p[0], NP, file) == NP;
    if (fclose(file) != 0)
    {
        ok = 0;
    }
    if (!ok)
    {
        fprintf(stderr, "Could not save model.\n");
    }
    return ok;
}

int load_model(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL)
    {
        perror("load model");
        return 0;
    }
    char magic[8];
    uint32_t dims[5];
    int ok = fread(magic, 1, sizeof magic, file) == sizeof magic &&
             memcmp(magic, model_magic, sizeof magic) == 0 &&
             fread(dims, sizeof dims[0], 5, file) == 5 &&
             dims[0] == V && dims[1] == T && dims[2] == D &&
             dims[3] == F && dims[4] == NP &&
             fread(p, sizeof p[0], NP, file) == NP;
    if (fclose(file) != 0)
    {
        ok = 0;
    }
    if (ok)
    {
        for (int i = 0; i < NP; ++i)
        {
            if (!isfinite(p[i]))
            {
                ok = 0;
                break;
            }
        }
    }
    if (!ok)
    {
        fprintf(stderr, "Invalid or incompatible model file.\n");
    }
    return ok;
}

// 取得最近一次前向計算的機率
const float *model_prob(int position)
{
    if (position < 0 || position >= T)
    {
        return NULL;
    }
    return c.prob[position];
}

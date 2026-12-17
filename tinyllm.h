#ifndef TINYLLM_H
#define TINYLLM_H

#include <stdint.h>

// V：位元組詞彙數；T：上下文長度；D：模型寬度；F：前饋層寬度
#define V 256
#define T 16
#define D 32
#define F 64

// 各矩陣在一維參數陣列中的起點；NP 是參數總數
enum
{
    EMB = 0, POS = EMB + V * D,
    WQ = POS + T * D, WK = WQ + D * D, WV = WK + D * D,
    WO = WV + D * D, W1 = WO + D * D, B1 = W1 + D * F,
    W2 = B1 + F, B2 = W2 + F * D,
    OUT = B2 + D, BOUT = OUT + D * V, NP = BOUT + V
};

// 訓練程式使用參數與梯度；動量只屬於訓練程式
extern float p[NP], grad[NP];
uint32_t random_u32(void);
float uniform(void);
void init_model(void);
float forward(const unsigned char *input, const unsigned char *target, int n);
void backward(const unsigned char *input, const unsigned char *target, int n);
const float *model_prob(int position);
int save_model(const char *path);
int load_model(const char *path);

#endif

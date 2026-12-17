#include "tinyllm.h"
#include <math.h>
#include <stdio.h>

// 用中央差分比較損失對參數的數值梯度與反向傳播梯度。
// 此測試只抽查少數參數，不能證明整個模型完全正確。
typedef struct
{
    const char *name;
    int begin;
    int end;
} ParameterGroup;

int main(void)
{
    const unsigned char sample[] = "a tiny model can learn";
    const float step = 0.01f;
    const float abs_tolerance = 0.0001f;
    const float rel_tolerance = 0.05f;
    const float min_signal = 0.0003f;
    const ParameterGroup groups[] =
    {
        {"EMB", EMB, POS}, {"POS", POS, WQ},
        {"WQ", WQ, WK}, {"WK", WK, WV}, {"WV", WV, WO},
        {"WO", WO, W1}, {"W1", W1, B1}, {"B1", B1, W2},
        {"W2", W2, B2}, {"B2", B2, OUT},
        {"OUT", OUT, BOUT}, {"BOUT", BOUT, NP}
    };
    int failed = 0;
    int inconclusive = 0;

    init_model();
    // 測試專用：放大注意力路徑，使數值梯度不被單精度雜訊淹沒。
    const float attention_test_scale = 4.0f;
    for (int i = EMB; i < W1; ++i)
    {
        p[i] *= attention_test_scale;
    }
    float loss = forward(sample, sample + 1, T);
    if (!isfinite(loss))
    {
        fprintf(stderr, "Initial loss is not finite.\n");
        return 1;
    }
    backward(sample, sample + 1, T);
    printf("Initial loss: %.6f\n", loss);

    // 每組先挑解析梯度絕對值最大的參數，減少浮點雜訊的影響。
    for (size_t g = 0; g < sizeof groups / sizeof groups[0]; ++g)
    {
        int best = groups[g].begin;
        for (int i = groups[g].begin; i < groups[g].end; ++i)
        {
            if (!isfinite(grad[i]))
            {
                fprintf(stderr, "%s: non-finite gradient\n", groups[g].name);
                return 1;
            }
            if (fabsf(grad[i]) > fabsf(grad[best]))
            {
                best = i;
            }
        }

        // 對同一個參數加減微小值，再用兩次損失的差估計導數。
        float original = p[best];
        float analytical = grad[best];
        float above = original + step;
        float below = original - step;
        p[best] = above;
        float high_loss = forward(sample, sample + 1, T);
        p[best] = below;
        float low_loss = forward(sample, sample + 1, T);
        p[best] = original;
        float numerical = (high_loss - low_loss) / (above - below);
        if (!isfinite(high_loss) || !isfinite(low_loss) || !isfinite(numerical))
        {
            printf("%s[%d]: non-finite result\n", groups[g].name, best);
            ++failed;
            continue;
        }
        float error = fabsf(numerical - analytical);
        float scale = fmaxf(fabsf(numerical), fabsf(analytical));
        const char *status;
        if (error > abs_tolerance + rel_tolerance * scale)
        {
            status = "FAIL";
            ++failed;
        }
        else if (scale < min_signal)
        {
            // 太接近零時單精度差分不可靠，不當作通過。
            status = "INCONCLUSIVE";
            ++inconclusive;
        }
        else
        {
            status = "PASS";
        }
        printf("%s[%d]: analytic=%.8g numeric=%.8g error=%.8g %s\n",
               groups[g].name, best, analytical, numerical, error, status);
    }

    printf("Failed: %d, inconclusive: %d\n", failed, inconclusive);
    if (failed != 0)
    {
        return 1;
    }
    if (inconclusive != 0)
    {
        return 2;
    }
    return 0;
}

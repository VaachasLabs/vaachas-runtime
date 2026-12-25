#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "quants.h"

#include "arch-fallback.h"

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            const GGML_F32_VEC ax = GGML_F32_VEC_LOAD(values);
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

static inline float vaachas_load_f32le(const uint8_t * p) {
    const uint32_t v = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    float f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

static inline int vaachas_u6_code(const uint8_t * qs, int index) {
    const int bit = index*6;
    const int byte = bit/8;
    const int off = bit%8;
    uint32_t v = qs[byte];
    if (off > 2) {
        v |= (uint32_t) qs[byte + 1] << 8;
    }
    return (int) ((v >> off) & 63);
}

#if defined(_MSC_VER)
#define VAACHAS_LUT_ALIGN __declspec(align(64))
#else
#define VAACHAS_LUT_ALIGN __attribute__((aligned(64)))
#endif
VAACHAS_LUT_ALIGN static const float vaachas_trit_lut[243][8] = {
    {-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,-1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,+0.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,-1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+0.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,-1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,-1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,-1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+0.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+0.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+0.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {-1.0f,+1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+0.0f,+1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
    {+1.0f,+1.0f,+1.0f,+1.0f,+1.0f,+0.0f,+0.0f,+0.0f},
};

static inline float vaachas_trit(const uint8_t * qs, int pos) {
    return vaachas_trit_lut[qs[pos/5]][pos%5];
}

static inline uint16_t vaachas_v2_load_u16le(const uint8_t * p) {
    return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
}

static inline int vaachas_v2_trit_qs(uint8_t qp, int digit) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    const uint8_t q = (uint8_t) (qp*pow3[digit]);
    return (int) (((uint16_t) q*3) >> 8) - 1;
}

static inline int vaachas_v2_trit_qh(uint8_t qp, int digit) {
    static const uint8_t pow3[4] = { 1, 3, 9, 27 };
    const uint8_t q = (uint8_t) (qp*pow3[digit]);
    return (int) (((uint16_t) q*3) >> 8) - 1;
}

#if (defined(GGML_AVX2) && defined(GGML_FMA)) || defined(GGML_AVX512)
static inline float vaachas_hsum8_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}
#endif

static void vaachas_vec_dot_impl(
        const uint8_t * GGML_RESTRICT row,
        const float * GGML_RESTRICT y,
        float * GGML_RESTRICT s,
        int group,
        int nplanes,
        int ngroups,
        int coeff_plane_bytes,
        int plane_bytes) {
    const uint8_t * coeff_qs = row + 2*4*nplanes;
    const uint8_t * planes = coeff_qs + nplanes*coeff_plane_bytes;

    float sumf = 0.0f;

    for (int p = 0; p < nplanes; ++p) {
        const float cmin = vaachas_load_f32le(row + p*4);
        const float cstep = vaachas_load_f32le(row + 4*nplanes + p*4);
        const uint8_t * cq = coeff_qs + p*coeff_plane_bytes;
        const uint8_t * qs = planes + p*plane_bytes;

        for (int g = 0; g < ngroups; ++g) {
            const int base = g*group;
            const int end = base + group;
            int pos = base;
            float sum = 0.0f;

            while (pos < end) {
                sum += vaachas_trit(qs, pos)*y[pos];
                ++pos;
            }

            const float coeff = cmin + (float) vaachas_u6_code(cq, g)*cstep;
            sumf += coeff*sum;
        }
    }

    *s = sumf;
}

#if (defined(GGML_AVX2) && defined(GGML_FMA)) || defined(GGML_AVX512)
#if defined(GGML_AVX512)
static inline __m512 vaachas_trit_triple(const uint8_t * qs, int pos) {
    const uint8_t * q = qs + pos/5;
    __m512 v = _mm512_mask_expandloadu_ps(_mm512_setzero_ps(), 0x001f, vaachas_trit_lut[q[0]]);
    v = _mm512_mask_expandloadu_ps(v, 0x03e0, vaachas_trit_lut[q[1]]);
    v = _mm512_mask_expandloadu_ps(v, 0x7c00, vaachas_trit_lut[q[2]]);
    return v;
}

#define VAACHAS_AVX512_TRIPLES(nplanes) \
    while (pos + 14 < end) { \
        const __m512 act = _mm512_maskz_loadu_ps(0x7fff, y + pos); \
        acc0a512 = _mm512_fmadd_ps(vaachas_trit_triple(qs0, pos), act, acc0a512); \
        acc1a512 = _mm512_fmadd_ps(vaachas_trit_triple(qs1, pos), act, acc1a512); \
        if ((nplanes) == 3) acc2a512 = _mm512_fmadd_ps(vaachas_trit_triple(qs2, pos), act, acc2a512); \
        pos += 15; \
    }

#define VAACHAS_HSUM512(v) _mm512_reduce_add_ps(v)
#define VAACHAS_ZMM __m512
#define VAACHAS_ZMM_ZERO() _mm512_setzero_ps()
#else
#define VAACHAS_AVX512_TRIPLES(nplanes)
#define VAACHAS_HSUM512(v) 0.0f
#define VAACHAS_ZMM float
#define VAACHAS_ZMM_ZERO() 0.0f
#endif

#define VAACHAS_TRIT_VEC(qs, pos) _mm256_loadu_ps(vaachas_trit_lut[(qs)[(pos)/5]])

#endif

static void vaachas_v2_dequantize_row_impl(
        const uint8_t * GGML_RESTRICT row,
        float * GGML_RESTRICT y,
        int width,
        int nplanes,
        int qb,
        int qhbytes,
        int coeffbytes,
        int nsuperblocks) {
    const int group = 5*qb + 4*qhbytes;
    const int weights_per_sb = VT_V2_GROUPS_PER_SUPERBLOCK*group;
    const int qs_bytes = nplanes*VT_V2_GROUPS_PER_SUPERBLOCK*qb;
    const int qh_bytes = nplanes*VT_V2_GROUPS_PER_SUPERBLOCK*qhbytes;
    const int sb_bytes = qs_bytes + qh_bytes + coeffbytes;
    const uint8_t * superblocks = row + 2*4*nplanes;

    assert(width == weights_per_sb*nsuperblocks);

    for (int j = 0; j < width; ++j) {
        y[j] = 0.0f;
    }

    for (int sb = 0; sb < nsuperblocks; ++sb) {
        const uint8_t * block = superblocks + sb*sb_bytes;
        const uint8_t * coeff = block + qs_bytes + qh_bytes;

        for (int p = 0; p < nplanes; ++p) {
            const float cmin = vaachas_load_f32le(row + p*4);
            const float cstep = vaachas_load_f32le(row + 4*nplanes + p*4);

            for (int g = 0; g < VT_V2_GROUPS_PER_SUPERBLOCK; ++g) {
                const int unit = p*VT_V2_GROUPS_PER_SUPERBLOCK + g;
                const float c = cmin + (float) coeff[unit]*cstep;
                const uint8_t * qs = block + unit*qb;
                const uint8_t * qh = block + qs_bytes + unit*qhbytes;
                float * out = y + sb*weights_per_sb + g*group;

                for (int j = 0; j < qb; ++j) {
                    for (int t = 0; t < 5; ++t) {
                        out[j + qb*t] += c*(float) vaachas_v2_trit_qs(qs[j], t);
                    }
                }
                for (int h = 0; h < qhbytes; ++h) {
                    for (int k = 0; k < 4; ++k) {
                        out[5*qb + 4*h + k] += c*(float) vaachas_v2_trit_qh(qh[h], k);
                    }
                }
            }
        }
    }
}

void dequantize_row_vt3w6656v2(const block_vt3w6656v2 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k == QK_VT3W6656_V2);
    UNUSED(k);
    vaachas_v2_dequantize_row_impl((const uint8_t *) x, y, QK_VT3W6656_V2, 3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, VT3W6656_V2_NSUPERBLOCKS);
}

void dequantize_row_vt3w4096v2(const block_vt3w4096v2 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k == QK_VT3W4096_V2);
    UNUSED(k);
    vaachas_v2_dequantize_row_impl((const uint8_t *) x, y, QK_VT3W4096_V2, 3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, VT3W4096_V2_NSUPERBLOCKS);
}

void dequantize_row_vt2w6656v2(const block_vt2w6656v2 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k == QK_VT2W6656_V2);
    UNUSED(k);
    vaachas_v2_dequantize_row_impl((const uint8_t *) x, y, QK_VT2W6656_V2, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, VT2W6656_V2_NSUPERBLOCKS);
}

void dequantize_row_vt2w19968v2(const block_vt2w19968v2 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k == QK_VT2W19968_V2);
    UNUSED(k);
    vaachas_v2_dequantize_row_impl((const uint8_t *) x, y, QK_VT2W19968_V2, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, VT2W19968_V2_NSUPERBLOCKS);
}

void dequantize_row_vq4g128v2(const block_vq4g128v2 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k == QK_VQ4G128_V2);
    UNUSED(k);

    for (int g = 0; g < VQ4G128_V2_NGROUPS; ++g) {
        const float d = GGML_CPU_FP16_TO_FP32(vaachas_v2_load_u16le(x->scales + 2*g));
        const uint8_t * qs = x->qs + g*VQ4G128_V2_QS_GROUP_BYTES;
        float * out = y + g*VQ4G128_V2_GROUP;

        for (int j = 0; j < VQ4G128_V2_QS_GROUP_BYTES; ++j) {
            const uint8_t q = qs[j];
            out[j] = (float) ((q & 0x0f) - 7)*d;
            out[j + VQ4G128_V2_QS_GROUP_BYTES] = (float) ((q >> 4) - 7)*d;
        }
    }
}

#if (defined(GGML_AVX2) && defined(GGML_FMA)) || defined(GGML_AVX512)
static inline __m256i vaachas_v2_decode_biased16_avx2(__m256i q16, int digit) {
    static const uint16_t pow3[5] = { 1, 3, 9, 27, 81 };
    __m256i v = _mm256_mullo_epi16(q16, _mm256_set1_epi16((short) pow3[digit]));
    v = _mm256_and_si256(v, _mm256_set1_epi16(0xff));
    return _mm256_mulhi_epu16(v, _mm256_set1_epi16(768));
}

static inline __m256 vaachas_v2_signed8_avx2(__m256i d16, int upper) {
    const __m128i d8 = upper ? _mm256_extracti128_si256(d16, 1) : _mm256_castsi256_si128(d16);
    const __m256i d32 = _mm256_cvtepu16_epi32(d8);
    return _mm256_sub_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(1.0f));
}

static inline __m256 vaachas_v2_zero_tail8_ps(__m256 v, int nvalid) {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(nvalid), lanes);
    return _mm256_and_ps(v, _mm256_castsi256_ps(mask));
}

#define VAACHAS_V2_DEFINE_UNIT_DOT_AVX2(NAME, QB, QHB) \
static inline float NAME(const uint8_t * GGML_RESTRICT qs, const uint8_t * GGML_RESTRICT qh, const float * GGML_RESTRICT ygroup) { \
    __m256 acc0 = _mm256_setzero_ps(); \
    __m256 acc1 = _mm256_setzero_ps(); \
    for (int jb = 0; jb < (QB); jb += 16) { \
        const __m256i q16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (qs + jb))); \
        for (int t = 0; t < 5; ++t) { \
            const __m256i d16 = vaachas_v2_decode_biased16_avx2(q16, t); \
            const float * y = ygroup + (QB)*t + jb; \
            const __m256 w0 = vaachas_v2_signed8_avx2(d16, 0); \
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(y), acc0); \
            if ((QB) - jb > 8) { \
                __m256 w1 = vaachas_v2_signed8_avx2(d16, 1); \
                const int nvalid = (QB) - jb - 8; \
                if (nvalid < 8) { \
                    w1 = vaachas_v2_zero_tail8_ps(w1, nvalid); \
                } \
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(y + 8), acc1); \
            } \
        } \
    } \
    float sum = vaachas_hsum8_ps(_mm256_add_ps(acc0, acc1)); \
    for (int h = 0; h < (QHB); ++h) { \
        for (int k = 0; k < 4; ++k) { \
            sum += (float) vaachas_v2_trit_qh(qh[h], k)*ygroup[5*(QB) + 4*h + k]; \
        } \
    } \
    return sum; \
}

VAACHAS_V2_DEFINE_UNIT_DOT_AVX2(vaachas_v2_unit_dot64_avx2, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES)
VAACHAS_V2_DEFINE_UNIT_DOT_AVX2(vaachas_v2_unit_dot128_avx2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES)

#if defined(GGML_AVX512)
static inline __m512 vaachas_v2_signed16_avx512(__m128i qbytes, int digit) {
    static const uint16_t pow3[5] = { 1, 3, 9, 27, 81 };
    const __m256i q16 = _mm256_cvtepu8_epi16(qbytes);
    __m256i v = _mm256_mullo_epi16(q16, _mm256_set1_epi16((short) pow3[digit]));
    v = _mm256_and_si256(v, _mm256_set1_epi16(0xff));
    v = _mm256_mulhi_epu16(v, _mm256_set1_epi16(768));
    const __m512i d32 = _mm512_cvtepu16_epi32(v);
    return _mm512_sub_ps(_mm512_cvtepi32_ps(d32), _mm512_set1_ps(1.0f));
}

static inline __m512 vaachas_v2_zero_tail16_ps(__m512 v, int nvalid) {
    const __mmask16 mask = (__mmask16) ((1u << nvalid) - 1u);
    return _mm512_maskz_mov_ps(mask, v);
}

#define VAACHAS_V2_DEFINE_UNIT_DOT_AVX512(NAME, QB, QHB) \
static inline float NAME(const uint8_t * GGML_RESTRICT qs, const uint8_t * GGML_RESTRICT qh, const float * GGML_RESTRICT ygroup) { \
    __m512 acc = _mm512_setzero_ps(); \
    for (int jb = 0; jb < (QB); jb += 16) { \
        const __m128i qbytes = _mm_loadu_si128((const __m128i *) (qs + jb)); \
        for (int t = 0; t < 5; ++t) { \
            __m512 w = vaachas_v2_signed16_avx512(qbytes, t); \
            const int nvalid = (QB) - jb < 16 ? (QB) - jb : 16; \
            if (nvalid < 16) { \
                w = vaachas_v2_zero_tail16_ps(w, nvalid); \
            } \
            acc = _mm512_fmadd_ps(w, _mm512_loadu_ps(ygroup + (QB)*t + jb), acc); \
        } \
    } \
    float sum = _mm512_reduce_add_ps(acc); \
    for (int h = 0; h < (QHB); ++h) { \
        for (int k = 0; k < 4; ++k) { \
            sum += (float) vaachas_v2_trit_qh(qh[h], k)*ygroup[5*(QB) + 4*h + k]; \
        } \
    } \
    return sum; \
}

VAACHAS_V2_DEFINE_UNIT_DOT_AVX512(vaachas_v2_unit_dot64_avx512, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES)
VAACHAS_V2_DEFINE_UNIT_DOT_AVX512(vaachas_v2_unit_dot128_avx512, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES)
#endif
#endif

static void vaachas_v2_vec_dot_impl(
        const uint8_t * GGML_RESTRICT row,
        const float * GGML_RESTRICT y,
        float * GGML_RESTRICT s,
        int nplanes,
        int qb,
        int qhbytes,
        int coeffbytes,
        int nsuperblocks) {
    const int group = 5*qb + 4*qhbytes;
    const int weights_per_sb = VT_V2_GROUPS_PER_SUPERBLOCK*group;
    const int qs_bytes = nplanes*VT_V2_GROUPS_PER_SUPERBLOCK*qb;
    const int qh_bytes = nplanes*VT_V2_GROUPS_PER_SUPERBLOCK*qhbytes;
    const int sb_bytes = qs_bytes + qh_bytes + coeffbytes;
    const uint8_t * superblocks = row + 2*4*nplanes;

    float sumf = 0.0f;

    for (int sb = 0; sb < nsuperblocks; ++sb) {
        const uint8_t * block = superblocks + sb*sb_bytes;
        const uint8_t * coeff = block + qs_bytes + qh_bytes;

        for (int p = 0; p < nplanes; ++p) {
            const float cmin = vaachas_load_f32le(row + p*4);
            const float cstep = vaachas_load_f32le(row + 4*nplanes + p*4);

            for (int g = 0; g < VT_V2_GROUPS_PER_SUPERBLOCK; ++g) {
                const int unit = p*VT_V2_GROUPS_PER_SUPERBLOCK + g;
                const float c = cmin + (float) coeff[unit]*cstep;
                const uint8_t * qs = block + unit*qb;
                const uint8_t * qh = block + qs_bytes + unit*qhbytes;
                const float * ygroup = y + sb*weights_per_sb + g*group;
                float sum = 0.0f;

#if (defined(GGML_AVX2) && defined(GGML_FMA)) || defined(GGML_AVX512)
#if defined(GGML_AVX512)
                if (qb == VT3_V2_QB) {
                    sum = vaachas_v2_unit_dot64_avx512(qs, qh, ygroup);
                } else {
                    sum = vaachas_v2_unit_dot128_avx512(qs, qh, ygroup);
                }
#else
                if (qb == VT3_V2_QB) {
                    sum = vaachas_v2_unit_dot64_avx2(qs, qh, ygroup);
                } else {
                    sum = vaachas_v2_unit_dot128_avx2(qs, qh, ygroup);
                }
#endif
#else
                for (int j = 0; j < qb; ++j) {
                    for (int t = 0; t < 5; ++t) {
                        sum += (float) vaachas_v2_trit_qs(qs[j], t)*ygroup[j + qb*t];
                    }
                }
                for (int h = 0; h < qhbytes; ++h) {
                    for (int k = 0; k < 4; ++k) {
                        sum += (float) vaachas_v2_trit_qh(qh[h], k)*ygroup[5*qb + 4*h + k];
                    }
                }
#endif

                sumf += c*sum;
            }
        }
    }

    *s = sumf;
}

void ggml_vec_dot_vt3w6656v2_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n == QK_VT3W6656_V2);
    assert(nrc == 1);
    UNUSED(n);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    vaachas_v2_vec_dot_impl((const uint8_t *) vx, (const float *) vy, s, 3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, VT3W6656_V2_NSUPERBLOCKS);
}

void ggml_vec_dot_vt3w4096v2_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n == QK_VT3W4096_V2);
    assert(nrc == 1);
    UNUSED(n);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    vaachas_v2_vec_dot_impl((const uint8_t *) vx, (const float *) vy, s, 3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, VT3W4096_V2_NSUPERBLOCKS);
}

void ggml_vec_dot_vt2w6656v2_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n == QK_VT2W6656_V2);
    assert(nrc == 1);
    UNUSED(n);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    vaachas_v2_vec_dot_impl((const uint8_t *) vx, (const float *) vy, s, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, VT2W6656_V2_NSUPERBLOCKS);
}

void ggml_vec_dot_vt2w19968v2_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n == QK_VT2W19968_V2);
    assert(nrc == 1);
    UNUSED(n);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    vaachas_v2_vec_dot_impl((const uint8_t *) vx, (const float *) vy, s, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, VT2W19968_V2_NSUPERBLOCKS);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
static inline __m512 vaachas_v2_vq4_dot64_avx512(__m512i qv, const float * GGML_RESTRICT y) {
    __m512 acc = _mm512_setzero_ps();
#define VAACHAS_V2_VQ4_CHUNK(i) do { \
        const __m128i q16 = _mm512_extracti32x4_epi32(qv, i); \
        const __m512i q32 = _mm512_cvtepi8_epi32(q16); \
        const __m512 qf = _mm512_cvtepi32_ps(q32); \
        acc = _mm512_fmadd_ps(qf, _mm512_loadu_ps(y + 16*(i)), acc); \
    } while (0)
    VAACHAS_V2_VQ4_CHUNK(0);
    VAACHAS_V2_VQ4_CHUNK(1);
    VAACHAS_V2_VQ4_CHUNK(2);
    VAACHAS_V2_VQ4_CHUNK(3);
#undef VAACHAS_V2_VQ4_CHUNK
    return acc;
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 vaachas_v2_vq4_dot8_avx2(__m128i qv, const float * GGML_RESTRICT y, __m256 acc) {
    const __m256i q32 = _mm256_cvtepi8_epi32(qv);
    const __m256 qf = _mm256_cvtepi32_ps(q32);
    return _mm256_fmadd_ps(qf, _mm256_loadu_ps(y), acc);
}

static inline void vaachas_v2_vq4_dot32_avx2(__m256i qv, const float * GGML_RESTRICT y, __m256 * acc0, __m256 * acc1) {
    const __m128i qlo = _mm256_castsi256_si128(qv);
    const __m128i qhi = _mm256_extracti128_si256(qv, 1);
    *acc0 = vaachas_v2_vq4_dot8_avx2(qlo, y, *acc0);
    *acc1 = vaachas_v2_vq4_dot8_avx2(_mm_srli_si128(qlo, 8), y + 8, *acc1);
    *acc0 = vaachas_v2_vq4_dot8_avx2(qhi, y + 16, *acc0);
    *acc1 = vaachas_v2_vq4_dot8_avx2(_mm_srli_si128(qhi, 8), y + 24, *acc1);
}

static inline float vaachas_v2_hsum8_ps_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 sum = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehl_ps(sum, sum);
    const __m128 sums = _mm_add_ps(sum, shuf);
    const __m128 lanes = _mm_add_ss(sums, _mm_movehdup_ps(sums));
    return _mm_cvtss_f32(lanes);
}
#endif

void ggml_vec_dot_vq4g128v2_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n == QK_VQ4G128_V2);
    assert(nrc == 1);
    UNUSED(n);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_vq4g128v2 * GGML_RESTRICT x = vx;
    const float           * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
    const __m512i nibble_mask = _mm512_set1_epi8(0x0f);
    const __m512i seven = _mm512_set1_epi8(7);
    for (int g = 0; g < VQ4G128_V2_NGROUPS; ++g) {
        const float d = GGML_CPU_FP16_TO_FP32(vaachas_v2_load_u16le(x->scales + 2*g));
        const uint8_t * qs = x->qs + g*VQ4G128_V2_QS_GROUP_BYTES;
        const float * ygroup = y + g*VQ4G128_V2_GROUP;
        const __m512i packed = _mm512_loadu_si512((const void *) qs);
        const __m512i low = _mm512_sub_epi8(_mm512_and_si512(packed, nibble_mask), seven);
        const __m512i high = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(packed, 4), nibble_mask), seven);
        const __m512 lowdot = vaachas_v2_vq4_dot64_avx512(low, ygroup);
        const __m512 highdot = vaachas_v2_vq4_dot64_avx512(high, ygroup + VQ4G128_V2_QS_GROUP_BYTES);
        sumf += d*_mm512_reduce_add_ps(_mm512_add_ps(lowdot, highdot));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i seven = _mm256_set1_epi8(7);
    for (int g = 0; g < VQ4G128_V2_NGROUPS; ++g) {
        const float d = GGML_CPU_FP16_TO_FP32(vaachas_v2_load_u16le(x->scales + 2*g));
        const uint8_t * qs = x->qs + g*VQ4G128_V2_QS_GROUP_BYTES;
        const float * ygroup = y + g*VQ4G128_V2_GROUP;
        const __m256i packed0 = _mm256_loadu_si256((const __m256i *) qs);
        const __m256i packed1 = _mm256_loadu_si256((const __m256i *) (qs + 32));
        const __m256i low0 = _mm256_sub_epi8(_mm256_and_si256(packed0, nibble_mask), seven);
        const __m256i low1 = _mm256_sub_epi8(_mm256_and_si256(packed1, nibble_mask), seven);
        const __m256i high0 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed0, 4), nibble_mask), seven);
        const __m256i high1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed1, 4), nibble_mask), seven);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        vaachas_v2_vq4_dot32_avx2(low0, ygroup, &acc0, &acc1);
        vaachas_v2_vq4_dot32_avx2(low1, ygroup + 32, &acc0, &acc1);
        vaachas_v2_vq4_dot32_avx2(high0, ygroup + VQ4G128_V2_QS_GROUP_BYTES, &acc2, &acc3);
        vaachas_v2_vq4_dot32_avx2(high1, ygroup + VQ4G128_V2_QS_GROUP_BYTES + 32, &acc2, &acc3);
        const __m256 sum01 = _mm256_add_ps(acc0, acc1);
        const __m256 sum23 = _mm256_add_ps(acc2, acc3);
        sumf += d*vaachas_v2_hsum8_ps_avx2(_mm256_add_ps(sum01, sum23));
    }
#else
    for (int g = 0; g < VQ4G128_V2_NGROUPS; ++g) {
        const float d = GGML_CPU_FP16_TO_FP32(vaachas_v2_load_u16le(x->scales + 2*g));
        const uint8_t * qs = x->qs + g*VQ4G128_V2_QS_GROUP_BYTES;
        const float * ygroup = y + g*VQ4G128_V2_GROUP;
        float sum = 0.0f;

        for (int j = 0; j < VQ4G128_V2_QS_GROUP_BYTES; ++j) {
            const uint8_t q = qs[j];
            sum += (float) ((q & 0x0f) - 7)*ygroup[j];
            sum += (float) ((q >> 4) - 7)*ygroup[j + VQ4G128_V2_QS_GROUP_BYTES];
        }

        sumf += d*sum;
    }
#endif

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}

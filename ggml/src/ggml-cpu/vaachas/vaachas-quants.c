#define GGML_COMMON_DECL_C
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
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <stdatomic.h>
#endif

#define UNUSED GGML_UNUSED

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

static inline float vaachas_v2_vq4_group_dot_scalar(const uint8_t * GGML_RESTRICT qs, const float * GGML_RESTRICT ygroup) {
    float sum = 0.0f;
    for (int j = 0; j < VQ4G128_V2_QS_GROUP_BYTES; ++j) {
        const uint8_t q = qs[j];
        sum += (float) ((q & 0x0f) - 7)*ygroup[j];
        sum += (float) ((q >> 4) - 7)*ygroup[j + VQ4G128_V2_QS_GROUP_BYTES];
    }
    return sum;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static bool vaachas_v2_vq4_neon_disabled() {
    static atomic_int disabled = -1;
    int value = atomic_load_explicit(&disabled, memory_order_relaxed);
    if (value < 0) {
        value = getenv("VAACHAS_V2_DISABLE_VQ4_NEON") != NULL;
        atomic_store_explicit(&disabled, value, memory_order_relaxed);
    }
    return value != 0;
}

static inline int8x16_t vaachas_v2_vq4_low16_neon(uint8x16_t packed) {
    return vreinterpretq_s8_u8(vsubq_u8(vandq_u8(packed, vdupq_n_u8(0x0f)), vdupq_n_u8(7)));
}

static inline int8x16_t vaachas_v2_vq4_high16_neon(uint8x16_t packed) {
    return vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(packed, 4), vdupq_n_u8(7)));
}

static inline void vaachas_v2_vq4_dot16_neon(int8x16_t qv, const float * GGML_RESTRICT y, float32x4_t * acc) {
    const int16x8_t qlo16 = vmovl_s8(vget_low_s8(qv));
    const int16x8_t qhi16 = vmovl_s8(vget_high_s8(qv));
    acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo16))), vld1q_f32(y));
    acc[1] = vfmaq_f32(acc[1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo16))), vld1q_f32(y + 4));
    acc[2] = vfmaq_f32(acc[2], vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi16))), vld1q_f32(y + 8));
    acc[3] = vfmaq_f32(acc[3], vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi16))), vld1q_f32(y + 12));
}

static inline float vaachas_v2_vq4_group_dot_neon(const uint8_t * GGML_RESTRICT qs, const float * GGML_RESTRICT ygroup) {
    float32x4_t lowacc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    float32x4_t highacc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    for (int j = 0; j < VQ4G128_V2_QS_GROUP_BYTES; j += 16) {
        const uint8x16_t packed = vld1q_u8(qs + j);
        vaachas_v2_vq4_dot16_neon(vaachas_v2_vq4_low16_neon(packed), ygroup + j, lowacc);
        vaachas_v2_vq4_dot16_neon(vaachas_v2_vq4_high16_neon(packed), ygroup + j + VQ4G128_V2_QS_GROUP_BYTES, highacc);
    }
    const float32x4_t lowsum = vaddq_f32(vaddq_f32(lowacc[0], lowacc[1]), vaddq_f32(lowacc[2], lowacc[3]));
    const float32x4_t highsum = vaddq_f32(vaddq_f32(highacc[0], highacc[1]), vaddq_f32(highacc[2], highacc[3]));
    return vaddvq_f32(vaddq_f32(lowsum, highsum));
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
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const bool use_neon = !vaachas_v2_vq4_neon_disabled();
    for (int g = 0; g < VQ4G128_V2_NGROUPS; ++g) {
        const float d = GGML_CPU_FP16_TO_FP32(vaachas_v2_load_u16le(x->scales + 2*g));
        const uint8_t * qs = x->qs + g*VQ4G128_V2_QS_GROUP_BYTES;
        const float * ygroup = y + g*VQ4G128_V2_GROUP;
        const float sum = use_neon ? vaachas_v2_vq4_group_dot_neon(qs, ygroup) : vaachas_v2_vq4_group_dot_scalar(qs, ygroup);
        sumf += d*sum;
    }
#else
    for (int g = 0; g < VQ4G128_V2_NGROUPS; ++g) {
        const float d = GGML_CPU_FP16_TO_FP32(vaachas_v2_load_u16le(x->scales + 2*g));
        const uint8_t * qs = x->qs + g*VQ4G128_V2_QS_GROUP_BYTES;
        const float * ygroup = y + g*VQ4G128_V2_GROUP;
        sumf += d*vaachas_v2_vq4_group_dot_scalar(qs, ygroup);
    }
#endif

    *s = sumf;
}

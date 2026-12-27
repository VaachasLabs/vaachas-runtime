#pragma once

#include "ggml.h"
#include "repack.h"

#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define VAACHAS_V2_BP_HAVE_NEON 1
#else
#define VAACHAS_V2_BP_HAVE_NEON 0
#endif

#if (defined(__AVX512F__) && defined(__AVX512BW__)) || (defined(__AVX2__) && defined(__FMA__)) || VAACHAS_V2_BP_HAVE_NEON
#define VAACHAS_V2_BP_HAVE_KERNEL 1
#else
#define VAACHAS_V2_BP_HAVE_KERNEL 0
#endif

namespace ggml::cpu::repack {

struct vaachas_v2_bp_spec {
    int nplanes;
    int qb;
    int qhb;
    int coeffbytes;
    int group;
    int nsb;
    int orig_row_bytes;
    int packed_row_bytes;
    int mask_unit_bytes;
    int packed_sb_bytes;
};

bool vaachas_v2_get_bitplane_spec(ggml_type type, int64_t width, vaachas_v2_bp_spec & spec);
bool vaachas_v2_bitplane_type(ggml_type type);
bool vaachas_v2_bitplane_available();
const tensor_traits_base * vaachas_v2_bitplane_traits();

}  // namespace ggml::cpu::repack

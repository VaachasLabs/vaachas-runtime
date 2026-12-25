#pragma once

#include "common-context.cuh"

static inline bool ggml_cuda_is_vaachas_type(const ggml_type type) {
    return type == GGML_TYPE_VT3W6656_V2 || type == GGML_TYPE_VT3W4096_V2 ||
        type == GGML_TYPE_VT2W6656_V2 || type == GGML_TYPE_VT2W19968_V2 || type == GGML_TYPE_VQ4G128_V2;
}

bool ggml_cuda_mul_mat_vaachas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

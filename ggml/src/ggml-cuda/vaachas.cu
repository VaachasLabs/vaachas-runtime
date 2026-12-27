#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "quantize-unpack.cuh"
#include "quantize.cuh"
#include "mma.cuh"
#include "vaachas.cuh"

#if !defined(GGML_USE_HIP)
#include <mma.h>
#endif

#if defined(GGML_USE_HIP)
#define VAACHAS_V2_HAS_NVIDIA_MMA 0
#else
#define VAACHAS_V2_HAS_NVIDIA_MMA 1
#endif

static void vaachas_v2_abort_nvidia_mma(const char * name) {
#if defined(GGML_USE_HIP)
    GGML_ABORT("%s requires NVIDIA tensor-core kernels and is unavailable in the HIP backend", name);
#else
    GGML_UNUSED(name);
#endif
}

static __device__ __forceinline__ float vaachas_mm_f32le(const uint8_t * p) {
    const uint32_t v = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    return __uint_as_float(v);
}

static __device__ __forceinline__ half vaachas_v2_half_from_i16_bits(const int16_t x) {
    static_assert(sizeof(half) == sizeof(int16_t), "unexpected half size");
    half out;
    memcpy(&out, &x, sizeof(out));
    return out;
}

static __device__ __forceinline__ int vaachas_v2_i16_bits_from_half(const half x) {
    static_assert(sizeof(half) == sizeof(int16_t), "unexpected half size");
    int16_t out;
    memcpy(&out, &x, sizeof(out));
    return out;
}

static __device__ __forceinline__ int vaachas_mm_u6v2(const uint8_t * qs, const int index) {
    return qs[index];
}

template<int GROUP>
static __device__ __forceinline__ int vaachas_q8t_word_offset(const int g, const int word) {
    constexpr int SUBS = GROUP/32;
    constexpr int WORDS_PER_UNIT = 9*SUBS;
    return (g/32)*32*WORDS_PER_UNIT + word*32 + (g%32);
}

static __global__ void vaachas_quantize_q8t_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int group, const int row_stride,
        const int64_t stride_token_x) {
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= width_padded) {
        return;
    }
    const int token = blockIdx.y;
    const float xi = i0 < width ? x[(int64_t) token*stride_token_x + i0] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    uint8_t * row = y + (int64_t) token*row_stride;
    const int ngroups = width_padded/group;
    const int g = i0/group;
    if (g >= ngroups) {
        return;
    }
    const int local = i0%group;
    const int subs = group/32;
    const int words_per_unit = 9*subs;
    const int chunk = g/32;
    const int lane = g%32;
    const int qword = local/4;
    const int qbyte = local%4;
    const int word_offset = chunk*32*words_per_unit + qword*32 + lane;
    row[4*word_offset + qbyte] = (uint8_t) q;

    if ((local%32) == 0) {
        const int sub = local/32;
        const int scale_offset = chunk*32*words_per_unit + (8*subs + sub)*32 + lane;
        *(half2 *) (row + 4*scale_offset) = make_half2(d, d*(float) sum);
    }
}

static __global__ void vaachas_quantize_q8s_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int row_stride,
        const int ntokens, const int64_t stride_token_x) {
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= width_padded) {
        return;
    }
    const int token = blockIdx.y;
    const float xi = token < ntokens && i0 < width ? x[(int64_t) token*stride_token_x + i0] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);

    uint8_t * row = y + (int64_t) token*row_stride;
    row[i0] = (uint8_t) q;
    if ((i0%32) == 0) {
        *(half *) (row + width_padded + 2*(i0/32)) = __float2half_rn(d);
    }
}

static __global__ void vaachas_quantize_q8f_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int group, const int tilect,
        const int ntokens, const int64_t stride_token_x) {
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= width_padded) {
        return;
    }
    const int token = blockIdx.y;
    const float xi = token < ntokens && i0 < width ? x[(int64_t) token*stride_token_x + i0] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);

    const int subs = group/32;
    const int g = i0/group;
    const int local = i0%group;
    const int ksub = local/32;
    const int r = local%32;
    const int nt = token/8;
    const int tokenln = token%8;
    const int qword = r/4;
    const int lane = 4*tokenln + qword%4;
    const int l = qword/4;
    const int byte = r%4;
    const int unit = g*subs + ksub;
    const int64_t qbase = ((int64_t) (unit*tilect + nt)*64 + lane*2 + l)*4;
    y[qbase + byte] = (uint8_t) q;
    if (r == 0) {
        const int64_t scale_bytes = (int64_t) width_padded*8*tilect;
        const int scale_index = (unit*tilect + nt)*8 + tokenln;
        *(half *) (y + scale_bytes + 2*scale_index) = __float2half_rn(d);
    }
}

constexpr int VAACHAS_Q8DF_UNIT_BYTES = 288;

static __device__ __forceinline__ int vaachas_v2_df_vt2_orig_local(const int m, const int r) {
    constexpr uint8_t pi[4][8] = {
        { 0,  1,  2,  3,  6,  7,  8,  9},
        {12, 13, 14, 15, 18, 19, 20, 21},
        {24, 25, 26, 27,  4,  5, 30, 31},
        {10, 11, 22, 23, 16, 17, 28, 29},
    };
    return 4*pi[m][r/4] + (r%4);
}

static __global__ void vaachas_quantize_q8df_vt2_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int tilect,
        const int ntokens, const int64_t stride_token_x) {
    constexpr int GROUP = 128;
    constexpr int SUBS = GROUP/32;
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= width_padded) {
        return;
    }
    const int token = blockIdx.y;
    const int unit = i0/32;
    const int r = i0%32;
    const int g = unit/SUBS;
    const int m = unit%SUBS;
    const int pos = g*GROUP + vaachas_v2_df_vt2_orig_local(m, r);
    const float xi = token < ntokens && pos < width ? x[(int64_t) token*stride_token_x + pos] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);
    int isum = q;
    isum = warp_reduce_sum<QK8_1>(isum);

    const int nt = token/8;
    const int tokenln = token%8;
    const int qword = r/4;
    const int lane = 4*tokenln + qword%4;
    const int l = qword/4;
    const int byte = r%4;
    uint8_t * base = y + (int64_t) (unit*tilect + nt)*VAACHAS_Q8DF_UNIT_BYTES;
    *(uint8_t *) (base + (lane*2 + l)*4 + byte) = (uint8_t) q;
    if (r == 0) {
        *(half *) (base + 256 + 2*tokenln) = __float2half_rn(d);
        *(int16_t *) (base + 272 + 2*tokenln) = (int16_t) isum;
    }
}

static __global__ void __launch_bounds__(128) vaachas_quantize_q8dfg_vt2_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int tilect,
        const int ntokens, const int64_t stride_token_x) {
    constexpr int GROUP = 128;
    constexpr int SUBS = GROUP/32;
    const int g = blockIdx.x;
    const int r128 = threadIdx.x;
    const int token = blockIdx.y;
    const int m = r128/32;
    const int r = r128%32;
    const int pos = g*GROUP + vaachas_v2_df_vt2_orig_local(m, r);
    const float xi = token < ntokens && pos < width ? x[(int64_t) token*stride_token_x + pos] : 0.0f;

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    __shared__ float sh_amax[4];
    __shared__ int sh_isum[4];
    if (lane == 0) {
        sh_amax[warp] = amax;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_amax[0] = max(max(sh_amax[0], sh_amax[1]), max(sh_amax[2], sh_amax[3]));
    }
    __syncthreads();
    amax = sh_amax[0];
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);
    int isum = q;
    isum = warp_reduce_sum<QK8_1>(isum);
    if (lane == 0) {
        sh_isum[warp] = isum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_isum[0] = sh_isum[0] + sh_isum[1] + sh_isum[2] + sh_isum[3];
    }
    __syncthreads();
    isum = sh_isum[0];

    const int unit = g*SUBS + m;
    const int nt = token/8;
    const int tokenln = token%8;
    const int qword = r/4;
    const int qlane = 4*tokenln + qword%4;
    const int l = qword/4;
    const int byte = r%4;
    uint8_t * base = y + (int64_t) (unit*tilect + nt)*VAACHAS_Q8DF_UNIT_BYTES;
    *(uint8_t *) (base + (qlane*2 + l)*4 + byte) = (uint8_t) q;
    if (r == 0) {
        *(half *) (base + 256 + 2*tokenln) = __float2half_rn(d);
        *(int16_t *) (base + 272 + 2*tokenln) = (int16_t) isum;
    }
}

static __device__ __forceinline__ int vaachas_v2_df_vt3_orig_local(const int m, const int r) {
    constexpr uint8_t pi[2][8] = {
        {0, 1, 2, 15, 3, 4, 5, 12},
        {6, 7, 8, 13, 9, 10, 11, 14},
    };
    return 4*pi[m][r/4] + (r%4);
}

static __global__ void __launch_bounds__(64) vaachas_quantize_q8dfg_vt3_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int tilect,
        const int ntokens, const int64_t stride_token_x) {
    constexpr int GROUP = 64;
    constexpr int SUBS = GROUP/32;
    const int g = blockIdx.x;
    const int r64 = threadIdx.x;
    const int token = blockIdx.y;
    const int m = r64/32;
    const int r = r64%32;
    const int pos = g*GROUP + vaachas_v2_df_vt3_orig_local(m, r);
    const float xi = token < ntokens && pos < width ? x[(int64_t) token*stride_token_x + pos] : 0.0f;

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    __shared__ float sh_amax[2];
    __shared__ int sh_isum[2];
    if (lane == 0) {
        sh_amax[warp] = amax;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_amax[0] = max(sh_amax[0], sh_amax[1]);
    }
    __syncthreads();
    amax = sh_amax[0];
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);
    int isum = q;
    isum = warp_reduce_sum<QK8_1>(isum);
    if (lane == 0) {
        sh_isum[warp] = isum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_isum[0] += sh_isum[1];
    }
    __syncthreads();
    isum = sh_isum[0];

    const int unit = g*SUBS + m;
    const int nt = token/8;
    const int tokenln = token%8;
    const int qword = r/4;
    const int qlane = 4*tokenln + qword%4;
    const int l = qword/4;
    const int byte = r%4;
    uint8_t * base = y + (int64_t) (unit*tilect + nt)*VAACHAS_Q8DF_UNIT_BYTES;
    *(uint8_t *) (base + (qlane*2 + l)*4 + byte) = (uint8_t) q;
    if (r == 0) {
        *(half *) (base + 256 + 2*tokenln) = __float2half_rn(d);
        *(int16_t *) (base + 272 + 2*tokenln) = (int16_t) isum;
    }
}

static __global__ void vaachas_quantize_q8pt_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int group, const int row_stride,
        const int ntokens, const int64_t stride_token_x) {
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= width_padded) {
        return;
    }
    const int token = blockIdx.y;
    const float xi = token < ntokens && i0 < width ? x[(int64_t) token*stride_token_x + i0] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);
    int isum = q;
    isum = warp_reduce_sum<QK8_1>(isum);

    uint8_t * row = y + (int64_t) token*row_stride;
    const int ngroups = width_padded/group;
    const int g = i0/group;
    const int local = i0%group;
    const int chunk = local/16;
    row[(chunk*ngroups + g)*16 + local%16] = (uint8_t) q;
    if ((local%32) == 0) {
        const int subs = group/32;
        half2 * ds = (half2 *) (row + width_padded) + g*subs + local/32;
        *ds = make_half2(__float2half(d), vaachas_v2_half_from_i16_bits((int16_t) isum));
    }
}

static __global__ void vaachas_quantize_q8a_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y,
        const int width, const int width_padded, const int row_stride,
        const int64_t stride_token_x) {
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= width_padded) {
        return;
    }
    const int token = blockIdx.y;
    const float xi = i0 < width ? x[(int64_t) token*stride_token_x + i0] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax/127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi/d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    const int ib = i0/QK8_1;
    const int lane = i0%QK8_1;
    uint8_t * block = y + (int64_t) token*row_stride + ib*48;
    if (lane == 0) {
        *(half2 *) block = make_half2(d, d*(float) sum);
    }
    block[16 + lane] = (uint8_t) q;
}

static __device__ __forceinline__ int vaachas_v2_int4_at(const int4 & v, const int k) {
    switch (k & 3) {
        case 0: return v.x;
        case 1: return v.y;
        case 2: return v.z;
        default: return v.w;
    }
}

static __device__ __forceinline__ float4 vaachas_mm_load_f4(const float * p, const bool aligned) {
    if (aligned) {
        return *(const float4 *) p;
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}



static bool vaachas_mm_debug() {
    static const bool debug = getenv("GGML_VAACHAS_DEBUG") != nullptr;
    return debug;
}

static void vaachas_mm_log_launch(const ggml_tensor * src0) {
    if (!vaachas_mm_debug()) {
        return;
    }
    static bool seen[GGML_TYPE_COUNT] = {};
    if (!seen[src0->type]) {
        seen[src0->type] = true;
        fprintf(stderr, "vaachas cuda direct mul_mat type=%s rows=%lld width=%lld\n",
            ggml_type_name(src0->type), (long long) src0->ne[1], (long long) src0->ne[0]);
    }
}

static void vaachas_mm_log_fallback(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const char * why) {
    if (!vaachas_mm_debug()) {
        return;
    }
    fprintf(stderr, "vaachas cuda mul_mat fallback type=%s why=%s src0=[%lld,%lld,%lld,%lld] src1=[%lld,%lld,%lld,%lld] dst=[%lld,%lld,%lld,%lld]\n",
        ggml_type_name(src0->type), why,
        (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3],
        (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2], (long long) src1->ne[3],
        (long long) dst->ne[0],  (long long) dst->ne[1],  (long long) dst->ne[2],  (long long) dst->ne[3]);
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int TOK_TILE>
static __global__ void vaachas_mul_mat_v2_kernel(
        const uint8_t * __restrict__ x, const block_q8_1 * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(NGROUPS%GROUPS_PER_SB == 0, "group count must be superblock-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp;
    if (row >= rows) {
        return;
    }
    const int token0 = blockIdx.z*TOK_TILE;
    const int nt = min(TOK_TILE, ntokens - token0);

    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    float cmin[NPLANES], cstep[NPLANES];
#pragma unroll
    for (int p = 0; p < NPLANES; ++p) {
        cmin[p] = vaachas_mm_f32le(row_data + p*4);
        cstep[p] = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
    }

    float acc[TOK_TILE];
#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = 0.0f;
    }

    for (int u = lane; u < NPLANES*NGROUPS; u += 32) {
        const int p = u/NGROUPS;
        const int g = u%NGROUPS;
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;
        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * qs = block + (p*GROUPS_PER_SB + gg)*QB;
        const uint8_t * qh = block + QS_SB_BYTES + (p*GROUPS_PER_SB + gg)*QHB;
        const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
        const float cf = cmin[p] + (float) vaachas_mm_u6v2(coeff, p*GROUPS_PER_SB + gg)*cstep[p];

        int sumi[TOK_TILE][SUBS];
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumi[t][k] = 0;
            }
        }

#pragma unroll
        for (int w = 0; w < QB/4; ++w) {
            const uint32_t packed = *(const uint32_t *) (qs + 4*w);
            uint32_t vlo = __byte_perm(packed, 0, 0x4140);
            uint32_t vhi = __byte_perm(packed, 0, 0x4342);
#pragma unroll
            for (int tt = 0; tt < 5; ++tt) {
                const uint32_t wlo = vlo*3;
                const uint32_t whi = vhi*3;
                vlo = wlo & 0x00FF00FF;
                vhi = whi & 0x00FF00FF;
                const int q = __byte_perm(wlo, whi, 0x7531);
                const int e = QB*tt + 4*w;
                const int sub = e/32;
                const int word = (e%32)/4;
#pragma unroll
                for (int t = 0; t < TOK_TILE; ++t) {
                    if (t < nt) {
                        const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*SUBS + sub;
                        sumi[t][sub] = ggml_cuda_dp4a(q, get_int_b4(yb->qs, word), sumi[t][sub]);
                    }
                }
            }
        }

#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            uint32_t v = qh[h];
            uint32_t q = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v *= 3;
                q |= (v >> 8) << (8*k);
                v &= 0xff;
            }
            const int e = 5*QB + 4*h;
            const int sub = e/32;
            const int word = (e%32)/4;
#pragma unroll
            for (int t = 0; t < TOK_TILE; ++t) {
                if (t < nt) {
                    const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*SUBS + sub;
                    sumi[t][sub] = ggml_cuda_dp4a((int) q, get_int_b4(yb->qs, word), sumi[t][sub]);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*SUBS;
                float dot = 0.0f;
                float sumy = 0.0f;
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    const half2 ds = yb[k].ds;
                    dot = fmaf(__low2float(ds), (float) sumi[t][k], dot);
                    sumy += __high2float(ds);
                }
                acc[t] = fmaf(cf, dot - sumy, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                dst[(int64_t) (token0 + t)*stride_token_dst + row] = acc[t];
            }
        }
    }
}

template<int TOK_TILE>
static __global__ void vq4g128_v2_coal_kernel(
        const uint8_t * __restrict__ x, const block_q8_1 * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    const int ngroups = width/VQ4G128_V2_GROUP;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp;
    if (row >= rows) {
        return;
    }
    const int token0 = blockIdx.z*TOK_TILE;
    const int nt = min(TOK_TILE, ntokens - token0);
    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    const ggml_half * scales = (const ggml_half *) row_data;
    const uint8_t * qrow = row_data + VQ4G128_V2_QS_OFFSET;
    const int lg = lane/4;
    const int chunk = lane%4;
    const int sublo = chunk/2;
    const int subhi = 2 + chunk/2;

    float acc[TOK_TILE];
#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = 0.0f;
    }

    for (int g0 = 0; g0 < ngroups; g0 += 8) {
        const int g = g0 + lg;
        const bool valid = g < ngroups;
        uint4 packed = make_uint4(0, 0, 0, 0);
        if (valid) {
            packed = *(const uint4 *) (qrow + g*VQ4G128_V2_QS_GROUP_BYTES + chunk*16);
        }
        int sumlo[TOK_TILE], sumhi[TOK_TILE];
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            sumlo[t] = 0;
            sumhi[t] = 0;
        }

        const uint32_t words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
        for (int iw = 0; iw < 4; ++iw) {
            const int wi = 4*chunk + iw;
            const uint32_t v = words[iw];
            const int qlo = __vsub4(v & 0x0F0F0F0F, 0x07070707);
            const int qhi = __vsub4((v >> 4) & 0x0F0F0F0F, 0x07070707);
            const int word = wi%8;
#pragma unroll
            for (int t = 0; t < TOK_TILE; ++t) {
                if (t < nt && valid) {
                    const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*4;
                    sumlo[t] = ggml_cuda_dp4a(qlo, get_int_b4(yb[sublo].qs, word), sumlo[t]);
                    sumhi[t] = ggml_cuda_dp4a(qhi, get_int_b4(yb[subhi].qs, word), sumhi[t]);
                }
            }
        }

        if (valid) {
            const float d = (float) scales[g];
#pragma unroll
            for (int t = 0; t < TOK_TILE; ++t) {
                if (t < nt) {
                    const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*4;
                    const float dot = __low2float(yb[sublo].ds)*(float) sumlo[t] +
                                      __low2float(yb[subhi].ds)*(float) sumhi[t];
                    acc[t] = fmaf(d, dot, acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                dst[(int64_t) (token0 + t)*stride_token_dst + row] = acc[t];
            }
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS>
static __global__ void __launch_bounds__(128, ROWS == 4 ? 4 : 1) vaachas_mul_mat_v2_rows_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const uint8_t * row_data[ROWS];
    float cmin[ROWS][NPLANES], cstep[ROWS][NPLANES];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, rows - 1);
        row_data[r] = x + (int64_t) row*stride_row_x;
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[r][p] = vaachas_mm_f32le(row_data[r] + p*4);
            cstep[r][p] = vaachas_mm_f32le(row_data[r] + 4*NPLANES + p*4);
        }
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int g = lane; g < NGROUPS; g += 32) {
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;
        constexpr int WORDS_PER_UNIT = 9*SUBS;
        const uint8_t * ybase = yq8 + 4*((g/32)*32*WORDS_PER_UNIT + (g%32));
        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const half2 ds = *(const half2 *) (ybase + 128*(8*SUBS + k));
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }

#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            const int unit = p*GROUPS_PER_SB + gg;
            float cf[ROWS];
            int sumi[ROWS][SUBS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
                cf[r] = cmin[r][p] + (float) vaachas_mm_u6v2(coeff, unit)*cstep[r][p];
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    sumi[r][k] = 0;
                }
            }

#define VAACHAS_PROCESS_QS_WORD(PACKED, WORD_INDEX)             do {                 uint32_t vlo = __byte_perm((PACKED), 0, 0x4140);                 uint32_t vhi = __byte_perm((PACKED), 0, 0x4342);                 uint32_t fp = 0;                 _Pragma("unroll")                 for (int tt = 0; tt < 5; ++tt) {                     constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};                     const uint32_t fn = __byte_perm(vlo*pow3[tt], vhi*pow3[tt], 0x7531);                     const uint32_t q = fn - 3*fp;                     fp = fn;                     const int e = QB*tt + 4*(WORD_INDEX);                     const int sub = e/32;                     const int qword = e/4;                     const int uy = *(const int *) (ybase + 128*qword);                     sumi[r][sub] = ggml_cuda_dp4a((int) q, uy, sumi[r][sub]);                 }             } while (0)

            if constexpr (QB%8 == 0) {
#pragma unroll
                for (int w = 0; w < QB/8; ++w) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                        const uint8_t * qs = block + unit*QB;
                        const uint2 packed2 = __ldg((const uint2 *) (qs + 8*w));
                        VAACHAS_PROCESS_QS_WORD(packed2.x, 2*w);
                        VAACHAS_PROCESS_QS_WORD(packed2.y, 2*w + 1);
                    }
                }
            } else {
#pragma unroll
                for (int w = 0; w < QB/4; ++w) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                        const uint8_t * qs = block + unit*QB;
                        const uint32_t packed = __ldg((const uint32_t *) (qs + 4*w));
                        VAACHAS_PROCESS_QS_WORD(packed, w);
                    }
                }
            }
#undef VAACHAS_PROCESS_QS_WORD

#pragma unroll
            for (int h = 0; h < QHB; ++h) {
                int q[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
                    uint32_t v = __ldg(qh + h);
                    uint32_t qr = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v *= 3;
                        qr |= (v >> 8) << (8*k);
                        v &= 0xff;
                    }
                    q[r] = (int) qr;
                }
                const int e = 5*QB + 4*h;
                const int sub = e/32;
                const int qword = e/4;
                const int uy = *(const int *) (ybase + 128*qword);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    sumi[r][sub] = ggml_cuda_dp4a(q[r], uy, sumi[r][sub]);
                }
            }

            float dot[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                dot[r] = 0.0f;
            }
            float sumy_total = 0.0f;
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumy_total += sumy[k];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    dot[r] = fmaf(d8[k], (float) sumi[r][k], dot[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r] = fmaf(cf[r], dot[r] - sumy_total, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < rows) {
                dst[(int64_t) row0 + r] = acc[r];
            }
        }
    }
}



template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS>
static __global__ void vaachas_mul_mat_v2_flat_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int TOTAL_UNITS = NGROUPS*NPLANES;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const uint8_t * row_data[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, rows - 1);
        row_data[r] = x + (int64_t) row*stride_row_x;
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int u = lane; u < TOTAL_UNITS; u += 32) {
        const int sb = u/UNITS_PER_SB;
        const int unit = u%UNITS_PER_SB;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;
        constexpr int WORDS_PER_UNIT = 9*SUBS;
        const uint8_t * ybase = yq8 + 4*((g/32)*32*WORDS_PER_UNIT + (g%32));
        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const half2 ds = *(const half2 *) (ybase + 128*(8*SUBS + k));
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }

        float cf[ROWS];
        int sumi[ROWS][SUBS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            cf[r] = vaachas_mm_f32le(row_data[r] + 4*p) + (float) vaachas_mm_u6v2(coeff, unit)*vaachas_mm_f32le(row_data[r] + 4*NPLANES + 4*p);
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumi[r][k] = 0;
            }
        }

#define VAACHAS_FLAT_PROCESS_QS_WORD(PACKED, WORD_INDEX)             do {                 uint32_t vlo = __byte_perm((PACKED), 0, 0x4140);                 uint32_t vhi = __byte_perm((PACKED), 0, 0x4342);                 uint32_t fp = 0;                 _Pragma("unroll")                 for (int tt = 0; tt < 5; ++tt) {                     constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};                     const uint32_t fn = __byte_perm(vlo*pow3[tt], vhi*pow3[tt], 0x7531);                     const uint32_t q = fn - 3*fp;                     fp = fn;                     const int e = QB*tt + 4*(WORD_INDEX);                     const int sub = e/32;                     const int qword = e/4;                     const int uy = *(const int *) (ybase + 128*qword);                     sumi[r][sub] = ggml_cuda_dp4a((int) q, uy, sumi[r][sub]);                 }             } while (0)

        if constexpr (QB%8 == 0) {
#pragma unroll
            for (int w = 0; w < QB/8; ++w) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * qs = block + unit*QB;
                    const uint2 packed2 = __ldg((const uint2 *) (qs + 8*w));
                    VAACHAS_FLAT_PROCESS_QS_WORD(packed2.x, 2*w);
                    VAACHAS_FLAT_PROCESS_QS_WORD(packed2.y, 2*w + 1);
                }
            }
        } else {
#pragma unroll
            for (int w = 0; w < QB/4; ++w) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * qs = block + unit*QB;
                    const uint32_t packed = __ldg((const uint32_t *) (qs + 4*w));
                    VAACHAS_FLAT_PROCESS_QS_WORD(packed, w);
                }
            }
        }
#undef VAACHAS_FLAT_PROCESS_QS_WORD

#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            int q[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
                uint32_t v = __ldg(qh + h);
                uint32_t qr = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v *= 3;
                    qr |= (v >> 8) << (8*k);
                    v &= 0xff;
                }
                q[r] = (int) qr;
            }
            const int e = 5*QB + 4*h;
            const int sub = e/32;
            const int qword = e/4;
            const int uy = *(const int *) (ybase + 128*qword);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                sumi[r][sub] = ggml_cuda_dp4a(q[r], uy, sumi[r][sub]);
            }
        }

        float sumy_total = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumy_total += sumy[k];
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float dot = 0.0f;
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                dot = fmaf(d8[k], (float) sumi[r][k], dot);
            }
            acc[r] = fmaf(cf[r], dot - sumy_total, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < rows) {
                dst[(int64_t) row0 + r] = acc[r];
            }
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS>
static __global__ void vaachas_mul_mat_v2_stage_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int q8_stride, const int64_t stride_row_x) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int NSB = NGROUPS/GROUPS_PER_SB;
    constexpr int ROW_BYTES = PREFIX_BYTES + NSB*SB_BYTES;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(QB%8 == 0 || QB%4 == 0, "packed trit bytes must be word-aligned");
    static_assert(ROW_BYTES%8 == 0, "Vaachas v2 rows must be uint2-aligned");

    extern __shared__ uint8_t vaachas_v2_stage_smem[];
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    uint8_t * row_data[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, rows - 1);
        const uint8_t * src = x + (int64_t) row*stride_row_x;
        row_data[r] = vaachas_v2_stage_smem + ((size_t) warp*ROWS + r)*ROW_BYTES;
#pragma unroll 2
        for (int off = 8*lane; off < ROW_BYTES; off += 8*32) {
            *(uint2 *) (row_data[r] + off) = __ldg((const uint2 *) (src + off));
        }
    }
    ggml_cuda_syncwarp();

    float cmin[ROWS][NPLANES], cstep[ROWS][NPLANES];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[r][p] = vaachas_mm_f32le(row_data[r] + p*4);
            cstep[r][p] = vaachas_mm_f32le(row_data[r] + 4*NPLANES + p*4);
        }
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int g = lane; g < NGROUPS; g += 32) {
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;
        constexpr int WORDS_PER_UNIT = 9*SUBS;
        const uint8_t * ybase = yq8 + 4*((g/32)*32*WORDS_PER_UNIT + (g%32));
        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const half2 ds = *(const half2 *) (ybase + 128*(8*SUBS + k));
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }

#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            const int unit = p*GROUPS_PER_SB + gg;
            float cf[ROWS];
            int sumi[ROWS][SUBS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
                cf[r] = cmin[r][p] + (float) vaachas_mm_u6v2(coeff, unit)*cstep[r][p];
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    sumi[r][k] = 0;
                }
            }

#pragma unroll
            for (int w = 0; w < QB/4; ++w) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * qs = block + unit*QB;
                    const uint32_t packed = *(const uint32_t *) (qs + 4*w);
                    const uint32_t vlo = __byte_perm(packed, 0, 0x4140);
                    const uint32_t vhi = __byte_perm(packed, 0, 0x4342);
                    uint32_t fp = 0;
#pragma unroll
                    for (int tt = 0; tt < 5; ++tt) {
                        constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
                        const uint32_t fn = __byte_perm(vlo*pow3[tt], vhi*pow3[tt], 0x7531);
                        const uint32_t q = fn - 3*fp;
                        fp = fn;
                        const int e = QB*tt + 4*w;
                        const int sub = e/32;
                        const int qword = e/4;
                        const int uy = *(const int *) (ybase + 128*qword);
                        sumi[r][sub] = ggml_cuda_dp4a((int) q, uy, sumi[r][sub]);
                    }
                }
            }

#pragma unroll
            for (int h = 0; h < QHB; ++h) {
                int q[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
                    uint32_t v = qh[h];
                    uint32_t qr = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v *= 3;
                        qr |= (v >> 8) << (8*k);
                        v &= 0xff;
                    }
                    q[r] = (int) qr;
                }
                const int e = 5*QB + 4*h;
                const int sub = e/32;
                const int qword = e/4;
                const int uy = *(const int *) (ybase + 128*qword);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    sumi[r][sub] = ggml_cuda_dp4a(q[r], uy, sumi[r][sub]);
                }
            }

            float sumy_total = 0.0f;
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumy_total += sumy[k];
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    dot = fmaf(d8[k], (float) sumi[r][k], dot);
                }
                acc[r] = fmaf(cf[r], dot - sumy_total, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < rows) {
                dst[(int64_t) row0 + r] = acc[r];
            }
        }
    }
}

static __device__ __forceinline__ void vaachas_v2_trits5(const uint32_t packed, uint32_t (&d)[5]) {
    const uint32_t vlo = __byte_perm(packed, 0, 0x4140);
    const uint32_t vhi = __byte_perm(packed, 0, 0x4342);
    uint32_t fp = 0;
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
        const uint32_t fn = __byte_perm(vlo*pow3[t], vhi*pow3[t], 0x7531);
        d[t] = fn - 3u*fp;
        fp = fn;
    }
}

static __device__ __forceinline__ uint32_t vaachas_v2_trits4_raw(uint32_t v) {
    uint32_t q = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v *= 3;
        q |= (v >> 8) << (8*k);
        v &= 0xff;
    }
    return q;
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int TOKMAX>
static __global__ void __launch_bounds__(64, 8) vaachas_mul_mat_v2_dfimma_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
#if VAACHAS_V2_HAS_NVIDIA_MMA && __CUDA_ARCH__ >= 800
    static_assert((GROUP == 128 && QB == 24 && QHB == 2 && NPLANES == 2) ||
        (GROUP == 64 && QB == 12 && QHB == 1 && NPLANES == 3), "unexpected dfimma weight layout");
    static_assert(TOKMAX == 8, "dfimma currently implements one 8-token tile");
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int BM = 32;
    constexpr int NSB_TOTAL = NGROUPS/GROUPS_PER_SB;
    GGML_UNUSED(q8_stride);

    using namespace ggml_cuda_mma;
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int r = lane/4;
    const int c = lane%4;
    const int row0 = blockIdx.x*BM;
    const int rowa = row0 + warp*16 + r;
    const int rowb = rowa + 8;
    const uint8_t * row_data_a = x + (int64_t) rowa*stride_row_x;
    const uint8_t * row_data_b = x + (int64_t) rowb*stride_row_x;

    __shared__ float sh_cfscale[2][16][NPLANES][2];
    if (c == 0) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const uint8_t * row_data = rr == 0 ? row_data_a : row_data_b;
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                sh_cfscale[warp][r + rr*8][p][0] = vaachas_mm_f32le(row_data + 4*p);
                sh_cfscale[warp][r + rr*8][p][1] = vaachas_mm_f32le(row_data + 4*NPLANES + 4*p);
            }
        }
    }
    __syncwarp();

    const int sb_begin = (blockIdx.y*NSB_TOTAL)/gridDim.y;
    const int sb_end = ((blockIdx.y + 1)*NSB_TOTAL)/gridDim.y;

    float acc[tile_C::ne];
#pragma unroll
    for (int l = 0; l < tile_C::ne; ++l) {
        acc[l] = 0.0f;
    }

    for (int sb = sb_begin; sb < sb_end; ++sb) {
#pragma unroll
        for (int gg = 0; gg < GROUPS_PER_SB; ++gg) {
            const int g = sb*GROUPS_PER_SB + gg;
            uint2 bvals[SUBS];
#pragma unroll
            for (int m = 0; m < SUBS; ++m) {
                const int act_unit = g*SUBS + m;
                const uint8_t * unit = yq8 + (int64_t) act_unit*VAACHAS_Q8DF_UNIT_BYTES;
                bvals[m] = *(const uint2 *) (unit + 8*lane);
            }
            const uint8_t * unit_scale = yq8 + (int64_t) (g*SUBS)*VAACHAS_Q8DF_UNIT_BYTES;
            const half2 dscale = *(const half2 *) (unit_scale + 256 + 4*c);
            const short2 isums = *(const short2 *) (unit_scale + 272 + 4*c);

#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                const int unit = p*GROUPS_PER_SB + gg;
                uint32_t aw[SUBS][2][2];
                uint8_t cfbyte0 = 0;
                uint8_t cfbyte1 = 0;

#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const uint8_t * row_data = rr == 0 ? row_data_a : row_data_b;
                    const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * qs = block + unit*QB;
                    if constexpr (GROUP == 128) {
                        const uint32_t packed0 = __ldg((const uint32_t *) (qs + 4*c));
                        uint32_t d0[5];
                        vaachas_v2_trits5(packed0, d0);

                        uint32_t d1[5] = {0, 0, 0, 0, 0};
                        if (c < 2) {
                            const uint32_t packed1 = __ldg((const uint32_t *) (qs + 16 + 4*c));
                            vaachas_v2_trits5(packed1, d1);
                        } else {
                            const uint32_t hv = __ldg(block + QS_SB_BYTES + unit*QHB + (c - 2));
                            d1[0] = vaachas_v2_trits4_raw(hv);
                        }
                        uint32_t send3 = c < 2 ? d1[3] : 0;
                        uint32_t send4 = c < 2 ? d1[4] : 0;
                        send3 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, send3, 2);
                        send4 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, send4, 2);
                        if (c >= 2) {
                            d1[1] = send3;
                            d1[2] = send4;
                        }

                        aw[0][rr][0] = d0[0];
                        aw[0][rr][1] = d0[1];
                        aw[1][rr][0] = d0[2];
                        aw[1][rr][1] = d0[3];
                        aw[2][rr][0] = d0[4];
                        aw[2][rr][1] = d1[0];
                        aw[3][rr][0] = d1[1];
                        aw[3][rr][1] = d1[2];
                    } else {
                        uint32_t d0[5] = {0, 0, 0, 0, 0};
                        if (c < 3) {
                            vaachas_v2_trits5(__ldg((const uint32_t *) (qs + 4*c)), d0);
                        }
                        const uint32_t hv = c == 3 ? vaachas_v2_trits4_raw(__ldg(block + QS_SB_BYTES + unit*QHB)) : 0;
                        const uint32_t send = c < 3 ? d0[4] : 0;
                        const int lane0 = lane - c;
                        const uint32_t s0 = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, send, lane0 + 0);
                        const uint32_t s1 = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, send, lane0 + 1);
                        const uint32_t s2 = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, send, lane0 + 2);
                        if (c < 3) {
                            aw[0][rr][0] = d0[0];
                            aw[0][rr][1] = d0[1];
                            aw[1][rr][0] = d0[2];
                            aw[1][rr][1] = d0[3];
                        } else {
                            aw[0][rr][0] = hv;
                            aw[0][rr][1] = s0;
                            aw[1][rr][0] = s1;
                            aw[1][rr][1] = s2;
                        }
                    }

                    if (rr == 0) {
                        cfbyte0 = __ldg(block + QS_SB_BYTES + QH_SB_BYTES + unit);
                    } else {
                        cfbyte1 = __ldg(block + QS_SB_BYTES + QH_SB_BYTES + unit);
                    }
                }

                float accg[tile_C::ne];
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    accg[l] = 0.0f;
                }

                tile_C C;
#pragma unroll
                for (int m = 0; m < SUBS; ++m) {
                    tile_A A;
                    A.x[0] = (int) aw[m][0][0];
                    A.x[1] = (int) aw[m][1][0];
                    A.x[2] = (int) aw[m][0][1];
                    A.x[3] = (int) aw[m][1][1];
                    tile_B B;
                    B.x[0] = (int) bvals[m].x;
                    B.x[1] = (int) bvals[m].y;
                    mma(C, A, B);
                }
                const float d0 = __half2float(dscale.x);
                const float d1 = __half2float(dscale.y);
                accg[0] = fmaf(d0, (float) (C.x[0] - isums.x), accg[0]);
                accg[1] = fmaf(d1, (float) (C.x[1] - isums.y), accg[1]);
                accg[2] = fmaf(d0, (float) (C.x[2] - isums.x), accg[2]);
                accg[3] = fmaf(d1, (float) (C.x[3] - isums.y), accg[3]);

                const float cfa = sh_cfscale[warp][r][p][0] + (float) cfbyte0*sh_cfscale[warp][r][p][1];
                const float cfb = sh_cfscale[warp][r + 8][p][0] + (float) cfbyte1*sh_cfscale[warp][r + 8][p][1];
                acc[0] = fmaf(cfa, accg[0], acc[0]);
                acc[1] = fmaf(cfa, accg[1], acc[1]);
                acc[2] = fmaf(cfb, accg[2], acc[2]);
                acc[3] = fmaf(cfb, accg[3], acc[3]);
            }
        }
    }

    const int token0 = 2*c;
    if (rowa < rows && token0 < ntokens) {
        if (gridDim.y == 1) {
            dst[(int64_t) token0*stride_token_dst + rowa] = acc[0];
        } else {
            atomicAdd(dst + (int64_t) token0*stride_token_dst + rowa, acc[0]);
        }
    }
    if (rowa < rows && token0 + 1 < ntokens) {
        if (gridDim.y == 1) {
            dst[(int64_t) (token0 + 1)*stride_token_dst + rowa] = acc[1];
        } else {
            atomicAdd(dst + (int64_t) (token0 + 1)*stride_token_dst + rowa, acc[1]);
        }
    }
    if (rowb < rows && token0 < ntokens) {
        if (gridDim.y == 1) {
            dst[(int64_t) token0*stride_token_dst + rowb] = acc[2];
        } else {
            atomicAdd(dst + (int64_t) token0*stride_token_dst + rowb, acc[2]);
        }
    }
    if (rowb < rows && token0 + 1 < ntokens) {
        if (gridDim.y == 1) {
            dst[(int64_t) (token0 + 1)*stride_token_dst + rowb] = acc[3];
        } else {
            atomicAdd(dst + (int64_t) (token0 + 1)*stride_token_dst + rowb, acc[3]);
        }
    }
#else
    GGML_UNUSED_VARS(x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
#endif
}

static __global__ void vaachas_zero_strided_kernel(float * __restrict__ dst, const int rows, const int ntokens, const int64_t stride_token_dst);

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static void launch_vaachas_mul_mat_v2_dfimma(
        const uint8_t * x, const uint8_t * yq8, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    vaachas_v2_abort_nvidia_mma("vaachas_mul_mat_v2_dfimma");
#if !defined(GGML_USE_HIP)
    constexpr int BM = 32;
    const int row_blocks = (rows + BM - 1)/BM;
    constexpr int nsb = NGROUPS/4;
    static const int split_env = getenv("GGML_VAACHAS_V2_DFIMMA_SPLIT") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_DFIMMA_SPLIT"));
    int split = split_env;
    if (split <= 0) {
        split = (1248 + row_blocks - 1)/row_blocks;
    }
    split = max(1, min(nsb, split));
    if (split > 1) {
        const int nout = rows*ntokens;
        vaachas_zero_strided_kernel<<<(nout + 255)/256, 256, 0, stream>>>(dst, rows, ntokens, stride_token_dst);
    }
    const dim3 block_nums(row_blocks, split, 1);
    const dim3 block_dims(32, BM/16, 1);
    vaachas_mul_mat_v2_dfimma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8><<<block_nums, block_dims, 0, stream>>>(
        x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
#endif
}


template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS>
static __global__ void __launch_bounds__(128, 4) vaachas_mul_mat_v2_bal_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int TOTAL_UNITS = NGROUPS*NPLANES;
    constexpr int TOTAL_TASKS = TOTAL_UNITS*ROWS;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(QB%4 == 0, "packed trit bytes must be word-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const uint8_t * row_data[ROWS];
    float cmin[ROWS][NPLANES], cstep[ROWS][NPLANES];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, rows - 1);
        row_data[r] = x + (int64_t) row*stride_row_x;
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[r][p] = vaachas_mm_f32le(row_data[r] + p*4);
            cstep[r][p] = vaachas_mm_f32le(row_data[r] + 4*NPLANES + p*4);
        }
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int task = lane; task < TOTAL_TASKS; task += 32) {
        const int u = task%TOTAL_UNITS;
        const int r = task/TOTAL_UNITS;
        const int sb = u/UNITS_PER_SB;
        const int unit = u%UNITS_PER_SB;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;

        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
            const half2 ds = *(const half2 *) (yq8 + 4*off);
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }

        const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
        const float cf = cmin[r][p] + (float) vaachas_mm_u6v2(coeff, unit)*cstep[r][p];
        const uint8_t * qs = block + unit*QB;
        int sumi[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumi[k] = 0;
        }

        if constexpr (QB%8 == 0) {
#pragma unroll
            for (int w = 0; w < QB/8; ++w) {
                const uint2 packed2 = __ldg((const uint2 *) (qs + 8*w));
                const uint32_t words[2] = {packed2.x, packed2.y};
#pragma unroll
                for (int iw = 0; iw < 2; ++iw) {
                    uint32_t digits[5];
                    vaachas_v2_trits5(words[iw], digits);
#pragma unroll
                    for (int tt = 0; tt < 5; ++tt) {
                        const int e = QB*tt + 4*(2*w + iw);
                        const int sub = e/32;
                        const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                        const int uy = *(const int *) (yq8 + 4*off);
                        sumi[sub] = ggml_cuda_dp4a((int) digits[tt], uy, sumi[sub]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int w = 0; w < QB/4; ++w) {
                uint32_t digits[5];
                vaachas_v2_trits5(__ldg((const uint32_t *) (qs + 4*w)), digits);
#pragma unroll
                for (int tt = 0; tt < 5; ++tt) {
                    const int e = QB*tt + 4*w;
                    const int sub = e/32;
                    const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                    const int uy = *(const int *) (yq8 + 4*off);
                    sumi[sub] = ggml_cuda_dp4a((int) digits[tt], uy, sumi[sub]);
                }
            }
        }

#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
            uint32_t v = __ldg(qh + h);
            uint32_t q = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v *= 3;
                q |= (v >> 8) << (8*k);
                v &= 0xff;
            }
            const int e = 5*QB + 4*h;
            const int sub = e/32;
            const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
            const int uy = *(const int *) (yq8 + 4*off);
            sumi[sub] = ggml_cuda_dp4a((int) q, uy, sumi[sub]);
        }

        float dot = 0.0f;
        float sumy_total = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumy_total += sumy[k];
            dot = fmaf(d8[k], (float) sumi[k], dot);
        }
        acc[r] = fmaf(cf, dot - sumy_total, acc[r]);
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < rows) {
                dst[(int64_t) row0 + r] = acc[r];
            }
        }
    }
}


template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static __global__ void __launch_bounds__(128, 4) vaachas_mul_mat_v2_sw_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int64_t stride_row_x) {
    constexpr int ROWS = 4;
    constexpr int LANES_PER_ROW = 8;
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int TOTAL_UNITS = NGROUPS*NPLANES;
    constexpr int UNITS_PER_LANE = TOTAL_UNITS/LANES_PER_ROW;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(QB%4 == 0, "packed trit bytes must be word-aligned");
    static_assert(TOTAL_UNITS%LANES_PER_ROW == 0, "subwarp schedule requires divisible unit count");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const int r = lane/LANES_PER_ROW;
    const int ulane = lane%LANES_PER_ROW;
    const int row = min(row0 + r, rows - 1);
    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    float acc = 0.0f;

    for (int item = 0; item < UNITS_PER_LANE; ++item) {
        const int u = item*LANES_PER_ROW + ulane;
        const int sb = u/UNITS_PER_SB;
        const int unit = u%UNITS_PER_SB;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;

        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
            const half2 ds = *(const half2 *) (yq8 + 4*off);
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }

        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
        const float cmin = vaachas_mm_f32le(row_data + p*4);
        const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
        const float cf = cmin + (float) vaachas_mm_u6v2(coeff, unit)*cstep;
        const uint8_t * qs = block + unit*QB;
        int sumi[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumi[k] = 0;
        }

        if constexpr (QB%8 == 0) {
#pragma unroll
            for (int w = 0; w < QB/8; ++w) {
                const uint2 packed2 = __ldg((const uint2 *) (qs + 8*w));
                const uint32_t words[2] = {packed2.x, packed2.y};
#pragma unroll
                for (int iw = 0; iw < 2; ++iw) {
                    uint32_t digits[5];
                    vaachas_v2_trits5(words[iw], digits);
#pragma unroll
                    for (int tt = 0; tt < 5; ++tt) {
                        const int e = QB*tt + 4*(2*w + iw);
                        const int sub = e/32;
                        const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                        const int uy = *(const int *) (yq8 + 4*off);
                        sumi[sub] = ggml_cuda_dp4a((int) digits[tt], uy, sumi[sub]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int w = 0; w < QB/4; ++w) {
                uint32_t digits[5];
                vaachas_v2_trits5(__ldg((const uint32_t *) (qs + 4*w)), digits);
#pragma unroll
                for (int tt = 0; tt < 5; ++tt) {
                    const int e = QB*tt + 4*w;
                    const int sub = e/32;
                    const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                    const int uy = *(const int *) (yq8 + 4*off);
                    sumi[sub] = ggml_cuda_dp4a((int) digits[tt], uy, sumi[sub]);
                }
            }
        }

#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
            uint32_t v = __ldg(qh + h);
            uint32_t q = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v *= 3;
                q |= (v >> 8) << (8*k);
                v &= 0xff;
            }
            const int e = 5*QB + 4*h;
            const int sub = e/32;
            const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
            const int uy = *(const int *) (yq8 + 4*off);
            sumi[sub] = ggml_cuda_dp4a((int) q, uy, sumi[sub]);
        }

        float dot = 0.0f;
        float sumy_total = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumy_total += sumy[k];
            dot = fmaf(d8[k], (float) sumi[k], dot);
        }
        acc = fmaf(cf, dot - sumy_total, acc);
    }

#pragma unroll
    for (int off = LANES_PER_ROW/2; off; off /= 2) {
        acc += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, acc, off);
    }
    if (ulane == 0 && row0 + r < rows) {
        dst[(int64_t) row0 + r] = acc;
    }
}


template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static __global__ void __launch_bounds__(128, 4) vaachas_mul_mat_v2_swg_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int64_t stride_row_x) {
    constexpr int ROWS = 4;
    constexpr int LANES_PER_ROW = 8;
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int YWORDS = GROUP/4;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(QB%4 == 0, "packed trit bytes must be word-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const int r = lane/LANES_PER_ROW;
    const int ulane = lane%LANES_PER_ROW;
    const int row = min(row0 + r, rows - 1);
    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    float acc = 0.0f;

    for (int g = ulane; g < NGROUPS; g += LANES_PER_ROW) {
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;

        int yw[YWORDS];
#pragma unroll
        for (int qword = 0; qword < YWORDS; ++qword) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, qword);
            yw[qword] = *(const int *) (yq8 + 4*off);
        }
        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
            const half2 ds = *(const half2 *) (yq8 + 4*off);
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }
        float sumy_total = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumy_total += sumy[k];
        }

#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            const int unit = p*GROUPS_PER_SB + gg;
            const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            const float cmin = vaachas_mm_f32le(row_data + p*4);
            const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
            const float cf = cmin + (float) vaachas_mm_u6v2(coeff, unit)*cstep;
            const uint8_t * qs = block + unit*QB;
            int sumi[SUBS];
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumi[k] = 0;
            }

            if constexpr (QB%8 == 0) {
#pragma unroll
                for (int w = 0; w < QB/8; ++w) {
                    const uint2 packed2 = __ldg((const uint2 *) (qs + 8*w));
                    const uint32_t words[2] = {packed2.x, packed2.y};
#pragma unroll
                    for (int iw = 0; iw < 2; ++iw) {
                        uint32_t digits[5];
                        vaachas_v2_trits5(words[iw], digits);
#pragma unroll
                        for (int tt = 0; tt < 5; ++tt) {
                            const int e = QB*tt + 4*(2*w + iw);
                            sumi[e/32] = ggml_cuda_dp4a((int) digits[tt], yw[e/4], sumi[e/32]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int w = 0; w < QB/4; ++w) {
                    uint32_t digits[5];
                    vaachas_v2_trits5(__ldg((const uint32_t *) (qs + 4*w)), digits);
#pragma unroll
                    for (int tt = 0; tt < 5; ++tt) {
                        const int e = QB*tt + 4*w;
                        sumi[e/32] = ggml_cuda_dp4a((int) digits[tt], yw[e/4], sumi[e/32]);
                    }
                }
            }

#pragma unroll
            for (int h = 0; h < QHB; ++h) {
                const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
                uint32_t v = __ldg(qh + h);
                uint32_t q = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v *= 3;
                    q |= (v >> 8) << (8*k);
                    v &= 0xff;
                }
                const int e = 5*QB + 4*h;
                sumi[e/32] = ggml_cuda_dp4a((int) q, yw[e/4], sumi[e/32]);
            }

            float dot = 0.0f;
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                dot = fmaf(d8[k], (float) sumi[k], dot);
            }
            acc = fmaf(cf, dot - sumy_total, acc);
        }
    }

#pragma unroll
    for (int off = LANES_PER_ROW/2; off; off /= 2) {
        acc += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, acc, off);
    }
    if (ulane == 0 && row0 + r < rows) {
        dst[(int64_t) row0 + r] = acc;
    }
}


template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS>
static __global__ void vaachas_mul_mat_v2_coal_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int q8_stride, const int64_t stride_row_x) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int WCHUNKS = QB/4;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int WORDS_PER_SB = UNITS_PER_SB*WCHUNKS;
    constexpr int QH_ITEMS_PER_SB = UNITS_PER_SB*QHB;
    constexpr int NSB = NGROUPS/GROUPS_PER_SB;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(QB%4 == 0, "packed trit bytes must be word-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const uint8_t * row_data[ROWS];
    float cmin[ROWS][NPLANES], cstep[ROWS][NPLANES];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, rows - 1);
        row_data[r] = x + (int64_t) row*stride_row_x;
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[r][p] = vaachas_mm_f32le(row_data[r] + p*4);
            cstep[r][p] = vaachas_mm_f32le(row_data[r] + 4*NPLANES + p*4);
        }
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = 0.0f;
    }

    int sb = lane/WORDS_PER_SB;
    int local = lane%WORDS_PER_SB;
    for (int item = lane; item < NSB*WORDS_PER_SB; item += 32) {
        const int unit = local/WCHUNKS;
        const int w = local%WCHUNKS;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;

        float d8[SUBS], sumy[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
            const half2 ds = *(const half2 *) (yq8 + 4*off);
            d8[k] = __low2float(ds);
            sumy[k] = __high2float(ds);
        }

        float cf[ROWS];
        int sumi[ROWS][SUBS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            float cmn = 0.0f, cst = 0.0f;
#pragma unroll
            for (int pp = 0; pp < NPLANES; ++pp) {
                if (pp == p) {
                    cmn = cmin[r][pp];
                    cst = cstep[r][pp];
                }
            }
            cf[r] = cmn + (float) vaachas_mm_u6v2(coeff, unit)*cst;
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumi[r][k] = 0;
            }
        }

        uint32_t vlo[ROWS], vhi[ROWS], fp[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
            const uint32_t packed = __ldg((const uint32_t *) (block + 4*local));
            vlo[r] = __byte_perm(packed, 0, 0x4140);
            vhi[r] = __byte_perm(packed, 0, 0x4342);
            fp[r] = 0;
        }
#pragma unroll
        for (int tt = 0; tt < 5; ++tt) {
            constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
            int q[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint32_t fn = __byte_perm(vlo[r]*pow3[tt], vhi[r]*pow3[tt], 0x7531);
                q[r] = fn - 3*fp[r];
                fp[r] = fn;
            }
            const int e = QB*tt + 4*w;
            const int sub = e/32;
            const int qword = e/4;
            const int off = vaachas_q8t_word_offset<GROUP>(g, qword);
            const int uy = *(const int *) (yq8 + 4*off);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int nd = ggml_cuda_dp4a(q[r], uy, 0);
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    if (k == sub) {
                        sumi[r][k] += nd;
                    }
                }
            }
        }

        if (w == 0) {
#pragma unroll
            for (int h = 0; h < QHB; ++h) {
                const int e = 5*QB + 4*h;
                const int sub = e/32;
                const int qword = e/4;
                const int aoff = vaachas_q8t_word_offset<GROUP>(g, qword);
                const int uy = *(const int *) (yq8 + 4*aoff);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
                    uint32_t v = __ldg(block + QS_SB_BYTES + unit*QHB + h);
                    uint32_t q = 0;
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        v *= 3;
                        q |= (v >> 8) << (8*kk);
                        v &= 0xff;
                    }
                    sumi[r][sub] = ggml_cuda_dp4a((int) q, uy, sumi[r][sub]);
                }
            }
        }

        float sumy_total = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumy_total += sumy[k];
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float dot = 0.0f;
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                dot = fmaf(d8[k], (float) sumi[r][k], dot);
            }
            if (w == 0) {
                dot -= sumy_total;
            }
            acc[r] = fmaf(cf[r], dot, acc[r]);
        }
        local += 32;
        if (local >= WORDS_PER_SB) {
            local -= WORDS_PER_SB;
            ++sb;
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < rows) {
                dst[(int64_t) row0 + r] = acc[r];
            }
        }
    }
}

template<int QHB>
static __device__ __forceinline__ void vaachas_v2_trits_qh(const uint8_t * qh, uint32_t (&d)[QHB]) {
#pragma unroll
    for (int h = 0; h < QHB; ++h) {
        uint32_t v = qh[h];
        uint32_t q = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v *= 3;
            q |= (v >> 8) << (8*k);
            v &= 0xff;
        }
        d[h] = q;
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS>
static __global__ void vaachas_mul_mat_v2_bonsai_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int rows_per_cta, const int64_t stride_row_x) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int YWORDS = GROUP/4;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(NGROUPS%GROUPS_PER_SB == 0, "group count must be superblock-aligned");

    extern __shared__ float partials[];
    const int bprp = NGROUPS + 1;
    const int row0 = rows_per_cta*blockIdx.x;
    const int n_rows_cta = min(rows_per_cta, rows - row0);
    const int tid = threadIdx.x;
    const int n_items = (rows_per_cta/ROWS)*NGROUPS;

    for (int idx = tid; idx < n_items; idx += 128) {
        const int rg = idx/NGROUPS;
        const int g = idx - rg*NGROUPS;
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;

        const uint8_t * yb = yq8 + g*SUBS*48;
        int4 ya[YWORDS/4];
        float d8[SUBS];
        float sumy = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const half2 ds = *(const half2 *) (yb + k*48);
            d8[k] = __low2float(ds);
            sumy += __high2float(ds);
            ya[2*k + 0] = *(const int4 *) (yb + k*48 + 16);
            ya[2*k + 1] = *(const int4 *) (yb + k*48 + 32);
        }

        float dots[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            int row_local = rg*ROWS + r;
            row_local = row_local < n_rows_cta ? row_local : n_rows_cta - 1;
            const uint8_t * row_data = x + (int64_t) (row0 + row_local)*stride_row_x;
            const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            float row_acc = 0.0f;
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                const float cmin = vaachas_mm_f32le(row_data + p*4);
                const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
                const int unit = p*GROUPS_PER_SB + gg;
                const float cf = cmin + (float) vaachas_mm_u6v2(coeff, unit)*cstep;
                const uint8_t * qs = block + unit*QB;
                const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;

                int sumi[SUBS];
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    sumi[k] = 0;
                }

#pragma unroll
                for (int w = 0; w < QB/4; ++w) {
                    uint32_t d[5];
                    vaachas_v2_trits5(__ldg((const uint32_t *) (qs + 4*w)), d);
#pragma unroll
                    for (int t = 0; t < 5; ++t) {
                        const int e = QB*t + 4*w;
                        sumi[e/32] = ggml_cuda_dp4a((int) d[t], vaachas_v2_int4_at(ya[e/16], (e/4)%4), sumi[e/32]);
                    }
                }

                uint32_t dh[QHB];
                vaachas_v2_trits_qh<QHB>(qh, dh);
#pragma unroll
                for (int h = 0; h < QHB; ++h) {
                    const int e = 5*QB + 4*h;
                    sumi[e/32] = ggml_cuda_dp4a((int) dh[h], vaachas_v2_int4_at(ya[e/16], (e/4)%4), sumi[e/32]);
                }

                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    dot = fmaf(d8[k], (float) sumi[k], dot);
                }
                row_acc = fmaf(cf, dot - sumy, row_acc);
            }
            dots[r] = row_acc;
        }

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            partials[(rg*ROWS + r)*bprp + g] = dots[r];
        }
    }

    __syncthreads();

    for (int row_local = tid; row_local < n_rows_cta; row_local += 128) {
        const float * src = partials + row_local*bprp;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int g = 0;
        for (; g + 4 <= NGROUPS; g += 4) {
            s0 += src[g + 0];
            s1 += src[g + 1];
            s2 += src[g + 2];
            s3 += src[g + 3];
        }
        for (; g < NGROUPS; ++g) {
            s0 += src[g];
        }
        dst[row0 + row_local] = (s0 + s1) + (s2 + s3);
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static __global__ void vaachas_mul_mat_v2_chunk_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int64_t stride_row_x) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int NSB = NGROUPS/GROUPS_PER_SB;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int CHUNKS_PER_UNIT = QB/4;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int CHUNKS_PER_SB = UNITS_PER_SB*CHUNKS_PER_UNIT;
    constexpr int TOTAL_CHUNKS = NSB*CHUNKS_PER_SB;
    constexpr int NUNITS = NPLANES*NGROUPS;
    static_assert(QB%4 == 0, "qs chunk size must be word-aligned");
    static_assert(NGROUPS%GROUPS_PER_SB == 0, "group count must be superblock-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp;
    const bool row_valid = row < rows;

    __shared__ float coeffs[4][NUNITS];
    if (row_valid) {
        const uint8_t * row_data = x + (int64_t) row*stride_row_x;
        float cmin[NPLANES], cstep[NPLANES];
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[p] = vaachas_mm_f32le(row_data + p*4);
            cstep[p] = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
        }
        for (int u = lane; u < NUNITS; u += 32) {
            const int p = u/NGROUPS;
            const int g = u%NGROUPS;
            const int sb = g/GROUPS_PER_SB;
            const int gg = g%GROUPS_PER_SB;
            const int unit = p*GROUPS_PER_SB + gg;
            const uint8_t * coeff = row_data + PREFIX_BYTES + sb*SB_BYTES + QS_SB_BYTES + QH_SB_BYTES;
            coeffs[warp][u] = cmin[p] + (float) vaachas_mm_u6v2(coeff, unit)*cstep[p];
        }
    }
    __syncthreads();
    if (!row_valid) {
        return;
    }

    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    float acc = 0.0f;

    for (int c = lane; c < TOTAL_CHUNKS; c += 32) {
        const int sb = c/CHUNKS_PER_SB;
        const int local = c%CHUNKS_PER_SB;
        const int unit = local/CHUNKS_PER_UNIT;
        const int w = local%CHUNKS_PER_UNIT;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;
        const uint8_t * qs = row_data + PREFIX_BYTES + sb*SB_BYTES + unit*QB + 4*w;

        float d8[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
            const half2 ds = *(const half2 *) (yq8 + 4*off);
            d8[k] = __low2float(ds);
        }

        int sumi[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumi[k] = 0;
        }

        const uint32_t packed = __ldg((const uint32_t *) qs);
        const uint32_t vlo0 = __byte_perm(packed, 0, 0x4140);
        const uint32_t vhi0 = __byte_perm(packed, 0, 0x4342);
        uint32_t fp = 0;
#pragma unroll
        for (int tt = 0; tt < 5; ++tt) {
            constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
            const uint32_t fn = __byte_perm(vlo0*pow3[tt], vhi0*pow3[tt], 0x7531);
            const uint32_t q0 = fn - 3u*fp;
            fp = fn;
            const int q = (int) __vsub4(q0, 0x01010101u);
            const int e = QB*tt + 4*w;
            const int sub = e/32;
            const int qword = e/4;
            const int off = vaachas_q8t_word_offset<GROUP>(g, qword);
            const int uy = *(const int *) (yq8 + 4*off);
            sumi[sub] = ggml_cuda_dp4a(q, uy, sumi[sub]);
        }

        float partial = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            partial = fmaf(d8[k], (float) sumi[k], partial);
        }
        acc = fmaf(coeffs[warp][p*NGROUPS + g], partial, acc);
    }

    for (int u = lane; u < NUNITS; u += 32) {
        const int p = u/NGROUPS;
        const int g = u%NGROUPS;
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;
        const int unit = p*GROUPS_PER_SB + gg;
        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
        float d8[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
            const half2 ds = *(const half2 *) (yq8 + 4*off);
            d8[k] = __low2float(ds);
        }
        int sumi[SUBS];
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            sumi[k] = 0;
        }
#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            uint32_t v = __ldg(qh + h);
            uint32_t qr = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v *= 3;
                qr |= (v >> 8) << (8*k);
                v &= 0xff;
            }
            const int q = (int) __vsub4(qr, 0x01010101u);
            const int e = 5*QB + 4*h;
            const int sub = e/32;
            const int qword = e/4;
            const int off = vaachas_q8t_word_offset<GROUP>(g, qword);
            const int uy = *(const int *) (yq8 + 4*off);
            sumi[sub] = ggml_cuda_dp4a(q, uy, sumi[sub]);
        }
        float partial = 0.0f;
#pragma unroll
        for (int k = 0; k < SUBS; ++k) {
            partial = fmaf(d8[k], (float) sumi[k], partial);
        }
        acc = fmaf(coeffs[warp][u], partial, acc);
    }

    acc = warp_reduce_sum<32>(acc);
    if (lane == 0) {
        dst[row] = acc;
    }
}

template<int TOKMAX, int BM, int THREADS>
static __global__ void __launch_bounds__(THREADS, THREADS == 64 ? 8 : (THREADS == 128 ? 4 : (BM == 64 ? 3 : 2))) vq4g128_v2_sbmma_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
#if VAACHAS_V2_HAS_NVIDIA_MMA && __CUDA_ARCH__ >= 800
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_GROUP_BYTES = VQ4G128_V2_QS_GROUP_BYTES;
    constexpr int QS_SB_BYTES = GROUPS_PER_SB*QS_GROUP_BYTES;
    constexpr int QS_WORDS_PER_GROUP = QS_GROUP_BYTES/4;
    constexpr int KW = VQ4G128_V2_GROUP/4;
    constexpr int KWP = KW + 4;
    constexpr int SUBS = VQ4G128_V2_GROUP/32;
    constexpr int CONSUMER_WARPS = BM/16;
    constexpr int NTILES = TOKMAX/8;
    constexpr int QS_VWORDS = QS_SB_BYTES/16;
    constexpr int QS_VITEMS = BM*QS_VWORDS;
    constexpr int QS_ITER = (QS_VITEMS + THREADS - 1)/THREADS;
    constexpr int AGG_STRIDE = BM*KWP + 8;

    using namespace ggml_cuda_mma;
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp*32 + lane;
    const int row0 = blockIdx.x*BM;
    const int ngroups = width/VQ4G128_V2_GROUP;
    const int nsb = ngroups/GROUPS_PER_SB;

    extern __shared__ int vaachas_q4sbmma_smem[];
    int * sh_a = vaachas_q4sbmma_smem;
    float * sh_scale = (float *) (sh_a + GROUPS_PER_SB*AGG_STRIDE);

    float acc[NTILES][tile_C::ne];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            acc[nt][l] = 0.0f;
        }
    }

    const int frag_i0 = tile_C::get_i(0);
    const int frag_j0 = tile_C::get_j(0);

    uint4 packed_qs[QS_ITER];
    auto load_packed_qs = [&](const int sb) {
#pragma unroll
        for (int it = 0; it < QS_ITER; ++it) {
            const int item = tid + it*THREADS;
            if (item < QS_VITEMS) {
                const int rl = item/QS_VWORDS;
                const int local = item%QS_VWORDS;
                const uint8_t * row_data = x + (int64_t) min(row0 + rl, rows - 1)*stride_row_x;
                packed_qs[it] = __ldg((const uint4 *) (row_data + VQ4G128_V2_QS_OFFSET + sb*QS_SB_BYTES + 16*local));
            } else {
                packed_qs[it] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    if (row0 < rows) {
        load_packed_qs(0);
    }

    for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
        for (int it = 0; it < QS_ITER; ++it) {
            const int item = tid + it*THREADS;
            if (item < QS_VITEMS) {
                const int rl = item/QS_VWORDS;
                const int localv = item%QS_VWORDS;
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) {
                    const int local = 4*localv + ww;
                    const int gg = local/QS_WORDS_PER_GROUP;
                    const int w = local%QS_WORDS_PER_GROUP;
                    const uint32_t v = ww == 0 ? packed_qs[it].x : (ww == 1 ? packed_qs[it].y : (ww == 2 ? packed_qs[it].z : packed_qs[it].w));
                    const int qlo = __vsub4(v & 0x0F0F0F0F, 0x07070707);
                    const int qhi = __vsub4((v >> 4) & 0x0F0F0F0F, 0x07070707);
                    int * out = sh_a + gg*AGG_STRIDE + rl*KWP;
                    out[w] = qlo;
                    out[QS_WORDS_PER_GROUP + w] = qhi;
                }
            }
        }

        if (sb + 1 < nsb) {
            load_packed_qs(sb + 1);
        }

        for (int item = tid; item < BM*GROUPS_PER_SB; item += THREADS) {
            const int rl = item/GROUPS_PER_SB;
            const int gg = item%GROUPS_PER_SB;
            const uint8_t * row_data = x + (int64_t) min(row0 + rl, rows - 1)*stride_row_x;
            const ggml_half * scales = (const ggml_half *) row_data;
            sh_scale[gg*BM + rl] = (float) scales[sb*GROUPS_PER_SB + gg];
        }
        __syncthreads();

        if (warp < CONSUMER_WARPS) {
            for (int gg = 0; gg < GROUPS_PER_SB; ++gg) {
#pragma unroll
                for (int ksub = 0; ksub < SUBS; ++ksub) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int g = sb*GROUPS_PER_SB + gg;
                        const int act_unit = g*SUBS + ksub;
                        const uint2 bv = *(const uint2 *) ((const int *) yq8 + (act_unit*NTILES + nt)*64 + lane*2);
                        const half * act_scales = (const half *) (yq8 + (int64_t) width*8*NTILES);
                        const int scale_index = (act_unit*NTILES + nt)*8 + frag_j0;
                        const half2 actd = *(const half2 *) (act_scales + scale_index);
                        tile_B B;
                        B.x[0] = (int) bv.x;
                        B.x[1] = (int) bv.y;
                        tile_A A;
                        tile_C C;
                        load_ldmatrix(A, sh_a + gg*AGG_STRIDE + (warp*16)*KWP + ksub*8, KWP);
                        mma(C, A, B);
                        static_assert(tile_C::ne == 4, "unexpected int8 mma accumulator layout");
                        const int ri0 = gg*BM + warp*16 + frag_i0;
                        const float cf0 = sh_scale[ri0];
                        const float cf1 = sh_scale[ri0 + 8];
                        const float d0 = __half2float(actd.x);
                        const float d1 = __half2float(actd.y);
                        acc[nt][0] = fmaf(cf0*d0, (float) C.x[0], acc[nt][0]);
                        acc[nt][1] = fmaf(cf0*d1, (float) C.x[1], acc[nt][1]);
                        acc[nt][2] = fmaf(cf1*d0, (float) C.x[2], acc[nt][2]);
                        acc[nt][3] = fmaf(cf1*d1, (float) C.x[3], acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp < CONSUMER_WARPS) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int row = row0 + warp*16 + tile_C::get_i(l);
                const int token = nt*8 + tile_C::get_j(l);
                if (row < rows && token < ntokens) {
                    dst[(int64_t) token*stride_token_dst + row] = acc[nt][l];
                }
            }
        }
    }
#endif
}

static bool vaachas_v2_use_q4mma(const int ntokens) {
    static const bool enabled = getenv("GGML_VAACHAS_V2_Q4MMA") == nullptr || atoi(getenv("GGML_VAACHAS_V2_Q4MMA")) != 0;
    return VAACHAS_V2_HAS_NVIDIA_MMA && enabled && ntokens <= 16 && (ntokens == 4 || ntokens >= 6);
}

template<int BM, int THREADS>
static void launch_vq4g128_v2_sbmma_impl(
        const uint8_t * x, const uint8_t * yq8, float * dst, const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    constexpr int KWP = VQ4G128_V2_GROUP/4 + 4;
    constexpr int AGG_STRIDE = BM*KWP + 8;
    const dim3 block_dims(32, THREADS/32, 1);
    const dim3 block_nums((rows + BM - 1)/BM, 1, 1);
    const size_t smem = (size_t) (4*AGG_STRIDE)*sizeof(int) + (size_t) (4*BM)*sizeof(float);
    static bool shared_configured = false;
    if (!shared_configured) {
        GGML_UNUSED(cudaFuncSetAttribute((const void *) vq4g128_v2_sbmma_kernel<8, BM, THREADS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        GGML_UNUSED(cudaFuncSetAttribute((const void *) vq4g128_v2_sbmma_kernel<16, BM, THREADS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        shared_configured = true;
    }
    if (ntokens <= 8) {
        vq4g128_v2_sbmma_kernel<8, BM, THREADS><<<block_nums, block_dims, smem, stream>>>(
            x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
    } else {
        vq4g128_v2_sbmma_kernel<16, BM, THREADS><<<block_nums, block_dims, smem, stream>>>(
            x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
    }
}

static void launch_vq4g128_v2_sbmma(
        const uint8_t * x, const uint8_t * yq8, float * dst, const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    vaachas_v2_abort_nvidia_mma("vq4g128_v2_sbmma");
#if !defined(GGML_USE_HIP)
    static const int variant = getenv("GGML_VAACHAS_V2_Q4MMAVAR") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_Q4MMAVAR"));
    if (variant == 1) {
        launch_vq4g128_v2_sbmma_impl<64, 128>(x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else if (variant == 2) {
        launch_vq4g128_v2_sbmma_impl<32, 64>(x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else if (variant == 3) {
        launch_vq4g128_v2_sbmma_impl<128, 256>(x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else {
        launch_vq4g128_v2_sbmma_impl<64, 256>(x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    }
#endif
}

static __global__ void __launch_bounds__(128, 2) vq4g128_v2_rowpair_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int TOK_TILE = 8;
    const int ngroups = width/VQ4G128_V2_GROUP;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = blockIdx.x*8 + warp*2;
    if (row0 >= rows) {
        return;
    }
    const int row1 = row0 + 1 < rows ? row0 + 1 : row0;
    const int token0 = blockIdx.z*TOK_TILE;
    const int nt = min(TOK_TILE, ntokens - token0);
    if (nt <= 0) {
        return;
    }
    const uint8_t * row_data0 = x + (int64_t) row0*stride_row_x;
    const uint8_t * row_data1 = x + (int64_t) row1*stride_row_x;
    const ggml_half * scales0 = (const ggml_half *) row_data0;
    const ggml_half * scales1 = (const ggml_half *) row_data1;
    const uint8_t * qrow0 = row_data0 + VQ4G128_V2_QS_OFFSET;
    const uint8_t * qrow1 = row_data1 + VQ4G128_V2_QS_OFFSET;
    const int lg = lane/4;
    const int chunk = lane%4;

    float acc0[TOK_TILE], acc1[TOK_TILE];
#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (int g0 = 0; g0 < ngroups; g0 += 8) {
        const int g = g0 + lg;
        const bool valid = g < ngroups;
        uint4 packed0 = make_uint4(0, 0, 0, 0);
        uint4 packed1 = make_uint4(0, 0, 0, 0);
        if (valid) {
            packed0 = *(const uint4 *) (qrow0 + g*VQ4G128_V2_QS_GROUP_BYTES + chunk*16);
            packed1 = *(const uint4 *) (qrow1 + g*VQ4G128_V2_QS_GROUP_BYTES + chunk*16);
        }
        const uint32_t words0[4] = { packed0.x, packed0.y, packed0.z, packed0.w };
        const uint32_t words1[4] = { packed1.x, packed1.y, packed1.z, packed1.w };
        int qlo0v[4], qhi0v[4], qlo1v[4], qhi1v[4];
#pragma unroll
        for (int iw = 0; iw < 4; ++iw) {
            const uint32_t v0 = words0[iw];
            const uint32_t v1 = words1[iw];
            qlo0v[iw] = __vsub4(v0 & 0x0F0F0F0F, 0x07070707);
            qhi0v[iw] = __vsub4((v0 >> 4) & 0x0F0F0F0F, 0x07070707);
            qlo1v[iw] = __vsub4(v1 & 0x0F0F0F0F, 0x07070707);
            qhi1v[iw] = __vsub4((v1 >> 4) & 0x0F0F0F0F, 0x07070707);
        }
        if (valid) {
            const int sublo = chunk/2;
            const int subhi = 2 + chunk/2;
            const float d0 = (float) scales0[g];
            const float d1 = (float) scales1[g];
#pragma unroll
            for (int t = 0; t < TOK_TILE; ++t) {
                if (t < nt) {
                    const uint8_t * ycol = yq8 + (int64_t) (token0 + t)*q8_stride;
                    const int4 ylo = *(const int4 *) (ycol + (chunk*ngroups + g)*16);
                    const int4 yhi = *(const int4 *) (ycol + ((chunk + 4)*ngroups + g)*16);
                    int sumlo0 = 0, sumhi0 = 0, sumlo1 = 0, sumhi1 = 0;
#pragma unroll
                    for (int iw = 0; iw < 4; ++iw) {
                        const int yloi = vaachas_v2_int4_at(ylo, iw);
                        const int yhii = vaachas_v2_int4_at(yhi, iw);
                        sumlo0 = ggml_cuda_dp4a(qlo0v[iw], yloi, sumlo0);
                        sumhi0 = ggml_cuda_dp4a(qhi0v[iw], yhii, sumhi0);
                        sumlo1 = ggml_cuda_dp4a(qlo1v[iw], yloi, sumlo1);
                        sumhi1 = ggml_cuda_dp4a(qhi1v[iw], yhii, sumhi1);
                    }
                    const half2 * ds = (const half2 *) (ycol + q8_stride*8/9) + g*4;
                    const float dot0 = __low2float(ds[sublo])*(float) sumlo0 +
                                       __low2float(ds[subhi])*(float) sumhi0;
                    const float dot1 = __low2float(ds[sublo])*(float) sumlo1 +
                                       __low2float(ds[subhi])*(float) sumhi1;
                    acc0[t] = fmaf(d0, dot0, acc0[t]);
                    acc1[t] = fmaf(d1, dot1, acc1[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc0[t] = warp_reduce_sum<32>(acc0[t]);
        acc1[t] = warp_reduce_sum<32>(acc1[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                dst[(int64_t) (token0 + t)*stride_token_dst + row0] = acc0[t];
                if (row1 != row0) {
                    dst[(int64_t) (token0 + t)*stride_token_dst + row1] = acc1[t];
                }
            }
        }
    }
}

static __global__ void vq4g128_v2_coal_pair_kernel(
        const uint8_t * __restrict__ x, const block_q8_1 * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int TOK_TILE = 4;
    const int ngroups = width/VQ4G128_V2_GROUP;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp%4;
    const int token0 = blockIdx.z*8 + (warp/4)*TOK_TILE;
    const int nt = min(TOK_TILE, ntokens - token0);
    if (row >= rows || nt <= 0) {
        return;
    }
    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    const ggml_half * scales = (const ggml_half *) row_data;
    const uint8_t * qrow = row_data + VQ4G128_V2_QS_OFFSET;
    const int lg = lane/4;
    const int chunk = lane%4;
    const int sublo = chunk/2;
    const int subhi = 2 + chunk/2;

    float acc[TOK_TILE];
#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = 0.0f;
    }

    for (int g0 = 0; g0 < ngroups; g0 += 8) {
        const int g = g0 + lg;
        const bool valid = g < ngroups;
        uint4 packed = make_uint4(0, 0, 0, 0);
        if (valid) {
            packed = *(const uint4 *) (qrow + g*VQ4G128_V2_QS_GROUP_BYTES + chunk*16);
        }
        int sumlo[TOK_TILE], sumhi[TOK_TILE];
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            sumlo[t] = 0;
            sumhi[t] = 0;
        }

        const uint32_t words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
        for (int iw = 0; iw < 4; ++iw) {
            const int wi = 4*chunk + iw;
            const uint32_t v = words[iw];
            const int qlo = __vsub4(v & 0x0F0F0F0F, 0x07070707);
            const int qhi = __vsub4((v >> 4) & 0x0F0F0F0F, 0x07070707);
            const int word = wi%8;
#pragma unroll
            for (int t = 0; t < TOK_TILE; ++t) {
                if (t < nt && valid) {
                    const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*4;
                    sumlo[t] = ggml_cuda_dp4a(qlo, get_int_b4(yb[sublo].qs, word), sumlo[t]);
                    sumhi[t] = ggml_cuda_dp4a(qhi, get_int_b4(yb[subhi].qs, word), sumhi[t]);
                }
            }
        }

        if (valid) {
            const float d = (float) scales[g];
#pragma unroll
            for (int t = 0; t < TOK_TILE; ++t) {
                if (t < nt) {
                    const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*4;
                    const float dot = __low2float(yb[sublo].ds)*(float) sumlo[t] +
                                      __low2float(yb[subhi].ds)*(float) sumhi[t];
                    acc[t] = fmaf(d, dot, acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                dst[(int64_t) (token0 + t)*stride_token_dst + row] = acc[t];
            }
        }
    }
}

template<int TOK_TILE>
static __global__ void vq4g128_v2_mul_mat_kernel(
        const uint8_t * __restrict__ x, const block_q8_1 * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    const int ngroups = width/VQ4G128_V2_GROUP;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp;
    if (row >= rows) {
        return;
    }
    const int token0 = blockIdx.z*TOK_TILE;
    const int nt = min(TOK_TILE, ntokens - token0);
    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    const ggml_half * scales = (const ggml_half *) row_data;
    const uint8_t * qrow = row_data + VQ4G128_V2_QS_OFFSET;

    float acc[TOK_TILE];
#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = 0.0f;
    }

    for (int g = lane; g < ngroups; g += 32) {
        const uint4 * q4 = (const uint4 *) (qrow + g*VQ4G128_V2_QS_GROUP_BYTES);
        int sumi[TOK_TILE][4];
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sumi[t][k] = 0;
            }
        }

#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const uint4 packed = q4[chunk];
            const uint32_t words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
            for (int iw = 0; iw < 4; ++iw) {
                const int wi = 4*chunk + iw;
                const uint32_t v = words[iw];
                const int qlo = __vsub4(v & 0x0F0F0F0F, 0x07070707);
                const int qhi = __vsub4((v >> 4) & 0x0F0F0F0F, 0x07070707);
                const int sublo = wi/8;
                const int subhi = 2 + wi/8;
                const int word = wi%8;
#pragma unroll
                for (int t = 0; t < TOK_TILE; ++t) {
                    if (t < nt) {
                        const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*4;
                        sumi[t][sublo] = ggml_cuda_dp4a(qlo, get_int_b4(yb[sublo].qs, word), sumi[t][sublo]);
                        sumi[t][subhi] = ggml_cuda_dp4a(qhi, get_int_b4(yb[subhi].qs, word), sumi[t][subhi]);
                    }
                }
            }
        }

        const float d = (float) scales[g];
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                const block_q8_1 * yb = yq8 + (int64_t) (token0 + t)*q8_stride + g*4;
                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dot = fmaf(__low2float(yb[k].ds), (float) sumi[t][k], dot);
                }
                acc[t] = fmaf(d, dot, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK_TILE; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK_TILE; ++t) {
            if (t < nt) {
                dst[(int64_t) (token0 + t)*stride_token_dst + row] = acc[t];
            }
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int TOK>
static __global__ void __launch_bounds__(128, 2) vaachas_mul_mat_v2_batch_dp4a_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int TOTAL_UNITS = NGROUPS*NPLANES;
    static_assert(GROUP == 64 || GROUP == 128, "unexpected Vaachas v2 group");
    static_assert(QB%4 == 0, "packed trit bytes must be word-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp;
    if (row >= rows) {
        return;
    }

    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    float cmin[NPLANES], cstep[NPLANES];
#pragma unroll
    for (int p = 0; p < NPLANES; ++p) {
        cmin[p] = vaachas_mm_f32le(row_data + p*4);
        cstep[p] = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
    }

    float acc[TOK];
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        acc[t] = 0.0f;
    }

    for (int u = lane; u < TOTAL_UNITS; u += 32) {
        const int p = u/NGROUPS;
        const int g = u%NGROUPS;
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;
        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * qs = block + (p*GROUPS_PER_SB + gg)*QB;
        const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
        const float cf = cmin[p] + (float) vaachas_mm_u6v2(coeff, p*GROUPS_PER_SB + gg)*cstep[p];

        int sumi[TOK][SUBS];
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
#pragma unroll
            for (int k = 0; k < SUBS; ++k) {
                sumi[t][k] = 0;
            }
        }

#pragma unroll
        for (int w = 0; w < QB/4; ++w) {
            uint32_t digits[5];
            vaachas_v2_trits5(__ldg((const uint32_t *) (qs + 4*w)), digits);
#pragma unroll
            for (int tt = 0; tt < 5; ++tt) {
                const int e = QB*tt + 4*w;
                const int sub = e/32;
                const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
#pragma unroll
                for (int t = 0; t < TOK; ++t) {
                    if (t < ntokens) {
                        const int uy = *(const int *) (yq8 + (int64_t) t*q8_stride + 4*off);
                        sumi[t][sub] = ggml_cuda_dp4a((int) digits[tt], uy, sumi[t][sub]);
                    }
                }
            }
        }

#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            const uint8_t * qh = block + QS_SB_BYTES + (p*GROUPS_PER_SB + gg)*QHB;
            uint32_t v = __ldg(qh + h);
            uint32_t q = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v *= 3;
                q |= (v >> 8) << (8*k);
                v &= 0xff;
            }
            const int e = 5*QB + 4*h;
            const int sub = e/32;
            const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
#pragma unroll
            for (int t = 0; t < TOK; ++t) {
                if (t < ntokens) {
                    const int uy = *(const int *) (yq8 + (int64_t) t*q8_stride + 4*off);
                    sumi[t][sub] = ggml_cuda_dp4a((int) q, uy, sumi[t][sub]);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            if (t < ntokens) {
                float dot = 0.0f;
                float sumy = 0.0f;
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
                    const half2 ds = *(const half2 *) (yq8 + (int64_t) t*q8_stride + 4*off);
                    dot = fmaf(__low2float(ds), (float) sumi[t][k], dot);
                    sumy += __high2float(ds);
                }
                acc[t] = fmaf(cf, dot - sumy, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            if (t < ntokens) {
                dst[(int64_t) t*stride_token_dst + row] = acc[t];
            }
        }
    }
}

static __device__ __forceinline__ int vaachas_int4_at(const int4 & v, const int k) {
    switch (k & 3) {
        case 0:  return v.x;
        case 1:  return v.y;
        case 2:  return v.z;
        default: return v.w;
    }
}

static __device__ __forceinline__ uint32_t vaachas_v2_trit_step(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = vlo*3;
    const uint32_t whi = vhi*3;
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

template<int GROUP, int NPLANES, int QB, int QHB, int COEFF_BYTES, int ncols>
static __device__ __forceinline__ void vaachas_v2_ptdp4a_group_dot(
        const uint8_t * __restrict__ row_data, const uint8_t * const (&ycol)[ncols],
        const int g, const int ngroups, float (&result)[ncols]) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int NW = QB/4;
    constexpr int WORDS = GROUP/4;
    constexpr int SUBS = GROUP/32;

    const int sb = g/GROUPS_PER_SB;
    const int gg = g%GROUPS_PER_SB;
    const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
    const uint8_t * coeffs = block + QS_SB_BYTES + QH_SB_BYTES;

    float cf[NPLANES];
    uint32_t vlo[NPLANES][NW], vhi[NPLANES][NW];
    uint32_t qh[NPLANES][QHB];
#pragma unroll
    for (int p = 0; p < NPLANES; ++p) {
        const float cmin = vaachas_mm_f32le(row_data + 4*p);
        const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + 4*p);
        const int unit = p*GROUPS_PER_SB + gg;
        cf[p] = cmin + (float) coeffs[unit]*cstep;
        const uint8_t * qs = block + unit*QB;
        const uint8_t * qhp = block + QS_SB_BYTES + unit*QHB;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const uint32_t packed = __ldg((const uint32_t *) (qs + 4*w));
            vlo[p][w] = __byte_perm(packed, 0, 0x4140);
            vhi[p][w] = __byte_perm(packed, 0, 0x4342);
        }
#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            qh[p][h] = __ldg(qhp + h);
        }
    }

    int sumi[ncols][NPLANES];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            sumi[j][p] = 0;
        }
        result[j] = 0.0f;
    }

    int4 u[ncols];
#pragma unroll
    for (int ow = 0; ow < WORDS; ++ow) {
        if ((ow & 3) == 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u[j] = *(const int4 *) (ycol[j] + ((ow/4)*ngroups + g)*16);
            }
        }
        const int component = ow & 3;
        if (ow < 5*NW) {
            const int w = ow%NW;
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                const uint32_t q = vaachas_v2_trit_step(vlo[p][w], vhi[p][w]);
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][p] = ggml_cuda_dp4a((int) q, vaachas_int4_at(u[j], component), sumi[j][p]);
                }
            }
        } else {
            const int h = ow - 5*NW;
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                uint32_t v = qh[p][h];
                uint32_t q = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v *= 3;
                    q |= (v >> 8) << (8*k);
                    v &= 0xffu;
                }
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][p] = ggml_cuda_dp4a((int) q, vaachas_int4_at(u[j], component), sumi[j][p]);
                }
            }
        }
        if ((ow & 7) == 7) {
            const int sub = ow/8;
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const half2 ds = *((const half2 *) (ycol[j] + ngroups*GROUP) + g*SUBS + sub);
                const float d = __low2float(ds);
                const int isum = vaachas_v2_i16_bits_from_half(__high2half(ds));
#pragma unroll
                for (int p = 0; p < NPLANES; ++p) {
                    result[j] = fmaf(cf[p]*d, (float) (sumi[j][p] - isum), result[j]);
                    sumi[j][p] = 0;
                }
            }
        }
    }
}

template<int GROUP, int NPLANES, int QB, int QHB, int COEFF_BYTES, int ncols>
static __device__ __forceinline__ void vaachas_v2_ptdp4a_group_dot_r2(
        const uint8_t * const (&row_data)[2], const uint8_t * const (&ycol)[ncols],
        const int g, const int ngroups, float (&result)[ncols][2]) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int NW = QB/4;
    constexpr int WORDS = GROUP/4;
    constexpr int SUBS = GROUP/32;

    const int sb = g/GROUPS_PER_SB;
    const int gg = g%GROUPS_PER_SB;

    float cf[2][NPLANES];
    uint32_t vlo[2][NPLANES][NW], vhi[2][NPLANES][NW];
    uint32_t qh[2][NPLANES][QHB];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint8_t * block = row_data[i] + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * coeffs = block + QS_SB_BYTES + QH_SB_BYTES;
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            const int unit = p*GROUPS_PER_SB + gg;
            const float cmin = vaachas_mm_f32le(row_data[i] + 4*p);
            const float cstep = vaachas_mm_f32le(row_data[i] + 4*NPLANES + 4*p);
            cf[i][p] = cmin + (float) coeffs[unit]*cstep;
            const uint8_t * qs = block + unit*QB;
            const uint8_t * qhp = block + QS_SB_BYTES + unit*QHB;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                const uint32_t packed = __ldg((const uint32_t *) (qs + 4*w));
                vlo[i][p][w] = __byte_perm(packed, 0, 0x4140);
                vhi[i][p][w] = __byte_perm(packed, 0, 0x4342);
            }
#pragma unroll
            for (int h = 0; h < QHB; ++h) {
                qh[i][p][h] = __ldg(qhp + h);
            }
        }
    }

    int sumi[ncols][2][NPLANES];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                sumi[j][i][p] = 0;
            }
            result[j][i] = 0.0f;
        }
    }

    int4 u[ncols];
#pragma unroll
    for (int ow = 0; ow < WORDS; ++ow) {
        if ((ow & 3) == 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u[j] = __ldg((const int4 *) (ycol[j] + ((ow/4)*ngroups + g)*16));
            }
        }
        const int component = ow & 3;
        if (ow < 5*NW) {
            const int w = ow%NW;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int p = 0; p < NPLANES; ++p) {
                    const uint32_t q = vaachas_v2_trit_step(vlo[i][p][w], vhi[i][p][w]);
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        sumi[j][i][p] = ggml_cuda_dp4a((int) q, vaachas_int4_at(u[j], component), sumi[j][i][p]);
                    }
                }
            }
        } else {
            const int h = ow - 5*NW;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int p = 0; p < NPLANES; ++p) {
                    uint32_t v = qh[i][p][h];
                    uint32_t q = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v *= 3;
                        q |= (v >> 8) << (8*k);
                        v &= 0xffu;
                    }
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        sumi[j][i][p] = ggml_cuda_dp4a((int) q, vaachas_int4_at(u[j], component), sumi[j][i][p]);
                    }
                }
            }
        }
        if ((ow & 7) == 7) {
            const int sub = ow/8;
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const half2 ds = __ldg((const half2 *) (ycol[j] + ngroups*GROUP + (g*SUBS + sub)*(int) sizeof(half2)));
                const float d = __low2float(ds);
                const int isum = vaachas_v2_i16_bits_from_half(__high2half(ds));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int p = 0; p < NPLANES; ++p) {
                        result[j][i] = fmaf(cf[i][p]*d, (float) (sumi[j][i][p] - isum), result[j][i]);
                        sumi[j][i][p] = 0;
                    }
                }
            }
        }
    }
}


template<int GROUP, int NPLANES, int QB, int QHB, int COEFF_BYTES, int ncols>
static __device__ __forceinline__ void vaachas_v2_ptdp4a_group_dot_r2p(
        const uint8_t * const (&row_data)[2], const uint8_t * const (&ycol)[ncols],
        const int g, const int plane, const int ngroups, float (&result)[ncols][2]) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int NW = QB/4;
    constexpr int WORDS = GROUP/4;
    constexpr int SUBS = GROUP/32;

    const int sb = g/GROUPS_PER_SB;
    const int gg = g%GROUPS_PER_SB;
    const int unit = plane*GROUPS_PER_SB + gg;

    float cf[2];
    uint32_t vlo[2][NW], vhi[2][NW];
    uint32_t qh[2][QHB];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint8_t * block = row_data[i] + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * coeffs = block + QS_SB_BYTES + QH_SB_BYTES;
        const float cmin = vaachas_mm_f32le(row_data[i] + 4*plane);
        const float cstep = vaachas_mm_f32le(row_data[i] + 4*NPLANES + 4*plane);
        cf[i] = cmin + (float) coeffs[unit]*cstep;
        const uint8_t * qs = block + unit*QB;
        const uint8_t * qhp = block + QS_SB_BYTES + unit*QHB;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const uint32_t packed = __ldg((const uint32_t *) (qs + 4*w));
            vlo[i][w] = __byte_perm(packed, 0, 0x4140);
            vhi[i][w] = __byte_perm(packed, 0, 0x4342);
        }
#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            qh[i][h] = __ldg(qhp + h);
        }
    }

    int sumi[ncols][2];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi[j][i] = 0;
            result[j][i] = 0.0f;
        }
    }

    int4 u[ncols];
#pragma unroll
    for (int ow = 0; ow < WORDS; ++ow) {
        if ((ow & 3) == 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u[j] = __ldg((const int4 *) (ycol[j] + ((ow/4)*ngroups + g)*16));
            }
        }
        const int component = ow & 3;
        if (ow < 5*NW) {
            const int w = ow%NW;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t q = vaachas_v2_trit_step(vlo[i][w], vhi[i][w]);
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][i] = ggml_cuda_dp4a((int) q, vaachas_int4_at(u[j], component), sumi[j][i]);
                }
            }
        } else {
            const int h = ow - 5*NW;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t v = qh[i][h];
                uint32_t q = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v *= 3;
                    q |= (v >> 8) << (8*k);
                    v &= 0xffu;
                }
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][i] = ggml_cuda_dp4a((int) q, vaachas_int4_at(u[j], component), sumi[j][i]);
                }
            }
        }
        if ((ow & 7) == 7) {
            const int sub = ow/8;
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const half2 ds = __ldg((const half2 *) (ycol[j] + ngroups*GROUP + (g*SUBS + sub)*(int) sizeof(half2)));
                const float d = __low2float(ds);
                const int isum = vaachas_v2_i16_bits_from_half(__high2half(ds));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    result[j][i] = fmaf(cf[i]*d, (float) (sumi[j][i] - isum), result[j][i]);
                    sumi[j][i] = 0;
                }
            }
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ncols>
static __global__ void __launch_bounds__(128, 3) vaachas_mul_mat_v2_ptdp4a_r2p_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ ypt, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, const int rows_per_cta) {
    extern __shared__ float partials[];
    const int row0 = rows_per_cta*blockIdx.x;
    const int tid = threadIdx.x;
    const int n_rows_cta = min(rows_per_cta, rows - row0);
    const int strideu = NGROUPS*NPLANES + 1;

    const uint8_t * ycol[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        ycol[j] = ypt + (int64_t) j*q8_stride;
    }

    const int row_pairs = (rows_per_cta + 1)/2;
    const int items_per_plane = row_pairs*NGROUPS;
    const int n_items = items_per_plane*NPLANES;
    for (int idx = tid; idx < n_items; idx += 128) {
        const int plane = idx/items_per_plane;
        const int rem = idx - plane*items_per_plane;
        const int rg = rem/NGROUPS;
        const int g = rem - rg*NGROUPS;
        const uint8_t * row_data[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = rg*2 + i;
            r = r < n_rows_cta ? r : n_rows_cta - 1;
            row_data[i] = x + (int64_t) (row0 + r)*stride_row_x;
        }
        float dots[ncols][2];
        vaachas_v2_ptdp4a_group_dot_r2p<GROUP, NPLANES, QB, QHB, COEFF_BYTES, ncols>(row_data, ycol, g, plane, NGROUPS, dots);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = rg*2 + i;
                partials[(j*rows_per_cta + r)*strideu + g*NPLANES + plane] = dots[j][i];
            }
        }
    }
    __syncthreads();

    for (int item = tid; item < rows_per_cta*ncols; item += 128) {
        const int j = item/rows_per_cta;
        const int r = item - j*rows_per_cta;
        const int row = row0 + r;
        const float * src = partials + (j*rows_per_cta + r)*strideu;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int u = 0;
        const int units = NGROUPS*NPLANES;
        for (; u + 4 <= units; u += 4) {
            s0 += src[u + 0];
            s1 += src[u + 1];
            s2 += src[u + 2];
            s3 += src[u + 3];
        }
        for (; u < units; ++u) {
            s0 += src[u];
        }
        if (row < rows && j < ntokens) {
            dst[(int64_t) j*stride_token_dst + row] = (s0 + s1) + (s2 + s3);
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ncols>
static void launch_vaachas_mul_mat_v2_ptdp4a_r2p_ncols(
        const uint8_t * x, const uint8_t * ypt, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    const int strideu = NGROUPS*NPLANES + 1;
    const int rmax = max(2, min(16, 4096/(ncols*strideu)));
    int rows_per_cta = 2;
    float best_util = 0.0f;
    for (int r = 2; r <= rmax; r += 2) {
        const int items = (r/2)*NGROUPS*NPLANES;
        const int iters = (items + 127)/128;
        const float util = (float) items/(float) (128*iters);
        if (util > best_util + 1e-6f) {
            best_util = util;
            rows_per_cta = r;
        }
    }
    static const int rows_env = getenv("GGML_VAACHAS_V2_PTROWS") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_PTROWS"));
    if (rows_env >= 2) {
        rows_per_cta = rows_env & ~1;
    }
    const int block_nums = (rows + rows_per_cta - 1)/rows_per_cta;
    const size_t smem = (size_t) ncols*rows_per_cta*strideu*sizeof(float);
    vaachas_mul_mat_v2_ptdp4a_r2p_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, ncols><<<block_nums, 128, smem, stream>>>(
        x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, rows_per_cta);
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ncols>
static __global__ void __launch_bounds__(128) vaachas_mul_mat_v2_ptdp4a_r2_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ ypt, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, const int rows_per_cta) {
    extern __shared__ float partials[];
    const int row0 = rows_per_cta*blockIdx.x;
    const int tid = threadIdx.x;
    const int n_rows_cta = min(rows_per_cta, rows - row0);
    const int stridep = NGROUPS + 1;

    const uint8_t * ycol[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        ycol[j] = ypt + (int64_t) j*q8_stride;
    }

    const int row_pairs = (rows_per_cta + 1)/2;
    const int n_items = row_pairs*NGROUPS;
    for (int idx = tid; idx < n_items; idx += 128) {
        const int rg = idx/NGROUPS;
        const int g = idx - rg*NGROUPS;
        const uint8_t * row_data[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = rg*2 + i;
            r = r < n_rows_cta ? r : n_rows_cta - 1;
            row_data[i] = x + (int64_t) (row0 + r)*stride_row_x;
        }
        float dots[ncols][2];
        vaachas_v2_ptdp4a_group_dot_r2<GROUP, NPLANES, QB, QHB, COEFF_BYTES, ncols>(row_data, ycol, g, NGROUPS, dots);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                partials[(j*rows_per_cta + rg*2 + i)*stridep + g] = dots[j][i];
            }
        }
    }
    __syncthreads();

    for (int item = tid; item < rows_per_cta*ncols; item += 128) {
        const int j = item/rows_per_cta;
        const int r = item - j*rows_per_cta;
        const int row = row0 + r;
        const float * src = partials + (j*rows_per_cta + r)*stridep;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int g = 0;
        for (; g + 4 <= NGROUPS; g += 4) {
            s0 += src[g + 0];
            s1 += src[g + 1];
            s2 += src[g + 2];
            s3 += src[g + 3];
        }
        for (; g < NGROUPS; ++g) {
            s0 += src[g];
        }
        if (row < rows && j < ntokens) {
            dst[(int64_t) j*stride_token_dst + row] = (s0 + s1) + (s2 + s3);
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ncols>
static void launch_vaachas_mul_mat_v2_ptdp4a_r2_ncols(
        const uint8_t * x, const uint8_t * ypt, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    const int stridep = NGROUPS + 1;
    const int rmax = max(2, min(16, 4096/(ncols*stridep)));
    int rows_per_cta = 2;
    float best_util = 0.0f;
    for (int r = 2; r <= rmax; r += 2) {
        const int items = (r/2)*NGROUPS;
        const int iters = (items + 127)/128;
        const float util = (float) items/(float) (128*iters);
        if (util > best_util + 1e-6f) {
            best_util = util;
            rows_per_cta = r;
        }
    }
    const int block_nums = (rows + rows_per_cta - 1)/rows_per_cta;
    const size_t smem = (size_t) ncols*rows_per_cta*stridep*sizeof(float);
    vaachas_mul_mat_v2_ptdp4a_r2_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, ncols><<<block_nums, 128, smem, stream>>>(
        x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, rows_per_cta);
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ncols>
static __global__ void __launch_bounds__(128) vaachas_mul_mat_v2_ptdp4a_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ ypt, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, const int rows_per_cta) {
    extern __shared__ float partials[];
    const int row0 = rows_per_cta*blockIdx.x;
    const int tid = threadIdx.x;
    const int n_rows_cta = min(rows_per_cta, rows - row0);
    const int stridep = NGROUPS + 1;

    const uint8_t * ycol[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        ycol[j] = ypt + (int64_t) j*q8_stride;
    }

    const int n_items = rows_per_cta*NGROUPS;
    for (int idx = tid; idx < n_items; idx += 128) {
        const int r = idx/NGROUPS;
        const int g = idx - r*NGROUPS;
        const int rc = r < n_rows_cta ? r : n_rows_cta - 1;
        const uint8_t * row_data = x + (int64_t) (row0 + rc)*stride_row_x;
        float dots[ncols];
        vaachas_v2_ptdp4a_group_dot<GROUP, NPLANES, QB, QHB, COEFF_BYTES, ncols>(row_data, ycol, g, NGROUPS, dots);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            partials[(j*rows_per_cta + r)*stridep + g] = dots[j];
        }
    }
    __syncthreads();

    for (int item = tid; item < rows_per_cta*ncols; item += 128) {
        const int j = item/rows_per_cta;
        const int r = item - j*rows_per_cta;
        const int row = row0 + r;
        const float * src = partials + (j*rows_per_cta + r)*stridep;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int g = 0;
        for (; g + 4 <= NGROUPS; g += 4) {
            s0 += src[g + 0];
            s1 += src[g + 1];
            s2 += src[g + 2];
            s3 += src[g + 3];
        }
        for (; g < NGROUPS; ++g) {
            s0 += src[g];
        }
        if (row < rows && j < ntokens) {
            dst[(int64_t) j*stride_token_dst + row] = (s0 + s1) + (s2 + s3);
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ncols>
static void launch_vaachas_mul_mat_v2_ptdp4a_ncols(
        const uint8_t * x, const uint8_t * ypt, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    const int stridep = NGROUPS + 1;
    const int rmax = max(1, min(16, 4096/(ncols*stridep)));
    int rows_per_cta = 1;
    float best_util = 0.0f;
    for (int r = 1; r <= rmax; ++r) {
        const int items = r*NGROUPS;
        const int iters = (items + 127)/128;
        const float util = (float) items/(float) (128*iters);
        if (util > best_util + 1e-6f) {
            best_util = util;
            rows_per_cta = r;
        }
    }
    const int block_nums = (rows + rows_per_cta - 1)/rows_per_cta;
    const size_t smem = (size_t) ncols*rows_per_cta*stridep*sizeof(float);
    vaachas_mul_mat_v2_ptdp4a_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, ncols><<<block_nums, 128, smem, stream>>>(
        x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, rows_per_cta);
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static void launch_vaachas_mul_mat_v2_ptdp4a(
        const uint8_t * x, const uint8_t * ypt, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    static const bool use_r2 = getenv("GGML_VAACHAS_V2_PTR2") == nullptr || atoi(getenv("GGML_VAACHAS_V2_PTR2")) != 0;
    static const bool use_r2p = getenv("GGML_VAACHAS_V2_PTPLANE") != nullptr && atoi(getenv("GGML_VAACHAS_V2_PTPLANE")) != 0;
    if (use_r2p && ntokens > 4) {
        launch_vaachas_mul_mat_v2_ptdp4a_r2p_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8>(
            x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else if (use_r2) {
        if (ntokens <= 2) {
            launch_vaachas_mul_mat_v2_ptdp4a_r2_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 2>(
                x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
        } else if (ntokens <= 4) {
            launch_vaachas_mul_mat_v2_ptdp4a_r2_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 4>(
                x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
        } else {
            launch_vaachas_mul_mat_v2_ptdp4a_r2_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8>(
                x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
        }
    } else if (ntokens <= 2) {
        launch_vaachas_mul_mat_v2_ptdp4a_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 2>(
            x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else if (ntokens <= 4) {
        launch_vaachas_mul_mat_v2_ptdp4a_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 4>(
            x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else {
        launch_vaachas_mul_mat_v2_ptdp4a_ncols<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8>(
            x, ypt, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    }
}

static __global__ void vaachas_zero_strided_kernel(float * __restrict__ dst, const int rows, const int ntokens, const int64_t stride_token_dst) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows*ntokens) {
        return;
    }
    const int token = i/rows;
    const int row = i%rows;
    dst[(int64_t) token*stride_token_dst + row] = 0.0f;
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int BM, int TOKMAX>
static __global__ void __launch_bounds__(32*(BM/16), BM == 128 ? 3 : (BM == 64 ? 6 : 12)) vaachas_mul_mat_v2_imma_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, const int experiment) {
#if VAACHAS_V2_HAS_NVIDIA_MMA && __CUDA_ARCH__ >= 800
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int WCHUNKS = QB/4;
    constexpr int KW = GROUP/4;
    constexpr int KWP = KW + 4;
    constexpr int PLANE_PAD = 16;
    constexpr int PLANE_STRIDE_WORDS = BM*KWP;
    constexpr int SH_A_WORDS = BM*KWP;
    constexpr int QBYTES = GROUP*NGROUPS;
    constexpr int BN = TOKMAX;
    constexpr int NTILES = TOKMAX/8;
    constexpr int WARPS = BM/16;
    constexpr int THREADS = 32*WARPS;

    using namespace ggml_cuda_mma;
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp*32 + lane;
    const int row0 = blockIdx.x*BM;

    extern __shared__ int vaachas_imma_smem[];
    int * sh_a = vaachas_imma_smem;
    float * sh_cf = (float *) (sh_a + SH_A_WORDS);

    float acc[NTILES][tile_C::ne];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            acc[nt][l] = 0.0f;
        }
    }

    const int frag_i0 = tile_C::get_i(0);
    const int frag_j0 = tile_C::get_j(0);

    constexpr int CF_ITEMS = 16*NPLANES;
    constexpr int CF_ITER = (CF_ITEMS + 31)/32;
    float cfminv[CF_ITER], cfstepv[CF_ITER];
#pragma unroll
    for (int it = 0; it < CF_ITER; ++it) {
        const int item = lane + it*32;
        if (item < CF_ITEMS) {
            const int rl = item/NPLANES;
            const int p = item%NPLANES;
            const uint8_t * row_data = x + (int64_t) (row0 + warp*16 + rl)*stride_row_x;
            cfminv[it] = vaachas_mm_f32le(row_data + 4*p);
            cfstepv[it] = vaachas_mm_f32le(row_data + 4*NPLANES + 4*p);
        } else {
            cfminv[it] = 0.0f;
            cfstepv[it] = 0.0f;
        }
    }

    constexpr int NSB_TOTAL = NGROUPS/GROUPS_PER_SB;
    const int sb_begin = (blockIdx.y*NSB_TOTAL)/gridDim.y;
    const int sb_end = ((blockIdx.y + 1)*NSB_TOTAL)/gridDim.y;

    auto prefetch_sb = [&](const int psb) {
        if ((experiment & 128) && psb < sb_end) {
            const int rl = lane/2;
            const int part = lane%2;
            const uint8_t * row_data = x + (int64_t) (row0 + warp*16 + rl)*stride_row_x;
            ggml_cuda_prefetch_l2(row_data + PREFIX_BYTES + psb*SB_BYTES + part*128);
        }
    };
    prefetch_sb(sb_begin);

    for (int sb_slice = sb_begin; sb_slice < sb_end; ++sb_slice) {
        prefetch_sb(sb_slice + 1);
      for (int gg = 0; gg < GROUPS_PER_SB; ++gg) {
        const int g = sb_slice*GROUPS_PER_SB + gg;
        const int sb = sb_slice;

        uint32_t cfbyte[CF_ITER];
        if (!(experiment & 64)) {
#pragma unroll
            for (int it = 0; it < CF_ITER; ++it) {
                const int item = lane + it*32;
                if (item < CF_ITEMS) {
                    const int rl = item/NPLANES;
                    const int p = item%NPLANES;
                    const int row = row0 + warp*16 + rl;
                    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
                    const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
                    const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
                    const int unit = p*GROUPS_PER_SB + gg;
                    cfbyte[it] = vaachas_mm_u6v2(coeff, unit);
                } else {
                    cfbyte[it] = 0;
                }
            }
#pragma unroll
            for (int it = 0; it < CF_ITER; ++it) {
                const int item = lane + it*32;
                if (item < CF_ITEMS) {
                    const int rl = item/NPLANES;
                    const int p = item%NPLANES;
                    sh_cf[(warp*16 + rl)*NPLANES + p] = cfminv[it] + (float) cfbyte[it]*cfstepv[it];
                }
            }
        }

        uint32_t bvals[SUBS][NTILES][2];
        half2 dscale[SUBS][NTILES];
#pragma unroll
        for (int ksub = 0; ksub < SUBS; ++ksub) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int act_unit = g*SUBS + ksub;
                if (experiment & 64) {
                    bvals[ksub][nt][0] = 0;
                    bvals[ksub][nt][1] = 0;
                    dscale[ksub][nt] = make_half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
                } else {
                    const uint2 bv = *(const uint2 *) ((const int *) yq8 + (act_unit*NTILES + nt)*64 + lane*2);
                    const int scale_index = (act_unit*NTILES + nt)*8 + frag_j0;
                    const half * act_scales = (const half *) (yq8 + (int64_t) QBYTES*8*NTILES);
                    const half2 actd = *(const half2 *) (act_scales + scale_index);
                    bvals[ksub][nt][0] = bv.x;
                    bvals[ksub][nt][1] = bv.y;
                    dscale[ksub][nt] = actd;
                }
            }
        }
        __syncwarp();

#define VAACHAS_IMMA_STORE_QS(PACKED, W, RL)             do {                 uint32_t digits[5];                 if (experiment & 1) {                     _Pragma("unroll")                     for (int tt = 0; tt < 5; ++tt) {                         digits[tt] = (PACKED);                     }                 } else {                     vaachas_v2_trits5((PACKED), digits);                 }                 int * out = sh_a + (warp*16 + (RL))*KWP;                 if (!(experiment & 16)) {                     _Pragma("unroll")                     for (int tt = 0; tt < 5; ++tt) {                         out[WCHUNKS*tt + (W)] = (int) __vsub4(digits[tt], 0x01010101u);                     }                 }             } while (0)

        constexpr int QS_ITEMS = 16*WCHUNKS;
        constexpr int QS_ITER = (QS_ITEMS + 31)/32;
        uint32_t packed_qs[NPLANES][QS_ITER];
        constexpr int QV_CHUNKS = WCHUNKS/2;
        constexpr int QS2_ITEMS = 16*QV_CHUNKS;
        constexpr int QS2_ITER = QB%8 == 0 ? (QS2_ITEMS + 31)/32 : 1;
        uint2 packed_qs2[NPLANES][QS2_ITER];
        constexpr int QH_ITEMS = 16*QHB;
        constexpr int QH_ITER = (QH_ITEMS + 31)/32;
        uint32_t packed_qh[NPLANES][QH_ITER];

#pragma unroll
        for (int pl = 0; pl < NPLANES; ++pl) {
            if constexpr (QB%8 == 0) {
#pragma unroll
                for (int it = 0; it < QS2_ITER; ++it) {
                    const int item = lane + it*32;
                    if (item < QS2_ITEMS) {
                        const int wv = item%QV_CHUNKS;
                        const int rl = item/QV_CHUNKS;
                        const int row = row0 + warp*16 + rl;
                        const uint8_t * row_data = x + (int64_t) row*stride_row_x;
                        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
                        const int unit = pl*GROUPS_PER_SB + gg;
                        packed_qs2[pl][it] = (experiment & 8) ? make_uint2(0u, 0u) : __ldg((const uint2 *) (block + unit*QB + 8*wv));
                    } else {
                        packed_qs2[pl][it] = make_uint2(0u, 0u);
                    }
                }
            } else {
#pragma unroll
                for (int it = 0; it < QS_ITER; ++it) {
                    const int item = lane + it*32;
                    if (item < QS_ITEMS) {
                        const int w = item%WCHUNKS;
                        const int rl = item/WCHUNKS;
                        const int row = row0 + warp*16 + rl;
                        const uint8_t * row_data = x + (int64_t) row*stride_row_x;
                        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
                        const int unit = pl*GROUPS_PER_SB + gg;
                        packed_qs[pl][it] = (experiment & 8) ? 0u : __ldg((const uint32_t *) (block + unit*QB + 4*w));
                    } else {
                        packed_qs[pl][it] = 0;
                    }
                }
            }
#pragma unroll
            for (int it = 0; it < QH_ITER; ++it) {
                const int item = lane + it*32;
                if (item < QH_ITEMS) {
                    const int h = item%QHB;
                    const int rl = item/QHB;
                    const int row = row0 + warp*16 + rl;
                    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
                    const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
                    const int unit = pl*GROUPS_PER_SB + gg;
                    packed_qh[pl][it] = __ldg(block + QS_SB_BYTES + unit*QHB + h);
                } else {
                    packed_qh[pl][it] = 0;
                }
            }

        }

#pragma unroll
        for (int ps = 0; ps < NPLANES; ++ps) {
            if constexpr (QB%8 == 0) {
#pragma unroll
                for (int it = 0; it < QS2_ITER; ++it) {
                    const int item = lane + it*32;
                    if (item < QS2_ITEMS) {
                        const int wv = item%QV_CHUNKS;
                        const int rl = item/QV_CHUNKS;
                        VAACHAS_IMMA_STORE_QS(packed_qs2[ps][it].x, 2*wv, rl);
                        VAACHAS_IMMA_STORE_QS(packed_qs2[ps][it].y, 2*wv + 1, rl);
                    }
                }
            } else {
#pragma unroll
                for (int it = 0; it < QS_ITER; ++it) {
                    const int item = lane + it*32;
                    if (item < QS_ITEMS) {
                        const int w = item%WCHUNKS;
                        const int rl = item/WCHUNKS;
                        VAACHAS_IMMA_STORE_QS(packed_qs[ps][it], w, rl);
                    }
                }
            }

#pragma unroll
            for (int it = 0; it < QH_ITER; ++it) {
                const int item = lane + it*32;
                if (item < QH_ITEMS) {
                    const int h = item%QHB;
                    const int rl = item/QHB;
                    uint32_t v = packed_qh[ps][it];
                    uint32_t q = v;
                    if (!(experiment & 1)) {
                        q = 0;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v *= 3;
                            q |= (v >> 8) << (8*k);
                            v &= 0xff;
                        }
                    }
                    if (!(experiment & 16)) {
                        sh_a[(warp*16 + rl)*KWP + 5*WCHUNKS + h] = (int) __vsub4(q, 0x01010101u);
                    }
                }
            }

            __syncwarp();
            if (!(experiment & 32)) {
                const int ri0 = warp*16 + frag_i0;
                const float cf0 = sh_cf[ri0*NPLANES + ps];
                const float cf1 = sh_cf[(ri0 + 8)*NPLANES + ps];
                float accg[NTILES][tile_C::ne];
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        accg[nt][l] = 0.0f;
                    }
                }
#pragma unroll
                for (int ksub = 0; ksub < SUBS; ++ksub) {
                    tile_A A;
                    if (!(experiment & 512)) {
                        load_ldmatrix(A, sh_a + (warp*16)*KWP + ksub*8, KWP);
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        tile_B B;
                        B.x[0] = (int) bvals[ksub][nt][0];
                        B.x[1] = (int) bvals[ksub][nt][1];
                        tile_C C;
                        if (!(experiment & 4)) {
                            mma(C, A, B);
                        }
                        static_assert(tile_C::ne == 4, "unexpected int8 mma accumulator layout");
                        const float d0 = __half2float(dscale[ksub][nt].x);
                        const float d1 = __half2float(dscale[ksub][nt].y);
                        if (!(experiment & 256)) {
                            accg[nt][0] = fmaf(d0, (float) C.x[0], accg[nt][0]);
                            accg[nt][1] = fmaf(d1, (float) C.x[1], accg[nt][1]);
                            accg[nt][2] = fmaf(d0, (float) C.x[2], accg[nt][2]);
                            accg[nt][3] = fmaf(d1, (float) C.x[3], accg[nt][3]);
                        }
                    }
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    acc[nt][0] = fmaf(cf0, accg[nt][0], acc[nt][0]);
                    acc[nt][1] = fmaf(cf0, accg[nt][1], acc[nt][1]);
                    acc[nt][2] = fmaf(cf1, accg[nt][2], acc[nt][2]);
                    acc[nt][3] = fmaf(cf1, accg[nt][3], acc[nt][3]);
                }
            }
            __syncwarp();
        }
#undef VAACHAS_IMMA_STORE_QS
      }
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int row = row0 + warp*16 + tile_C::get_i(l);
            const int token = nt*8 + tile_C::get_j(l);
            if (row < rows && token < ntokens) {
                if (gridDim.y == 1) {
                    dst[(int64_t) token*stride_token_dst + row] = acc[nt][l];
                } else {
                    atomicAdd(dst + (int64_t) token*stride_token_dst + row, acc[nt][l]);
                }
            }
        }
    }
#endif
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int TOKMAX>
static __global__ void __launch_bounds__(256, 3) vaachas_mul_mat_v2_sbimma_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
#if VAACHAS_V2_HAS_NVIDIA_MMA && __CUDA_ARCH__ >= 800
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int WCHUNKS = QB/4;
    constexpr int KW = GROUP/4;
    constexpr int KWP = KW + 4;
    constexpr int QBYTES = GROUP*NGROUPS;
    constexpr int BM = 32;
    constexpr int CONSUMER_WARPS = BM/16;
    constexpr int BN = TOKMAX;
    constexpr int NTILES = TOKMAX/8;
    constexpr int THREADS = 256;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int WORDS_PER_SB = UNITS_PER_SB*WCHUNKS;
    constexpr int QH_LOCAL_BYTES = UNITS_PER_SB*QHB;
    constexpr int AGG_STRIDE = BM*NPLANES*KWP + 8;
    constexpr int ACT_UNITS = GROUPS_PER_SB*SUBS;
    constexpr int ACT_Q_WORDS = ACT_UNITS*NTILES*64;
    constexpr int ACT_SCALE_FLOATS = ACT_UNITS*NTILES*4;
    constexpr int ACT_Q_VECS = ACT_Q_WORDS/4;
    constexpr int ACT_SCALE_VECS = ACT_UNITS*NTILES;

    using namespace ggml_cuda_mma;
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp*32 + lane;
    constexpr int WORKERS_PER_ROW = (THREADS/32)/CONSUMER_WARPS;
    constexpr int TASKS_PER_WORKER = (NPLANES*GROUPS_PER_SB)/WORKERS_PER_ROW;
    static_assert(WORKERS_PER_ROW*CONSUMER_WARPS == THREADS/32, "bad sbimma worker geometry");
    static_assert((NPLANES*GROUPS_PER_SB)%WORKERS_PER_ROW == 0, "bad sbimma task geometry");
    const int row_warp = warp/WORKERS_PER_ROW;
    const int worker = warp%WORKERS_PER_ROW;
    const int row0 = blockIdx.x*BM;

    extern __shared__ int vaachas_sbimma_smem[];
    int * sh_a = vaachas_sbimma_smem;
    int * sh_b = sh_a + GROUPS_PER_SB*AGG_STRIDE;
    float * sh_d = (float *) (sh_b + ACT_Q_WORDS);
    float * sh_out = sh_d + ACT_SCALE_FLOATS;
    float * sh_cf = sh_out + (THREADS/32)*16*TOKMAX;

    float acc[NTILES][tile_C::ne];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            acc[nt][l] = 0.0f;
        }
    }

    const int frag_i0 = tile_C::get_i(0);
    const int frag_j0 = tile_C::get_j(0);

    constexpr int NSB_TOTAL = NGROUPS/GROUPS_PER_SB;
    const int sb_begin = (blockIdx.y*NSB_TOTAL)/gridDim.y;
    const int sb_end = ((blockIdx.y + 1)*NSB_TOTAL)/gridDim.y;

    constexpr int QS_VWORDS = WORDS_PER_SB/2;
    constexpr int QS_VITEMS = BM*QS_VWORDS;
    constexpr int QS_ITER = (QS_VITEMS + THREADS - 1)/THREADS;
    constexpr int QH_ITEMS = BM*QH_LOCAL_BYTES;
    constexpr int QH_ITER = (QH_ITEMS + THREADS - 1)/THREADS;
    uint2 packed_qs[QS_ITER];
    uint32_t packed_qh[QH_ITER];

    auto load_packed_qs = [&](const int sbv) {
#pragma unroll
        for (int it = 0; it < QS_ITER; ++it) {
            const int item = tid + it*THREADS;
            if (item < QS_VITEMS) {
                const int rl = item/QS_VWORDS;
                const int local = item%QS_VWORDS;
                const int row = row0 + rl;
                const uint8_t * row_data = x + (int64_t) row*stride_row_x;
                const uint8_t * block = row_data + PREFIX_BYTES + sbv*SB_BYTES;
                packed_qs[it] = __ldg((const uint2 *) (block + 8*local));
            } else {
                packed_qs[it] = make_uint2(0, 0);
            }
        }
    };
    auto load_packed_qh = [&](const int sbv) {
#pragma unroll
        for (int it = 0; it < QH_ITER; ++it) {
            const int item = tid + it*THREADS;
            if (item < QH_ITEMS) {
                const int rl = item/QH_LOCAL_BYTES;
                const int local = item%QH_LOCAL_BYTES;
                const int row = row0 + rl;
                const uint8_t * row_data = x + (int64_t) row*stride_row_x;
                const uint8_t * block = row_data + PREFIX_BYTES + sbv*SB_BYTES;
                packed_qh[it] = __ldg(block + QS_SB_BYTES + local);
            } else {
                packed_qh[it] = 0;
            }
        }
    };
    if (sb_begin < sb_end) {
        load_packed_qs(sb_begin);
        load_packed_qh(sb_begin);
    }

    for (int sb = sb_begin; sb < sb_end; ++sb) {
        const int4 * actq_src = (const int4 *) ((const int *) yq8 + (int64_t) sb*ACT_Q_WORDS);
        for (int item = tid; item < ACT_Q_VECS; item += THREADS) {
            ((int4 *) sh_b)[item] = __ldg(actq_src + item);
        }
        const half * act_scale_base = (const half *) (yq8 + (int64_t) QBYTES*8*NTILES);
        const int4 * acts_src = (const int4 *) (act_scale_base + (int64_t) sb*ACT_UNITS*NTILES*8);
        for (int item = tid; item < ACT_SCALE_VECS; item += THREADS) {
            ((int4 *) sh_d)[item] = __ldg(acts_src + item);
        }

#pragma unroll
        for (int it = 0; it < QS_ITER; ++it) {
            const int item = tid + it*THREADS;
            if (item < QS_VITEMS) {
                const int rl = item/QS_VWORDS;
                const int localv = item%QS_VWORDS;
#pragma unroll
                for (int ww = 0; ww < 2; ++ww) {
                    const int local = 2*localv + ww;
                    const int unit = local/WCHUNKS;
                    const int w = local%WCHUNKS;
                    const int p = unit/GROUPS_PER_SB;
                    const int gg = unit%GROUPS_PER_SB;
                    uint32_t digits[5];
                    const uint32_t packed = ww == 0 ? packed_qs[it].x : packed_qs[it].y;
                    vaachas_v2_trits5(packed, digits);
                    int * out = sh_a + gg*AGG_STRIDE + (rl*NPLANES + p)*KWP;
#pragma unroll
                    for (int tt = 0; tt < 5; ++tt) {
                        out[WCHUNKS*tt + w] = (int) __vsub4(digits[tt], 0x01010101u);
                    }
                }
            }
        }

        if (sb + 1 < sb_end) {
            load_packed_qs(sb + 1);
        }

#pragma unroll
        for (int it = 0; it < QH_ITER; ++it) {
            const int item = tid + it*THREADS;
            if (item < QH_ITEMS) {
                const int rl = item/QH_LOCAL_BYTES;
                const int local = item%QH_LOCAL_BYTES;
                const int unit = local/QHB;
                const int h = local%QHB;
                const int p = unit/GROUPS_PER_SB;
                const int gg = unit%GROUPS_PER_SB;
                uint32_t v = packed_qh[it];
                uint32_t q = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v *= 3;
                    q |= (v >> 8) << (8*k);
                    v &= 0xff;
                }
                sh_a[gg*AGG_STRIDE + (rl*NPLANES + p)*KWP + 5*WCHUNKS + h] = (int) __vsub4(q, 0x01010101u);
            }
        }

        if (sb + 1 < sb_end) {
            load_packed_qh(sb + 1);
        }

        for (int item = tid; item < BM*COEFF_BYTES; item += THREADS) {
            const int rl = item/COEFF_BYTES;
            const int unit = item%COEFF_BYTES;
            const int p = unit/GROUPS_PER_SB;
            const int gg = unit%GROUPS_PER_SB;
            const int row = row0 + rl;
            const uint8_t * row_data = x + (int64_t) row*stride_row_x;
            const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            const float cmin = vaachas_mm_f32le(row_data + 4*p);
            const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + 4*p);
            sh_cf[(gg*BM + rl)*NPLANES + p] = cmin + (float) vaachas_mm_u6v2(coeff, unit)*cstep;
        }
        __syncthreads();

        {
#pragma unroll
            for (int taskit = 0; taskit < TASKS_PER_WORKER; ++taskit) {
                const int task = worker*TASKS_PER_WORKER + taskit;
                const int gg = task%GROUPS_PER_SB;
                const int plane = task/GROUPS_PER_SB;
#pragma unroll
                for (int ksub = 0; ksub < SUBS; ++ksub) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int act_unit = gg*SUBS + ksub;
                        const uint2 bv = *(const uint2 *) (sh_b + (act_unit*NTILES + nt)*64 + lane*2);
                        const half * act_scales = (const half *) sh_d;
                        const int scale_index = (act_unit*NTILES + nt)*8 + frag_j0;
                        const half2 actd = *(const half2 *) (act_scales + scale_index);
                        tile_B B;
                        B.x[0] = (int) bv.x;
                        B.x[1] = (int) bv.y;
                        const float d0 = __half2float(actd.x);
                        const float d1 = __half2float(actd.y);
                        {
                            const int p = plane;
                            tile_A A;
                            tile_C C;
                            load_ldmatrix(A, sh_a + gg*AGG_STRIDE + ((row_warp*16)*NPLANES + p)*KWP + ksub*8, NPLANES*KWP);
                            mma(C, A, B);
                            static_assert(tile_C::ne == 4, "unexpected int8 mma accumulator layout");
                            const int ri0 = gg*BM + row_warp*16 + frag_i0;
                            const float cf0 = sh_cf[ri0*NPLANES + p];
                            const float cf1 = sh_cf[(ri0 + 8)*NPLANES + p];
                            acc[nt][0] = fmaf(cf0*d0, (float) C.x[0], acc[nt][0]);
                            acc[nt][1] = fmaf(cf0*d1, (float) C.x[1], acc[nt][1]);
                            acc[nt][2] = fmaf(cf1*d0, (float) C.x[2], acc[nt][2]);
                            acc[nt][3] = fmaf(cf1*d1, (float) C.x[3], acc[nt][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int rl = tile_C::get_i(l);
                const int token = nt*8 + tile_C::get_j(l);
                sh_out[(warp*16 + rl)*TOKMAX + token] = acc[nt][l];
            }
        }
    }
    __syncthreads();

    if (warp < CONSUMER_WARPS) {
        const int out_row_warp = warp;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int rl16 = tile_C::get_i(l);
                const int rl = out_row_warp*16 + rl16;
                const int row = row0 + rl;
                const int token = nt*8 + tile_C::get_j(l);
                float sum = 0.0f;
#pragma unroll
                for (int ww = 0; ww < WORKERS_PER_ROW; ++ww) {
                    const int srcwarp = out_row_warp*WORKERS_PER_ROW + ww;
                    sum += sh_out[(srcwarp*16 + rl16)*TOKMAX + token];
                }
                if (row < rows && token < ntokens) {
                    if (gridDim.y == 1) {
                        dst[(int64_t) token*stride_token_dst + row] = sum;
                    } else {
                        atomicAdd(dst + (int64_t) token*stride_token_dst + row, sum);
                    }
                }
            }
        }
    }
#endif
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static void launch_vaachas_mul_mat_v2_sbimma(
        const uint8_t * x, const uint8_t * yq8, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    vaachas_v2_abort_nvidia_mma("vaachas_mul_mat_v2_sbimma");
#if !defined(GGML_USE_HIP)
    constexpr int KW = GROUP/4;
    constexpr int KWP = KW + 4;
    constexpr int SUBS = GROUP/32;
    constexpr int BM = 32;
    constexpr int MAX_BN = 16;
    const dim3 block_dims(32, 8, 1);
    const int row_blocks = (rows + BM - 1)/BM;
    constexpr int nsb = NGROUPS/4;
    static const int split_env = getenv("GGML_VAACHAS_V2_SBIMMA_SPLIT") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_SBIMMA_SPLIT"));
    int split = split_env;
    if (split <= 0) {
        split = (768 + row_blocks - 1)/row_blocks;
    }
    split = max(1, min(nsb, split));
    if (split > 1) {
        const int nout = rows*ntokens;
        vaachas_zero_strided_kernel<<<(nout + 255)/256, 256, 0, stream>>>(dst, rows, ntokens, stride_token_dst);
    }
    const dim3 block_nums(row_blocks, split, 1);
    constexpr int ACT_UNITS = 4*SUBS;
    const int ntiles = ntokens <= 8 ? 1 : 2;
    const int tokmax = ntiles*8;
    const size_t smem = (size_t) (4*(BM*NPLANES*KWP + 8) + ACT_UNITS*ntiles*64)*sizeof(int) +
        (size_t) (ACT_UNITS*ntiles*4 + 8*16*tokmax + 4*BM*NPLANES)*sizeof(float);
    const size_t smem_max = (size_t) (4*(BM*NPLANES*KWP + 8) + ACT_UNITS*2*64)*sizeof(int) +
        (size_t) (ACT_UNITS*2*4 + 8*16*MAX_BN + 4*BM*NPLANES)*sizeof(float);
    static bool shared_configured = false;
    if (!shared_configured) {
        cudaFuncSetAttribute((const void *) vaachas_mul_mat_v2_sbimma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_max);
        cudaFuncSetAttribute((const void *) vaachas_mul_mat_v2_sbimma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_max);
        shared_configured = true;
    }
    if (ntokens <= 8) {
        vaachas_mul_mat_v2_sbimma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8><<<block_nums, block_dims, smem, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
    } else {
        vaachas_mul_mat_v2_sbimma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 16><<<block_nums, block_dims, smem, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
    }
#endif
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int BM>
static void launch_vaachas_mul_mat_v2_imma(
        const uint8_t * x, const uint8_t * yq8, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    vaachas_v2_abort_nvidia_mma("vaachas_mul_mat_v2_imma");
#if !defined(GGML_USE_HIP)
    if constexpr (BM != 32) {
        static const bool use_bm32 = getenv("GGML_VAACHAS_V2_IMMA_BM32") != nullptr && atoi(getenv("GGML_VAACHAS_V2_IMMA_BM32")) != 0;
        if (use_bm32) {
            launch_vaachas_mul_mat_v2_imma<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 32>(
                x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            return;
        }
    }
    static const bool use_sbimma_env = getenv("GGML_VAACHAS_V2_SBIMMA") != nullptr && atoi(getenv("GGML_VAACHAS_V2_SBIMMA")) != 0;
    static const bool use_sbimma_vt3 = getenv("GGML_VAACHAS_V2_SBIMMA_VT3") == nullptr || atoi(getenv("GGML_VAACHAS_V2_SBIMMA_VT3")) != 0;
    const bool use_sbimma = use_sbimma_env || (NPLANES == 3 && use_sbimma_vt3 && ntokens > 4);
    if (use_sbimma) {
        launch_vaachas_mul_mat_v2_sbimma<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
        return;
    }
    constexpr int KW = GROUP/4;
    constexpr int KWP = KW + 4;
    constexpr int SH_A_WORDS = BM*KWP;
    constexpr int SUBS = GROUP/32;
    constexpr int BN = 16;
    constexpr int WARPS = BM/16;
    const dim3 block_dims(32, WARPS, 1);
    const int row_blocks = (rows + BM - 1)/BM;
    constexpr int nsb = NGROUPS/4;
    static const int split_env = getenv("GGML_VAACHAS_V2_IMMA_SPLIT") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_IMMA_SPLIT"));
    int split = split_env;
    if (split <= 0) {
        split = (2496 + row_blocks - 1)/row_blocks;
    }
    split = max(1, min(nsb, split));
    if (split > 1) {
        const int nout = rows*ntokens;
        vaachas_zero_strided_kernel<<<(nout + 255)/256, 256, 0, stream>>>(dst, rows, ntokens, stride_token_dst);
    }
    const dim3 block_nums(row_blocks, split, 1);
    const size_t smem = (size_t) SH_A_WORDS*sizeof(int) + (size_t) (BM*NPLANES)*sizeof(float);
    static bool shared_configured = false;
    if (!shared_configured) {
        cudaFuncSetAttribute((const void *) vaachas_mul_mat_v2_imma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, BM, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute((const void *) vaachas_mul_mat_v2_imma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, BM, 16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        shared_configured = true;
    }
    static const int experiment_base = getenv("GGML_VAACHAS_V2_IMMA_EXPERIMENT") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_IMMA_EXPERIMENT"));
    static const bool use_prefetch = getenv("GGML_VAACHAS_V2_IMMA_PREFETCH") != nullptr && atoi(getenv("GGML_VAACHAS_V2_IMMA_PREFETCH")) != 0;
    const int experiment = experiment_base | (use_prefetch ? 128 : 0);
    if (ntokens <= 8) {
        vaachas_mul_mat_v2_imma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, BM, 8><<<block_nums, block_dims, smem, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, experiment);
    } else {
        vaachas_mul_mat_v2_imma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, BM, 16><<<block_nums, block_dims, smem, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, experiment);
    }
#endif
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static __global__ void vaachas_mul_mat_v2_mma_kernel(
        const uint8_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int rows, const int ntokens, const int64_t stride_row_x,
        const int64_t stride_token_y, const int64_t stride_token_dst) {
#if VAACHAS_V2_HAS_NVIDIA_MMA && __CUDA_ARCH__ >= 800
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int BM = 128;
    constexpr int BN = 16;
    const int row0 = blockIdx.x*BM;
    const int token0 = blockIdx.z*BN;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;

    extern __shared__ __align__(16) uint8_t vaachas_mma_smem[];
    half * sh_a = (half *) vaachas_mma_smem;
    half * sh_b = (half *) (vaachas_mma_smem + BM*GROUP*sizeof(half));

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
    nvcuda::wmma::fill_fragment(acc, 0.0f);

    constexpr int NSB_TOTAL = NGROUPS/GROUPS_PER_SB;
    const int sb_begin = (blockIdx.y*NSB_TOTAL)/gridDim.y;
    const int sb_end = ((blockIdx.y + 1)*NSB_TOTAL)/gridDim.y;
    for (int sb_slice = sb_begin; sb_slice < sb_end; ++sb_slice) {
      for (int gg_slice = 0; gg_slice < GROUPS_PER_SB; ++gg_slice) {
        const int g = sb_slice*GROUPS_PER_SB + gg_slice;
        constexpr int QS_WORDS = QB/4;
        constexpr int QS_ITEMS = BM*QS_WORDS;
        constexpr int MMA_THREADS = 256;
        constexpr int QS_ITERS = (QS_ITEMS + MMA_THREADS - 1)/MMA_THREADS;
        uint32_t packed_qs[QS_ITERS][NPLANES];
        float cf_qs[QS_ITERS][NPLANES];
        int rl_qs[QS_ITERS];
        int iw_qs[QS_ITERS];
        bool valid_qs[QS_ITERS];

#pragma unroll
        for (int it = 0; it < QS_ITERS; ++it) {
            const int item = threadIdx.x + it*MMA_THREADS;
            valid_qs[it] = item < QS_ITEMS;
            const int safe_item = valid_qs[it] ? item : 0;
            const int rl = safe_item/QS_WORDS;
            const int iw = safe_item%QS_WORDS;
            rl_qs[it] = rl;
            iw_qs[it] = iw;
            const int row = row0 + rl;
            const uint8_t * row_data = x + (int64_t) row*stride_row_x;
            const int sb = g/GROUPS_PER_SB;
            const int gg = g%GROUPS_PER_SB;
            const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                const int unit = p*GROUPS_PER_SB + gg;
                const float cmin = vaachas_mm_f32le(row_data + 4*p);
                const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + 4*p);
                cf_qs[it][p] = cmin + (float) vaachas_mm_u6v2(coeff, unit)*cstep;
                packed_qs[it][p] = valid_qs[it] ? __ldg((const uint32_t *) (block + unit*QB + 4*iw)) : 0;
            }
        }

#pragma unroll
        for (int it = 0; it < QS_ITERS; ++it) {
            if (!valid_qs[it]) {
                continue;
            }
            half * out_row = sh_a + rl_qs[it]*GROUP;
            const int iw = iw_qs[it];
            float vals[4][5] = {};
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                const float c = cf_qs[it][p];
                uint32_t digits[5];
                vaachas_v2_trits5(packed_qs[it][p], digits);
#pragma unroll
                for (int t = 0; t < 5; ++t) {
                    const uint32_t dt = digits[t];
                    vals[0][t] = fmaf(c, (float) ((int) (dt & 0xff) - 1), vals[0][t]);
                    vals[1][t] = fmaf(c, (float) ((int) ((dt >> 8) & 0xff) - 1), vals[1][t]);
                    vals[2][t] = fmaf(c, (float) ((int) ((dt >> 16) & 0xff) - 1), vals[2][t]);
                    vals[3][t] = fmaf(c, (float) ((int) (dt >> 24) - 1), vals[3][t]);
                }
            }
#pragma unroll
            for (int t = 0; t < 5; ++t) {
                half2 * out2 = (half2 *) (out_row + QB*t + 4*iw);
                out2[0] = __floats2half2_rn(vals[0][t], vals[1][t]);
                out2[1] = __floats2half2_rn(vals[2][t], vals[3][t]);
            }
        }

        for (int item = threadIdx.x; item < BM*QHB; item += blockDim.x) {
            const int rl = item/QHB;
            const int h = item%QHB;
            const int row = row0 + rl;
            const uint8_t * row_data = x + (int64_t) row*stride_row_x;
            const int sb = g/GROUPS_PER_SB;
            const int gg = g%GROUPS_PER_SB;
            const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            half * out_row = sh_a + rl*GROUP;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int p = 0; p < NPLANES; ++p) {
                const int unit = p*GROUPS_PER_SB + gg;
                const float cmin = vaachas_mm_f32le(row_data + 4*p);
                const float cstep = vaachas_mm_f32le(row_data + 4*NPLANES + 4*p);
                const float c = cmin + (float) vaachas_mm_u6v2(coeff, unit)*cstep;
                uint32_t v = block[QS_SB_BYTES + unit*QHB + h];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v *= 3;
                    const int d = (int) (v >> 8) - 1;
                    v &= 0xff;
                    vals[k] = fmaf(c, (float) d, vals[k]);
                }
            }
            half2 * out2 = (half2 *) (out_row + 5*QB + 4*h);
            out2[0] = __floats2half2_rn(vals[0], vals[1]);
            out2[1] = __floats2half2_rn(vals[2], vals[3]);
        }

        constexpr int B_ITEMS = GROUP*BN;
        constexpr int B_ITERS = (B_ITEMS + MMA_THREADS - 1)/MMA_THREADS;
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int i = threadIdx.x + it*MMA_THREADS;
            if (B_ITEMS%MMA_THREADS == 0 || i < B_ITEMS) {
                const int token = i/GROUP;
                const int k = i%GROUP;
                const int t = token0 + token;
                sh_b[token*GROUP + k] = t < ntokens ? __float2half_rn(y[(int64_t) t*stride_token_y + g*GROUP + k]) : __float2half_rn(0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int k0 = 0; k0 < GROUP; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> afrag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> bfrag;
            nvcuda::wmma::load_matrix_sync(afrag, sh_a + (warp*16)*GROUP + k0, GROUP);
            nvcuda::wmma::load_matrix_sync(bfrag, sh_b + k0, GROUP);
            nvcuda::wmma::mma_sync(acc, afrag, bfrag, acc);
        }
        __syncthreads();
      }
    }

    float * sh_c = (float *) sh_a;
    nvcuda::wmma::store_matrix_sync(sh_c + warp*16*BN, acc, BN, nvcuda::wmma::mem_row_major);
    __syncthreads();

    const int nwarps = blockDim.x/32;
    for (int i = threadIdx.x; i < nwarps*16*BN; i += blockDim.x) {
        const int w = i/(16*BN);
        const int rem = i%(16*BN);
        const int r = rem/BN;
        const int c = rem%BN;
        const int row = row0 + w*16 + r;
        const int token = token0 + c;
        if (row < rows && token < ntokens) {
            if (gridDim.y == 1) {
                dst[(int64_t) token*stride_token_dst + row] = sh_c[w*16*BN + r*BN + c];
            } else {
                atomicAdd(dst + (int64_t) token*stride_token_dst + row, sh_c[w*16*BN + r*BN + c]);
            }
        }
    }
#endif
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int ROWS, int TOK>
static __global__ void __launch_bounds__(128, 1) vaachas_mul_mat_v2_batch_coal_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int WCHUNKS = QB/4;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int CHUNKS_PER_SB = UNITS_PER_SB*WCHUNKS;
    constexpr int NSB = NGROUPS/GROUPS_PER_SB;
    constexpr int TOTAL_CHUNKS = NSB*CHUNKS_PER_SB;
    static_assert(QB%4 == 0, "packed trit bytes must be word-aligned");
    static_assert(NGROUPS%GROUPS_PER_SB == 0, "group count must be superblock-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row0 = (blockIdx.x*4 + warp)*ROWS;
    if (row0 >= rows) {
        return;
    }

    const uint8_t * row_data[ROWS];
    float cmin[ROWS][NPLANES], cstep[ROWS][NPLANES];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, rows - 1);
        row_data[r] = x + (int64_t) row*stride_row_x;
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[r][p] = vaachas_mm_f32le(row_data[r] + 4*p);
            cstep[r][p] = vaachas_mm_f32le(row_data[r] + 4*NPLANES + 4*p);
        }
    }

    float acc[ROWS][TOK];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    int sb = lane/CHUNKS_PER_SB;
    int local = lane%CHUNKS_PER_SB;
    for (int item = lane; item < TOTAL_CHUNKS; item += 32) {
        const int unit = local/WCHUNKS;
        const int w = local%WCHUNKS;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;

        uint32_t packed[ROWS];
        float cf[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
            packed[r] = __ldg((const uint32_t *) (block + 4*local));
            const uint8_t * coeff = block + QS_SB_BYTES + QH_SB_BYTES;
            cf[r] = cmin[r][p] + (float) vaachas_mm_u6v2(coeff, unit)*cstep[r][p];
        }

        uint32_t qdigits[ROWS][5];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            vaachas_v2_trits5(packed[r], qdigits[r]);
#pragma unroll
            for (int tt = 0; tt < 5; ++tt) {
                qdigits[r][tt] = __vsub4(qdigits[r][tt], 0x01010101u);
            }
        }

        uint32_t qh_digits[ROWS][QHB];
        const bool has_qh = w == 0;
        if (has_qh) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint8_t * block = row_data[r] + PREFIX_BYTES + sb*SB_BYTES;
#pragma unroll
                for (int h = 0; h < QHB; ++h) {
                    uint32_t v = __ldg(block + QS_SB_BYTES + unit*QHB + h);
                    uint32_t q = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v *= 3;
                        q |= (v >> 8) << (8*k);
                        v &= 0xff;
                    }
                    qh_digits[r][h] = __vsub4(q, 0x01010101u);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            if (t < ntokens) {
                const uint8_t * ytoken = yq8 + (int64_t) t*q8_stride;
                int sumi[ROWS][SUBS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
#pragma unroll
                    for (int k = 0; k < SUBS; ++k) {
                        sumi[r][k] = 0;
                    }
                }

#pragma unroll
                for (int tt = 0; tt < 5; ++tt) {
                    const int e = QB*tt + 4*w;
                    const int sub = e/32;
                    const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                    const int uy = *(const int *) (ytoken + 4*off);
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const int nd = ggml_cuda_dp4a((int) qdigits[r][tt], uy, 0);
#pragma unroll
                        for (int k = 0; k < SUBS; ++k) {
                            if (k == sub) {
                                sumi[r][k] += nd;
                            }
                        }
                    }
                }

                if (has_qh) {
#pragma unroll
                    for (int h = 0; h < QHB; ++h) {
                        const int e = 5*QB + 4*h;
                        const int sub = e/32;
                        const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                        const int uy = *(const int *) (ytoken + 4*off);
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const int nd = ggml_cuda_dp4a((int) qh_digits[r][h], uy, 0);
#pragma unroll
                            for (int k = 0; k < SUBS; ++k) {
                                if (k == sub) {
                                    sumi[r][k] += nd;
                                }
                            }
                        }
                    }
                }

                float d8[SUBS];
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
                    const half2 ds = *(const half2 *) (ytoken + 4*off);
                    d8[k] = __low2float(ds);
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float partial = 0.0f;
#pragma unroll
                    for (int k = 0; k < SUBS; ++k) {
                        partial = fmaf(d8[k], (float) sumi[r][k], partial);
                    }
                    acc[r][t] = fmaf(cf[r], partial, acc[r][t]);
                }
            }
        }

        local += 32;
        if (local >= CHUNKS_PER_SB) {
            local -= CHUNKS_PER_SB;
            ++sb;
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            acc[r][t] = warp_reduce_sum<32>(acc[r][t]);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            if (row < rows) {
#pragma unroll
                for (int t = 0; t < TOK; ++t) {
                    if (t < ntokens) {
                        dst[(int64_t) t*stride_token_dst + row] = acc[r][t];
                    }
                }
            }
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES, int TOK>
static __global__ void vaachas_mul_mat_v2_batch_chunk_dp4a_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ yq8, float * __restrict__ dst,
        const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst) {
    constexpr int GROUPS_PER_SB = 4;
    constexpr int NSB = NGROUPS/GROUPS_PER_SB;
    constexpr int QS_SB_BYTES = NPLANES*GROUPS_PER_SB*QB;
    constexpr int QH_SB_BYTES = NPLANES*GROUPS_PER_SB*QHB;
    constexpr int SB_BYTES = QS_SB_BYTES + QH_SB_BYTES + COEFF_BYTES;
    constexpr int PREFIX_BYTES = 2*4*NPLANES;
    constexpr int SUBS = GROUP/32;
    constexpr int CHUNKS_PER_UNIT = QB/4;
    constexpr int UNITS_PER_SB = NPLANES*GROUPS_PER_SB;
    constexpr int CHUNKS_PER_SB = UNITS_PER_SB*CHUNKS_PER_UNIT;
    constexpr int TOTAL_CHUNKS = NSB*CHUNKS_PER_SB;
    constexpr int NUNITS = NPLANES*NGROUPS;
    static_assert(QB%4 == 0, "qs chunk size must be word-aligned");
    static_assert(NGROUPS%GROUPS_PER_SB == 0, "group count must be superblock-aligned");

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + warp;
    const bool row_valid = row < rows;

    __shared__ float coeffs[4][NUNITS];
    if (row_valid) {
        const uint8_t * row_data = x + (int64_t) row*stride_row_x;
        float cmin[NPLANES], cstep[NPLANES];
#pragma unroll
        for (int p = 0; p < NPLANES; ++p) {
            cmin[p] = vaachas_mm_f32le(row_data + p*4);
            cstep[p] = vaachas_mm_f32le(row_data + 4*NPLANES + p*4);
        }
        for (int u = lane; u < NUNITS; u += 32) {
            const int p = u/NGROUPS;
            const int g = u%NGROUPS;
            const int sb = g/GROUPS_PER_SB;
            const int gg = g%GROUPS_PER_SB;
            const int unit = p*GROUPS_PER_SB + gg;
            const uint8_t * coeff = row_data + PREFIX_BYTES + sb*SB_BYTES + QS_SB_BYTES + QH_SB_BYTES;
            coeffs[warp][u] = cmin[p] + (float) vaachas_mm_u6v2(coeff, unit)*cstep[p];
        }
    }
    __syncthreads();
    if (!row_valid) {
        return;
    }

    const uint8_t * row_data = x + (int64_t) row*stride_row_x;
    float acc[TOK];
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        acc[t] = 0.0f;
    }

    for (int c = lane; c < TOTAL_CHUNKS; c += 32) {
        const int sb = c/CHUNKS_PER_SB;
        const int local = c%CHUNKS_PER_SB;
        const int unit = local/CHUNKS_PER_UNIT;
        const int w = local%CHUNKS_PER_UNIT;
        const int p = unit/GROUPS_PER_SB;
        const int gg = unit%GROUPS_PER_SB;
        const int g = sb*GROUPS_PER_SB + gg;
        const uint8_t * qs = row_data + PREFIX_BYTES + sb*SB_BYTES + unit*QB + 4*w;

        uint32_t digits[5];
        vaachas_v2_trits5(__ldg((const uint32_t *) qs), digits);
#pragma unroll
        for (int tt = 0; tt < 5; ++tt) {
            digits[tt] = __vsub4(digits[tt], 0x01010101u);
        }
        const float cf = coeffs[warp][p*NGROUPS + g];

#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            if (t < ntokens) {
                const uint8_t * ytoken = yq8 + (int64_t) t*q8_stride;
                int sumi[SUBS];
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    sumi[k] = 0;
                }
#pragma unroll
                for (int tt = 0; tt < 5; ++tt) {
                    const int e = QB*tt + 4*w;
                    const int sub = e/32;
                    const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                    const int uy = *(const int *) (ytoken + 4*off);
                    const int nd = ggml_cuda_dp4a((int) digits[tt], uy, 0);
#pragma unroll
                    for (int k = 0; k < SUBS; ++k) {
                        if (k == sub) {
                            sumi[k] += nd;
                        }
                    }
                }
                float partial = 0.0f;
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
                    const half2 ds = *(const half2 *) (ytoken + 4*off);
                    partial = fmaf(__low2float(ds), (float) sumi[k], partial);
                }
                acc[t] = fmaf(cf, partial, acc[t]);
            }
        }
    }

    for (int u = lane; u < NUNITS; u += 32) {
        const int p = u/NGROUPS;
        const int g = u%NGROUPS;
        const int sb = g/GROUPS_PER_SB;
        const int gg = g%GROUPS_PER_SB;
        const int unit = p*GROUPS_PER_SB + gg;
        const uint8_t * block = row_data + PREFIX_BYTES + sb*SB_BYTES;
        const uint8_t * qh = block + QS_SB_BYTES + unit*QHB;
        uint32_t qh_digits[QHB];
#pragma unroll
        for (int h = 0; h < QHB; ++h) {
            uint32_t v = __ldg(qh + h);
            uint32_t qr = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v *= 3;
                qr |= (v >> 8) << (8*k);
                v &= 0xff;
            }
            qh_digits[h] = __vsub4(qr, 0x01010101u);
        }
        const float cf = coeffs[warp][u];

#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            if (t < ntokens) {
                const uint8_t * ytoken = yq8 + (int64_t) t*q8_stride;
                int sumi[SUBS];
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    sumi[k] = 0;
                }
#pragma unroll
                for (int h = 0; h < QHB; ++h) {
                    const int e = 5*QB + 4*h;
                    const int sub = e/32;
                    const int off = vaachas_q8t_word_offset<GROUP>(g, e/4);
                    const int uy = *(const int *) (ytoken + 4*off);
                    const int nd = ggml_cuda_dp4a((int) qh_digits[h], uy, 0);
#pragma unroll
                    for (int k = 0; k < SUBS; ++k) {
                        if (k == sub) {
                            sumi[k] += nd;
                        }
                    }
                }
                float partial = 0.0f;
#pragma unroll
                for (int k = 0; k < SUBS; ++k) {
                    const int off = vaachas_q8t_word_offset<GROUP>(g, 8*SUBS + k);
                    const half2 ds = *(const half2 *) (ytoken + 4*off);
                    partial = fmaf(__low2float(ds), (float) sumi[k], partial);
                }
                acc[t] = fmaf(cf, partial, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            if (t < ntokens) {
                dst[(int64_t) t*stride_token_dst + row] = acc[t];
            }
        }
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static void launch_vaachas_mul_mat_v2_batch_dp4a(
        const uint8_t * x, const uint8_t * yq8, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    const dim3 block_dims(128, 1, 1);
    const dim3 block_nums((rows + 3)/4, 1, 1);
    static const bool use_bcoal = getenv("GGML_VAACHAS_V2_BCOAL") != nullptr && atoi(getenv("GGML_VAACHAS_V2_BCOAL")) != 0;
    if (use_bcoal) {
        static const int rows_per = getenv("GGML_VAACHAS_V2_BCOALROWS") == nullptr ? 2 : atoi(getenv("GGML_VAACHAS_V2_BCOALROWS"));
        if (ntokens <= 4) {
            if (rows_per == 4) {
                const dim3 bnums((rows + 15)/16, 1, 1);
                vaachas_mul_mat_v2_batch_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 4, 4><<<bnums, block_dims, 0, stream>>>(
                    x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
            } else {
                const dim3 bnums((rows + 7)/8, 1, 1);
                vaachas_mul_mat_v2_batch_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 2, 4><<<bnums, block_dims, 0, stream>>>(
                    x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
            }
        } else {
            if (rows_per == 4) {
                const dim3 bnums((rows + 15)/16, 1, 1);
                vaachas_mul_mat_v2_batch_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 4, 8><<<bnums, block_dims, 0, stream>>>(
                    x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
            } else {
                const dim3 bnums((rows + 7)/8, 1, 1);
                vaachas_mul_mat_v2_batch_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 2, 8><<<bnums, block_dims, 0, stream>>>(
                    x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
            }
        }
        return;
    }
    static const bool use_chunk = getenv("GGML_VAACHAS_V2_CHUNKTOK") != nullptr && atoi(getenv("GGML_VAACHAS_V2_CHUNKTOK")) != 0;
    if (use_chunk) {
        if (ntokens <= 4) {
            vaachas_mul_mat_v2_batch_chunk_dp4a_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 4><<<block_nums, block_dims, 0, stream>>>(
                x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
        } else {
            vaachas_mul_mat_v2_batch_chunk_dp4a_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8><<<block_nums, block_dims, 0, stream>>>(
                x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
        }
    } else if (ntokens <= 4) {
        vaachas_mul_mat_v2_batch_dp4a_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 4><<<block_nums, block_dims, 0, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
    } else {
        vaachas_mul_mat_v2_batch_dp4a_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, 8><<<block_nums, block_dims, 0, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
    }
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static void launch_vaachas_mul_mat_v2_mma(
        const uint8_t * x, const float * y, float * dst, const int rows, const int ntokens,
        const int64_t stride_row_x, const int64_t stride_token_y, const int64_t stride_token_dst, cudaStream_t stream) {
    vaachas_v2_abort_nvidia_mma("vaachas_mul_mat_v2_mma");
#if !defined(GGML_USE_HIP)
    constexpr int BM = 128;
    constexpr int BN = 16;
    const dim3 block_dims(256, 1, 1);
    const int row_blocks = (rows + BM - 1)/BM;
    constexpr int nsb = NGROUPS/4;
    static const int split_env = getenv("GGML_VAACHAS_V2_MMA_SPLIT") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_MMA_SPLIT"));
    int split = split_env;
    if (split <= 0) {
        split = (432 + row_blocks - 1)/row_blocks;
    }
    split = max(1, min(nsb, split));
    if (split > 1) {
        const int nout = rows*ntokens;
        vaachas_zero_strided_kernel<<<(nout + 255)/256, 256, 0, stream>>>(dst, rows, ntokens, stride_token_dst);
    }
    const dim3 block_nums(row_blocks, split, (ntokens + BN - 1)/BN);
    const size_t smem = (size_t) (BM*GROUP + GROUP*BN)*sizeof(half);
    vaachas_mul_mat_v2_mma_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES><<<block_nums, block_dims, smem, stream>>>(
        x, y, dst, rows, ntokens, stride_row_x, stride_token_y, stride_token_dst);
#endif
}

template<int GROUP, int NPLANES, int NGROUPS, int QB, int QHB, int COEFF_BYTES>
static void launch_vaachas_mul_mat_v2(
        const uint8_t * x, const block_q8_1 * yq8, float * dst, const int rows, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    const dim3 block_dims(128, 1, 1);
    if (ntokens == 1) {
        static const bool use_bal = getenv("GGML_VAACHAS_V2_BAL") != nullptr;
        if (use_bal) {
            constexpr int rows_per = 4;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_bal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
            return;
        }
        static const bool use_sw = getenv("GGML_VAACHAS_V2_SW") != nullptr;
        if (use_sw) {
            constexpr int rows_per = 4;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_sw_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, stride_row_x);
            return;
        }
        static const bool use_swg = getenv("GGML_VAACHAS_V2_SWG") != nullptr;
        if (use_swg) {
            constexpr int rows_per = 4;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_swg_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, stride_row_x);
            return;
        }
        static const bool use_flat = getenv("GGML_VAACHAS_V2_FLAT") != nullptr;
        if (use_flat) {
            constexpr int rows_per = NPLANES == 3 ? 2 : 4;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_flat_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
            return;
        }
        static const bool use_stage = getenv("GGML_VAACHAS_V2_STAGE") != nullptr;
        if (use_stage) {
            constexpr int rows_per = 1;
            constexpr int sb_bytes = NPLANES*4*QB + NPLANES*4*QHB + COEFF_BYTES;
            constexpr int row_bytes = 2*4*NPLANES + (NGROUPS/4)*sb_bytes;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            const size_t smem = (size_t) 4*rows_per*row_bytes;
            vaachas_mul_mat_v2_stage_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, smem, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x);
            return;
        }
        static const bool use_chunk = getenv("GGML_VAACHAS_V2_CHUNK") != nullptr;
        static const bool use_bonsai = getenv("GGML_VAACHAS_V2_BONSAI") != nullptr;
        if (use_bonsai) {
            static const int rows_per_item_env = getenv("GGML_VAACHAS_V2_BROWS") == nullptr ? 2 : atoi(getenv("GGML_VAACHAS_V2_BROWS"));
#define VAACHAS_LAUNCH_BONSAI(ROWS_PER_ITEM, ROWS_PER_CTA)             do {                 const dim3 block_nums((rows + ROWS_PER_CTA - 1)/ROWS_PER_CTA, 1, 1);                 const size_t smem = (size_t) ROWS_PER_CTA*(NGROUPS + 1)*sizeof(float);                 vaachas_mul_mat_v2_bonsai_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, ROWS_PER_ITEM><<<block_nums, block_dims, smem, stream>>>(                     x, (const uint8_t *) yq8, dst, rows, ROWS_PER_CTA, stride_row_x);                 return;             } while (0)
            if (rows_per_item_env == 1) {
                VAACHAS_LAUNCH_BONSAI(1, 16);
            } else if (rows_per_item_env == 3) {
                VAACHAS_LAUNCH_BONSAI(3, 15);
            } else if (rows_per_item_env == 4) {
                VAACHAS_LAUNCH_BONSAI(4, 16);
            } else {
                VAACHAS_LAUNCH_BONSAI(2, 16);
            }
#undef VAACHAS_LAUNCH_BONSAI
        }
        static const bool use_coal = getenv("GGML_VAACHAS_V2_COAL") != nullptr;
        if (use_coal) {
            static const int rows_per_warp_coal = getenv("GGML_VAACHAS_V2_COALROWS") == nullptr ? (NPLANES == 3 ? 2 : 4) : atoi(getenv("GGML_VAACHAS_V2_COALROWS"));
            if (rows_per_warp_coal == 1) {
                constexpr int rows_per = 1;
                const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
                vaachas_mul_mat_v2_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                    x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x);
            } else if (rows_per_warp_coal == 4) {
                constexpr int rows_per = 4;
                const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
                vaachas_mul_mat_v2_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                    x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x);
            } else {
                constexpr int rows_per = 2;
                const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
                vaachas_mul_mat_v2_coal_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                    x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x);
            }
            return;
        }
        if (use_chunk) {
            const dim3 block_nums((rows + 3)/4, 1, 1);
            vaachas_mul_mat_v2_chunk_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, stride_row_x);
            return;
        }
        static const int rows_per_warp = getenv("GGML_VAACHAS_V2_ROWS") == nullptr ? (NPLANES == 3 ? 2 : 4) : atoi(getenv("GGML_VAACHAS_V2_ROWS"));
        if (rows_per_warp == 1) {
            constexpr int rows_per = 1;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_rows_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
        } else if (rows_per_warp == 3) {
            constexpr int rows_per = 3;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_rows_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
        } else if (rows_per_warp == 8) {
            constexpr int rows_per = 8;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_rows_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
        } else if (rows_per_warp == 4) {
            constexpr int rows_per = 4;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_rows_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
        } else {
            constexpr int rows_per = 2;
            const dim3 block_nums((rows + 4*rows_per - 1)/(4*rows_per), 1, 1);
            vaachas_mul_mat_v2_rows_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, rows_per><<<block_nums, block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, q8_stride, stride_row_x, stride_token_dst);
        }
    } else {
        constexpr int tok_tile = 4;
        const dim3 block_nums((rows + 3)/4, 1, (ntokens + tok_tile - 1)/tok_tile);
        vaachas_mul_mat_v2_kernel<GROUP, NPLANES, NGROUPS, QB, QHB, COEFF_BYTES, tok_tile><<<block_nums, block_dims, 0, stream>>>(
            x, yq8, dst, rows, ntokens, q8_stride, stride_row_x, stride_token_dst);
    }
}

static void launch_vq4g128_v2_mul_mat(
        const uint8_t * x, const block_q8_1 * yq8, float * dst, const int rows, const int width, const int ntokens, const int q8_stride,
        const int64_t stride_row_x, const int64_t stride_token_dst, cudaStream_t stream) {
    const dim3 block_dims(128, 1, 1);
    static const bool use_coal = getenv("GGML_VAACHAS_V2_Q4COAL") == nullptr || atoi(getenv("GGML_VAACHAS_V2_Q4COAL")) != 0;
    if (vaachas_v2_use_q4mma(ntokens)) {
        launch_vq4g128_v2_sbmma(x, (const uint8_t *) yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
    } else if (ntokens == 1) {
        constexpr int tok_tile = 1;
        const dim3 block_nums((rows + 3)/4, 1, 1);
        if (use_coal) {
            vq4g128_v2_coal_kernel<tok_tile><<<block_nums, block_dims, 0, stream>>>(
                x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
        } else {
            vq4g128_v2_mul_mat_kernel<tok_tile><<<block_nums, block_dims, 0, stream>>>(
                x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
        }
    } else if (use_coal) {
        static const bool use_pair = getenv("GGML_VAACHAS_V2_Q4PAIR") != nullptr && atoi(getenv("GGML_VAACHAS_V2_Q4PAIR")) != 0;
        static const bool use_rowpair = getenv("GGML_VAACHAS_V2_Q4ROWPAIR") == nullptr || atoi(getenv("GGML_VAACHAS_V2_Q4ROWPAIR")) != 0;
        if (ntokens > 4 && use_rowpair) {
            const dim3 rowpair_block_dims(128, 1, 1);
            const dim3 block_nums((rows + 7)/8, 1, (ntokens + 7)/8);
            vq4g128_v2_rowpair_kernel<<<block_nums, rowpair_block_dims, 0, stream>>>(
                x, (const uint8_t *) yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
        } else if (ntokens > 4 && use_pair) {
            const dim3 pair_block_dims(256, 1, 1);
            const dim3 block_nums((rows + 3)/4, 1, (ntokens + 7)/8);
            vq4g128_v2_coal_pair_kernel<<<block_nums, pair_block_dims, 0, stream>>>(
                x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
        } else if (ntokens > 4) {
            constexpr int tok_tile = 8;
            const dim3 block_nums((rows + 3)/4, 1, (ntokens + tok_tile - 1)/tok_tile);
            vq4g128_v2_coal_kernel<tok_tile><<<block_nums, block_dims, 0, stream>>>(
                x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
        } else {
            constexpr int tok_tile = 4;
            const dim3 block_nums((rows + 3)/4, 1, (ntokens + tok_tile - 1)/tok_tile);
            vq4g128_v2_coal_kernel<tok_tile><<<block_nums, block_dims, 0, stream>>>(
                x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
        }
    } else {
        constexpr int tok_tile = 4;
        const dim3 block_nums((rows + 3)/4, 1, (ntokens + tok_tile - 1)/tok_tile);
        vq4g128_v2_mul_mat_kernel<tok_tile><<<block_nums, block_dims, 0, stream>>>(
            x, yq8, dst, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst);
    }
}

enum vaachas_src1_q8_layout {
    VAACHAS_SRC1_Q8_GENERIC = 1,
    VAACHAS_SRC1_Q8T,
    VAACHAS_SRC1_Q8A,
    VAACHAS_SRC1_Q8PT,
    VAACHAS_SRC1_Q8F,
    VAACHAS_SRC1_Q8DF,
};

static void * vaachas_src1_q8_cache_get_alloc(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        int layout, size_t need, int q8_stride, bool & hit, int & cached_stride) {
    hit = false;
    ggml_cuda_vaachas_src1_cache_entry * reuse = nullptr;
    for (ggml_cuda_vaachas_src1_cache_entry & entry : ctx.vaachas_src1_q8_cache) {
        if (entry.valid && entry.src1 == src1 && entry.data == src1->data && entry.ne0 == src1->ne[0] &&
                entry.ne1 == src1->ne[1] && entry.nb1 == src1->nb[1] && entry.layout == layout &&
                entry.stream_no == ctx.curr_stream_no) {
            hit = true;
            cached_stride = entry.q8_stride;
            return entry.buf;
        }
        if (!entry.valid && entry.stream_no == ctx.curr_stream_no && entry.capacity >= need &&
                (reuse == nullptr || entry.capacity < reuse->capacity)) {
            reuse = &entry;
        }
    }

    if (reuse == nullptr) {
        ggml_cuda_vaachas_src1_cache_entry entry;
        size_t actual_size = 0;
        entry.buf = ctx.pool().alloc(need, &actual_size);
        entry.capacity = actual_size;
        ctx.vaachas_src1_q8_cache.push_back(entry);
        reuse = &ctx.vaachas_src1_q8_cache.back();
    }

    reuse->src1 = src1;
    reuse->data = src1->data;
    reuse->ne0 = src1->ne[0];
    reuse->ne1 = src1->ne[1];
    reuse->nb1 = src1->nb[1];
    reuse->layout = layout;
    reuse->stream_no = ctx.curr_stream_no;
    reuse->q8_stride = q8_stride;
    reuse->valid = true;
    cached_stride = q8_stride;
    return reuse->buf;
}

bool ggml_cuda_mul_mat_vaachas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        vaachas_mm_log_fallback(src0, src1, dst, "io-type");
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1) {
        vaachas_mm_log_fallback(src0, src1, dst, "batch-shape");
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        vaachas_mm_log_fallback(src0, src1, dst, "stride-type");
        return false;
    }

    const int rows = (int) src0->ne[1];
    const int width = (int) src0->ne[0];
    const int ntokens = (int) src1->ne[1];
    if (ntokens <= 0 || rows <= 0) {
        vaachas_mm_log_fallback(src0, src1, dst, "empty-shape");
        return false;
    }

    const uint8_t * x = (const uint8_t *) src0->data;
    const float * y = (const float *) src1->data;
    float * out = (float *) dst->data;
    const int64_t stride_row_x = src0->nb[1];
    const int64_t stride_token_y = src1->nb[1]/sizeof(float);
    const int64_t stride_token_dst = dst->nb[1]/sizeof(float);
    cudaStream_t stream = ctx.stream();

    const bool use_v2 = src0->type == GGML_TYPE_VT3W6656_V2 || src0->type == GGML_TYPE_VT3W4096_V2 ||
        src0->type == GGML_TYPE_VT2W6656_V2 || src0->type == GGML_TYPE_VT2W19968_V2 || src0->type == GGML_TYPE_VQ4G128_V2;
    const bool use_v2_ternary = src0->type == GGML_TYPE_VT3W6656_V2 || src0->type == GGML_TYPE_VT3W4096_V2 ||
        src0->type == GGML_TYPE_VT2W6656_V2 || src0->type == GGML_TYPE_VT2W19968_V2;
    static const bool ptdp4a_disabled = getenv("GGML_VAACHAS_V2_PTDP4A") != nullptr && atoi(getenv("GGML_VAACHAS_V2_PTDP4A")) <= 0;
    static const int ptdp4a_mode = getenv("GGML_VAACHAS_V2_PTDP4A") == nullptr ? 0 : atoi(getenv("GGML_VAACHAS_V2_PTDP4A"));
    const bool is_vt3_v2 = src0->type == GGML_TYPE_VT3W6656_V2 || src0->type == GGML_TYPE_VT3W4096_V2;
    const bool is_vt2_v2 = src0->type == GGML_TYPE_VT2W6656_V2 || src0->type == GGML_TYPE_VT2W19968_V2;
#if defined(GGML_USE_HIP)
    const bool use_ptdp4a = !ptdp4a_disabled && use_v2_ternary && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ntokens > 1 && ntokens <= 8;
#else
    const bool use_ptdp4a = !ptdp4a_disabled && use_v2_ternary && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ((ntokens > 1 && ntokens <= 4) || ((ptdp4a_mode == 2 || (ptdp4a_mode == 1 && is_vt3_v2)) && ntokens > 4 && ntokens <= 8));
#endif
    const int dfimma_mode = getenv("GGML_VAACHAS_V2_DFIMMA") == nullptr ? 1 : atoi(getenv("GGML_VAACHAS_V2_DFIMMA"));
    static const bool dfimma_vt3 = getenv("GGML_VAACHAS_V2_DFIMMA_VT3") != nullptr && atoi(getenv("GGML_VAACHAS_V2_DFIMMA_VT3")) != 0;
    const bool use_dfimma_kernel = is_vt2_v2 ? dfimma_mode != 0 : dfimma_mode > 1 || dfimma_vt3;
    const bool use_dfimma = VAACHAS_V2_HAS_NVIDIA_MMA && use_dfimma_kernel && (is_vt2_v2 || is_vt3_v2) && !use_ptdp4a &&
        ntokens > 1 && ntokens <= 8 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && rows%32 == 0;
    static const bool use_lowbatch_imma_env = getenv("GGML_VAACHAS_V2_IMMA") == nullptr || atoi(getenv("GGML_VAACHAS_V2_IMMA")) != 0;
    const bool use_lowbatch_imma = VAACHAS_V2_HAS_NVIDIA_MMA && !use_dfimma && !use_ptdp4a && use_lowbatch_imma_env && use_v2_ternary && ntokens > 1 && ntokens <= 16 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && rows%128 == 0;
    static const bool use_batch_dp4a_env = getenv("GGML_VAACHAS_V2_DP4A") != nullptr && atoi(getenv("GGML_VAACHAS_V2_DP4A")) != 0;
    const bool use_batch_dp4a = !use_lowbatch_imma && use_batch_dp4a_env && use_v2_ternary && ntokens > 1 && ntokens <= 8 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
    static const bool use_lowbatch_mma_env = getenv("GGML_VAACHAS_V2_MMA") != nullptr && atoi(getenv("GGML_VAACHAS_V2_MMA")) != 0;
    const bool use_lowbatch_mma = VAACHAS_V2_HAS_NVIDIA_MMA && !use_lowbatch_imma && !use_batch_dp4a && use_lowbatch_mma_env && use_v2_ternary && ntokens > 1 && ntokens <= 32 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && rows%128 == 0;
    const block_q8_1 * yq8 = nullptr;
    int q8_stride = 0;
    if (use_v2 && !use_lowbatch_mma) {
        const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
        const bool use_bonsai_kernel = getenv("GGML_VAACHAS_V2_BONSAI") != nullptr;
        if (use_dfimma) {
            const int ntokens_padded = 8;
            const size_t need = (size_t) (ne10_padded/32)*VAACHAS_Q8DF_UNIT_BYTES;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8DF + (is_vt3_v2 ? 16 : 0), need, 1, cache_hit, q8_stride);
            if (!cache_hit) {
                if (is_vt2_v2) {
                    vaachas_quantize_q8dfg_vt2_kernel<<<dim3((ne10_padded + 127)/128, ntokens_padded, 1), 128, 0, stream>>>(
                        (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                        1, ntokens, src1->nb[1]/sizeof(float));
                } else {
                    vaachas_quantize_q8dfg_vt3_kernel<<<dim3((ne10_padded + 63)/64, ntokens_padded, 1), 64, 0, stream>>>(
                        (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                        1, ntokens, src1->nb[1]/sizeof(float));
                }
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else if (use_ptdp4a) {
            const int ncolsq = ntokens <= 2 ? 2 : (ntokens <= 4 ? 4 : 8);
            const int group = src0->type == GGML_TYPE_VT3W6656_V2 || src0->type == GGML_TYPE_VT3W4096_V2 ? 64 : 128;
            const int row_stride = (int) (ne10_padded/8*9);
            const size_t need = (size_t) ncolsq*row_stride;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8PT + (group == 64 ? 16 : 0), need, row_stride, cache_hit, q8_stride);
            if (!cache_hit) {
                const dim3 qblocks((ne10_padded + 255)/256, ncolsq, 1);
                vaachas_quantize_q8pt_kernel<<<qblocks, 256, 0, stream>>>(
                    (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                    group, row_stride, ntokens, src1->nb[1]/sizeof(float));
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else if (use_lowbatch_imma) {
            const int tilect = ntokens <= 8 ? 1 : 2;
            const int ntokens_padded = tilect*8;
            const int group = src0->type == GGML_TYPE_VT3W6656_V2 || src0->type == GGML_TYPE_VT3W4096_V2 ? 64 : 128;
            const size_t need = (size_t) tilect*ne10_padded*17/2;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8F + (group == 64 ? 16 : 0), need, tilect, cache_hit, q8_stride);
            if (!cache_hit) {
                const dim3 qblocks((ne10_padded + 255)/256, ntokens_padded, 1);
                vaachas_quantize_q8f_kernel<<<qblocks, 256, 0, stream>>>(
                    (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                    group, tilect, ntokens, src1->nb[1]/sizeof(float));
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else if (ntokens == 1 && src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_VQ4G128_V2 && use_bonsai_kernel) {
            const int row_stride = (int) (ne10_padded/QK8_1)*48;
            const size_t need = (size_t) ntokens*row_stride;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8A, need, row_stride, cache_hit, q8_stride);
            if (!cache_hit) {
                const dim3 qblocks((ne10_padded + 255)/256, ntokens, 1);
                vaachas_quantize_q8a_kernel<<<qblocks, 256, 0, stream>>>(
                    (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                    row_stride, src1->nb[1]/sizeof(float));
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else if ((ntokens == 1 || use_batch_dp4a) && src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_VQ4G128_V2) {
            const int group = src0->type == GGML_TYPE_VT3W6656_V2 || src0->type == GGML_TYPE_VT3W4096_V2 ? 64 : 128;
            const int ngroups = (int) (ne10_padded/group);
            const int subs = group/32;
            const int words_per_unit = 9*subs;
            const int chunks = (ngroups + 31)/32;
            const int row_stride = chunks*32*words_per_unit*4;
            const size_t need = (size_t) ntokens*row_stride;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8T, need, row_stride, cache_hit, q8_stride);
            if (!cache_hit) {
                const dim3 qblocks((ne10_padded + 255)/256, ntokens, 1);
                vaachas_quantize_q8t_kernel<<<qblocks, 256, 0, stream>>>(
                    (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                    group, row_stride, src1->nb[1]/sizeof(float));
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else if (src0->type == GGML_TYPE_VQ4G128_V2 && src1->type == GGML_TYPE_F32 && vaachas_v2_use_q4mma(ntokens)) {
            const int tilect = ntokens <= 8 ? 1 : 2;
            const int ntokens_padded = tilect*8;
            const size_t need = (size_t) tilect*ne10_padded*17/2;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8F, need, tilect, cache_hit, q8_stride);
            if (!cache_hit) {
                const dim3 qblocks((ne10_padded + 255)/256, ntokens_padded, 1);
                vaachas_quantize_q8f_kernel<<<qblocks, 256, 0, stream>>>(
                    (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                    VQ4G128_V2_GROUP, tilect, ntokens, src1->nb[1]/sizeof(float));
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else if (src0->type == GGML_TYPE_VQ4G128_V2 && src1->type == GGML_TYPE_F32 && ntokens > 4 &&
                (getenv("GGML_VAACHAS_V2_Q4COAL") == nullptr || atoi(getenv("GGML_VAACHAS_V2_Q4COAL")) != 0) &&
                (getenv("GGML_VAACHAS_V2_Q4ROWPAIR") == nullptr || atoi(getenv("GGML_VAACHAS_V2_Q4ROWPAIR")) != 0)) {
            const int row_stride = (int) (ne10_padded/8*9);
            const size_t need = (size_t) ntokens*row_stride;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8PT, need, row_stride, cache_hit, q8_stride);
            if (!cache_hit) {
                const dim3 qblocks((ne10_padded + 255)/256, ntokens, 1);
                vaachas_quantize_q8pt_kernel<<<qblocks, 256, 0, stream>>>(
                    (const float *) src1->data, (uint8_t *) q8buf, (int) src1->ne[0], (int) ne10_padded,
                    VQ4G128_V2_GROUP, row_stride, ntokens, src1->nb[1]/sizeof(float));
            }
            yq8 = (const block_q8_1 *) q8buf;
        } else {
            const int row_stride = (int) (ne10_padded/QK8_1);
            const size_t need = (size_t) ntokens*ne10_padded*sizeof(block_q8_1)/QK8_1;
            bool cache_hit = false;
            void * q8buf = vaachas_src1_q8_cache_get_alloc(ctx, src1, VAACHAS_SRC1_Q8_GENERIC, need, row_stride, cache_hit, q8_stride);
            if (!cache_hit) {
                quantize_row_q8_1_cuda(src1->data, src1->type, q8buf, src1->ne[0], src1->nb[1]/sizeof(float),
                    src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), ne10_padded, ntokens, 1, 1, stream);
            }
            yq8 = (const block_q8_1 *) q8buf;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_VT3W6656_V2:
            if (width != QK_VT3W6656_V2) return false;
            vaachas_mm_log_launch(src0);
            if (use_dfimma) {
                launch_vaachas_mul_mat_v2_dfimma<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_ptdp4a) {
                launch_vaachas_mul_mat_v2_ptdp4a<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_imma) {
                static const bool imma_bm64 = getenv("GGML_VAACHAS_V2_IMMA_BM64") != nullptr && atoi(getenv("GGML_VAACHAS_V2_IMMA_BM64")) != 0;
                if (rows <= 256 || imma_bm64) {
                    launch_vaachas_mul_mat_v2_imma<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, 64>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                } else {
                    launch_vaachas_mul_mat_v2_imma<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, 128>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                }
            } else if (use_batch_dp4a) {
                launch_vaachas_mul_mat_v2_batch_dp4a<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_mma) {
                launch_vaachas_mul_mat_v2_mma<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, y, out, rows, ntokens, stride_row_x, stride_token_y, stride_token_dst, stream);
            } else {
                launch_vaachas_mul_mat_v2<VT3_V2_GROUP, 3, VT3W6656_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            }
            return true;
        case GGML_TYPE_VT3W4096_V2:
            if (width != QK_VT3W4096_V2) return false;
            vaachas_mm_log_launch(src0);
            if (use_dfimma) {
                launch_vaachas_mul_mat_v2_dfimma<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_ptdp4a) {
                launch_vaachas_mul_mat_v2_ptdp4a<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_imma) {
                static const bool imma_bm64 = getenv("GGML_VAACHAS_V2_IMMA_BM64") != nullptr && atoi(getenv("GGML_VAACHAS_V2_IMMA_BM64")) != 0;
                if (rows <= 256 || imma_bm64) {
                    launch_vaachas_mul_mat_v2_imma<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, 64>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                } else {
                    launch_vaachas_mul_mat_v2_imma<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, 128>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                }
            } else if (use_batch_dp4a) {
                launch_vaachas_mul_mat_v2_batch_dp4a<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_mma) {
                launch_vaachas_mul_mat_v2_mma<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, y, out, rows, ntokens, stride_row_x, stride_token_y, stride_token_dst, stream);
            } else {
                launch_vaachas_mul_mat_v2<VT3_V2_GROUP, 3, VT3W4096_NGROUPS, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES>(
                    x, yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            }
            return true;
        case GGML_TYPE_VT2W6656_V2:
            if (width != QK_VT2W6656_V2) return false;
            vaachas_mm_log_launch(src0);
            if (use_dfimma) {
                launch_vaachas_mul_mat_v2_dfimma<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_ptdp4a) {
                launch_vaachas_mul_mat_v2_ptdp4a<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_imma) {
                static const char * imma_bm64_env = getenv("GGML_VAACHAS_V2_IMMA_BM64");
                static const bool imma_bm64 = imma_bm64_env == nullptr || atoi(imma_bm64_env) != 0;
                if (rows <= 256 || imma_bm64) {
                    launch_vaachas_mul_mat_v2_imma<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, 64>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                } else {
                    launch_vaachas_mul_mat_v2_imma<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, 128>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                }
            } else if (use_batch_dp4a) {
                launch_vaachas_mul_mat_v2_batch_dp4a<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_mma) {
                launch_vaachas_mul_mat_v2_mma<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, y, out, rows, ntokens, stride_row_x, stride_token_y, stride_token_dst, stream);
            } else {
                launch_vaachas_mul_mat_v2<VT2_V2_GROUP, 2, VT2W6656_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            }
            return true;
        case GGML_TYPE_VT2W19968_V2:
            if (width != QK_VT2W19968_V2) return false;
            vaachas_mm_log_launch(src0);
            if (use_dfimma) {
                launch_vaachas_mul_mat_v2_dfimma<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_ptdp4a) {
                launch_vaachas_mul_mat_v2_ptdp4a<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_imma) {
                static const char * imma_bm64_env = getenv("GGML_VAACHAS_V2_IMMA_BM64");
                static const bool imma_bm64 = imma_bm64_env == nullptr || atoi(imma_bm64_env) != 0;
                if (rows <= 256 || imma_bm64) {
                    launch_vaachas_mul_mat_v2_imma<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, 64>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                } else {
                    launch_vaachas_mul_mat_v2_imma<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, 128>(
                        x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
                }
            } else if (use_batch_dp4a) {
                launch_vaachas_mul_mat_v2_batch_dp4a<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, (const uint8_t *) yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            } else if (use_lowbatch_mma) {
                launch_vaachas_mul_mat_v2_mma<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, y, out, rows, ntokens, stride_row_x, stride_token_y, stride_token_dst, stream);
            } else {
                launch_vaachas_mul_mat_v2<VT2_V2_GROUP, 2, VT2W19968_NGROUPS, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES>(
                    x, yq8, out, rows, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            }
            return true;
        case GGML_TYPE_VQ4G128_V2:
            if (width != QK_VQ4G128_V2) return false;
            vaachas_mm_log_launch(src0);
            launch_vq4g128_v2_mul_mat(x, yq8, out, rows, width, ntokens, q8_stride, stride_row_x, stride_token_dst, stream);
            return true;
        default:
            return false;
    }
}

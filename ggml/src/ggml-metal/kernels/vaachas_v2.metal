#include "common.h"
#include "dequantize.h"

constant short FC_mul_mv_nsg  [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_ne12 [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2   [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3   [[function_constant(FC_MUL_MV + 4)]];

static inline float vaachas_v2_load_f32le(device const uint8_t * p) {
    const uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return as_type<float>(v);
}

static inline float vaachas_v2_load_f16le(device const uint8_t * p) {
    const ushort v = ushort(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
    return float(as_type<half>(v));
}

static inline int vaachas_v2_trit_qs(uint8_t qp, int digit) {
    uint32_t scale = 1;
    for (int i = 0; i < digit; ++i) {
        scale *= 3;
    }
    const uint8_t q = uint8_t(uint32_t(qp)*scale);
    return int((uint32_t(q)*3u) >> 8u) - 1;
}

template<int NPLANES, int QB, int QHB, int COEFF_BYTES>
static inline float vaachas_v2_vt_weight(device const uint8_t * row, int pos) {
    constexpr int GROUP = 5*QB + 4*QHB;
    constexpr int QS_BYTES = NPLANES*VT_V2_GROUPS_PER_SUPERBLOCK*QB;
    constexpr int QH_BYTES = NPLANES*VT_V2_GROUPS_PER_SUPERBLOCK*QHB;
    constexpr int SB_BYTES = QS_BYTES + QH_BYTES + COEFF_BYTES;
    constexpr int WEIGHTS_PER_SB = VT_V2_GROUPS_PER_SUPERBLOCK*GROUP;

    const int sb = pos/WEIGHTS_PER_SB;
    const int rem = pos - sb*WEIGHTS_PER_SB;
    const int gg = rem/GROUP;
    const int e = rem - gg*GROUP;

    device const uint8_t * block = row + 8*NPLANES + sb*SB_BYTES;
    device const uint8_t * coeff = block + QS_BYTES + QH_BYTES;

    float res = 0.0f;
    for (int p = 0; p < NPLANES; ++p) {
        const int unit = p*VT_V2_GROUPS_PER_SUPERBLOCK + gg;
        const float cmin = vaachas_v2_load_f32le(row + 4*p);
        const float cstep = vaachas_v2_load_f32le(row + 4*NPLANES + 4*p);
        const float c = cmin + float(coeff[unit])*cstep;

        int trit = 0;
        if (e < 5*QB) {
            const int digit = e/QB;
            const int j = e - digit*QB;
            trit = vaachas_v2_trit_qs(block[unit*QB + j], digit);
        } else {
            const int ee = e - 5*QB;
            const int h = ee/4;
            const int digit = ee - 4*h;
            trit = vaachas_v2_trit_qs(block[QS_BYTES + unit*QHB + h], digit);
        }
        res += c*float(trit);
    }

    return res;
}

template<int NPLANES, int QB, int QHB, int COEFF_BYTES>
static inline float vaachas_v2_vt_dot_group(device const uint8_t * row, device const float * y, int g) {
    constexpr int GROUP = 5*QB + 4*QHB;
    constexpr int QS_BYTES = NPLANES*VT_V2_GROUPS_PER_SUPERBLOCK*QB;
    constexpr int QH_BYTES = NPLANES*VT_V2_GROUPS_PER_SUPERBLOCK*QHB;
    constexpr int SB_BYTES = QS_BYTES + QH_BYTES + COEFF_BYTES;

    const int sb = g/VT_V2_GROUPS_PER_SUPERBLOCK;
    const int gg = g - sb*VT_V2_GROUPS_PER_SUPERBLOCK;

    device const uint8_t * block = row + 8*NPLANES + sb*SB_BYTES;
    device const uint8_t * coeff = block + QS_BYTES + QH_BYTES;
    device const float * yg = y + g*GROUP;

    float sum = 0.0f;
    for (int p = 0; p < NPLANES; ++p) {
        const int unit = p*VT_V2_GROUPS_PER_SUPERBLOCK + gg;
        const float cmin = vaachas_v2_load_f32le(row + 4*p);
        const float cstep = vaachas_v2_load_f32le(row + 4*NPLANES + 4*p);
        const float c = cmin + float(coeff[unit])*cstep;

        device const uint8_t * qs = block + unit*QB;
        for (int j = 0; j < QB; ++j) {
            uint32_t v = qs[j];
            for (int digit = 0; digit < 5; ++digit) {
                const uint32_t w = v*3u;
                const int raw = int(w >> 8u);
                v = w & 0xffu;
                sum += c*(float(raw) - 1.0f)*yg[j + QB*digit];
            }
        }

        device const uint8_t * qh = block + QS_BYTES + unit*QHB;
        for (int h = 0; h < QHB; ++h) {
            uint32_t v = qh[h];
            for (int digit = 0; digit < 4; ++digit) {
                const uint32_t w = v*3u;
                const int raw = int(w >> 8u);
                v = w & 0xffu;
                sum += c*(float(raw) - 1.0f)*yg[5*QB + 4*h + digit];
            }
        }
    }

    return sum;
}

static inline float vaachas_v2_vq4_weight(device const uint8_t * row, int pos) {
    const int g = pos/VQ4G128_V2_GROUP;
    const int e = pos - g*VQ4G128_V2_GROUP;
    const int byte = e%VQ4G128_V2_QS_GROUP_BYTES;
    const uint8_t q = row[VQ4G128_V2_QS_OFFSET + g*VQ4G128_V2_QS_GROUP_BYTES + byte];
    const int code = e < VQ4G128_V2_QS_GROUP_BYTES ? (q & 0x0f) : (q >> 4);
    const float d = vaachas_v2_load_f16le(row + 2*g);
    return float(code - 7)*d;
}

static inline float vaachas_v2_vq4_dot_group(device const uint8_t * row, device const float * y, int g) {
    device const uint8_t * qs = row + VQ4G128_V2_QS_OFFSET + g*VQ4G128_V2_QS_GROUP_BYTES;
    device const float * yg = y + g*VQ4G128_V2_GROUP;
    const float d = vaachas_v2_load_f16le(row + 2*g);

    float sum = 0.0f;
    for (int j = 0; j < VQ4G128_V2_QS_GROUP_BYTES; ++j) {
        const uint8_t q = qs[j];
        sum += float((q & 0x0f) - 7)*yg[j];
        sum += float((q >> 4) - 7)*yg[j + VQ4G128_V2_QS_GROUP_BYTES];
    }

    return d*sum;
}

template<int NPLANES, int QB, int QHB, int COEFF_BYTES, int NGROUPS>
static inline void kernel_mul_mv_vt_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * reduction,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = (tgpig.x*NSG + sgitg);
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    float sumf = 0.0f;
    if (r0 < args.ne01) {
        const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        const uint64_t offset1 = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

        device const uint8_t * row = (device const uint8_t *) (src0 + offset0);
        device const float * y = (device const float *) (src1 + offset1);

        for (int g = tiisg; g < NGROUPS; g += N_SIMDWIDTH) {
            sumf += vaachas_v2_vt_dot_group<NPLANES, QB, QHB, COEFF_BYTES>(row, y, g);
        }
    }

    const int lane0 = sgitg*N_SIMDWIDTH;
    reduction[lane0 + tiisg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int stride = N_SIMDWIDTH/2; stride > 0; stride >>= 1) {
        if (tiisg < stride) {
            reduction[lane0 + tiisg] += reduction[lane0 + tiisg + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiisg == 0 && r0 < args.ne01) {
        device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
        dst_f32[r0] = reduction[lane0];
    }
}

template<int NGROUPS>
static inline void kernel_mul_mv_vq4_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * reduction,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = (tgpig.x*NSG + sgitg);
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    float sumf = 0.0f;
    if (r0 < args.ne01) {
        const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        const uint64_t offset1 = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

        device const uint8_t * row = (device const uint8_t *) (src0 + offset0);
        device const float * y = (device const float *) (src1 + offset1);

        for (int g = tiisg; g < NGROUPS; g += N_SIMDWIDTH) {
            sumf += vaachas_v2_vq4_dot_group(row, y, g);
        }
    }

    const int lane0 = sgitg*N_SIMDWIDTH;
    reduction[lane0 + tiisg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int stride = N_SIMDWIDTH/2; stride > 0; stride >>= 1) {
        if (tiisg < stride) {
            reduction[lane0 + tiisg] += reduction[lane0 + tiisg + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiisg == 0 && r0 < args.ne01) {
        device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
        dst_f32[r0] = reduction[lane0];
    }
}

#define VAACHAS_V2_MV_VT_INSTANCE(NAME, NPLANES, QB, QHB, COEFF_BYTES, NGROUPS) \
    [[host_name("kernel_mul_mv_" #NAME "_f32")]] \
    kernel void kernel_mul_mv_##NAME##_f32( \
            constant ggml_metal_kargs_mul_mv & args, \
            device const char * src0, \
            device const char * src1, \
            device       char * dst, \
            threadgroup float * reduction [[threadgroup(0)]], \
            uint3  tgpig[[threadgroup_position_in_grid]], \
            ushort tiisg[[thread_index_in_simdgroup]], \
            ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
        kernel_mul_mv_vt_impl<NPLANES, QB, QHB, COEFF_BYTES, NGROUPS>(args, src0, src1, dst, reduction, tgpig, tiisg, sgitg); \
    }

VAACHAS_V2_MV_VT_INSTANCE(vt3w6656v2,  3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, 4*VT3W6656_V2_NSUPERBLOCKS)
VAACHAS_V2_MV_VT_INSTANCE(vt3w4096v2,  3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES, 4*VT3W4096_V2_NSUPERBLOCKS)
VAACHAS_V2_MV_VT_INSTANCE(vt2w6656v2,  2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, 4*VT2W6656_V2_NSUPERBLOCKS)
VAACHAS_V2_MV_VT_INSTANCE(vt2w19968v2, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES, 4*VT2W19968_V2_NSUPERBLOCKS)

[[host_name("kernel_mul_mv_vq4g128v2_f32")]]
kernel void kernel_mul_mv_vq4g128v2_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * reduction [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_vq4_impl<VQ4G128_V2_NGROUPS>(args, src0, src1, dst, reduction, tgpig, tiisg, sgitg);
}

template<int NPLANES, int QB, int QHB, int COEFF_BYTES>
static inline void kernel_get_rows_vt_impl(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3   tgpig,
        ushort  tiitg,
        ushort3 ntg) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    device const uint8_t * psrc = (device const uint8_t *) ((const device char *) src0 + i12*args.nb03 + i11*args.nb02 + r*args.nb01);
    device float * pdst = (device float *) ((device char *) dst + i12*args.nb3 + i11*args.nb2 + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        const int base = ind*16;
        for (int i = 0; i < 16; ++i) {
            pdst[base + i] = vaachas_v2_vt_weight<NPLANES, QB, QHB, COEFF_BYTES>(psrc, base + i);
        }
        break;
    }
}

template<int NPLANES, int QB, int QHB, int COEFF_BYTES>
static inline void kernel_cpy_vt_f32_impl(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig,
        ushort3 tpitg,
        ushort3 ntg) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device const uint8_t * src_row = (device const uint8_t *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device char * dst_row = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        const int base = i00*16;
        for (int i = 0; i < 16; ++i) {
            *(device float *)(dst_row + (base + i)*args.nb0) = vaachas_v2_vt_weight<NPLANES, QB, QHB, COEFF_BYTES>(src_row, base + i);
        }
        break;
    }
}

template<int ROW_BYTES>
static inline void kernel_cpy_v2_same_impl(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig,
        ushort3 tpitg,
        ushort3 ntg) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device const uint8_t * src_row = (device const uint8_t *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device uint8_t * dst_row = (device uint8_t *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        for (int b = i00; b < ROW_BYTES; b += args.nk0) {
            dst_row[b] = src_row[b];
        }
        break;
    }
}

static inline void kernel_rows_vq4_impl(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3   tgpig,
        ushort  tiitg,
        ushort3 ntg) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    device const uint8_t * psrc = (device const uint8_t *) ((const device char *) src0 + i12*args.nb03 + i11*args.nb02 + r*args.nb01);
    device float * pdst = (device float *) ((device char *) dst + i12*args.nb3 + i11*args.nb2 + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        const int base = ind*16;
        for (int i = 0; i < 16; ++i) {
            pdst[base + i] = vaachas_v2_vq4_weight(psrc, base + i);
        }
        break;
    }
}

static inline void kernel_cpy_vq4_f32_impl(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig,
        ushort3 tpitg,
        ushort3 ntg) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device const uint8_t * src_row = (device const uint8_t *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device char * dst_row = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        const int base = i00*16;
        for (int i = 0; i < 16; ++i) {
            *(device float *)(dst_row + (base + i)*args.nb0) = vaachas_v2_vq4_weight(src_row, base + i);
        }
        break;
    }
}

#define VAACHAS_V2_GET_ROWS_INSTANCE(NAME, NPLANES, QB, QHB, COEFF_BYTES) \
    [[host_name("kernel_get_rows_" #NAME)]] \
    kernel void kernel_get_rows_##NAME( \
            constant ggml_metal_kargs_get_rows & args, \
            device const void * src0, \
            device const void * src1, \
            device       void * dst, \
            uint3   tgpig[[threadgroup_position_in_grid]], \
            ushort  tiitg[[thread_index_in_threadgroup]], \
            ushort3 ntg  [[threads_per_threadgroup]]) { \
        kernel_get_rows_vt_impl<NPLANES, QB, QHB, COEFF_BYTES>(args, src0, src1, dst, tgpig, tiitg, ntg); \
    }

#define VAACHAS_V2_CPY_INSTANCE(NAME, TYPE_SIZE, NPLANES, QB, QHB, COEFF_BYTES) \
    [[host_name("kernel_cpy_" #NAME "_f32")]] \
    kernel void kernel_cpy_##NAME##_f32( \
            constant ggml_metal_kargs_cpy & args, \
            device  const char * src0, \
            device        char * dst, \
            uint3   tgpig[[threadgroup_position_in_grid]], \
            ushort3 tpitg[[thread_position_in_threadgroup]], \
            ushort3 ntg  [[threads_per_threadgroup]]) { \
        kernel_cpy_vt_f32_impl<NPLANES, QB, QHB, COEFF_BYTES>(args, src0, dst, tgpig, tpitg, ntg); \
    } \
    [[host_name("kernel_cpy_" #NAME "_" #NAME)]] \
    kernel void kernel_cpy_##NAME##_##NAME( \
            constant ggml_metal_kargs_cpy & args, \
            device  const char * src0, \
            device        char * dst, \
            uint3   tgpig[[threadgroup_position_in_grid]], \
            ushort3 tpitg[[thread_position_in_threadgroup]], \
            ushort3 ntg  [[threads_per_threadgroup]]) { \
        kernel_cpy_v2_same_impl<TYPE_SIZE>(args, src0, dst, tgpig, tpitg, ntg); \
    }

VAACHAS_V2_GET_ROWS_INSTANCE(vt3w6656v2,  3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES)
VAACHAS_V2_GET_ROWS_INSTANCE(vt3w4096v2,  3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES)
VAACHAS_V2_GET_ROWS_INSTANCE(vt2w6656v2,  2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES)
VAACHAS_V2_GET_ROWS_INSTANCE(vt2w19968v2, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES)

VAACHAS_V2_CPY_INSTANCE(vt3w6656v2,  4392, 3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES)
VAACHAS_V2_CPY_INSTANCE(vt3w4096v2,  2712, 3, VT3_V2_QB, VT3_V2_QH_GROUP_BYTES, VT3_V2_COEFF_BYTES)
VAACHAS_V2_CPY_INSTANCE(vt2w6656v2,  2824, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES)
VAACHAS_V2_CPY_INSTANCE(vt2w19968v2, 8440, 2, VT2_V2_QB, VT2_V2_QH_GROUP_BYTES, VT2_V2_COEFF_BYTES)

[[host_name("kernel_get_rows_vq4g128v2")]]
kernel void kernel_get_rows_vq4g128v2(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    kernel_rows_vq4_impl(args, src0, src1, dst, tgpig, tiitg, ntg);
}

[[host_name("kernel_cpy_vq4g128v2_f32")]]
kernel void kernel_cpy_vq4g128v2_f32(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    kernel_cpy_vq4_f32_impl(args, src0, dst, tgpig, tpitg, ntg);
}

[[host_name("kernel_cpy_vq4g128v2_vq4g128v2")]]
kernel void kernel_cpy_vq4g128v2_vq4g128v2(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    kernel_cpy_v2_same_impl<3440>(args, src0, dst, tgpig, tpitg, ntg);
}

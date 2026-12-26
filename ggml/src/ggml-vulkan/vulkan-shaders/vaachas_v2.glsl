#if !defined(VAACHAS_V2_GLSL)
#define VAACHAS_V2_GLSL

// data_a must be declared before including this file. Rows are read as words
// and bytes are extracted explicitly so the layout does not depend on 8-bit
// storage-buffer access.

uint vaachas_v2_u8(uint ib, uint byte_offset) {
    const uint word = data_a[ib].data[byte_offset >> 2u];
    return (word >> ((byte_offset & 3u) * 8u)) & 0xffu;
}

float vaachas_v2_f32le(uint ib, uint byte_offset) {
    return uintBitsToFloat(data_a[ib].data[byte_offset >> 2u]);
}

uint vaachas_v2_pow3_qs(uint digit) {
    return digit == 0u ? 1u : digit == 1u ? 3u : digit == 2u ? 9u : digit == 3u ? 27u : 81u;
}

uint vaachas_v2_pow3_qh(uint digit) {
    return digit == 0u ? 1u : digit == 1u ? 3u : digit == 2u ? 9u : 27u;
}

int vaachas_v2_trit_qs(uint qbyte, uint digit) {
    const uint q = (qbyte * vaachas_v2_pow3_qs(digit)) & 0xffu;
    return int((q * 3u) >> 8u) - 1;
}

int vaachas_v2_trit_qh(uint qbyte, uint digit) {
    const uint q = (qbyte * vaachas_v2_pow3_qh(digit)) & 0xffu;
    return int((q * 3u) >> 8u) - 1;
}

#if defined(VAACHAS_V2_VT)

float vaachas_v2_vt_val(uint ib, uint e) {
    const uint nplanes = uint(VAACHAS_V2_NPLANES);
    const uint qb = uint(VAACHAS_V2_QB);
    const uint qhbytes = uint(VAACHAS_V2_QH_GROUP_BYTES);
    const uint group = 5u*qb + 4u*qhbytes;
    const uint weights_per_sb = 4u*group;
    const uint qs_bytes = nplanes*4u*qb;
    const uint qh_bytes = nplanes*4u*qhbytes;
    const uint sb_bytes = qs_bytes + qh_bytes + uint(VAACHAS_V2_COEFF_BYTES);

    const uint sb = e / weights_per_sb;
    const uint er = e - sb*weights_per_sb;
    const uint g = er / group;
    const uint j = er - g*group;
    const uint block_base = 8u*nplanes + sb*sb_bytes;

    float v = 0.0f;
    for (uint plane = 0u; plane < nplanes; ++plane) {
        const uint unit = plane*4u + g;
        const float cmin = vaachas_v2_f32le(ib, plane*4u);
        const float cstep = vaachas_v2_f32le(ib, 4u*nplanes + plane*4u);
        const float coeff = float(vaachas_v2_u8(ib, block_base + qs_bytes + qh_bytes + unit));
        const float c = cmin + coeff*cstep;

        int trit;
        if (j < 5u*qb) {
            const uint digit = j / qb;
            const uint jb = j - digit*qb;
            const uint qbyte = vaachas_v2_u8(ib, block_base + unit*qb + jb);
            trit = vaachas_v2_trit_qs(qbyte, digit);
        } else {
            const uint hj = j - 5u*qb;
            const uint h = hj / 4u;
            const uint digit = hj - h*4u;
            const uint qbyte = vaachas_v2_u8(ib, block_base + qs_bytes + unit*qhbytes + h);
            trit = vaachas_v2_trit_qh(qbyte, digit);
        }
        v += c*float(trit);
    }
    return v;
}

#endif

#if defined(VAACHAS_V2_VQ4)

float vaachas_v2_vq4_val(uint ib, uint e) {
    const uint group = uint(VAACHAS_V2_GROUP);
    const uint g = e / group;
    const uint j = e - g*group;
    const uint bits = vaachas_v2_u8(ib, 2u*g) | (vaachas_v2_u8(ib, 2u*g + 1u) << 8u);
    const float d = unpackHalf2x16(bits).x;
    const uint qbyte = vaachas_v2_u8(ib, uint(VAACHAS_V2_QS_OFFSET) + g*uint(VAACHAS_V2_QS_GROUP_BYTES) + (j & 63u));
    const uint nibble = j < 64u ? (qbyte & 0x0fu) : (qbyte >> 4u);
    return float(int(nibble) - 7)*d;
}

#endif

float vaachas_v2_val(uint ib, uint e) {
#if defined(VAACHAS_V2_VT)
    return vaachas_v2_vt_val(ib, e);
#elif defined(VAACHAS_V2_VQ4)
    return vaachas_v2_vq4_val(ib, e);
#else
#error unsupported vaachas v2 type
#endif
}

#endif

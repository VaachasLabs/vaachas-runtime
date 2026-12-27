// Unit tests for the Vaachas v2 packed weight formats.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int VT_V2_GROUPS_PER_SUPERBLOCK_TEST = 4;

struct vt_spec {
    ggml_type type;
    const char * name;
    int width;
    int nplanes;
    int qb;
    int qhbytes;
    int coeffbytes;
    int nsuperblocks;
    size_t row_bytes;
};

const vt_spec VT_SPECS[] = {
    { GGML_TYPE_VT3W6656_V2,  "vt3w6656v2",   6656, 3, 12, 1, 12, 26, 4392 },
    { GGML_TYPE_VT3W4096_V2,  "vt3w4096v2",   4096, 3, 12, 1, 12, 16, 2712 },
    { GGML_TYPE_VT2W6656_V2,  "vt2w6656v2",   6656, 2, 24, 2,  8, 13, 2824 },
    { GGML_TYPE_VT2W19968_V2, "vt2w19968v2", 19968, 2, 24, 2,  8, 39, 8440 },
};

int ref_trit_qs(uint8_t qp, int digit) {
    static const uint32_t pow3[5] = { 1, 3, 9, 27, 81 };
    const uint32_t q = (uint32_t(qp)*pow3[digit]) & 0xffu;
    return int((q*3u) >> 8u) - 1;
}

int ref_trit_qh(uint8_t qp, int digit) {
    static const uint32_t pow3[4] = { 1, 3, 9, 27 };
    const uint32_t q = (uint32_t(qp)*pow3[digit]) & 0xffu;
    return int((q*3u) >> 8u) - 1;
}

void store_f32le(uint8_t * p, float value) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    p[0] = uint8_t(bits);
    p[1] = uint8_t(bits >> 8);
    p[2] = uint8_t(bits >> 16);
    p[3] = uint8_t(bits >> 24);
}

float load_f32le(const uint8_t * p) {
    const uint32_t bits = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint16_t load_u16le(const uint8_t * p) {
    return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

int vt_group(const vt_spec & spec) {
    return 5*spec.qb + 4*spec.qhbytes;
}

int vt_qs_bytes(const vt_spec & spec) {
    return spec.nplanes*VT_V2_GROUPS_PER_SUPERBLOCK_TEST*spec.qb;
}

int vt_qh_bytes(const vt_spec & spec) {
    return spec.nplanes*VT_V2_GROUPS_PER_SUPERBLOCK_TEST*spec.qhbytes;
}

int vt_sb_bytes(const vt_spec & spec) {
    return vt_qs_bytes(spec) + vt_qh_bytes(spec) + spec.coeffbytes;
}

std::vector<uint8_t> make_vt_row(const vt_spec & spec, int variant) {
    std::vector<uint8_t> row(spec.row_bytes, 0);

    static const float cmin[3]  = { -0.5f,    0.25f,     -0.125f };
    static const float cstep[3] = { 1.0f/64,  1.0f/128,  -1.0f/32 };

    for (int p = 0; p < spec.nplanes; ++p) {
        store_f32le(row.data() + p*4, cmin[p]);
        store_f32le(row.data() + 4*spec.nplanes + p*4, cstep[p]);
    }

    const int qs_bytes = vt_qs_bytes(spec);
    const int qh_bytes = vt_qh_bytes(spec);
    const int data_bytes = qs_bytes + qh_bytes;
    for (int sb = 0; sb < spec.nsuperblocks; ++sb) {
        uint8_t * block = row.data() + 8*spec.nplanes + sb*vt_sb_bytes(spec);
        for (int i = 0; i < qs_bytes; ++i) {
            const uint32_t index = uint32_t(sb*qs_bytes + i);
            block[i] = uint8_t(37u*index + 11u);
        }
        for (int i = 0; i < qh_bytes; ++i) {
            const uint32_t index = uint32_t(sb*qh_bytes + i);
            block[qs_bytes + i] = uint8_t(37u*index + 13u + 64u*uint32_t(variant));
        }
        uint8_t * coeff = block + data_bytes;
        for (int unit = 0; unit < spec.nplanes*VT_V2_GROUPS_PER_SUPERBLOCK_TEST; ++unit) {
            coeff[unit] = uint8_t((17*unit + 11*sb + 7) % 64);
        }
    }

    return row;
}

void ref_dequantize_vt(const vt_spec & spec, const uint8_t * row, float * y) {
    const int group = vt_group(spec);
    const int weights_per_sb = VT_V2_GROUPS_PER_SUPERBLOCK_TEST*group;
    const int qs_bytes = vt_qs_bytes(spec);
    const int qh_bytes = vt_qh_bytes(spec);
    const int sb_bytes = vt_sb_bytes(spec);
    const uint8_t * superblocks = row + 8*spec.nplanes;

    for (int j = 0; j < spec.width; ++j) {
        y[j] = 0.0f;
    }

    for (int sb = 0; sb < spec.nsuperblocks; ++sb) {
        const uint8_t * block = superblocks + sb*sb_bytes;
        const uint8_t * coeff = block + qs_bytes + qh_bytes;

        for (int p = 0; p < spec.nplanes; ++p) {
            const float cmin = load_f32le(row + p*4);
            const float cstep = load_f32le(row + 4*spec.nplanes + p*4);

            for (int g = 0; g < VT_V2_GROUPS_PER_SUPERBLOCK_TEST; ++g) {
                const int unit = p*VT_V2_GROUPS_PER_SUPERBLOCK_TEST + g;
                const float c = cmin + float(coeff[unit])*cstep;
                const uint8_t * qs = block + unit*spec.qb;
                const uint8_t * qh = block + qs_bytes + unit*spec.qhbytes;
                float * out = y + sb*weights_per_sb + g*group;

                for (int j = 0; j < spec.qb; ++j) {
                    for (int t = 0; t < 5; ++t) {
                        out[j + spec.qb*t] += c*float(ref_trit_qs(qs[j], t));
                    }
                }
                for (int h = 0; h < spec.qhbytes; ++h) {
                    for (int k = 0; k < 4; ++k) {
                        out[5*spec.qb + 4*h + k] += c*float(ref_trit_qh(qh[h], k));
                    }
                }
            }
        }
    }
}

bool test_digit_vectors() {
    struct known {
        uint8_t byte;
        int qs[5];
        int qh[4];
    };

    static const known knowns[] = {
        {   0, { -1,-1,-1,-1,-1 }, { -1,-1,-1,-1 } },
        {   1, { -1,-1,-1,-1,-1 }, { -1,-1,-1,-1 } },
        {   2, { -1,-1,-1,-1, 0 }, { -1,-1,-1,-1 } },
        {   3, { -1,-1,-1,-1, 1 }, { -1,-1,-1,-1 } },
        {  27, { -1,-1, 1, 1, 0 }, { -1,-1, 1, 1 } },
        { 121, {  0, 0,-1, 1,-1 }, {  0, 0,-1, 1 } },
        { 171, {  1,-1,-1,-1,-1 }, {  1,-1,-1,-1 } },
        { 242, {  1, 1, 0, 0, 0 }, {  1, 1, 0, 0 } },
        { 255, {  1, 1, 1, 1, 1 }, {  1, 1, 1, 1 } },
    };

    bool ok = true;
    for (const known & k : knowns) {
        for (int t = 0; t < 5; ++t) {
            const int got = ref_trit_qs(k.byte, t);
            if (got != k.qs[t]) {
                std::printf("FAIL qs digit byte=%u digit=%d got=%d expected=%d\n", unsigned(k.byte), t, got, k.qs[t]);
                ok = false;
            }
        }
        for (int t = 0; t < 4; ++t) {
            const int got = ref_trit_qh(k.byte, t);
            if (got != k.qh[t]) {
                std::printf("FAIL qh digit byte=%u digit=%d got=%d expected=%d\n", unsigned(k.byte), t, got, k.qh[t]);
                ok = false;
            }
        }
    }

    for (int byte = 0; byte < 256; ++byte) {
        int qs_sum = 0;
        int qh_sum = 0;
        int qs_pos = 0;
        int qs_neg = 0;
        int qh_pos = 0;
        int qh_neg = 0;
        for (int t = 0; t < 5; ++t) {
            const int trit = ref_trit_qs(uint8_t(byte), t);
            if (trit < -1 || trit > 1) {
                std::printf("FAIL qs range byte=%d digit=%d got=%d\n", byte, t, trit);
                ok = false;
            }
            qs_sum += trit;
            qs_pos += trit == 1;
            qs_neg += trit == -1;
        }
        for (int t = 0; t < 4; ++t) {
            const int trit = ref_trit_qh(uint8_t(byte), t);
            if (trit < -1 || trit > 1) {
                std::printf("FAIL qh range byte=%d digit=%d got=%d\n", byte, t, trit);
                ok = false;
            }
            qh_sum += trit;
            qh_pos += trit == 1;
            qh_neg += trit == -1;
        }
        if (qs_sum != qs_pos - qs_neg || qh_sum != qh_pos - qh_neg) {
            std::printf("FAIL isum identity byte=%d\n", byte);
            ok = false;
        }
    }

    return ok;
}

bool test_vt_spec(const vt_spec & spec) {
    bool ok = true;
    const ggml_type_traits * traits = ggml_get_type_traits(spec.type);

    if (std::string(traits->type_name) != spec.name) {
        std::printf("FAIL %s type name got=%s\n", spec.name, traits->type_name);
        ok = false;
    }
    if (traits->blck_size != spec.width || traits->type_size != spec.row_bytes || !traits->is_quantized) {
        std::printf("FAIL %s traits blck=%lld size=%zu quantized=%d\n", spec.name,
            (long long) traits->blck_size, traits->type_size, int(traits->is_quantized));
        ok = false;
    }
    if (traits->from_float_ref != nullptr) {
        std::printf("FAIL %s unexpectedly has from_float_ref\n", spec.name);
        ok = false;
    }
    if (ggml_row_size(spec.type, spec.width) != spec.row_bytes) {
        std::printf("FAIL %s row size got=%zu expected=%zu\n", spec.name,
            ggml_row_size(spec.type, spec.width), spec.row_bytes);
        ok = false;
    }

    bool qs_seen[256] = {};
    bool qh_seen[256] = {};
    const int qs_bytes = vt_qs_bytes(spec);
    const int qh_bytes = vt_qh_bytes(spec);

    for (int variant = 0; variant < 2; ++variant) {
        std::vector<uint8_t> row = make_vt_row(spec, variant);
        std::vector<float> got(spec.width, INFINITY);
        std::vector<float> expected(spec.width, 0.0f);

        for (int sb = 0; sb < spec.nsuperblocks; ++sb) {
            const uint8_t * block = row.data() + 8*spec.nplanes + sb*vt_sb_bytes(spec);
            for (int i = 0; i < qs_bytes; ++i) {
                qs_seen[block[i]] = true;
            }
            for (int i = 0; i < qh_bytes; ++i) {
                qh_seen[block[qs_bytes + i]] = true;
            }
        }

        traits->to_float(row.data(), got.data(), spec.width);
        ref_dequantize_vt(spec, row.data(), expected.data());

        int mismatches = 0;
        for (int i = 0; i < spec.width; ++i) {
            if (got[i] != expected[i]) {
                if (mismatches < 8) {
                    std::printf("FAIL %s dequant variant=%d i=%d got=%.9g expected=%.9g\n", spec.name, variant, i, got[i], expected[i]);
                }
                ++mismatches;
            }
        }
        if (mismatches != 0) {
            std::printf("FAIL %s dequant variant=%d mismatches=%d width=%d\n", spec.name, variant, mismatches, spec.width);
            ok = false;
        }
    }

    for (int i = 0; i < 256; ++i) {
        if (!qs_seen[i] || !qh_seen[i]) {
            std::printf("FAIL %s fixture coverage byte=%d qs=%d qh=%d\n", spec.name, i, int(qs_seen[i]), int(qh_seen[i]));
            ok = false;
        }
    }

    return ok;
}

std::vector<uint8_t> make_vq4_row() {
    constexpr size_t row_bytes = 3440;
    constexpr int ngroups = 52;
    constexpr int scale_bytes = 104;
    constexpr int qs_offset = 112;
    constexpr int qs_group_bytes = 64;

    std::vector<uint8_t> row(row_bytes, 0);
    static const uint16_t scales[3] = { 0x3c00, 0x3800, 0x4000 }; // 1.0, 0.5, 2.0

    for (int g = 0; g < ngroups; ++g) {
        const uint16_t h = scales[g % 3];
        row[2*g] = uint8_t(h);
        row[2*g + 1] = uint8_t(h >> 8);
    }
    for (int i = scale_bytes; i < qs_offset; ++i) {
        row[i] = 0xa5;
    }
    for (int i = 0; i < ngroups*qs_group_bytes; ++i) {
        row[qs_offset + i] = uint8_t(37u*uint32_t(i) + 19u);
    }

    return row;
}

bool test_vq4() {
    constexpr ggml_type type = GGML_TYPE_VQ4G128_V2;
    constexpr const char * name = "vq4g128v2";
    constexpr int width = 6656;
    constexpr int ngroups = 52;
    constexpr int group = 128;
    constexpr int qs_offset = 112;
    constexpr int qs_group_bytes = 64;
    constexpr size_t row_bytes = 3440;

    bool ok = true;
    const ggml_type_traits * traits = ggml_get_type_traits(type);

    if (std::string(traits->type_name) != name || traits->blck_size != width || traits->type_size != row_bytes || !traits->is_quantized) {
        std::printf("FAIL %s traits name=%s blck=%lld size=%zu quantized=%d\n", name,
            traits->type_name, (long long) traits->blck_size, traits->type_size, int(traits->is_quantized));
        ok = false;
    }
    if (traits->from_float_ref != nullptr) {
        std::printf("FAIL %s unexpectedly has from_float_ref\n", name);
        ok = false;
    }
    if (ggml_row_size(type, width) != row_bytes) {
        std::printf("FAIL %s row size got=%zu expected=%zu\n", name, ggml_row_size(type, width), row_bytes);
        ok = false;
    }

    std::vector<uint8_t> row = make_vq4_row();
    std::vector<float> got(width, INFINITY);
    std::vector<float> expected(width, 0.0f);

    traits->to_float(row.data(), got.data(), width);

    for (int g = 0; g < ngroups; ++g) {
        const float d = ggml_fp16_to_fp32(load_u16le(row.data() + 2*g));
        const uint8_t * qs = row.data() + qs_offset + g*qs_group_bytes;
        float * out = expected.data() + g*group;
        for (int j = 0; j < qs_group_bytes; ++j) {
            const uint8_t q = qs[j];
            out[j] = float((q & 0x0f) - 7)*d;
            out[j + qs_group_bytes] = float((q >> 4) - 7)*d;
        }
    }

    int mismatches = 0;
    for (int i = 0; i < width; ++i) {
        if (got[i] != expected[i]) {
            if (mismatches < 8) {
                std::printf("FAIL %s dequant i=%d got=%.9g expected=%.9g\n", name, i, got[i], expected[i]);
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::printf("FAIL %s dequant mismatches=%d width=%d\n", name, mismatches, width);
        ok = false;
    }

    bool q_seen[256] = {};
    for (int i = 0; i < ngroups*qs_group_bytes; ++i) {
        q_seen[row[qs_offset + i]] = true;
    }
    for (int i = 0; i < 256; ++i) {
        if (!q_seen[i]) {
            std::printf("FAIL %s fixture coverage byte=%d\n", name, i);
            ok = false;
        }
    }

    std::vector<uint8_t> probe = row;
    probe[qs_offset] = 0x00;
    probe[qs_offset + 1] = 0x77;
    probe[qs_offset + 2] = 0xff;
    traits->to_float(probe.data(), got.data(), width);
    const float d = ggml_fp16_to_fp32(load_u16le(probe.data()));
    if (got[0] != -7.0f*d || got[64] != -7.0f*d || got[1] != 0.0f || got[65] != 0.0f || got[2] != 8.0f*d || got[66] != 8.0f*d) {
        std::printf("FAIL %s nibble zero-point probe\n", name);
        ok = false;
    }

    return ok;
}

struct repack_test_env {
    ggml_backend_ptr backend;
    ggml_backend_buffer_type_t cpu_buft = nullptr;
    ggml_backend_buffer_type_t repack_buft = nullptr;
};

bool init_repack_test_env(repack_test_env & env) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        std::printf("vaachas repack: no CPU backend device\n");
        return false;
    }

    env.backend.reset(ggml_backend_dev_init(dev, nullptr));
    if (!env.backend) {
        std::printf("vaachas repack: failed to initialize CPU backend\n");
        return false;
    }
    env.cpu_buft = ggml_backend_get_default_buffer_type(env.backend.get());

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(dev) : nullptr; it && *it; ++it) {
        if (std::string(ggml_backend_buft_name(*it)) == "CPU_REPACK") {
            env.repack_buft = *it;
            break;
        }
    }
    if (env.repack_buft == nullptr) {
        std::printf("vaachas repack: CPU_REPACK buffer type unavailable\n");
        return false;
    }
    return true;
}

float repack_test_activation(int i, int token) {
    uint32_t h = uint32_t(i)*1664525u ^ uint32_t(token)*1013904223u ^ 0x9e3779b9u;
    h ^= h >> 16;
    h *= 2246822519u;
    h ^= h >> 13;
    float x = float((h >> 8) & 0xffff)*(1.0f/32768.0f) - 1.0f;
    if ((i + 29*token) % 211 == 0) {
        x += 1.5f;
    }
    return x;
}

bool test_vt_repack_spec(const repack_test_env & env, const vt_spec & spec, int64_t tokens, bool & used_repack) {
    constexpr int64_t rows = 37;
    used_repack = false;

    std::vector<uint8_t> weight_data(size_t(rows)*spec.row_bytes);
    std::vector<float> weight_ref(size_t(rows)*spec.width);
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<uint8_t> row = make_vt_row(spec, int(r%2));
        std::memcpy(weight_data.data() + size_t(r)*spec.row_bytes, row.data(), spec.row_bytes);
        ref_dequantize_vt(spec, row.data(), weight_ref.data() + size_t(r)*spec.width);
    }

    ggml_init_params wparams = {
        /* .mem_size = */ ggml_tensor_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx_w(ggml_init(wparams));
    if (!ctx_w) {
        std::printf("FAIL %s repack weight context\n", spec.name);
        return false;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), spec.type, spec.width, rows);

    if (env.repack_buft != nullptr) {
        used_repack = ggml_backend_buft_get_alloc_size(env.repack_buft, w) != ggml_nbytes(w);
    }
    ggml_backend_buffer_type_t weight_buft = used_repack ? env.repack_buft : env.cpu_buft;
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), weight_buft));
    if (!wbuf) {
        std::printf("FAIL %s repack weight allocation\n", spec.name);
        return false;
    }
    ggml_backend_tensor_set(w, weight_data.data(), 0, weight_data.size());

    if (used_repack && w->extra == nullptr) {
        std::printf("FAIL %s repack tensor traits missing\n", spec.name);
        return false;
    }

    std::vector<float> xdata(size_t(spec.width)*tokens);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int i = 0; i < spec.width; ++i) {
            xdata[size_t(token)*spec.width + i] = repack_test_activation(i, int(token));
        }
    }

    std::vector<double> ref(size_t(rows)*tokens, 0.0);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            for (int i = 0; i < spec.width; ++i) {
                sum += double(weight_ref[size_t(r)*spec.width + i])*double(xdata[size_t(token)*spec.width + i]);
            }
            ref[size_t(token)*rows + r] = sum;
        }
    }

    ggml_init_params params = {
        /* .mem_size = */ 4*ggml_tensor_overhead() + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        std::printf("FAIL %s repack compute context\n", spec.name);
        return false;
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, spec.width, tokens);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), env.cpu_buft));
    if (!buf) {
        std::printf("FAIL %s repack compute allocation\n", spec.name);
        return false;
    }
    ggml_backend_tensor_set(x, xdata.data(), 0, xdata.size()*sizeof(float));

    if (!ggml_backend_supports_op(env.backend.get(), out)) {
        std::printf("FAIL %s repack mul_mat unsupported n=%lld mode=%s\n", spec.name, (long long) tokens, used_repack ? "repack" : "control");
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(env.backend.get(), gf) != GGML_STATUS_SUCCESS) {
        std::printf("FAIL %s repack compute n=%lld mode=%s\n", spec.name, (long long) tokens, used_repack ? "repack" : "control");
        return false;
    }

    std::vector<float> got(size_t(rows)*tokens);
    ggml_backend_tensor_get(out, got.data(), 0, got.size()*sizeof(float));

    double err2 = 0.0;
    double ref2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = double(got[i]) - ref[i];
        err2 += diff*diff;
        ref2 += ref[i]*ref[i];
        max_abs = std::max(max_abs, std::abs(diff));
    }
    const double nmse = ref2 > 0.0 ? err2/ref2 : err2;
    std::printf("vaachas repack %s n=%lld mode=%s nmse=%.6g max_abs=%.6g\n",
        spec.name, (long long) tokens, used_repack ? "repack" : "control", nmse, max_abs);

    if (!(nmse <= 2e-3)) {
        std::printf("FAIL %s repack nmse n=%lld mode=%s nmse=%.6g\n", spec.name, (long long) tokens, used_repack ? "repack" : "control", nmse);
        return false;
    }
    return true;
}

bool test_vq4_backend_spec(const repack_test_env & env, int64_t tokens) {
    constexpr int64_t rows = 37;
    constexpr int width = 6656;
    constexpr size_t row_bytes = 3440;
    constexpr int ngroups = 52;
    constexpr int group = 128;
    constexpr int qs_offset = 112;
    constexpr int qs_group_bytes = 64;

    std::vector<uint8_t> weight_data(size_t(rows)*row_bytes);
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<uint8_t> row = make_vq4_row();
        for (int i = 0; i < ngroups*qs_group_bytes; ++i) {
            row[qs_offset + i] = uint8_t(row[qs_offset + i] + 17u*uint32_t(r));
        }
        std::memcpy(weight_data.data() + size_t(r)*row_bytes, row.data(), row_bytes);
    }

    ggml_init_params wparams = {
        /* .mem_size = */ ggml_tensor_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx_w(ggml_init(wparams));
    if (!ctx_w) {
        std::printf("FAIL vq4g128v2 backend weight context\n");
        return false;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_VQ4G128_V2, width, rows);
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), env.cpu_buft));
    if (!wbuf) {
        std::printf("FAIL vq4g128v2 backend weight allocation\n");
        return false;
    }
    ggml_backend_tensor_set(w, weight_data.data(), 0, weight_data.size());

    std::vector<float> xdata(size_t(width)*tokens);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int i = 0; i < width; ++i) {
            xdata[size_t(token)*width + i] = float(((i*37 + 11 + int(token)*17)%5) - 2)*0.125f;
        }
    }

    std::vector<float> expected(size_t(rows)*tokens, 0.0f);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t * row = weight_data.data() + size_t(r)*row_bytes;
            float rowsum = 0.0f;
            for (int g = 0; g < ngroups; ++g) {
                const float d = ggml_fp16_to_fp32(load_u16le(row + 2*g));
                const uint8_t * qs = row + qs_offset + g*qs_group_bytes;
                const float * ygroup = xdata.data() + size_t(token)*width + g*group;
                float sum = 0.0f;
                for (int j = 0; j < qs_group_bytes; ++j) {
                    const uint8_t q = qs[j];
                    sum += float((q & 0x0f) - 7)*ygroup[j];
                    sum += float((q >> 4) - 7)*ygroup[j + qs_group_bytes];
                }
                rowsum += d*sum;
            }
            expected[size_t(token)*rows + r] = rowsum;
        }
    }

    ggml_init_params params = {
        /* .mem_size = */ 4*ggml_tensor_overhead() + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        std::printf("FAIL vq4g128v2 backend compute context\n");
        return false;
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), env.cpu_buft));
    if (!buf) {
        std::printf("FAIL vq4g128v2 backend compute allocation\n");
        return false;
    }
    ggml_backend_tensor_set(x, xdata.data(), 0, xdata.size()*sizeof(float));

    if (!ggml_backend_supports_op(env.backend.get(), out)) {
        std::printf("FAIL vq4g128v2 backend mul_mat unsupported n=%lld\n", (long long) tokens);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(env.backend.get(), gf) != GGML_STATUS_SUCCESS) {
        std::printf("FAIL vq4g128v2 backend compute n=%lld\n", (long long) tokens);
        return false;
    }

    std::vector<float> got(size_t(rows)*tokens);
    ggml_backend_tensor_get(out, got.data(), 0, got.size()*sizeof(float));

    int mismatches = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float diff = std::abs(got[i] - expected[i]);
        max_abs = std::max(max_abs, diff);
        if (got[i] != expected[i]) {
            ++mismatches;
        }
    }
    std::printf("vaachas vq4g128v2 backend n=%lld mismatches=%d max_abs=%.6g\n", (long long) tokens, mismatches, max_abs);
    if (mismatches != 0) {
        std::printf("FAIL vq4g128v2 backend exact power-of-two oracle n=%lld\n", (long long) tokens);
        return false;
    }
    return true;
}

bool test_vt_repack(bool require_repack, bool require_control) {
    repack_test_env env;
    if (!init_repack_test_env(env)) {
        return !require_repack && !require_control;
    }

    bool ok = true;
    bool all_repack = true;
    bool all_control = true;
    for (const vt_spec & spec : VT_SPECS) {
        for (int64_t tokens : {1, 4, 7, 8}) {
            bool used_repack = false;
            const bool case_ok = test_vt_repack_spec(env, spec, tokens, used_repack);
            ok = ok && case_ok;
            all_repack = all_repack && used_repack;
            all_control = all_control && !used_repack;
        }
    }
    for (int64_t tokens : {1, 4, 8}) {
        ok = test_vq4_backend_spec(env, tokens) && ok;
    }

    if (require_repack && !all_repack) {
        std::printf("FAIL vaachas repack required but scalar control path was used\n");
        ok = false;
    }
    if (require_control && !all_control) {
        std::printf("FAIL vaachas scalar control required but repack path was used\n");
        ok = false;
    }
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    bool require_repack = false;
    bool require_control = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--require-repack") {
            require_repack = true;
        } else if (std::string(argv[i]) == "--require-control") {
            require_control = true;
        } else {
            std::printf("usage: %s [--require-repack|--require-control]\n", argv[0]);
            return 1;
        }
    }

    int failures = 0;

    failures += !test_digit_vectors();
    for (const vt_spec & spec : VT_SPECS) {
        failures += !test_vt_spec(spec);
    }
    failures += !test_vq4();
    failures += !test_vt_repack(require_repack, require_control);

    if (failures != 0) {
        std::printf("vaachas codec: %d test group(s) failed\n", failures);
        return 1;
    }

    std::printf("vaachas codec: all tests passed\n");
    return 0;
}

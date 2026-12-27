#include "llama.h"

#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t capture_version = 1;

struct probe_params {
    std::string model_path;
    std::string prompt_path;
    std::string prompt_list_path;
    std::string output_path;
    std::string output_dir;
    std::vector<int32_t> layers = {2, 14, 26, 38, 50};
    int32_t n_gpu_layers = 999;
    int32_t n_ctx        = 4096;
    int32_t n_batch      = 2048;
    int32_t n_ubatch     = 512;
    int32_t n_threads    = 0;
};

struct capture_job {
    std::string prompt_path;
    std::string output_path;
};

struct backend_guard {
    backend_guard()  { llama_backend_init(); }
    ~backend_guard() { llama_backend_free(); }
};

void print_usage(const char * argv0) {
    std::fprintf(stderr, "usage: %s -m model.gguf --prompt-file prompt.txt -o output.bin [options]\n", argv0);
    std::fprintf(stderr, "   or: %s -m model.gguf --prompt-list list.txt --output-dir dir [options]\n", argv0);
    std::fprintf(stderr, "\n");
    std::fprintf(stderr, "options:\n");
    std::fprintf(stderr, "  --layers LIST     comma-separated layer-input ids (default: 2,14,26,38,50)\n");
    std::fprintf(stderr, "  -ngl N            model layers to offload to GPU (default: 999)\n");
    std::fprintf(stderr, "  -c N              context size (default: 4096)\n");
    std::fprintf(stderr, "  -b N              logical batch size (default: 2048)\n");
    std::fprintf(stderr, "  -ub N             physical batch size (default: 512)\n");
    std::fprintf(stderr, "  -t N              threads for batch processing (default: library default)\n");
}

bool parse_int(const std::string & text, int32_t & result) {
    try {
        size_t pos = 0;
        const int32_t value = std::stoi(text, &pos);
        if (pos != text.size()) {
            return false;
        }
        result = value;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_layers(const std::string & text, std::vector<int32_t> & result) {
    std::vector<int32_t> layers;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        int32_t layer = -1;
        if (item.empty() || !parse_int(item, layer)) {
            return false;
        }
        layers.push_back(layer);
    }
    if (layers.empty()) {
        return false;
    }
    result = layers;
    return true;
}

bool read_file(const std::string & path, std::string & result) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }
    result.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    return !result.empty() && result.size() <= 1024*1024;
}

bool write_u32(std::ofstream & output, uint32_t value) {
    const char data[4] = {
        (char) (value & 0xff),
        (char) ((value >> 8) & 0xff),
        (char) ((value >> 16) & 0xff),
        (char) ((value >> 24) & 0xff),
    };
    output.write(data, sizeof(data));
    return output.good();
}

bool little_endian_host() {
    const uint16_t value = 1;
    return *(const uint8_t *) &value == 1;
}

bool write_f32(std::ofstream & output, float value) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return write_u32(output, bits);
}

bool require_value(int i, int argc, const char * arg) {
    if (i + 1 < argc) {
        return true;
    }
    std::fprintf(stderr, "error: %s requires a value\n", arg);
    return false;
}

int capture_prompt(llama_model * model, const probe_params & params, const capture_job & job) {
    std::string prompt;
    if (!read_file(job.prompt_path, prompt)) {
        std::fprintf(stderr, "error: failed to read a non-empty prompt file of at most 1 MiB: %s\n", job.prompt_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_special = true;
    const bool parse_special = true;

    const int32_t n_prompt = -llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), nullptr, 0, add_special, parse_special);
    if (n_prompt <= 0) {
        std::fprintf(stderr, "error: prompt tokenization produced no tokens: %s\n", job.prompt_path.c_str());
        return 1;
    }

    std::vector<llama_token> tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), tokens.data(), n_prompt, add_special, parse_special) != n_prompt) {
        std::fprintf(stderr, "error: failed to tokenize prompt: %s\n", job.prompt_path.c_str());
        return 1;
    }

    if (n_prompt > params.n_batch) {
        std::fprintf(stderr, "error: prompt has %d tokens but logical batch is %d; increase -b\n", n_prompt, params.n_batch);
        return 1;
    }
    if (n_prompt > params.n_ctx) {
        std::fprintf(stderr, "error: prompt has %d tokens but context is %d; increase -c\n", n_prompt, params.n_ctx);
        return 1;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx     = params.n_ctx;
    ctx_params.n_batch   = params.n_batch;
    ctx_params.n_ubatch  = params.n_ubatch;
    ctx_params.n_seq_max = 1;

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model, ctx_params), llama_free);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to create context\n");
        return 1;
    }

    if (params.n_threads > 0) {
        llama_set_n_threads(ctx.get(), params.n_threads, params.n_threads);
    }

    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd  = llama_model_n_embd(model);
    for (int32_t layer : params.layers) {
        if (layer < 0 || layer >= n_layer) {
            std::fprintf(stderr, "error: layer-input id %d is outside [0, %d)\n", layer, n_layer);
            return 1;
        }
        llama_set_embeddings_layer_inp(ctx.get(), (uint32_t) layer, true);
    }

    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) {
        std::fprintf(stderr, "error: failed to allocate batch\n");
        return 1;
    }

    for (int32_t i = 0; i < n_prompt; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
        if (idx != i) {
            std::fprintf(stderr, "error: failed to add token %d to batch\n", i);
            return 1;
        }
        const llama_pos pos = i;
        if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
            std::fprintf(stderr, "error: failed to set position for token %d\n", i);
            return 1;
        }
    }
    llama_batch_ext_set_output_logits(batch.get(), n_prompt - 1, true);

    const int32_t process_rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (process_rc != 0) {
        std::fprintf(stderr, "error: decode failed with status %d\n", process_rc);
        return 1;
    }

    std::vector<const float *> layer_rows;
    for (int32_t layer : params.layers) {
        const float * rows = llama_get_embeddings_layer_inp(ctx.get(), (uint32_t) layer);
        if (rows == nullptr) {
            std::fprintf(stderr, "error: no host layer-input rows for layer %d\n", layer);
            return 1;
        }
        layer_rows.push_back(rows);
    }

    std::ofstream output(job.output_path, std::ios::binary | std::ios::trunc);
    if (!output) {
        std::fprintf(stderr, "error: failed to open output file: %s\n", job.output_path.c_str());
        return 1;
    }

    output.write("DFLHIDE1", 8);
    const uint32_t flags = (add_special ? 1u : 0u) | (parse_special ? 2u : 0u);
    bool ok = true;
    ok = ok && write_u32(output, capture_version);
    ok = ok && write_u32(output, (uint32_t) n_embd);
    ok = ok && write_u32(output, (uint32_t) n_prompt);
    ok = ok && write_u32(output, (uint32_t) params.layers.size());
    ok = ok && write_u32(output, flags);
    ok = ok && write_u32(output, 0);
    ok = ok && write_u32(output, 0);
    ok = ok && write_u32(output, 0);
    for (int32_t layer : params.layers) {
        ok = ok && write_u32(output, (uint32_t) layer);
    }
    for (llama_token token : tokens) {
        ok = ok && write_u32(output, (uint32_t) token);
    }

    if (ok && little_endian_host()) {
        for (const float * rows : layer_rows) {
            for (int32_t i = 0; i < n_prompt && ok; ++i) {
                output.write((const char *) (rows + (size_t) i*n_embd), (std::streamsize) n_embd*sizeof(float));
                ok = output.good();
            }
        }
    } else if (ok) {
        for (const float * rows : layer_rows) {
            for (int32_t i = 0; i < n_prompt && ok; ++i) {
                for (int32_t j = 0; j < n_embd && ok; ++j) {
                    ok = write_f32(output, rows[(size_t) i*n_embd + j]);
                }
            }
        }
    }

    output.close();
    if (!ok || !output) {
        std::fprintf(stderr, "error: failed while writing output file: %s\n", job.output_path.c_str());
        return 1;
    }

    std::printf("wrote %s: tokens=%d layers=%zu embd=%d\n", job.output_path.c_str(), n_prompt, params.layers.size(), n_embd);

    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    probe_params params;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-m") {
            if (!require_value(i, argc, arg.c_str())) return 1;
            params.model_path = argv[++i];
        } else if (arg == "--prompt-file") {
            if (!require_value(i, argc, arg.c_str())) return 1;
            params.prompt_path = argv[++i];
        } else if (arg == "--prompt-list") {
            if (!require_value(i, argc, arg.c_str())) return 1;
            params.prompt_list_path = argv[++i];
        } else if (arg == "-o" || arg == "--output") {
            if (!require_value(i, argc, arg.c_str())) return 1;
            params.output_path = argv[++i];
        } else if (arg == "--output-dir") {
            if (!require_value(i, argc, arg.c_str())) return 1;
            params.output_dir = argv[++i];
        } else if (arg == "--layers") {
            if (!require_value(i, argc, arg.c_str())) return 1;
            if (!parse_layers(argv[++i], params.layers)) {
                std::fprintf(stderr, "error: invalid --layers value\n");
                return 1;
            }
        } else if (arg == "-ngl" || arg == "--n-gpu-layers") {
            if (!require_value(i, argc, arg.c_str()) || !parse_int(argv[++i], params.n_gpu_layers)) {
                std::fprintf(stderr, "error: invalid -ngl value\n");
                return 1;
            }
        } else if (arg == "-c" || arg == "--ctx") {
            if (!require_value(i, argc, arg.c_str()) || !parse_int(argv[++i], params.n_ctx)) {
                std::fprintf(stderr, "error: invalid -c value\n");
                return 1;
            }
        } else if (arg == "-b" || arg == "--batch") {
            if (!require_value(i, argc, arg.c_str()) || !parse_int(argv[++i], params.n_batch)) {
                std::fprintf(stderr, "error: invalid -b value\n");
                return 1;
            }
        } else if (arg == "-ub" || arg == "--ubatch") {
            if (!require_value(i, argc, arg.c_str()) || !parse_int(argv[++i], params.n_ubatch)) {
                std::fprintf(stderr, "error: invalid -ub value\n");
                return 1;
            }
        } else if (arg == "-t" || arg == "--threads") {
            if (!require_value(i, argc, arg.c_str()) || !parse_int(argv[++i], params.n_threads)) {
                std::fprintf(stderr, "error: invalid -t value\n");
                return 1;
            }
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    const bool single_mode = !params.prompt_path.empty();
    const bool list_mode = !params.prompt_list_path.empty();
    if (params.model_path.empty() || single_mode == list_mode) {
        print_usage(argv[0]);
        return 1;
    }
    if (single_mode && params.output_path.empty()) {
        std::fprintf(stderr, "error: --prompt-file requires -o/--output\n");
        return 1;
    }
    if (list_mode && params.output_dir.empty()) {
        std::fprintf(stderr, "error: --prompt-list requires --output-dir\n");
        return 1;
    }
    if (!params.output_path.empty() && list_mode) {
        std::fprintf(stderr, "error: -o/--output cannot be used with --prompt-list\n");
        return 1;
    }
    if (!params.output_dir.empty() && single_mode) {
        std::fprintf(stderr, "error: --output-dir cannot be used with --prompt-file\n");
        return 1;
    }
    if (params.n_ctx <= 0 || params.n_batch <= 0 || params.n_ubatch <= 0) {
        std::fprintf(stderr, "error: context and batch sizes must be positive\n");
        return 1;
    }
    if (params.n_ubatch > params.n_batch) {
        std::fprintf(stderr, "error: -ub cannot exceed -b\n");
        return 1;
    }

    std::vector<capture_job> jobs;
    if (single_mode) {
        jobs.push_back({params.prompt_path, params.output_path});
    } else {
        std::string list_data;
        if (!read_file(params.prompt_list_path, list_data)) {
            std::fprintf(stderr, "error: failed to read a non-empty prompt list of at most 1 MiB: %s\n", params.prompt_list_path.c_str());
            return 1;
        }
        std::error_code ec;
        std::filesystem::create_directories(params.output_dir, ec);
        if (ec) {
            std::fprintf(stderr, "error: failed to create output directory: %s\n", params.output_dir.c_str());
            return 1;
        }
        std::set<std::string> stems;
        std::stringstream stream(list_data);
        std::string line;
        while (std::getline(stream, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                std::fprintf(stderr, "error: prompt list contains an empty line\n");
                return 1;
            }
            const std::string stem = std::filesystem::path(line).stem().string();
            if (stem.empty() || stems.count(stem) != 0) {
                std::fprintf(stderr, "error: prompt list has an empty or duplicate stem: %s\n", stem.c_str());
                return 1;
            }
            stems.insert(stem);
            jobs.push_back({line, (std::filesystem::path(params.output_dir)/(stem + ".bin")).string()});
        }
        if (jobs.empty()) {
            std::fprintf(stderr, "error: prompt list contains no prompts\n");
            return 1;
        }
    }

    backend_guard backend;

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = params.n_gpu_layers;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(params.model_path.c_str(), model_params), llama_model_free);
    if (!model) {
        std::fprintf(stderr, "error: unable to load model: %s\n", params.model_path.c_str());
        return 1;
    }

    for (const capture_job & job : jobs) {
        const int rc = capture_prompt(model.get(), params, job);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}

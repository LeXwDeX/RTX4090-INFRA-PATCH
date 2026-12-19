// Build a standalone quantized/pruned DFlash2 draft LM head GGUF from a target model's output.weight.
// Dynamically inspects GGUF metadata (no hardcoded offsets/dimensions), preserves all draft KV & tensors
// verbatim, appends quantized output.weight (+ optional i32 d2t mapping table), and audits row cosine
// similarity. Target model files are opened read-only and never modified.
//
// Build example (against a built llama.cpp tree):
//   g++ -O2 -std=c++17 -Wall -Wextra tools/make_dflash2_head.cpp -I/path/to/llama.cpp/ggml/include -L/opt/qwen4-llama/build-cuda/bin -Wl,-rpath,/opt/qwen4-llama/build-cuda/bin -lggml-base -lggml-cpu -o tools/make_dflash2_head

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const std::string & msg) {
    fprintf(stderr, "ERROR: %s\n", msg.c_str());
    exit(1);
}

static void usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s --target <target.gguf> --draft <draft.gguf> --out <out.gguf> [options]\n"
        "\n"
        "Options:\n"
        "  --target <path>        Target GGUF containing output.weight (read-only)\n"
        "  --draft  <path>        Base DFlash2 draft GGUF without output.weight (read-only)\n"
        "  --out    <path>        Output DFlash2 GGUF path (written atomically via .tmp)\n"
        "  --mode   <name>        Vocab mode: 148k (default, full ZH+EN+Code) | 147k | 98k | full | custom\n"
        "  --qtype  <type>        Draft head type: q4_0 (default) | q8_0 | q4_k | q3_k | q5_0 | q6_k\n"
        "  --head-count <N>       Keep leading tokens [0, N) when --mode custom\n"
        "  --special-start <N>    Keep trailing special tokens [N, n_vocab) when --mode custom (default: n_vocab)\n"
        "  --dry-run              Inspect target/draft metadata and exit without writing\n"
        "  -h, --help             Show this help\n",
        prog);
}

static ggml_type parse_qtype(const std::string & name) {
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    if (name == "q4_k") return GGML_TYPE_Q4_K;
    if (name == "q3_k") return GGML_TYPE_Q3_K;
    if (name == "q5_0") return GGML_TYPE_Q5_0;
    if (name == "q6_k") return GGML_TYPE_Q6_K;
    die("unknown --qtype: " + name);
    return GGML_TYPE_COUNT;
}

int main(int argc, char ** argv) {
    setbuf(stdout, nullptr);

    std::string target_path;
    std::string draft_path;
    std::string out_path;
    std::string mode  = "148k";
    std::string qname = "q4_0";
    int64_t custom_head = -1;
    int64_t custom_special_start = -1;
    bool dry_run = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char * opt) -> std::string {
            if (i + 1 >= argc) die(std::string("missing value for ") + opt);
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            return 0;
        } else if (arg == "--target") {
            target_path = need_val("--target");
        } else if (arg == "--draft") {
            draft_path = need_val("--draft");
        } else if (arg == "--out") {
            out_path = need_val("--out");
        } else if (arg == "--mode") {
            mode = need_val("--mode");
        } else if (arg == "--qtype") {
            qname = need_val("--qtype");
        } else if (arg == "--head-count") {
            custom_head = std::stoll(need_val("--head-count"));
        } else if (arg == "--special-start") {
            custom_special_start = std::stoll(need_val("--special-start"));
        } else if (arg == "--dry-run") {
            dry_run = true;
        } else {
            usage(argv[0]);
            die("unknown argument: " + arg);
        }
    }

    if (target_path.empty() || draft_path.empty() || (!dry_run && out_path.empty())) {
        usage(argv[0]);
        return 2;
    }

    const ggml_type qtype = parse_qtype(qname);

    // 1. Dynamically inspect target GGUF for output.weight metadata & exact byte offset
    struct ggml_context * tgt_mctx = nullptr;
    struct gguf_init_params tgt_gp = { /*no_alloc=*/true, &tgt_mctx };
    struct gguf_context * tgt_gguf = gguf_init_from_file(target_path.c_str(), tgt_gp);
    if (!tgt_gguf) die("failed to open target GGUF: " + target_path);

    const int64_t out_tid = gguf_find_tensor(tgt_gguf, "output.weight");
    if (out_tid < 0) {
        die("target GGUF does not contain tensor 'output.weight' (pass the shard that owns output.weight)");
    }
    const ggml_tensor * tgt_out = ggml_get_tensor(tgt_mctx, "output.weight");
    if (!tgt_out) die("missing ggml_tensor for output.weight");

    const int64_t n_embd   = tgt_out->ne[0];
    const int64_t n_vocab  = tgt_out->ne[1];
    const ggml_type src_type = tgt_out->type;
    const uint64_t tgt_data_off = (uint64_t)gguf_get_data_offset(tgt_gguf) +
                                  (uint64_t)gguf_get_tensor_offset(tgt_gguf, out_tid);
    const size_t src_row_bytes  = ggml_row_size(src_type, n_embd);
    const size_t src_total_bytes = src_row_bytes * (size_t)n_vocab;

    printf("Target output.weight: type=%s dims=[%lld, %lld] offset=%llu size=%.1f MiB\n",
           ggml_type_name(src_type), (long long)n_embd, (long long)n_vocab,
           (unsigned long long)tgt_data_off, src_total_bytes / 1048576.0);

    // Build selected row index table (d2t)
    std::vector<int32_t> keep;
    if (mode == "full") {
        keep.resize((size_t)n_vocab);
        for (int64_t i = 0; i < n_vocab; ++i) keep[(size_t)i] = (int32_t)i;
    } else if (mode == "148k" || mode == "147k" || mode == "98k") {
        const int64_t lead = (mode == "148k") ? 148480 : ((mode == "147k") ? 147456 : 98304);
        if (lead >= n_vocab) die("mode '" + mode + "' exceeds target n_vocab");
        // For Qwen4 248,320 vocab, 248044..248319 holds all 276 special/control tokens.
        const int64_t tail_start = (custom_special_start >= 0)
            ? custom_special_start
            : (n_vocab == 248320 ? 248044 : n_vocab);
        for (int64_t i = 0; i < lead; ++i) keep.push_back((int32_t)i);
        for (int64_t i = std::max(lead, tail_start); i < n_vocab; ++i) keep.push_back((int32_t)i);
    } else if (mode == "custom") {
        if (custom_head <= 0 || custom_head > n_vocab) {
            die("--mode custom requires 0 < --head-count <= n_vocab");
        }
        const int64_t tail_start = (custom_special_start >= 0) ? custom_special_start : n_vocab;
        if (tail_start < custom_head || tail_start > n_vocab) {
            die("--special-start must satisfy head-count <= special-start <= n_vocab");
        }
        for (int64_t i = 0; i < custom_head; ++i) keep.push_back((int32_t)i);
        for (int64_t i = tail_start; i < n_vocab; ++i) keep.push_back((int32_t)i);
    } else {
        die("unknown --mode: " + mode);
    }

    const int64_t n_draft = (int64_t)keep.size();
    const bool has_d2t = (n_draft != n_vocab);
    const size_t dst_row_bytes = ggml_row_size(qtype, n_embd);

    printf("Plan: mode=%s qtype=%s n_draft=%lld/%lld (%.1f%%) has_d2t=%d head_size=%.1f MiB\n",
           mode.c_str(), qname.c_str(), (long long)n_draft, (long long)n_vocab,
           100.0 * (double)n_draft / (double)n_vocab, (int)has_d2t,
           (dst_row_bytes * (size_t)n_draft) / 1048576.0);

    if (dry_run) {
        gguf_free(tgt_gguf);
        ggml_free(tgt_mctx);
        printf("DRY-RUN OK\n");
        return 0;
    }

    // 2. Read target output.weight raw bytes
    FILE * ft = fopen(target_path.c_str(), "rb");
    if (!ft) die("fopen target failed: " + target_path);
    if (fseeko(ft, (off_t)tgt_data_off, SEEK_SET) != 0) die("fseeko target output.weight failed");
    std::vector<uint8_t> tgt_raw(src_total_bytes);
    if (fread(tgt_raw.data(), 1, tgt_raw.size(), ft) != tgt_raw.size()) {
        die("fread target output.weight failed");
    }
    fclose(ft);

    // 3. Gather selected rows and quantize if needed
    std::vector<uint8_t> out_bytes(dst_row_bytes * (size_t)n_draft);
    if (qtype == src_type) {
        for (int64_t r = 0; r < n_draft; ++r) {
            memcpy(out_bytes.data() + (size_t)r * dst_row_bytes,
                   tgt_raw.data() + (size_t)keep[(size_t)r] * src_row_bytes,
                   src_row_bytes);
        }
        printf("Copied %lld rows verbatim as %s (%.1f MiB)\n",
               (long long)n_draft, qname.c_str(), out_bytes.size() / 1048576.0);
    } else {
        const auto * qt_src = ggml_get_type_traits(src_type);
        const auto * qt_dst = ggml_get_type_traits(qtype);
        if (!qt_src || !qt_src->to_float) die("source type lacks to_float dequantizer");
        if (!qt_dst || !qt_dst->to_float) die("dest type lacks to_float dequantizer");

        std::vector<float> f32_buf((size_t)n_draft * (size_t)n_embd);
        for (int64_t r = 0; r < n_draft; ++r) {
            const uint8_t * srow = tgt_raw.data() + (size_t)keep[(size_t)r] * src_row_bytes;
            float * drow = f32_buf.data() + (size_t)r * (size_t)n_embd;
            if (src_type == GGML_TYPE_F32) {
                memcpy(drow, srow, (size_t)n_embd * sizeof(float));
            } else {
                qt_src->to_float(srow, drow, n_embd);
            }
        }
        // Release raw target buffer before quantizing
        std::vector<uint8_t>().swap(tgt_raw);

        const size_t q_written = ggml_quantize_chunk(qtype, f32_buf.data(), out_bytes.data(), 0, n_draft, n_embd, nullptr);
        if (q_written != out_bytes.size()) {
            die("ggml_quantize_chunk size mismatch");
        }

        const int64_t n_audit = std::min<int64_t>(n_draft, 256);
        std::vector<float> rec((size_t)n_embd);
        double sum_cos = 0.0, min_cos = 1.0;
        for (int64_t r = 0; r < n_audit; ++r) {
            qt_dst->to_float(out_bytes.data() + (size_t)r * dst_row_bytes, rec.data(), n_embd);
            const float * orig = f32_buf.data() + (size_t)r * (size_t)n_embd;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int64_t c = 0; c < n_embd; ++c) {
                dot += (double)orig[c] * (double)rec[c];
                na  += (double)orig[c] * (double)orig[c];
                nb  += (double)rec[c]  * (double)rec[c];
            }
            const double cs = dot / (sqrt(na) * sqrt(nb) + 1e-12);
            sum_cos += cs;
            if (cs < min_cos) min_cos = cs;
        }
        printf("Quantized %s (%lld x %lld) -> %.1f MiB, cos_avg=%.5f cos_min=%.5f (first %lld rows)\n",
               qname.c_str(), (long long)n_embd, (long long)n_draft,
               out_bytes.size() / 1048576.0, sum_cos / (double)n_audit, min_cos, (long long)n_audit);
    }

    gguf_free(tgt_gguf);
    ggml_free(tgt_mctx);

    // 4. Load base draft GGUF meta + tensors
    struct ggml_context * gctx_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/false, &gctx_in };
    struct gguf_context * in_gguf = gguf_init_from_file(draft_path.c_str(), gp);
    if (!in_gguf) die("failed to open draft GGUF: " + draft_path);

    const int64_t n_t_in = gguf_get_n_tensors(in_gguf);
    printf("Draft input: %lld tensors, %lld kv\n",
           (long long)n_t_in, (long long)gguf_get_n_kv(in_gguf));

    struct gguf_context * out_gguf = gguf_init_empty();
    gguf_set_kv(out_gguf, in_gguf);

    struct ggml_init_params mp = { 16ULL * 1024 * 1024, nullptr, /*no_alloc=*/true };
    struct ggml_context * mctx = ggml_init(mp);
    std::vector<ggml_tensor *> out_tensors;
    std::vector<const void *>  out_data;
    std::vector<size_t>        out_sizes;

    for (int64_t i = 0; i < n_t_in; ++i) {
        const char * name = gguf_get_tensor_name(in_gguf, i);
        ggml_tensor * src = ggml_get_tensor(gctx_in, name);
        if (!src) die(std::string("missing tensor in draft GGUF: ") + name);
        if (strcmp(name, "output.weight") == 0 || strcmp(name, "d2t") == 0) {
            die(std::string("draft GGUF already contains ") + name + " (pass the unmodified base draft GGUF)");
        }
        ggml_tensor * t = ggml_dup_tensor(mctx, src);
        ggml_set_name(t, name);
        gguf_add_tensor(out_gguf, t);
        out_tensors.push_back(t);
        out_data.push_back(src->data);
        out_sizes.push_back(ggml_nbytes(src));
    }

    ggml_tensor * t_out = ggml_new_tensor_2d(mctx, qtype, n_embd, n_draft);
    ggml_set_name(t_out, "output.weight");
    gguf_add_tensor(out_gguf, t_out);
    out_tensors.push_back(t_out);
    out_data.push_back(out_bytes.data());
    out_sizes.push_back(out_bytes.size());

    if (has_d2t) {
        ggml_tensor * t_d2t = ggml_new_tensor_1d(mctx, GGML_TYPE_I32, n_draft);
        ggml_set_name(t_d2t, "d2t");
        gguf_add_tensor(out_gguf, t_d2t);
        out_tensors.push_back(t_d2t);
        out_data.push_back(keep.data());
        out_sizes.push_back(keep.size() * sizeof(int32_t));
    }

    // 5. Write metadata + aligned tensor payloads atomically via .tmp + rename
    const std::string tmp_path = out_path + ".tmp";
    FILE * fo = fopen(tmp_path.c_str(), "wb");
    if (!fo) die("fopen output tmp failed: " + tmp_path);
    if (!gguf_write_to_file_ptr(out_gguf, fo, /*only_meta=*/true)) {
        die("gguf_write_to_file_ptr failed");
    }
    const size_t align = gguf_get_alignment(out_gguf);
    const uint64_t data_base = (uint64_t)ftello(fo);
    std::vector<uint8_t> zeros(align, 0);

    for (size_t i = 0; i < out_tensors.size(); ++i) {
        const uint64_t want_off = data_base + (uint64_t)gguf_get_tensor_offset(out_gguf, (int64_t)i);
        const uint64_t cur = (uint64_t)ftello(fo);
        if (cur < want_off) {
            size_t pad = (size_t)(want_off - cur);
            while (pad > 0) {
                const size_t chunk = std::min(pad, zeros.size());
                if (fwrite(zeros.data(), 1, chunk, fo) != chunk) die("fwrite pad failed");
                pad -= chunk;
            }
        } else if (cur > want_off) {
            die("output cursor exceeded tensor offset");
        }
        if (fwrite(out_data[i], 1, out_sizes[i], fo) != out_sizes[i]) {
            die("fwrite tensor payload failed");
        }
    }

    const uint64_t end_pos = (uint64_t)ftello(fo);
    const uint64_t rem = end_pos % align;
    if (rem) {
        const size_t pad = (size_t)(align - rem);
        if (fwrite(zeros.data(), 1, pad, fo) != pad) die("fwrite tail pad failed");
    }
    const uint64_t final_bytes = (uint64_t)ftello(fo);
    fclose(fo);

    if (rename(tmp_path.c_str(), out_path.c_str()) != 0) die("rename output failed");
    printf("WROTE %s (%zu tensors, %.1f MiB)\n",
           out_path.c_str(), out_tensors.size(), final_bytes / 1048576.0);

    gguf_free(out_gguf);
    gguf_free(in_gguf);
    ggml_free(mctx);
    ggml_free(gctx_in);
    return 0;
}

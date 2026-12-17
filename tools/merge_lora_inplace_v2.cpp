#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <unistd.h>
#include <vector>

static void pread_all(int fd, void * buf, size_t n, off_t off) {
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, off + static_cast<off_t>(done));
        if (r <= 0) {
            std::fprintf(stderr, "pread failed at off=%lld done=%zu/%zu\n", (long long)off, done, n);
            std::exit(1);
        }
        done += static_cast<size_t>(r);
    }
}

static void pwrite_all(int fd, const void * buf, size_t n, off_t off) {
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = pwrite(fd, p + done, n - done, off + static_cast<off_t>(done));
        if (r <= 0) {
            std::fprintf(stderr, "pwrite failed at off=%lld done=%zu/%zu\n", (long long)off, done, n);
            std::exit(1);
        }
        done += static_cast<size_t>(r);
    }
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <model_inplace.gguf> <lora.gguf> <adapter_scale>\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * lora_path = argv[2];
    const float adapter_scale = std::strtof(argv[3], nullptr);

    struct ggml_context * ctx_model = nullptr;
    struct gguf_init_params mparams = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_model };
    struct gguf_context * gguf_model = gguf_init_from_file(model_path, mparams);
    if (!gguf_model || !ctx_model) {
        std::fprintf(stderr, "Failed to open model GGUF: %s\n", model_path);
        return 1;
    }

    struct ggml_context * ctx_lora = nullptr;
    struct gguf_init_params lparams = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_lora };
    struct gguf_context * gguf_lora = gguf_init_from_file(lora_path, lparams);
    if (!gguf_lora || !ctx_lora) {
        std::fprintf(stderr, "Failed to open LoRA GGUF: %s\n", lora_path);
        return 1;
    }

    int64_t alpha_key = gguf_find_key(gguf_lora, "adapter.lora.alpha");
    if (alpha_key < 0) {
        alpha_key = gguf_find_key(gguf_lora, "adapter.lora_alpha");
    }
    const float alpha = (alpha_key >= 0) ? gguf_get_val_f32(gguf_lora, alpha_key) : 0.0f;
    const size_t data_off = gguf_get_data_offset(gguf_model);
    const int64_t n_model_tensors = gguf_get_n_tensors(gguf_model);
    const int64_t n_lora_tensors = gguf_get_n_tensors(gguf_lora);

    std::printf("Model tensors: %lld, LoRA tensors: %lld, adapter_scale=%.4f, lora_alpha=%.4f\n",
                (long long)n_model_tensors, (long long)n_lora_tensors, adapter_scale, alpha);

    int fd = open(model_path, O_RDWR);
    if (fd < 0) {
        std::perror("open model_path O_RDWR");
        return 1;
    }

    int64_t n_merged = 0;
    double worst_snr = 999.0;
    double sum_delta_rel = 0.0;

    for (int64_t tid = 0; tid < n_model_tensors; ++tid) {
        const char * tname = gguf_get_tensor_name(gguf_model, tid);
        std::string name(tname);
        struct ggml_tensor * ta = ggml_get_tensor(ctx_lora, (name + ".lora_a").c_str());
        struct ggml_tensor * tb = ggml_get_tensor(ctx_lora, (name + ".lora_b").c_str());
        if (!ta && !tb) continue;
        if (!ta || !tb) {
            std::fprintf(stderr, "ERROR: partial LoRA pair for %s\n", tname);
            return 1;
        }
        const struct ggml_type_traits * ta_traits = ggml_get_type_traits(ta->type);
        const struct ggml_type_traits * tb_traits = ggml_get_type_traits(tb->type);
        if ((ta->type != GGML_TYPE_F32 && !ta_traits->to_float) ||
            (tb->type != GGML_TYPE_F32 && !tb_traits->to_float)) {
            std::fprintf(stderr, "ERROR: unsupported LoRA tensor dtype (%s, %s) for %s\n",
                         ggml_type_name(ta->type), ggml_type_name(tb->type), tname);
            return 1;
        }

        struct ggml_tensor * w = ggml_get_tensor(ctx_model, tname);
        if (!w) {
            std::fprintf(stderr, "ERROR: tensor %s missing in ctx_model\n", tname);
            return 1;
        }
        const struct ggml_type_traits * traits = ggml_get_type_traits(w->type);
        if (!traits->to_float || !traits->from_float_ref) {
            std::fprintf(stderr, "ERROR: unsupported tensor type %s for %s\n", ggml_type_name(w->type), tname);
            return 1;
        }

        const int64_t ne0 = w->ne[0];
        const int64_t ne1 = w->ne[1];
        const int64_t ne2 = w->ne[2];
        const int64_t ne3 = w->ne[3];
        assert(ne3 == 1);

        const size_t row_bytes = ggml_row_size(w->type, ne0);
        const size_t total_bytes = row_bytes * static_cast<size_t>(ne1) * static_cast<size_t>(ne2);
        const size_t gguf_bytes = gguf_get_tensor_size(gguf_model, tid);
        if (total_bytes != gguf_bytes) {
            std::fprintf(stderr, "ERROR: byte mismatch for %s: calc=%zu gguf=%zu\n", tname, total_bytes, gguf_bytes);
            return 1;
        }

        const bool is_tok_embd = (name.rfind("token_embd", 0) == 0);
        const int64_t r = tb->ne[0];
        const float scale = (alpha != 0.0f) ? (adapter_scale * alpha / static_cast<float>(r)) : adapter_scale;

        if (is_tok_embd) {
            if (ta->ne[0] != r || ta->ne[1] != ne1 || tb->ne[0] != r || tb->ne[1] != ne0 || ne2 != 1) {
                std::fprintf(stderr, "ERROR: token_embd shape mismatch\n");
                return 1;
            }
        } else {
            if (ta->ne[0] != ne0 || ta->ne[1] != r || ta->ne[2] != ne2 ||
                tb->ne[0] != r   || tb->ne[1] != ne1 || tb->ne[2] != ne2) {
                std::fprintf(stderr, "ERROR: shape mismatch for %s: W=[%lld,%lld,%lld] A=[%lld,%lld,%lld] B=[%lld,%lld,%lld]\n",
                             tname, (long long)ne0, (long long)ne1, (long long)ne2,
                             (long long)ta->ne[0], (long long)ta->ne[1], (long long)ta->ne[2],
                             (long long)tb->ne[0], (long long)tb->ne[1], (long long)tb->ne[2]);
                return 1;
            }
        }

        std::vector<uint8_t> raw(total_bytes);
        const off_t file_off = static_cast<off_t>(data_off + gguf_get_tensor_offset(gguf_model, tid));
        pread_all(fd, raw.data(), total_bytes, file_off);

        std::vector<float> A_vec, B_vec;
        const float * A = nullptr;
        const float * B = nullptr;
        if (ta->type == GGML_TYPE_F32) {
            A = static_cast<const float *>(ta->data);
        } else {
            const int64_t n_a = ggml_nelements(ta);
            A_vec.resize(static_cast<size_t>(n_a));
            ta_traits->to_float(ta->data, A_vec.data(), n_a);
            A = A_vec.data();
        }
        if (tb->type == GGML_TYPE_F32) {
            B = static_cast<const float *>(tb->data);
        } else {
            const int64_t n_b = ggml_nelements(tb);
            B_vec.resize(static_cast<size_t>(n_b));
            tb_traits->to_float(tb->data, B_vec.data(), n_b);
            B = B_vec.data();
        }

        double sum_w2 = 0.0;
        double sum_d2 = 0.0;
        double sum_e2 = 0.0;
        int bad_fp = 0;
        const int64_t total_rows = ne1 * ne2;

        #pragma omp parallel reduction(+:sum_w2,sum_d2,sum_e2,bad_fp)
        {
            std::vector<float> row_f32(ne0);
            std::vector<float> row_chk(ne0);

            #pragma omp for schedule(static)
            for (int64_t row_idx = 0; row_idx < total_rows; ++row_idx) {
                const int64_t e = row_idx / ne1;
                const int64_t j = row_idx % ne1;
                uint8_t * row_ptr = raw.data() + static_cast<size_t>(row_idx) * row_bytes;

                traits->to_float(row_ptr, row_f32.data(), ne0);

                double lw2 = 0.0, ld2 = 0.0, le2 = 0.0;
                if (is_tok_embd) {
                    const float * a_row = A + j * r;
                    for (int64_t i = 0; i < ne0; ++i) {
                        float acc = 0.0f;
                        const float * b_row = B + i * r;
                        for (int64_t k = 0; k < r; ++k) acc += b_row[k] * a_row[k];
                        const float d = scale * acc;
                        const float w0 = row_f32[i];
                        const float w1 = w0 + d;
                        if (!std::isfinite(w1)) bad_fp++;
                        lw2 += (double)w1 * (double)w1;
                        ld2 += (double)d * (double)d;
                        row_f32[i] = w1;
                    }
                } else {
                    const float * b_row = B + (e * ne1 + j) * r;
                    for (int64_t i = 0; i < ne0; ++i) {
                        float acc = 0.0f;
                        for (int64_t k = 0; k < r; ++k) {
                            acc += b_row[k] * A[(e * r + k) * ne0 + i];
                        }
                        const float d = scale * acc;
                        const float w0 = row_f32[i];
                        const float w1 = w0 + d;
                        if (!std::isfinite(w1)) bad_fp++;
                        lw2 += (double)w1 * (double)w1;
                        ld2 += (double)d * (double)d;
                        row_f32[i] = w1;
                    }
                }

                traits->from_float_ref(row_f32.data(), row_ptr, ne0);
                traits->to_float(row_ptr, row_chk.data(), ne0);
                for (int64_t i = 0; i < ne0; ++i) {
                    const double diff = (double)row_chk[i] - (double)row_f32[i];
                    le2 += diff * diff;
                }
                sum_w2 += lw2;
                sum_d2 += ld2;
                sum_e2 += le2;
            }
        }

        if (bad_fp > 0) {
            std::fprintf(stderr, "ERROR: %d non-finite floats in %s\n", bad_fp, tname);
            return 1;
        }

        pwrite_all(fd, raw.data(), total_bytes, file_off);

        const double rel_delta = (sum_w2 > 0.0) ? std::sqrt(sum_d2 / sum_w2) : 0.0;
        const double snr_db = (sum_e2 > 0.0) ? 10.0 * std::log10(sum_w2 / sum_e2) : 999.0;
        if (snr_db < worst_snr) worst_snr = snr_db;
        sum_delta_rel += rel_delta;
        n_merged++;

        if (n_merged <= 8 || n_merged % 20 == 0 || is_tok_embd || name.find("ple_value") != std::string::npos) {
            std::printf("[%3lld] %-32s %-4s [%lld,%lld,%lld] rel_delta=%.5f roundtrip_SNR=%.2f dB\n",
                        (long long)n_merged, tname, ggml_type_name(w->type),
                        (long long)ne0, (long long)ne1, (long long)ne2, rel_delta, snr_db);
        }
    }

    fsync(fd);
    close(fd);

    if (n_merged * 2 != n_lora_tensors) {
        std::fprintf(stderr, "ERROR: merged %lld pairs != expected %lld/2 LoRA tensors!\n",
                     (long long)n_merged, (long long)n_lora_tensors);
        return 1;
    }

    std::printf("SUCCESS: merged %lld/%lld LoRA sites cleanly. mean_rel_delta=%.5f worst_roundtrip_SNR=%.2f dB\n",
                (long long)n_merged, (long long)(n_lora_tensors / 2), sum_delta_rel / n_merged, worst_snr);

    gguf_free(gguf_lora);
    ggml_free(ctx_lora);
    gguf_free(gguf_model);
    ggml_free(ctx_model);
    return 0;
}

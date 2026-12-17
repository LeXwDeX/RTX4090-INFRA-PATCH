// Selective BF16 -> Q8_0 GGUF repacker using libggml-base exact quantization.
// Preserves all KV metadata and all untouched tensors bit-for-bit verbatim.
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <string>
#include <thread>
#include <vector>

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t in_type = 0;
    uint32_t out_type = 0;
    uint64_t in_offset = 0;
    uint64_t out_offset = 0;
    uint64_t in_nbytes = 0;
    uint64_t out_nbytes = 0;
    bool convert = false;
};

static void read_exact(FILE * f, void * dst, size_t n) {
    if (n && fread(dst, 1, n, f) != n) {
        fprintf(stderr, "ERROR: unexpected EOF reading %zu bytes\n", n);
        exit(1);
    }
}
static void write_exact(FILE * f, const void * src, size_t n) {
    if (n && fwrite(src, 1, n, f) != n) {
        fprintf(stderr, "ERROR: failed writing %zu bytes\n", n);
        exit(1);
    }
}

template <typename T>
static T read_pod(FILE * f) {
    T v{};
    read_exact(f, &v, sizeof(T));
    return v;
}
template <typename T>
static void write_pod(FILE * f, T v) {
    write_exact(f, &v, sizeof(T));
}

static std::string read_gguf_str(FILE * f) {
    uint64_t len = read_pod<uint64_t>(f);
    std::string s(len, 0);
    if (len) read_exact(f, s.data(), len);
    return s;
}
static void write_gguf_str(FILE * f, const std::string & s) {
    uint64_t len = s.size();
    write_pod(f, len);
    if (len) write_exact(f, s.data(), len);
}

static void skip_gguf_val(FILE * f, uint32_t vtype, uint64_t * out_u32 = nullptr) {
    switch (vtype) {
        case 0: case 1: case 7: fseeko(f, 1, SEEK_CUR); break;
        case 2: case 3: fseeko(f, 2, SEEK_CUR); break;
        case 4: {
            uint32_t v = read_pod<uint32_t>(f);
            if (out_u32) *out_u32 = v;
            break;
        }
        case 5: case 6: fseeko(f, 4, SEEK_CUR); break;
        case 10: case 11: case 12: fseeko(f, 8, SEEK_CUR); break;
        case 8: {
            uint64_t len = read_pod<uint64_t>(f);
            fseeko(f, (off_t)len, SEEK_CUR);
            break;
        }
        case 9: {
            uint32_t et = read_pod<uint32_t>(f);
            uint64_t ln = read_pod<uint64_t>(f);
            if (et == 0 || et == 1 || et == 7) fseeko(f, (off_t)ln, SEEK_CUR);
            else if (et == 2 || et == 3) fseeko(f, (off_t)(2 * ln), SEEK_CUR);
            else if (et == 4 || et == 5 || et == 6) fseeko(f, (off_t)(4 * ln), SEEK_CUR);
            else if (et == 10 || et == 11 || et == 12) fseeko(f, (off_t)(8 * ln), SEEK_CUR);
            else for (uint64_t i = 0; i < ln; ++i) skip_gguf_val(f, et);
            break;
        }
        default:
            fprintf(stderr, "ERROR: unknown GGUF value type %u\n", vtype);
            exit(1);
    }
}

static uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) / a * a;
}

static uint64_t calc_nbytes(uint32_t ttype, const std::vector<uint64_t> & dims) {
    if (dims.empty()) return 0;
    uint64_t nrows = 1;
    for (size_t i = 1; i < dims.size(); ++i) nrows *= dims[i];
    return (uint64_t)ggml_row_size((ggml_type)ttype, (int64_t)dims[0]) * nrows;
}

int main(int argc, char ** argv) {
    std::string in_path, out_path;
    std::vector<std::regex> include_patterns;
    std::vector<std::regex> exclude_patterns;
    int n_threads = 4;
    bool dry_run = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-i" && i + 1 < argc) in_path = argv[++i];
        else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--include" && i + 1 < argc) include_patterns.emplace_back(argv[++i]);
        else if (a == "--exclude" && i + 1 < argc) exclude_patterns.emplace_back(argv[++i]);
        else if (a == "-t" && i + 1 < argc) n_threads = std::max(1, atoi(argv[++i]));
        else if (a == "--dry-run") dry_run = true;
        else {
            fprintf(stderr, "Usage: %s -i in.gguf [-o out.gguf] --include REGEX [--exclude REGEX] [-t 4] [--dry-run]\n", argv[0]);
            return 1;
        }
    }
    if (in_path.empty() || (!dry_run && out_path.empty()) || include_patterns.empty()) {
        fprintf(stderr, "Missing required args (-i, -o or --dry-run, --include)\n");
        return 1;
    }

    FILE * fin = fopen(in_path.c_str(), "rb");
    if (!fin) { perror("fopen input"); return 1; }
    fseeko(fin, 0, SEEK_END);
    uint64_t in_file_size = (uint64_t)ftello(fin);
    fseeko(fin, 0, SEEK_SET);

    char magic[4];
    read_exact(fin, magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) { fprintf(stderr, "Not a GGUF file\n"); return 1; }
    uint32_t ver = read_pod<uint32_t>(fin);
    uint64_t n_tensors = read_pod<uint64_t>(fin);
    uint64_t n_kv = read_pod<uint64_t>(fin);
    if (ver != 3) { fprintf(stderr, "Expected GGUF v3, got %u\n", ver); return 1; }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_gguf_str(fin);
        uint32_t vt = read_pod<uint32_t>(fin);
        uint64_t tmp = 0;
        if (key == "general.alignment" && vt == 4) {
            skip_gguf_val(fin, vt, &tmp);
            alignment = tmp;
        } else {
            skip_gguf_val(fin, vt);
        }
    }
    uint64_t kv_end_pos = (uint64_t)ftello(fin);

    std::vector<TensorInfo> tensors(n_tensors);
    uint64_t conv_cnt = 0, conv_in_bytes = 0, conv_out_bytes = 0;
    uint64_t kept_bf16_cnt = 0, kept_bf16_bytes = 0;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto & t = tensors[i];
        t.name = read_gguf_str(fin);
        uint32_t nd = read_pod<uint32_t>(fin);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = read_pod<uint64_t>(fin);
        t.in_type = read_pod<uint32_t>(fin);
        t.in_offset = read_pod<uint64_t>(fin);
        t.in_nbytes = calc_nbytes(t.in_type, t.dims);

        bool match_inc = false;
        for (const auto & r : include_patterns) if (std::regex_search(t.name, r)) { match_inc = true; break; }
        bool match_exc = false;
        for (const auto & r : exclude_patterns) if (std::regex_search(t.name, r)) { match_exc = true; break; }

        if (t.in_type == GGML_TYPE_BF16 && match_inc && !match_exc) {
            if (t.dims.empty() || (t.dims[0] % 32) != 0) {
                fprintf(stderr, "ERROR: tensor %s dim0=%llu not divisible by 32\n",
                        t.name.c_str(), (unsigned long long)(t.dims.empty() ? 0 : t.dims[0]));
                return 1;
            }
            t.convert = true;
            t.out_type = GGML_TYPE_Q8_0;
            t.out_nbytes = calc_nbytes(GGML_TYPE_Q8_0, t.dims);
            conv_cnt++;
            conv_in_bytes += t.in_nbytes;
            conv_out_bytes += t.out_nbytes;
        } else {
            t.convert = false;
            t.out_type = t.in_type;
            t.out_nbytes = t.in_nbytes;
            if (t.in_type == GGML_TYPE_BF16) {
                kept_bf16_cnt++;
                kept_bf16_bytes += t.in_nbytes;
            }
        }
    }
    uint64_t in_table_end = (uint64_t)ftello(fin);
    uint64_t in_data_start = align_up(in_table_end, alignment);

    // Validate input tensor bounds (non-overlapping, within file)
    std::vector<size_t> order(n_tensors);
    for (size_t i = 0; i < n_tensors; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tensors[a].in_offset < tensors[b].in_offset; });
    for (size_t k = 0; k < n_tensors; ++k) {
        const auto & cur = tensors[order[k]];
        if (in_data_start + cur.in_offset + cur.in_nbytes > in_file_size) {
            fprintf(stderr, "ERROR: tensor %s exceeds EOF\n", cur.name.c_str());
            return 1;
        }
        if (k + 1 < n_tensors) {
            const auto & nxt = tensors[order[k + 1]];
            if (cur.in_offset + cur.in_nbytes > nxt.in_offset) {
                fprintf(stderr, "ERROR: tensor %s overlaps %s\n", cur.name.c_str(), nxt.name.c_str());
                return 1;
            }
        }
    }

    // Compute output offsets in original data order
    uint64_t cur_off = 0;
    for (size_t idx : order) {
        cur_off = align_up(cur_off, alignment);
        tensors[idx].out_offset = cur_off;
        cur_off += tensors[idx].out_nbytes;
    }
    uint64_t out_data_size = align_up(cur_off, alignment);

    printf("GGUF v%u | tensors=%llu | kv=%llu | alignment=%llu | kv_bytes=%llu | in_data_start=%llu\n",
           ver, (unsigned long long)n_tensors, (unsigned long long)n_kv,
           (unsigned long long)alignment, (unsigned long long)kv_end_pos, (unsigned long long)in_data_start);
    printf("Convert BF16->Q8_0: %llu tensors | %.2f MiB -> %.2f MiB (save %.2f MiB)\n",
           (unsigned long long)conv_cnt, conv_in_bytes / 1048576.0, conv_out_bytes / 1048576.0,
           (conv_in_bytes - conv_out_bytes) / 1048576.0);
    printf("Kept in BF16:       %llu tensors | %.2f MiB\n",
           (unsigned long long)kept_bf16_cnt, kept_bf16_bytes / 1048576.0);
    printf("Input file size:    %.2f GiB | Expected output size: %.2f GiB\n",
           in_file_size / (1024.0 * 1024.0 * 1024.0),
           (in_data_start + out_data_size) / (1024.0 * 1024.0 * 1024.0));

    if (dry_run) {
        printf("\n[DRY RUN] Sample converted tensors (first 20):\n");
        int shown = 0;
        for (const auto & t : tensors) {
            if (t.convert && shown++ < 20) {
                printf("  CONVERT %-42s %.2f -> %.2f MiB\n", t.name.c_str(), t.in_nbytes / 1048576.0, t.out_nbytes / 1048576.0);
            }
        }
        printf("[DRY RUN] Kept BF16 tensors (non-blk.40):\n");
        for (const auto & t : tensors) {
            if (!t.convert && t.in_type == GGML_TYPE_BF16 && t.name.rfind("blk.40.", 0) != 0) {
                printf("  KEEP    %-42s %.2f MiB\n", t.name.c_str(), t.in_nbytes / 1048576.0);
            }
        }
        fclose(fin);
        return 0;
    }

    FILE * fout = fopen(out_path.c_str(), "wb");
    if (!fout) { perror("fopen output"); fclose(fin); return 1; }

    // 1. Copy header + KV metadata verbatim
    std::vector<uint8_t> hdr(kv_end_pos);
    fseeko(fin, 0, SEEK_SET);
    read_exact(fin, hdr.data(), kv_end_pos);
    write_exact(fout, hdr.data(), kv_end_pos);

    // 2. Write updated tensor info table (same entry order as input)
    for (const auto & t : tensors) {
        write_gguf_str(fout, t.name);
        write_pod<uint32_t>(fout, (uint32_t)t.dims.size());
        for (uint64_t d : t.dims) write_pod<uint64_t>(fout, d);
        write_pod<uint32_t>(fout, t.out_type);
        write_pod<uint64_t>(fout, t.out_offset);
    }
    uint64_t out_table_end = (uint64_t)ftello(fout);
    uint64_t out_data_start = align_up(out_table_end, alignment);
    if (out_data_start > out_table_end) {
        std::vector<uint8_t> zeros(out_data_start - out_table_end, 0);
        write_exact(fout, zeros.data(), zeros.size());
    }

    // 3. Stream tensor data in offset order, converting selected BF16 -> Q8_0 with SNR audit
    const auto * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<uint8_t> copy_buf(16 * 1024 * 1024);
    double min_sqnr = 1e9, min_cos = 1.0, worst_max_err = 0.0;
    std::string worst_sqnr_name;
    uint64_t done_conv = 0;

    for (size_t idx : order) {
        const auto & t = tensors[idx];
        uint64_t cur_pos = (uint64_t)ftello(fout);
        uint64_t target_pos = out_data_start + t.out_offset;
        if (target_pos < cur_pos) { fprintf(stderr, "ERROR: non-monotonic offset\n"); return 1; }
        if (target_pos > cur_pos) {
            std::vector<uint8_t> pad(target_pos - cur_pos, 0);
            write_exact(fout, pad.data(), pad.size());
        }

        fseeko(fin, (off_t)(in_data_start + t.in_offset), SEEK_SET);
        if (!t.convert) {
            uint64_t rem = t.in_nbytes;
            while (rem > 0) {
                size_t chunk = (size_t)std::min<uint64_t>(rem, copy_buf.size());
                read_exact(fin, copy_buf.data(), chunk);
                write_exact(fout, copy_buf.data(), chunk);
                rem -= chunk;
            }
        } else {
            int64_t ne0 = (int64_t)t.dims[0];
            int64_t nrows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) nrows *= (int64_t)t.dims[d];
            std::vector<ggml_bf16_t> in_bf16((size_t)ne0 * nrows);
            read_exact(fin, in_bf16.data(), t.in_nbytes);
            std::vector<uint8_t> out_q8(t.out_nbytes);
            size_t row_bytes_q8 = (size_t)ggml_row_size(GGML_TYPE_Q8_0, ne0);

            struct Metrics { double x2 = 0, e2 = 0, dot = 0, xh2 = 0, maxe = 0; };
            int nt = std::min<int>(n_threads, (int)nrows);
            std::vector<Metrics> ms(nt);
            std::vector<std::thread> workers;
            for (int tid = 0; tid < nt; ++tid) {
                int64_t r0 = nrows * tid / nt;
                int64_t r1 = nrows * (tid + 1) / nt;
                workers.emplace_back([&, tid, r0, r1]() {
                    std::vector<float> row_f32(ne0);
                    std::vector<float> row_deq(ne0);
                    Metrics m{};
                    for (int64_t r = r0; r < r1; ++r) {
                        ggml_bf16_to_fp32_row(in_bf16.data() + r * ne0, row_f32.data(), ne0);
                        uint8_t * dst_row = out_q8.data() + r * row_bytes_q8;
                        ggml_quantize_chunk(GGML_TYPE_Q8_0, row_f32.data(), dst_row, 0, 1, ne0, nullptr);
                        q8_traits->to_float(dst_row, row_deq.data(), ne0);
                        for (int64_t j = 0; j < ne0; ++j) {
                            double a = row_f32[j], b = row_deq[j], d = a - b;
                            m.x2 += a * a;
                            m.e2 += d * d;
                            m.dot += a * b;
                            m.xh2 += b * b;
                            double ad = std::abs(d);
                            if (ad > m.maxe) m.maxe = ad;
                        }
                    }
                    ms[tid] = m;
                });
            }
            for (auto & w : workers) w.join();

            Metrics tot{};
            for (const auto & m : ms) {
                tot.x2 += m.x2; tot.e2 += m.e2; tot.dot += m.dot; tot.xh2 += m.xh2;
                if (m.maxe > tot.maxe) tot.maxe = m.maxe;
            }
            double sqnr = 10.0 * std::log10((tot.x2 + 1e-30) / (tot.e2 + 1e-30));
            double cos_sim = tot.dot / (std::sqrt(tot.x2 * tot.xh2) + 1e-30);
            if (sqnr < min_sqnr) { min_sqnr = sqnr; worst_sqnr_name = t.name; }
            if (cos_sim < min_cos) min_cos = cos_sim;
            if (tot.maxe > worst_max_err) worst_max_err = tot.maxe;

            write_exact(fout, out_q8.data(), t.out_nbytes);
            done_conv++;
            if (done_conv <= 5 || done_conv % 25 == 0 || done_conv == conv_cnt) {
                printf("  [%3llu/%3llu] %-38s SQNR=%5.2f dB cos=%.7f maxErr=%.5f\n",
                       (unsigned long long)done_conv, (unsigned long long)conv_cnt,
                       t.name.c_str(), sqnr, cos_sim, tot.maxe);
                fflush(stdout);
            }
        }
    }

    // Pad EOF to alignment
    uint64_t final_pos = (uint64_t)ftello(fout);
    uint64_t padded_end = align_up(final_pos, alignment);
    if (padded_end > final_pos) {
        std::vector<uint8_t> pad(padded_end - final_pos, 0);
        write_exact(fout, pad.data(), pad.size());
    }
    fclose(fout);
    fclose(fin);

    printf("\nDONE! Output size: %.2f GiB | Worst SQNR: %.2f dB (%s) | Min Cosine: %.7f | Max Abs Err: %.6f\n",
           padded_end / (1024.0 * 1024.0 * 1024.0), min_sqnr, worst_sqnr_name.c_str(), min_cos, worst_max_err);
    return 0;
}

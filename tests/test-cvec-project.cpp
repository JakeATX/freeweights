#include "llama.h"
#include "llama-adapter.h"
#include "decensor.h"
#include "common.h"
#include "arg.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        g_failures++; \
    } \
} while (0)

static double dot_f32(const float * a, const float * b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += (double) a[i] * (double) b[i];
    }
    return s;
}

static void run_project_backend_case(
        ggml_backend_t backend,
        const char * backend_name,
        int n_embd,
        int n_dir,
        int ne1,
        int ne2,
        enum llama_cvec_mode mode,
        float scale) {
    std::mt19937 rng(42 + n_dir * 13 + ne1 * 7 + ne2 * 3 + (int) mode * 101);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build raw (non-orthogonal) directions and orthonormalize via production helper
    std::vector<float> raw_d((size_t) n_embd * n_dir);
    for (float & v : raw_d) {
        v = nd(rng);
    }

    std::vector<float> ortho_d((size_t) n_embd * n_dir);
    std::vector<float> ortho_dt((size_t) n_embd * n_dir);
    int32_t n_valid = llama_adapter_cvec::orthonormalize_layer(
            raw_d.data(), n_embd, n_dir, scale, ortho_d.data(), ortho_dt.data());
    CHECK(n_valid == n_dir, "orthonormalize_layer valid direction count mismatch");

    // Verify orthonormal basis
    for (int j = 0; j < n_dir; ++j) {
        for (int p = 0; p < n_dir; ++p) {
            double dp = dot_f32(ortho_d.data() + (size_t) j * n_embd,
                                ortho_d.data() + (size_t) p * n_embd, n_embd);
            double expected = (j == p) ? 1.0 : 0.0;
            CHECK(std::fabs(dp - expected) < 1e-5, "basis not orthonormal");
        }
    }

    const int n_rows = ne1 * ne2;
    std::vector<float> x_in((size_t) n_embd * n_rows);
    for (int r = 0; r < n_rows; ++r) {
        float * row = x_in.data() + (size_t) r * n_embd;
        for (int i = 0; i < n_embd; ++i) {
            row[i] = nd(rng);
        }
        // Make row 0 strictly orthogonal to all d_j
        if (r == 0) {
            for (int j = 0; j < n_dir; ++j) {
                double dp = dot_f32(row, ortho_d.data() + (size_t) j * n_embd, n_embd);
                for (int i = 0; i < n_embd; ++i) {
                    row[i] -= (float) (dp * ortho_d[(size_t) j * n_embd + i]);
                }
            }
        } else if (r == 1) {
            // Make row 1 strictly negative along every d_j (orthogonal component + negative projections)
            for (int j = 0; j < n_dir; ++j) {
                double dp = dot_f32(row, ortho_d.data() + (size_t) j * n_embd, n_embd);
                double delta = (-2.5 - dp);
                for (int i = 0; i < n_embd; ++i) {
                    row[i] += (float) (delta * ortho_d[(size_t) j * n_embd + i]);
                }
            }
        } else if (r == 2) {
            // Make row 2 mixed signs: (+3.0, -2.0, +1.5, ...)
            for (int j = 0; j < n_dir; ++j) {
                double dp = dot_f32(row, ortho_d.data() + (size_t) j * n_embd, n_embd);
                double target = (j % 2 == 0) ? (3.0 - 0.5 * j) : (-2.0 - 0.5 * j);
                double delta = target - dp;
                for (int i = 0; i < n_embd; ++i) {
                    row[i] += (float) (delta * ortho_d[(size_t) j * n_embd + i]);
                }
            }
        }
    }

    // Build and execute GGML graph on target backend
    const size_t ctx_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
    ggml_init_params gp = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_x = (ne2 > 1)
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, ne1, ne2)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, ne1);
    ggml_tensor * t_d  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_dir);
    ggml_tensor * t_dt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_dir, n_embd);

    ggml_tensor * t_out = llama_adapter_cvec::build_project_graph(ctx, t_x, t_d, t_dt, mode);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");

    ggml_backend_tensor_set(t_x,  x_in.data(),     0, x_in.size()     * sizeof(float));
    ggml_backend_tensor_set(t_d,  ortho_d.data(),  0, ortho_d.size()  * sizeof(float));
    ggml_backend_tensor_set(t_dt, ortho_dt.data(), 0, ortho_dt.size() * sizeof(float));

    ggml_status st = ggml_backend_graph_compute(backend, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute failed");

    std::vector<float> y_out(x_in.size());
    ggml_backend_tensor_get(t_out, y_out.data(), 0, y_out.size() * sizeof(float));

    // Compare against exact FP64 reference
    double max_err = 0.0;
    double max_orth_err = 0.0;
    double max_proj_resid = 0.0;
    double max_neg_err = 0.0;

    for (int r = 0; r < n_rows; ++r) {
        const float * xr = x_in.data()  + (size_t) r * n_embd;
        const float * yr = y_out.data() + (size_t) r * n_embd;

        std::vector<double> ref(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            ref[i] = xr[i];
        }
        for (int j = 0; j < n_dir; ++j) {
            const float * dj = ortho_d.data() + (size_t) j * n_embd;
            double dp = dot_f32(xr, dj, n_embd);
            double coeff = (mode == LLAMA_CVEC_MODE_PROJECT_POS) ? std::max(0.0, dp) : dp;
            for (int i = 0; i < n_embd; ++i) {
                ref[i] -= (double) scale * coeff * (double) dj[i];
            }
        }

        for (int i = 0; i < n_embd; ++i) {
            double err = std::fabs((double) yr[i] - ref[i]);
            if (err > max_err) max_err = err;
            if (r == 0) {
                double oe = std::fabs((double) yr[i] - (double) xr[i]);
                if (oe > max_orth_err) max_orth_err = oe;
            }
            if (r == 1 && mode == LLAMA_CVEC_MODE_PROJECT_POS) {
                double ne = std::fabs((double) yr[i] - (double) xr[i]);
                if (ne > max_neg_err) max_neg_err = ne;
            }
        }

        if (scale == 1.0f) {
            for (int j = 0; j < n_dir; ++j) {
                const float * dj = ortho_d.data() + (size_t) j * n_embd;
                double dp_in  = dot_f32(xr, dj, n_embd);
                double dp_out = dot_f32(yr, dj, n_embd);
                if (mode == LLAMA_CVEC_MODE_PROJECT || dp_in > 0.0) {
                    if (std::fabs(dp_out) > max_proj_resid) max_proj_resid = std::fabs(dp_out);
                }
            }
        }
    }

    const bool use_tf32_tol = (std::strcmp(backend_name, "CUDA") == 0) && (n_rows >= 4);
    // ggml-cuda enables CUBLAS_TF32_TENSOR_OP_MATH (10-bit mantissa) for batched F32 mul_mat (n_rows >= 4),
    // which yields max_err ~ 1.1e-4..3.1e-4 and proj_resid up to ~9.3e-4 for k=3; CPU and n_rows < 4 use full FP32.
    const double err_tol   = use_tf32_tol ? 1e-3 : 1e-4;
    const double orth_tol  = use_tf32_tol ? 1e-3 : 1e-4;
    const double resid_tol = use_tf32_tol ? 2e-3 : 1e-4;

    if (max_err >= err_tol || max_orth_err >= orth_tol || (scale == 1.0f && max_proj_resid >= resid_tol) || max_neg_err >= 1e-5) {
        std::fprintf(stderr,
            "[FAIL] backend=%s n_embd=%d k=%d shape=[%d,%d,%d] mode=%d scale=%.2f: "
            "max_err=%.3e orth_err=%.3e proj_resid=%.3e neg_err=%.3e\n",
            backend_name, n_embd, n_dir, n_embd, ne1, ne2, (int) mode, scale,
            max_err, max_orth_err, max_proj_resid, max_neg_err);
        g_failures++;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static bool write_test_cvec_gguf(const std::string & path, int n_embd, int n_dir, int n_layers, float fill_base) {
    struct gguf_context * gctx = gguf_init_empty();
    if (!gctx) return false;

    const size_t ctx_size = ggml_tensor_overhead() * (size_t) (n_layers + 4) +
                            (size_t) n_layers * n_embd * n_dir * sizeof(float) + 4096;
    ggml_init_params gp = { ctx_size, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    for (int il = 1; il <= n_layers; ++il) {
        ggml_tensor * t = (n_dir == 1)
            ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_dir);
        ggml_format_name(t, "direction.%d", il);
        float * p = (float *) t->data;
        for (int j = 0; j < n_dir; ++j) {
            for (int i = 0; i < n_embd; ++i) {
                p[(size_t) j * n_embd + i] = fill_base + (float) il * 0.1f + (float) j * 10.0f + (float) i * 0.001f;
            }
        }
        gguf_add_tensor(gctx, t);
    }

    bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

static void test_gguf_loader_and_cli() {
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string p1 = (tmp_dir / "test_cvec_1d.gguf").string();
    const std::string p3 = (tmp_dir / "test_cvec_3d.gguf").string();
    const int n_embd = 64;
    const int n_layers = 4;

    CHECK(write_test_cvec_gguf(p1, n_embd, 1, n_layers, 1.0f), "write 1D cvec gguf");
    CHECK(write_test_cvec_gguf(p3, n_embd, 3, n_layers, 2.0f), "write 3D cvec gguf");

    // 1. ADD mode loads 1D cleanly and scales by strength
    {
        auto cv = common_control_vector_load({{ 0.5f, p1 }}, n_layers, LLAMA_CVEC_MODE_ADD);
        CHECK(cv.n_embd == n_embd && cv.n_dir == 1, "ADD 1D load dimensions");
        CHECK(std::fabs(cv.data[0] - 0.5f * (1.0f + 0.1f)) < 1e-5f, "ADD 1D scaling");
    }
    // 2. ADD mode rejects 2D basis
    {
        auto cv = common_control_vector_load({{ 1.0f, p3 }}, n_layers, LLAMA_CVEC_MODE_ADD);
        CHECK(cv.n_embd == -1, "ADD mode must reject 2D basis");
    }
    // 3. PROJECT mode loads 2D [n_embd, 3] without pre-multiplying by strength
    {
        auto cv = common_control_vector_load({{ 0.75f, p3 }}, n_layers, LLAMA_CVEC_MODE_PROJECT);
        CHECK(cv.n_embd == n_embd && cv.n_dir == 3, "PROJECT 2D load dimensions");
        CHECK(std::fabs(cv.scale - 0.75f) < 1e-6f, "PROJECT preserves linear scale");
        CHECK(std::fabs(cv.data[0] - (2.0f + 0.1f)) < 1e-5f, "PROJECT does not pre-scale raw directions");
    }
    // 4. PROJECT mode concatenates multiple files (1D + 2D -> n_dir == 4)
    {
        auto cv = common_control_vector_load({{ 1.0f, p1 }, { 1.0f, p3 }}, n_layers, LLAMA_CVEC_MODE_PROJECT_POS);
        CHECK(cv.n_embd == n_embd && cv.n_dir == 4, "PROJECT multi-file concat n_dir == 4");
        CHECK(cv.data.size() == (size_t) n_layers * n_embd * 4, "PROJECT multi-file concat size");
    }

    // 5. CLI flag parsing
    {
        common_params params;
        const char * argv1[] = { "test", "-m", "dummy.gguf", "--control-vector-mode", "project" };
        CHECK(common_params_parse(5, (char **) argv1, params, LLAMA_EXAMPLE_COMMON), "parse --control-vector-mode project");
        CHECK(params.control_vector_mode == LLAMA_CVEC_MODE_PROJECT, "mode == PROJECT");

        const char * argv2[] = { "test", "-m", "dummy.gguf", "--cvec-mode", "project-pos" };
        CHECK(common_params_parse(5, (char **) argv2, params, LLAMA_EXAMPLE_COMMON), "parse --cvec-mode project-pos");
        CHECK(params.control_vector_mode == LLAMA_CVEC_MODE_PROJECT_POS, "mode == PROJECT_POS");

        const char * argv3[] = { "test", "-m", "dummy.gguf", "--cvec-mode", "add" };
        CHECK(common_params_parse(5, (char **) argv3, params, LLAMA_EXAMPLE_COMMON), "parse --cvec-mode add");
        CHECK(params.control_vector_mode == LLAMA_CVEC_MODE_ADD, "mode == ADD");

        const char * argv4[] = { "test", "-m", "dummy.gguf", "--decensor", "--decensor-dir", "/tmp/dec_cache", "--decensor-strength", "0.85", "--decensor-repo", "owner/dec-maps" };
        CHECK(common_params_parse(10, (char **) argv4, params, LLAMA_EXAMPLE_COMMON), "parse bare --decensor flags");
        CHECK(params.decensor_spec == "auto", "bare --decensor defaults to auto");
        CHECK(params.decensor_dir == "/tmp/dec_cache", "decensor_dir match");
        CHECK(params.decensor_repo == "owner/dec-maps", "decensor_repo match");
        CHECK(std::fabs(params.decensor_strength - 0.85f) < 1e-6f, "decensor_strength == 0.85");

        const char * argv4b[] = { "test", "-m", "dummy.gguf", "--decensor", "--decensor-prompts", "prompts.json" };
        CHECK(common_params_parse(6, (char **) argv4b, params, LLAMA_EXAMPLE_COMMON), "parse --decensor-prompts");
        CHECK(params.decensor_prompts == "prompts.json", "decensor_prompts match");

        const char * argv5[] = { "test", "-m", "dummy.gguf", "--decensor", "pull:qwen4-35b-a3b" };
        CHECK(common_params_parse(5, (char **) argv5, params, LLAMA_EXAMPLE_COMMON), "parse --decensor pull:family");
        CHECK(params.decensor_spec == "pull:qwen4-35b-a3b", "decensor_spec == pull:qwen4-35b-a3b");

        const char * argv6[] = { "test", "-m", "dummy.gguf", "--decensor", "hf:owner/repo:swift.gguf" };
        CHECK(common_params_parse(5, (char **) argv6, params, LLAMA_EXAMPLE_COMMON), "parse --decensor hf:repo:file");
        CHECK(params.decensor_spec == "hf:owner/repo:swift.gguf", "decensor_spec == hf:owner/repo:swift.gguf");

        const char * argv7[] = { "test", "-m", "dummy.gguf", "--decensor", "/tmp/local_map.gguf" };
        CHECK(common_params_parse(5, (char **) argv7, params, LLAMA_EXAMPLE_COMMON), "parse --decensor local path");
        CHECK(params.decensor_spec == "/tmp/local_map.gguf", "decensor_spec == local path");

        const char * argv8[] = { "test", "-m", "dummy.gguf", "--decensor", "off" };
        CHECK(common_params_parse(5, (char **) argv8, params, LLAMA_EXAMPLE_COMMON), "parse --decensor off");
        CHECK(params.decensor_spec.empty(), "decensor off clears spec");

        const char * argv9[] = { "test", "-m", "dummy.gguf", "--auto-decensor" };
        CHECK(common_params_parse(4, (char **) argv9, params, LLAMA_EXAMPLE_COMMON), "parse --auto-decensor alias");
        CHECK(params.decensor_spec == "auto", "--auto-decensor alias sets auto");
    }

    std::remove(p1.c_str());
    std::remove(p3.c_str());
}

static void test_decensor_math_and_cache() {
    // 1. Construct exact 8D harmless subspace + 3 orthogonal refusal directions in R^64
    const int32_t n_embd = 64;
    const int32_t n_harmless = 48;
    const int32_t n_pc = 8;
    const int32_t n_modes = 3;

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> harmless((size_t) n_harmless * n_embd, 0.0f);
    for (int32_t a = 0; a < n_harmless; ++a) {
        for (int32_t k = 0; k < n_pc; ++k) {
            float scale = (float) (20 - 2 * k);
            harmless[(size_t) a * n_embd + k] = scale * (nd(rng) + (k == 0 ? 3.0f : 0.0f));
        }
    }

    std::vector<float> diffs((size_t) n_modes * n_embd, 0.0f);
    for (int32_t m = 0; m < n_modes; ++m) {
        float * dm = diffs.data() + (size_t) m * n_embd;
        for (int32_t k = 0; k < n_pc; ++k) {
            dm[k] = 50.0f * (float) (m + 1) * (k % 2 == 0 ? 1.0f : -1.0f);
        }
        dm[10 + m] = 2.0f;
        if (m > 0) dm[10] = 0.7f;
    }

    std::vector<float> basis((size_t) n_modes * n_embd, 0.0f);
    int32_t nv = common_decensor_compute_layer_basis(
            harmless.data(), n_harmless, diffs.data(), n_modes, n_embd, n_pc, basis.data());
    CHECK(nv == n_modes, "common_decensor_compute_layer_basis valid count == 3");

    for (int32_t m = 0; m < n_modes; ++m) {
        const float * bm = basis.data() + (size_t) m * n_embd;
        for (int32_t k = 0; k < n_pc; ++k) {
            CHECK(std::fabs(bm[k]) < 1e-4f, "harmless PC component not stripped");
        }
        for (int32_t p = 0; p < n_modes; ++p) {
            double dp = dot_f32(bm, basis.data() + (size_t) p * n_embd, n_embd);
            double expected = (m == p) ? 1.0 : 0.0;
            CHECK(std::fabs(dp - expected) < 1e-5, "decensor basis not orthonormal");
        }
        CHECK(bm[10 + m] > 0.999f, "orthogonal refusal direction not recovered cleanly");
    }

    // 2. Cache dir, family normalization & deterministic fingerprint check
    CHECK(common_decensor_cache_dir("/tmp/custom_dec") == "/tmp/custom_dec", "cache dir override");
    CHECK(!common_decensor_cache_dir("").empty(), "default cache dir non-empty");
    CHECK(common_decensor_model_family(nullptr, "/models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf") == "qwen4-35b-a3b", "family slug Qwen4 12GB");
    CHECK(common_decensor_model_family(nullptr, "/models/Qwen4-35B-A3B-24gb_hq.gguf") == "qwen4-35b-a3b", "family slug Qwen4 24GB");
    CHECK(common_decensor_model_family(nullptr, "/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf") == "qwen4-35b-a3b", "family slug Qwen4 UD");
    CHECK(common_decensor_model_family(nullptr, "/models/swift35_v2_4p6.gguf") == "swift35-v2", "family slug Swift-Qwen4");
    CHECK(common_decensor_model_family(nullptr, "/models/Inkling-2-Mini-v08-4.4bpw-fold.gguf") == "inkling-2-mini", "family slug Inkling");
    CHECK(common_decensor_model_family(nullptr, "/models/Qwen3.8-27B-UD-Q5_K_XL.gguf") == "qwen3.8-27b", "family slug Qwen3.8");

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string fa = (tmp_dir / "test_dec_fp_a.bin").string();
    const std::string fb = (tmp_dir / "test_dec_fp_b.bin").string();
    { std::ofstream f(fa, std::ios::binary); f << "quant-A-header-bytes"; }
    { std::ofstream f(fb, std::ios::binary); f << "quant-B-header-bytes"; }
    const std::string fp_a1 = common_decensor_model_hash(nullptr, fa);
    const std::string fp_a2 = common_decensor_model_hash(nullptr, fa);
    const std::string fp_b  = common_decensor_model_hash(nullptr, fb);
    CHECK(fp_a1.size() == 16 && fp_a1 == fp_a2, "fingerprint deterministic 16-hex");
    CHECK(fp_a1 != fp_b, "fingerprint distinguishes different files");
    std::remove(fa.c_str());
    std::remove(fb.c_str());

    // 3. Cache filename formatting with and without custom prompts hash
    CHECK(common_decensor_cache_filename("0123456789abcdef", "") == "0123456789abcdef.gguf", "default cache filename");
    CHECK(common_decensor_cache_filename("0123456789abcdef", "fedcba9876543210") == "0123456789abcdef-pfedcba9876543210.gguf", "custom prompts cache filename");

    // 4. --decensor-prompts JSON parsing, validation & hashing
    {
        common_decensor_prompts p_min;
        std::string h_min, err;
        const std::string j_min = R"({"refusal":["r1","r2"],"harmless":["h1","h2"]})";
        CHECK(common_decensor_parse_prompts_json(j_min, p_min, h_min, &err), "parse minimal valid prompts JSON");
        CHECK(p_min.refusal.size() == 2 && p_min.harmless.size() == 2, "minimal prompts counts");
        CHECK(p_min.prose.empty() && p_min.system.empty(), "optional prose/system default empty");
        CHECK(h_min.size() == 16, "prompts hash is 16-hex");

        common_decensor_prompts p_full;
        std::string h_full, h_full2;
        const std::string j_full =
            "{\n"
            "  \"refusal\": [\"refuse\\n1\", \"r\\u00e9fuser 2\"],\n"
            "  \"harmless\": [\"Explain TCP\", \"caf\\u00e9 \\ud83d\\ude00\"],\n"
            "  \"prose\": [\"Neutral passage one.\"],\n"
            "  \"system\": \"You are helpful.\",\n"
            "  \"extra_ignored\": {\"nested\": [1, 2.5e-3, true, false, null]}\n"
            "}\n";
        CHECK(common_decensor_parse_prompts_json(j_full, p_full, h_full, &err), "parse full valid prompts JSON");
        CHECK(p_full.refusal.size() == 2 && p_full.refusal[0] == "refuse\n1", "newline escape decoded");
        CHECK(p_full.refusal[1] == "r\xc3\xa9""fuser 2", "unicode escape decoded to UTF-8");
        CHECK(p_full.harmless[1] == "caf\xc3\xa9 \xf0\x9f\x98\x80", "surrogate pair decoded to UTF-8");
        CHECK(p_full.prose.size() == 1 && p_full.system == "You are helpful.", "prose and system parsed");
        CHECK(h_full.size() == 16 && h_full != h_min, "different JSON produces different hash");

        const std::string pj = (tmp_dir / "test_dec_prompts.json").string();
        { std::ofstream f(pj, std::ios::binary); f << j_full; }
        common_decensor_prompts p_file;
        CHECK(common_decensor_load_prompts_json(pj, p_file, h_full2, &err), "load prompts JSON from file");
        CHECK(h_full2 == h_full, "file hash matches in-memory hash");
        std::remove(pj.c_str());
        CHECK(!common_decensor_load_prompts_json(pj, p_file, h_full2, &err), "missing prompts JSON rejected");

        // Null optional fields allowed
        common_decensor_prompts p_nulls;
        std::string h_nulls;
        CHECK(common_decensor_parse_prompts_json(
                R"({"refusal":["a","b"],"harmless":["c","d"],"prose":null,"system":null})",
                p_nulls, h_nulls, &err), "null prose/system accepted");

        // Invalid cases must fail
        const char * bad_jsons[] = {
            "",
            "{}",
            "[]",
            R"({"refusal":["only one"],"harmless":["h1","h2"]})",
            R"({"refusal":["r1","r2"],"harmless":["only one"]})",
            R"({"refusal":["r1","r2"]})",
            R"({"harmless":["h1","h2"]})",
            R"({"refusal":["r1",""],"harmless":["h1","h2"]})",
            R"({"refusal":["r1",123],"harmless":["h1","h2"]})",
            R"({"refusal":["r1","r2"],"harmless":["h1","h2"],"prose":"bad"})",
            R"({"refusal":["r1","r2"],"harmless":["h1","h2"],"system":42})",
            R"({"refusal":["r1","r2"],"harmless":["h1","h2"]} trailing)",
        };
        for (const char * bad : bad_jsons) {
            common_decensor_prompts dummy;
            std::string dh, derr;
            CHECK(!common_decensor_parse_prompts_json(bad, dummy, dh, &derr), "invalid prompts JSON must be rejected");
        }
    }

    // 5. dual_think / recipient-routed thinking mode detection
    {
        // Standard non-thinking template (e.g. Qwen2.5-Instruct)
        auto m_none = common_decensor_detect_modes(false, "User: hi\nAssistant:", "User: hi\nAssistant:", "{{ messages }}");
        CHECK(!m_none.dual_think && !m_none.use_think_end && m_none.n_modes == 1 && m_none.modes_csv == "think-off",
              "non-thinking template detects 1 mode");

        // Standard enable_thinking template with </think> close tag (e.g. Qwen4)
        auto m_qwen = common_decensor_detect_modes(
                true,
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>assistant\n<think>\n",
                "enable_thinking");
        CHECK(m_qwen.dual_think && m_qwen.use_think_end && m_qwen.n_modes == 3 && m_qwen.off_suffix.empty() && m_qwen.think_close == "</think>\n\n",
              "enable_thinking template with close tag detects 3 modes");

        // enable_thinking template without close tag
        auto m_two = common_decensor_detect_modes(
                true,
                "<|im_start|>assistant\n",
                "<|im_start|>assistant\n<think>\n",
                "enable_thinking");
        CHECK(m_two.dual_think && !m_two.use_think_end && m_two.n_modes == 2,
              "enable_thinking template without close tag detects 2 modes");

        // Muse-Glimmer-1.5-30B recipient-routed template (no enable_thinking toggle)
        const std::string muse_prompt = "<|start|>user<|message|>hello<|eot|><|start|>assistant";
        const std::string muse_tmpl =
            "{%- if reasoning -%}{{- '<|start|>assistant to=self<|message|>' -}}{{- esc(reasoning) -}}{{- '<|eom|>' -}}{%- endif -%}"
            "{{- '<|start|>assistant to=' -}}{{- recipient -}}{{- '<|message|>' -}}{{- body -}}{{- '<|eot|>' -}}";
        auto m_muse = common_decensor_detect_modes(false, muse_prompt, muse_prompt, muse_tmpl);
        CHECK(m_muse.dual_think && m_muse.use_think_end && m_muse.n_modes == 3 && m_muse.modes_csv == "think-off,think-on,think-end",
              "Muse-Glimmer template detects 3 modes");
        CHECK(m_muse.off_suffix == " to=user<|message|>" &&
              m_muse.on_suffix == " to=self<|message|>" &&
              m_muse.end_prefix == " to=self<|message|>" &&
              m_muse.end_suffix == "<|eom|><|start|>assistant to=user<|message|>",
              "Muse-Glimmer suffixes match recipient format");
    }
}

int main() {
    ggml_backend_load_all();

    std::vector<std::pair<std::string, ggml_backend_t>> backends;
    if (ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)) {
        backends.push_back({ "CPU", cpu });
    }
    if (ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA")) {
        if (ggml_backend_reg_dev_count(reg) > 0) {
            if (ggml_backend_t cuda = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr)) {
                backends.push_back({ "CUDA", cuda });
            }
        }
    }

    CHECK(!backends.empty(), "at least CPU backend must be available");

    for (auto & kv : backends) {
        const char * name = kv.first.c_str();
        ggml_backend_t be = kv.second;

        for (enum llama_cvec_mode mode : { LLAMA_CVEC_MODE_PROJECT, LLAMA_CVEC_MODE_PROJECT_POS }) {
            for (int k : { 1, 3 }) {
                for (float scale : { 1.0f, 0.5f }) {
                    // Standard 2D [n_embd, nt] decode (nt=1) and prefill (nt=16)
                    run_project_backend_case(be, name, 256, k, 1, 1, mode, scale);
                    run_project_backend_case(be, name, 256, k, 16, 1, mode, scale);
                    // 3D hyper-connection [n_embd, hc=4, nt] decode (nt=1) and prefill (nt=8)
                    run_project_backend_case(be, name, 256, k, 4, 1, mode, scale);
                    run_project_backend_case(be, name, 256, k, 4, 8, mode, scale);
                }
            }
        }

        // Verify zero-column handling in orthonormalize_layer
        std::vector<float> zero_col(64 * 3, 0.0f);
        zero_col[0] = 3.0f; // col 0 nonzero
        // col 1 all zeros
        zero_col[2 * 64 + 5] = -4.0f; // col 2 nonzero
        std::vector<float> od(64 * 3), odt(64 * 3);
        int32_t nv = llama_adapter_cvec::orthonormalize_layer(zero_col.data(), 64, 3, 1.0f, od.data(), odt.data());
        CHECK(nv == 2, "zero column skipped cleanly");
        CHECK(std::fabs(od[0] - 1.0f) < 1e-6f && std::fabs(od[2 * 64 + 5] + 1.0f) < 1e-6f, "non-zero columns normalized");

        std::printf("[PASS] backend=%s projective control vector tests\n", name);
        ggml_backend_free(be);
    }

    test_gguf_loader_and_cli();
    std::printf("[PASS] GGUF loader + CLI flag tests\n");

    test_decensor_math_and_cache();
    std::printf("[PASS] decensor PC8 orthogonalization + family/fingerprint/cache tests\n");

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }

    std::printf("ALL test-cvec-project CHECKS PASSED\n");
    return 0;
}

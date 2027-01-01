#pragma once

// Standalone, portable runtime orthogonal-projection decensoring for llama.cpp.
// Pure C++17 + standard llama.h / ggml.h / gguf.h APIs (zero fork-specific dependencies).

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct common_decensor_params {
    // Specification:
    //   "" / "off"           : disabled
    //   "auto"               : check local cache by model hash; extract & cache on miss
    //   "pull"               : try HF pull by hash -> family (from repo), else fallback to auto-extract
    //   "pull:<family>"      : try HF pull by explicit family slug, else fallback to auto-extract
    //   "hf:<repo>:<file>"   : pull explicit GGUF file from Hugging Face repo into cache & apply
    //   "<path.gguf>"        : load explicit local projective decensor map file
    std::string spec;
    std::string cache_dir;             // optional cache directory override
    std::string hf_repo;               // optional HF repo (owner/repo) for "pull"
    std::string hf_token;              // optional HF bearer token
    std::string chat_template;         // optional chat template override
    std::string prompts_path;          // optional JSON prompt set file (--decensor-prompts)
    float       strength    = 1.0f;    // linear projection scale
    int32_t     layer_start = -1;      // optional layer range start (1-based inclusive; <=0 = auto)
    int32_t     layer_end   = -1;      // optional layer range end (1-based inclusive; <=0 = auto)
    bool        offline     = false;   // forbid remote pulls
    bool        is_embedding = false;  // skip embedding models
};

struct common_decensor_prompts {
    std::vector<std::string> refusal;  // >= 2 required
    std::vector<std::string> harmless; // >= 2 required
    std::vector<std::string> prose;    // optional; falls back to built-in passages when empty
    std::string              system;   // optional; prepended before every refusal/harmless prompt
};

struct common_decensor_mode_config {
    bool        dual_think    = false;
    bool        use_think_end = false;
    int32_t     n_modes       = 1;
    std::string modes_csv     = "think-off";
    // Non-empty for recipient-routed thinking templates (e.g., Muse-Glimmer / Muse Spark):
    std::string off_suffix;
    std::string on_suffix;
    std::string end_prefix;
    std::string end_suffix;
    // Used for enable_thinking toggle templates (e.g., Qwen / Inkling / Gemma):
    std::string think_close;
};

struct common_decensor_map {
    bool               enabled          = false;
    std::vector<float> data;
    int32_t            n_embd           = 0;
    int32_t            n_dir            = 0;
    int32_t            il_start         = -1;
    int32_t            il_end           = -1;
    float              base_strength    = 1.0f;
    float              applied_strength = 0.0f;
};

// Resolve the platform cache directory (or explicit override / LLAMA_DECENSOR_CACHE env var).
std::string common_decensor_cache_dir(const std::string & dir_override);

// Compute a deterministic 16-hex-char FNV-1a fingerprint for the loaded model/quant.
std::string common_decensor_model_hash(
        const struct llama_model * model,
        const std::string & model_path);

// Derive a normalized lowercase model family slug (e.g. "swift-qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini").
std::string common_decensor_model_family(
        const struct llama_model * model,
        const std::string & model_path);

// Compute cache filename: "<model_hash>.gguf" or "<model_hash>-p<prompts_hash>.gguf" when custom prompts are used.
std::string common_decensor_cache_filename(
        const std::string & model_hash,
        const std::string & prompts_hash);

// Load and validate a --decensor-prompts JSON file.
// Schema: { "refusal": [>=2], "harmless": [>=2], "prose": [...] (optional), "system": "..." (optional) }
// Sets out_hash to the 16-hex-char FNV-1a hash of the raw JSON file contents.
bool common_decensor_load_prompts_json(
        const std::string & path,
        common_decensor_prompts & out_prompts,
        std::string & out_hash,
        std::string * out_error = nullptr);

// Parse and validate a --decensor-prompts JSON string directly (exposed for unit testing).
bool common_decensor_parse_prompts_json(
        const std::string & json_text,
        common_decensor_prompts & out_prompts,
        std::string & out_hash,
        std::string * out_error = nullptr);

// Detect thinking extraction modes from chat template probe outputs and raw template source.
// Supports both enable_thinking toggle templates (Qwen/Inkling/Gemma) and recipient-routed
// reasoning templates (Muse-Glimmer / Muse Spark: <|start|>assistant + to=self / to=user + <|eom|>).
common_decensor_mode_config common_decensor_detect_modes(
        bool supports_enable_thinking,
        const std::string & probe_off,
        const std::string & probe_on,
        const std::string & tmpl_src);

// Pure C++ orthogonalized refusal basis computation for a single layer:
//   - harmless_all: n_harmless vectors of length n_embd (row-major [n_harmless, n_embd])
//   - mode_diffs:   n_modes mean-difference vectors (harmful - harmless), [n_modes, n_embd]
//   - n_pc:         number of top harmless principal components to project out (e.g. 8)
//   - out_basis:    output [n_modes, n_embd] F32 orthonormal directions
// Returns number of valid non-zero orthonormal directions written.
int32_t common_decensor_compute_layer_basis(
        const float * harmless_all,
        int32_t n_harmless,
        const float * mode_diffs,
        int32_t n_modes,
        int32_t n_embd,
        int32_t n_pc,
        float * out_basis);

// Resolve, pull/load/extract (cached), and attach the projective decensor control vector to ctx.
// Also records the loaded basis for fast in-place per-request strength updates via common_decensor_set_strength.
bool common_decensor_apply(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const common_decensor_params & dparams);

// Query whether decensoring is active on ctx and retrieve its current applied strength.
bool common_decensor_get_state(
        const struct llama_context * ctx,
        float * out_strength);

// Re-apply the active decensor basis on ctx at a new linear projection strength in place.
// Strength 0 disables projection identically to --decensor off without discarding the cached basis.
// No-op (returns true) when strength matches the already-applied strength.
bool common_decensor_set_strength(
        struct llama_context * ctx,
        float strength);

// Remove any cached decensor basis associated with ctx (call before destroying ctx).
void common_decensor_forget_context(const struct llama_context * ctx);

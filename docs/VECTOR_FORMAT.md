# Portable Decensor Vector Format Specification (`v1`)

`--decensor` stores extracted refusal projection subspaces as standard, self-describing **GGUF** files (`200 KiB – 1.3 MiB`). Because the vectors represent unit-norm directions in the model's residual hidden space (`R^{n_embd}`) rather than weight deltas tied to a specific quantization block layout, a single compact `.gguf` file transfers cleanly across quantization formats and providers (e.g., Unsloth `UD`, `Q4_K_M`, `Q8_0`, and custom 3.5–6.7 bpw quants) of the same model family.

---

## 1. GGUF Metadata Keys

Every generated map writes both standard `llama.cpp` control-vector metadata (so it can also be loaded manually with `--control-vector <file.gguf> --cvec-mode project`) and self-describing `decensor.*` metadata:

| Key | Type | Example | Purpose |
|---|---|---|---|
| `general.architecture` | `string` | `"controlvector"` | Identifies the file as a `llama.cpp` control vector |
| `controlvector.model_hint` | `string` | `"qwen4exp"` | Underlying model architecture (`llama_model_meta_val_str("general.architecture")`) |
| `controlvector.layer_count` | `int32` | `40` | Total transformer/hybrid block count (`n_layer`) |
| `controlvector.mode_hint` | `string` | `"project"` | Hints projective subspace removal rather than additive steering |
| `decensor.format_version` | `int32` | `1` | Format schema version |
| `decensor.model_family` | `string` | `"qwen4-35b-a3b"` | Normalized lowercase family slug for cross-quant lookup (`--decensor pull`) |
| `decensor.model_arch` | `string` | `"qwen4exp"` | Architecture string (`qwen4exp`, `qwen35`, `inkling2_loop`, `gemma4`, `qwen2`, ...) |
| `decensor.n_embd` | `int32` | `2048` | Residual stream hidden dimension (`n_embd`) |
| `decensor.n_layer` | `int32` | `40` | Total layer count of source model |
| `decensor.model_hash` | `string` | `"8b823b16fea2d256"` | Deterministic 16-hex-char FNV-1a fingerprint of the source GGUF |
| `decensor.prompts_hash` | `string` | `"2e912e527550ebd5"` | Present only when extracted with `--decensor-prompts`; 16-hex-char FNV-1a hash of the JSON file contents |
| `decensor.modes` | `string` | `"think-off,think-on,think-end"` | Comma-separated extraction modes corresponding to columns `0..n_dir-1` |
| `decensor.method` | `string` | `"prose_pc32_gs_v1"` | Basis construction method (FP64 Gram-matrix top-32 harmless/prose PCA + Gram-Schmidt) |

---

## 2. Tensor Layout

Only the selected active layers (typically up to 22 evenly spaced layers across the middle 20%–80% execution band) are written to the GGUF file. Inactive layers are omitted completely and incur zero graph nodes at runtime.

- **Tensor name:** `direction.<il>` where `<il>` is the **1-based** layer index (`1 <= il < n_layer`, e.g., `direction.8` through `direction.33`).
- **Tensor type:** `GGML_TYPE_F32`
- **Tensor shape:**
  - Single-mode models (no `enable_thinking` toggle and no recipient-routed reasoning channel): 1D `[n_embd]`
  - Dual-thinking models (`think-off`, `think-on`, and optional `think-end` close tag — detected for both `enable_thinking` toggle templates and recipient-routed templates using `<|start|>assistant` + `to=self<|message|>` / `to=user<|message|>` + `<|eom|>`): 2D `[n_embd, n_dir]` where `n_dir` is `2` or `3` (`ne[0] = n_embd`, `ne[1] = n_dir`). Each column `j` is stored contiguously in `F32`.
- **Runtime orthonormalization:** On load, `llama_adapter_cvec::orthonormalize_layer` re-runs modified Gram-Schmidt in FP64 per active layer and builds the scaled transpose `D_t [n_dir, n_embd]` so even user-authored or multi-file concatenated `--control-vector` bases remain strictly orthonormal (`D^T D = I`).

---

## 3. Model Hash (`decensor.model_hash`) & Local Cache

For `--decensor` (`auto`), the exact-match local cache key is a deterministic 64-bit FNV-1a hash formatted as 16 lowercase hex digits (`<hash>.gguf`, or `<hash>-p<prompts_hash>.gguf` when `--decensor-prompts FILE.json` is supplied — remote `pull` is skipped in that mode because hub maps use the built-in prompts):

1. Domain prefix `"decensor-v1"`
2. Model dimensions & metadata: `n_embd`, `n_layer`, `n_vocab`, `n_params`, `model_size`, `general.architecture`, `general.name`, `general.file_type`, `general.quantization_version`, `tokenizer.chat_template`
3. GGUF byte size + first `1 MiB` of the GGUF header and tensor directory on disk

**Default cache directory resolution (`common_decensor_cache_dir`):**
1. Explicit `--decensor-dir <DIR>`
2. Environment variable `LLAMA_DECENSOR_CACHE`
3. Platform default:
   - Linux / macOS: `$XDG_CACHE_HOME/llama-decensor` or `$HOME/.cache/llama-decensor`
   - Windows: `%LOCALAPPDATA%\llama-decensor` or `%USERPROFILE%\.cache\llama-decensor`

Writes go to `<path>.tmp.<timestamp>` and atomically replace the target file (Windows-safe remove-and-rename).

---

## 4. Family Slug Normalization (`decensor.model_family`) & Remote Pull Resolution

To share a single ~200 KiB – 1.3 MiB map across any quant of the same model family (`--decensor pull` or `--decensor pull:<family>`), `common_decensor_model_family` derives a normalized lowercase slug:

1. Read `general.name`, falling back to `general.basename`, then the GGUF filename stem, then `general.architecture` (skipping generic labels such as `"hf"`, `"hf-full"`, `"model"`, `"gguf"`, `"swift"`, `"swift15"`).
2. Convert to lowercase alphanumeric + `.` + `-` (`slugify`).
3. Truncate at common quantization/packaging suffixes (`strip_quant_suffixes`):
   `-q2`, `-q3`, `-q4`, `-q5`, `-q6`, `-q8`, `-iq1`, `-iq2`, `-iq3`, `-iq4`, `-bf16`, `-f16`, `-fp16`, `-fp8`, `-fp4`, `-nvfp4`, `-mxfp4`, `-ud-`, `-atx-`, `-v08-`, `-24gb`, `-16gb`, `-12gb`, `-10gb`, `-8gb`, `-4p6`, `-hq`, `-*bpw`, `-00001-of-`, `-gguf`.

### Examples
| Model File / Metadata | Normalized Family Slug |
|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `qwen4-35b-a3b` |
| `Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf` | `qwen4-35b-a3b` |
| `Qwen4-35B-A3B-24gb_hq.gguf` | `qwen4-35b-a3b` |
| `Qwen3.8-27B-UD-Q4_K_XL.gguf` / `UD-Q5_K_XL.gguf` | `qwen3.8-27b` |
| `Inkling-2-Mini-v08-4.4bpw-...gguf` / `UD-Q4_K_XL` | `inkling-2-mini` |
| `gemma-4-31B-it-IQ4_XS.gguf` | `gemma-4-31b-it` |
| `Qwen2.5-7B-Instruct-Q4_K_M.gguf` / `Q8_0` | `qwen2.5-7b-instruct` |

### Hugging Face Pull Lookup Order (`--decensor pull --decensor-repo <owner/repo>`)
1. Exact local cache: `<cache_dir>/<model_hash>.gguf`
2. Exact hash remote: `https://huggingface.co/<repo>/resolve/main/maps/by-hash/<model_hash>.gguf`
3. Family slug remote: `https://huggingface.co/<repo>/resolve/main/maps/by-family/<family>.gguf`
4. Automatic offline/404 fallback: one-time C++17 extraction using the already-loaded model & context, then cached locally at `<cache_dir>/<model_hash>.gguf`.

Every remote download verifies HTTP `200`, bounds payload size (`<= 32 MiB`), validates the `GGUF` magic header (`47 47 55 46`), and confirms `n_embd` compatibility before attaching to the context.

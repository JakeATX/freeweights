# Integration Patches for `llama.cpp`

Choose the patch matching your target tree:

1. **`upstream-llama-cpp.patch`** *(Recommended for upstream `llama.cpp`; `+561/-48` LOC)*
   - Complete, self-contained integration patch for upstream `ggml-org/llama.cpp`: adds multi-direction orthogonal projection (`llama_set_adapter_cvec_ex` / `--cvec-mode project` in `src/llama-adapter.*`), optional-argument CLI parsing (`--decensor`, `--decensor-strength`, `--decensor-dir`, `--decensor-repo` in `common/arg.*`), runtime callback activation capture (`llama_set_eval_callback` in `src/llama-context.*`), and `test-cvec-project` CMake registration.
   - Verified cleanly with `git apply --check` and a full CMake CPU build (`test-cvec-project`, `llama-server`, `llama-cli`).

2. **`decensor-hook-only.patch`** *(`+104/-4` LOC)*
   - Hook-only `--decensor` CLI, `llama_set_eval_callback`, and `test-cvec-project` patch for trees that already include `llama_set_adapter_cvec_ex` and `LLAMA_CVEC_MODE_PROJECT`.
   - *Note for forks with persistent disk prompt caching:* If your server computes a serialized disk prompt-cache identity key (unlike upstream in-memory prompt caching), include `params_base.decensor_spec` and `params_base.decensor_strength` in that cache-identity string as well.

## Apply Automatically

```bash
./scripts/apply_to_llama_cpp.sh /path/to/llama.cpp
# Or for trees that already have LLAMA_CVEC_MODE_PROJECT:
./scripts/apply_to_llama_cpp.sh /path/to/llama.cpp --hook-only
```

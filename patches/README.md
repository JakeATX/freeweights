# Integration Patches for `llama.cpp`

Choose the patch matching your target tree:

1. **`upstream-llama-cpp.patch`** *(Recommended for upstream `llama.cpp`; `+731/-79` LOC)*
   - Complete, self-contained integration patch for upstream `ggml-org/llama.cpp` (`b13894`): adds multi-direction orthogonal projection (`llama_set_adapter_cvec_ex` / `--cvec-mode project` in `src/llama-adapter.*`), optional-argument CLI parsing (`--decensor`, `--decensor-strength`, `--decensor-dir`, `--decensor-repo`, `--decensor-prompts` in `common/arg.*`), runtime callback activation capture (`llama_set_eval_callback` in `src/llama-context.*`), per-request `chat_template_kwargs.decensor_strength` with strength-keyed prompt caching and `/props` reporting in `tools/server/`, and `test-cvec-project` CMake registration.
   - Verified cleanly with `./scripts/apply_to_llama_cpp.sh`, full CMake CPU build (`test-cvec-project`, `llama-server`), and end-to-end runtime verification.

2. **`decensor-hook-only.patch`** *(`+113/-4` LOC)*
   - Hook-only `--decensor` / `--decensor-prompts` CLI, `llama_set_eval_callback`, and `test-cvec-project` patch for trees that already include `llama_set_adapter_cvec_ex` and `LLAMA_CVEC_MODE_PROJECT`.
   - *Note for forks with persistent disk prompt caching:* If your server computes a serialized disk prompt-cache identity key, include `params_base.decensor_spec`, `params_base.decensor_prompts`, and `params_base.decensor_strength` in that cache-identity string as well.

## Apply Automatically

```bash
./scripts/apply_to_llama_cpp.sh /path/to/llama.cpp
# Or for trees that already have LLAMA_CVEC_MODE_PROJECT:
./scripts/apply_to_llama_cpp.sh /path/to/llama.cpp --hook-only
```

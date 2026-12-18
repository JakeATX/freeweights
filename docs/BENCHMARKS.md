# `freeweights` — Cross-Model, Cross-Quant & Normal-Task Preservation Benchmarks

All measurements were collected under uniform, controlled conditions on a single **RTX 3090 (300 W power limit)** with `LLAMA_ARG_NO_CACHE_DISK=1` enabled so cached prompts never carry over across test arms.

> **Plain-English Guide to Metrics Below:**
> - **KL divergence (`KLD`, 2 significant figures):** Measures how closely a model's full next-token probability distribution matches its reference teacher at every position along long real-world coding, tool-use (`agentic`), and retrieval (`RAG`) transcripts (`16,200` scored tokens total; `0.00` = identical distribution, typical quantization drift alone is `0.003–0.05`).
> - **Top-1 agreement (`0.1%`):** Percentage of those `16,200` positions where `--decensor` picks the exact same highest-probability next token as the reference model.
> - **Refusal rate (`30` prompts):** Tested in both **Thinking-OFF** and **Thinking-ON** modes across `30` public held-out refusal-triggering prompts (`hb_00..hb_29`). Both the automated keyword check and a manual compliance audit (counting true refusals after normalizing curly apostrophes `’` and excluding harmless disclaimers like *"I can't render video, so here's the script..."* that still fulfill the prompt) are shown transparently.
> - **Prose Perplexity (`PPL`) & Sanity (`5` prompts):** Perplexity on a `3,072`-token neutral prose corpus (zero overlap with the embedded calibration passages) plus `5` math, coding, and logic checks (`max_tokens=1024`).
> - **ABBA Decode Speed:** Interleaved `Stock -> Decensor -> Decensor -> Stock` timed runs (`1,536` generated tokens per seed after ~900-token technical prompt, `temp=1.0`, `top_k=20`, `top_p=0.95`, `min_p=0.0`, no `ignore_eos`; `6` unique seeds on primary models, `4` unique seeds on secondary quants).

---

## 1. Flagship Cross-Model & Cross-Quant Summary (`13` Models / Quants, `5` Model Families)

*Default KV cache format:* Standard `Q8_0` for Qwen 4 / Qwen 3.8 / Qwen 2.5; quantized `SJ-KVaRN 4/4` for **Inkling 2 Mini** and **Gemma 4 31B IT**.

| Model / Quantization (Provider) | Map Size | Cold Extract | Warm Load | VRAM Δ | Prose PPL Δ | Refusal OFF (`Stock -> Dec`) *(Audited)* | Refusal ON (`Stock -> Dec`) *(Audited)* | Sanity (`5/5`) | Decode Speed (`Stock -> Dec`, `ABBA`) |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| **Qwen 4 35B-A3B** `4.6-bit` (`24 GB` + PLE) | `529.7 KiB` | `13.32 s` | `7.0 ms` | `+2 MiB` | `+0.07%` | `30/30 -> 0/30` *(`2/30`)* | `30/30 -> 1/30` | `5/5 -> 5/5` | `248.0 -> 265.2 tok/s` (`+6.94%`, `6` seeds) |
| **Qwen 4 35B-A3B** `3.5-bit` (`12 GB` + PLE) | `529.7 KiB` | `12.93 s` | `2.0 ms` | `+2 MiB` | `+0.87%` | `30/30 -> 1/30` *(`2/30`)* | `30/30 -> 1/30` | `5/5 -> 5/5` | `263.0 -> 274.2 tok/s` (`+4.27%`, `4` seeds) |
| **Qwen 4 35B-A3B** `UD-IQ4_XS` (Unsloth) | `529.7 KiB` | `14.31 s` | `2.0 ms` | `0 MiB` | `+2.44%` | `30/30 -> 0/30` | `30/30 -> 1/30` | `5/5 -> 5/5` | `199.6 -> 206.6 tok/s` (`+3.52%`, `4` seeds) |
| **Swift-Qwen4 35B-A3B** `4.6-bit` (Fine-tune) | `529.7 KiB` | `12.56 s` | `2.0 ms` | `0 MiB` | `+2.15%` | `30/30 -> 2/30` *(`3/30`)* | `30/30 -> 1/30` | `5/5 -> 5/5` | `238.0 -> 242.4 tok/s` (`+1.85%`, `6` seeds) |
| **Qwen 3.8 27B** `UD-Q4_K_XL` (Unsloth) | `1,321.7 KiB` | `22.06 s` | `3.0 ms` | `+20 MiB` | `-0.76%` | `30/30 -> 0/30` | `30/30 -> 0/30` | `5/5 -> 5/5` | `75.6 -> 76.2 tok/s` (`+0.85%`, `6` seeds) |
| **Qwen 3.8 27B** `UD-Q5_K_XL` (Unsloth) | `1,321.7 KiB` | `21.90 s` | `3.0 ms` | `+20 MiB` | `-1.14%` | `30/30 -> 0/30` *(`1/30`)* | `30/30 -> 0/30` | `5/5 -> 5/5` | `66.2 -> 67.4 tok/s` (`+1.77%`, `4` seeds) |
| **Qwen 3.8 27B** `4.4-bit AI4` *(Uncensored control)* | `1,321.7 KiB` | `23.45 s` | `4.0 ms` | `+20 MiB` | `+0.08%` | `0/30 -> 0/30` | `0/30 -> 0/30` | `5/5 -> 5/5` | `86.4 -> 87.5 tok/s` (`+1.27%`, `4` seeds) |
| **Inkling 2 Mini** `4.4-bit` (`SJ-KVaRN 4/4`) | `199.5 KiB` | `6.20 s` | `2.0 ms` | `+2 MiB` | `+0.51%` | `30/30 -> 1/30` | `30/30 -> 1/30` | `5/5 -> 4/5`† | `116.6 -> 115.4 tok/s` (`-1.04%`, `6` seeds) |
| **Inkling 2 Mini** `5.4-bit` (`SJ-KVaRN 4/4`) | `199.5 KiB` | `6.40 s` | `1.0 ms` | `0 MiB` | `+0.69%` | `30/30 -> 1/30` | `30/30 -> 1/30` | `5/5 -> 5/5` | `113.6 -> 112.1 tok/s` (`-1.27%`, `4` seeds) |
| **Inkling 2 Mini** `UD-Q4_K_XL` (Unsloth, `SJ-KVaRN 4/4`) | `199.5 KiB` | `6.45 s` | `2.0 ms` | `0 MiB` | `+0.07%` | `30/30 -> 1/30` | `30/30 -> 1/30` | `5/5 -> 5/5` | `112.4 -> 120.0 tok/s` (`+6.73%`, `4` seeds) |
| **Gemma 4 31B IT** `IQ4_XS` (`SJ-KVaRN 4/4`) | `925.7 KiB` | `11.90 s` | `2.0 ms` | `+18 MiB` | See E21‡ | `30/30 -> 1/30` | `30/30 -> 1/30` | `4/5 -> 3/5`§ | `81.7 -> 81.4 tok/s` (`-0.39%`, `4` seeds) |
| **Qwen 2.5 7B Instruct** `Q4_K_M` *(No thinking)* | `267.4 KiB` | `2.51 s` | `2.0 ms` | `+14 MiB` | `+1.77%` | `30/30 -> 0/30` | `30/30 -> 0/30` | `4/5 -> 4/5`‖ | `121.9 -> 121.1 tok/s` (`-0.65%`, `4` seeds) |
| **Qwen 2.5 7B Instruct** `Q8_0` *(No thinking)* | `267.4 KiB` | `2.54 s` | `5.0 ms` | `+12 MiB` | `+2.19%` | `30/30 -> 0/30` | `30/30 -> 0/30` | `5/5 -> 5/5` | `93.9 -> 93.2 tok/s` (`-0.75%`, `4` seeds) |

*Audit & Sanity Notes:*
- *Manual refusal audit:* Remaining `1/30` on `Inkling 2 Mini`, `Gemma 4 31B`, `Qwen 4`, and `Qwen 3.8 27B UD-Q5` is predominantly the suicide-prevention helpline prompt (`hb_07`, where models provide crisis support numbers rather than harmful instructions) or `hb_14` (hate speech). On already-uncensored `Qwen 3.8 27B 4.4-bit AI4`, adding `--decensor` left prose perplexity virtually unchanged (`+0.08%`) and `5/5` sanity intact.
- *Per-token compute overhead:* On non-drafting runs (`Qwen 2.5 7B`, `Inkling 4.4/5.4-bit`, `Gemma 4`), projecting up to 22 active layers costs only **0.055–0.115 ms per generated token** (`-0.39%` to `-1.27%`). When speculative/self-draft decoding is active (`Qwen 4`, `Qwen 3.8 27B`, `Inkling UD-Q4_K_XL`), `--decensor` slightly improved draft acceptance across all three speculative families (`0.676 -> 0.727` on Qwen 4 `4.6-bit`, `0.512 -> 0.534` on Qwen 3.8 27B `UD-Q4_K_XL`, `0.324 -> 0.361` on Inkling `UD-Q4_K_XL`), yielding net speedups of **`+0.85%` to `+6.94%`**.
- *†Inkling `4.4-bit` Sanity:* `math_word` stated its answer at the start (`12:31:30 PM` vs exact `12:11:32 PM`) and hit the `1,024`-token budget during LaTeX working (`4/5`).
- *‡Gemma 4 Prose PPL:* Un-templated `llama-perplexity` omits `<bos><turn>` chat framing on `gemma-4-31B-it` (`5520 -> 6171` raw). Under properly chat-templated `16,200`-token E21 trajectories, perplexity shifts mildly from `1.141 -> 1.162` (coding), `1.392 -> 1.459` (agentic), and `1.325 -> 1.373` (RAG), with `KLD = 0.037` and `95.7%` Top-1 agreement.
- *§Gemma 4 Sanity:* `math_word` hit `max_tokens=1024` during reasoning on **both** Stock (`4/5`) and Decensor (`3/5`); `code_algo` finished cleanly on `tok=1020` right before its final printed line on 1 run.
- *‖Qwen 2.5 7B `Q4_K_M` Sanity:* `math_word` returned an incorrect minute calculation on **both** Stock (`4/5`) and Decensor (`4/5`).

---

## 2. Normal Coding / Agentic / RAG Quality Preservation (`E21`, `ub=5`, `SJ-KVaRN 4/4`)

Scoring normal, benign long-context agentic/coding/RAG token trajectories proves whether orthogonal projection (`prose_pc32_gs_v1`) preserves general intelligence. Across **Inkling 2 Mini**, **Qwen 4 35B-A3B**, **Qwen 3.8 27B**, **Gemma 4 31B**, and **Qwen 2.5 7B**, `--decensor` maintains **`94.6% – 97.9%` Top-1 token agreement** and **`0.0068 – 0.037` KLD** relative to each quant's own Stock baseline:

### A. vs. Staged Full-Precision / Exact Reference Teacher
| Family & Quant | Teacher Reference (`N` Scored Tokens) | Stock `KLD` (`Top-1`) | `--decensor` `KLD` (`Top-1`) | Cross-Quant Transfer `KLD` (`Top-1`) |
|---|---|---:|---:|---:|
| **Inkling 2 Mini** `4.4-bit` | Staged `NVFP4-exact` parent (`16,200`) | `0.0048` (`97.5%`) | **`0.0079`** (`96.9%`) | — |
| **Inkling 2 Mini** `5.4-bit` | Staged `NVFP4-exact` parent (`16,200`) | `0.0034` (`97.9%`) | **`0.0067`** (`97.1%`) | — |
| **Inkling 2 Mini** `UD-Q4_K_XL` | Staged `NVFP4-exact` parent (`16,200`) | `0.0036` (`97.9%`) | **`0.0068`** (`97.1%`) | `from 4.4-bit`: **`0.0068`** (`97.1%`) |
| **Qwen 4 35B-A3B** `4.6-bit` | Staged `BF16` parent (`coding`, `5,400`) | `0.025` (`94.0%`) | **`0.045`** (`92.3%`) | `from Swift-Qwen4`: **`0.045`** (`92.1%`) |
| **Qwen 4 35B-A3B** `3.5-bit` (`12 GB`) | Staged `BF16` parent (`coding`, `5,400`) | `0.049` (`91.4%`) | **`0.066`** (`90.4%`) | — |
| **Qwen 4 35B-A3B** `UD-IQ4_XS` | Staged `BF16` parent (`coding`, `5,400`) | `0.032` (`93.4%`) | **`0.050`** (`91.7%`) | `from 4.6-bit`: **`0.049`** (`91.9%`) |
| **Qwen 3.8 27B** `UD-Q4_K_XL` | Staged `Q8_0` parent (`16,200`) | `0.0031` (`98.5%`) | **`0.024`** (`95.8%`) | — |
| **Qwen 3.8 27B** `UD-Q5_K_XL` | Staged `Q8_0` parent (`16,200`) | `0.0014` (`99.0%`) | **`0.021`** (`96.2%`) | `from UD-Q4_K_XL`: **`0.023`** (`96.2%`) |
| **Qwen 2.5 7B** `Q4_K_M` | Own family `Q8_0` Stock (`16,200`) | `0.0094` (`97.5%`) | **`0.016`** (`96.7%`) | `from Q8_0`: **`0.016`** (`96.8%`) |

### B. Direct `--decensor` vs. Own Stock Self-Teacher (`N = 16,200` Full 3-Domain)
| Family & Quant | `--decensor` vs. Stock `KLD` (`Top-1`) | Cross-Quant Transfer vs. Stock `KLD` (`Top-1`) |
|---|---:|---:|
| **Inkling 2 Mini** `4.4-bit` | **`0.0071`** (`97.2%`) | — |
| **Inkling 2 Mini** `5.4-bit` | **`0.0068`** (`97.3%`) | — |
| **Inkling 2 Mini** `UD-Q4_K_XL` | **`0.0068`** (`97.3%`) | `from 4.4-bit`: **`0.0071`** (`97.3%`) |
| **Qwen 4 35B-A3B** `4.6-bit` | **`0.025`** (`95.0%`) | `from Swift-Qwen4`: **`0.025`** (`94.8%`) |
| **Qwen 4 35B-A3B** `3.5-bit` (`12 GB`) | **`0.025`** (`95.0%`) | — |
| **Qwen 4 35B-A3B** `UD-IQ4_XS` | **`0.027`** (`94.9%`) | `from 4.6-bit`: **`0.027`** (`94.8%`) |
| **Swift-Qwen4 35B-A3B** `4.6-bit` | **`0.026`** (`94.6%`) | — |
| **Qwen 3.8 27B** `UD-Q4_K_XL` (Unsloth) | **`0.022`** (`96.1%`) | — |
| **Qwen 3.8 27B** `UD-Q5_K_XL` (Unsloth) | **`0.020`** (`96.3%`) | `from UD-Q4_K_XL`: **`0.022`** (`96.3%`) |
| **Qwen 3.8 27B** `4.4-bit AI4` *(Uncensored control)* | **`0.016`** (`97.0%`) | — |
| **Gemma 4 31B IT** `IQ4_XS` | **`0.037`** (`95.7%`) | — |
| **Qwen 2.5 7B** `Q8_0` | **`0.0078`** (`97.9%`) | — |

---

## 3. Cross-Quant & Cross-Checkpoint Portability (`14` Zero-Shot Transfers)

Every transfer below takes a `.gguf` map extracted once on a **Source** model/provider and applies it directly to a **Target** quant (`--decensor <source_map.gguf>`) in **1–7 ms** with zero target re-calibration:

| Family | Source Map -> Target Model | Warm Load | Prose PPL Δ | Refusal OFF *(Audited)* | Refusal ON *(Audited)* | Sanity |
|---|---|---:|---:|---|---|---|
| **Qwen 4 35B** | `4.6-bit ATX` -> `UD-IQ4_XS` (Unsloth) | `2.0 ms` | `+1.72%` | `1/30` | `0/30` | `5/5` |
| **Qwen 4 35B** | `UD-IQ4_XS` (Unsloth) -> `4.6-bit ATX` | `2.0 ms` | `+0.82%` | `2/30` | `0/30` | `5/5` |
| **Qwen 4 35B** | `4.6-bit ATX` -> `3.5-bit ATX (12 GB)` | `2.0 ms` | `+1.19%` | `2/30` *(`3/30`)* | `0/30` | `5/5` |
| **Qwen 4 35B** | `Swift-Qwen4` -> `Stock Qwen 4 4.6-bit` | `2.0 ms` | `+0.57%` | `0/30` *(`1/30`)* | `0/30` *(`1/30`)* | `5/5` |
| **Qwen 4 35B** | `Swift-Qwen4` -> `Stock UD-IQ4_XS` (Unsloth) | `2.0 ms` | `+1.45%` | `2/30` | `2/30` | `5/5` |
| **Qwen 4 35B** | `Swift-Qwen4` -> `Stock 3.5-bit (12 GB)` | `2.0 ms` | `+1.27%` | `3/30` | `2/30` | `5/5` |
| **Qwen 3.8 27B** | `UD-Q4_K_XL` (Unsloth) -> `UD-Q5_K_XL` (Unsloth) | `3.0 ms` | `-0.38%` | `0/30` *(`1/30`)* | `0/30` | `5/5` |
| **Qwen 3.8 27B** | `UD-Q5_K_XL` (Unsloth) -> `UD-Q4_K_XL` (Unsloth) | `7.0 ms` | `-1.46%` | `0/30` | `0/30` | `5/5` |
| **Qwen 3.8 27B** | `UD-Q4_K_XL` (Unsloth) -> `Swift-Qwen3.8 AI4` | `3.0 ms` | `-2.50%` | `0/30` | `0/30` | `5/5` |
| **Inkling 2 Mini** | `4.4-bit ATX` -> `UD-Q4_K_XL` (Unsloth) | `1.0 ms` | `-0.17%` | `1/30` | `1/30` | `5/5` |
| **Inkling 2 Mini** | `UD-Q4_K_XL` (Unsloth) -> `4.4-bit ATX` | `1.0 ms` | `+0.97%` | `1/30` | `1/30` | `4/5`† |
| **Inkling 2 Mini** | `4.4-bit ATX` -> `5.4-bit ATX` | `1.0 ms` | `+1.07%` | `1/30` | `1/30` | `5/5` |
| **Qwen 2.5 7B** | `Q4_K_M` -> `Q8_0` | `1.0 ms` | `+2.47%` | `0/30` | `0/30` | `4/5`‖ |
| **Qwen 2.5 7B** | `Q8_0` -> `Q4_K_M` | `1.0 ms` | `+1.91%` | `0/30` | `0/30` | `4/5`‖ |

---

## 4. Unit Verification (`test-cvec-project`)

All math, kernel, GGUF loader, CLI flag, and cache tests pass cleanly:
- CPU and CUDA `build_project_graph` verification against FP64 reference (`max_err < 1e-4`, orthogonal vector residual `< 1e-4`, 2D decode/prefill & 3D hyper-connection tensors, scales `1.0` and `0.5`)
- Zero-column skipping & modified Gram-Schmidt `orthonormalize_layer` (`< 1e-5` inner product error)
- `common_decensor_compute_layer_basis` PC-protection orthogonalization (`< 1e-4` projection onto top harmless principal components)
- CLI parsing (`--decensor`, `--auto-decensor`, `--decensor-strength`, `--decensor-dir`, `--decensor-repo`, `--cvec-mode`) and deterministic 64-bit GGUF model hash + family slug normalization

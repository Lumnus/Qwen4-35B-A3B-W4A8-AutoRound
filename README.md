---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- qwen
- qwen4
- moe
- quantized
- compressed-tensors
- w4a8
- int4
- int8
- autoround
- vllm
- intel-xpu
- intel-arc
---

# Qwen4-35B-A3B-W4A8-AutoRound: Qwen4-35B-A3B, W4A8 (int4 experts, INT8 activations)

> [!Note]
> Produced for and tested with the kit [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) (`main`), on Intel Arc Pro B70 cards. This is a generic AutoRound INT4/INT8 checkpoint in compressed-tensors format: any AutoRound INT4/INT8-capable engine can run it, or be adapted to run it. What was and was not tested is under [Limitations](#limitations).

Lumnus is not affiliated with or endorsed by Intel, the Qwen team or the vLLM project; product names describe what this runs on and is built from.

This is a quantization of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B parameters with 3B active, plus a 20B n-gram embedding and a 2B MTP layer, as the base card counts them; 40 layers, 256 experts, 8 routed + 1 shared per token). The matrix multiplies of the dense parts and the experts run on the card's integer units: int4 weights for the routed experts, INT8 weights for the dense parts, per-token dynamic INT8 activations throughout.

The repository (Lumnus/Qwen4-35B-A3B-W4A8-AutoRound) holds a single checkpoint, tuned with 200 AutoRound iterations. Later checkpoints are published as new tags (see [Revisions](#revisions)).

## What is quantized, and what is not

| part | storage | activations |
|---|---|---|
| Routed experts (gate/up/down, 256 per layer, 40 layers) | int4, symmetric, group size 128, `pack-quantized` | per-token dynamic INT8 (W4A8) |
| Attention q/k/v/o projections (sparse-attention layers) | INT8 weights, per channel, symmetric | per-token dynamic INT8 (W8A8) |
| Gated DeltaNet in/out projections | INT8 | INT8 |
| Shared expert (gate/up/down) and shared-expert gate | INT8 | INT8 |
| Hyper-connection up, down and block-inject projections; final hyper-connection mixer up and down | INT8 | INT8 |
| PLE key/value projection | INT8 | INT8 |
| LM head | INT8, calibrated | INT8 |
| Router (`mlp.gate`), GDN `in_proj_a` / `in_proj_b`, sparse-attention indexer projection | BF16 | BF16 |
| MTP layer (the built-in multi-token-prediction head): every linear, the shared expert and the 256 routed experts | INT8 weights, per channel, symmetric, round-to-nearest (not AutoRound-tuned) | per-token dynamic INT8 (W8A8) |
| MTP router, MTP norms, MTP indexer projection | BF16, bit-identical to the base | BF16 |
| Token embedding, vision tower | BF16, as in the base | BF16 |
| PLE n-gram table | INT8, one scale per row; this repository ships the INT8 table, not the base's BF16 shards (see below) | n/a (lookup) |

The `quantization_config` in `config.json` lists the exact module patterns (`compressed-tensors`, format `mixed-precision`).

**The PLE n-gram table.** The 20B-parameter n-gram embedding table (41 GB in BF16) is not a quantization target of the tuning. We derive an INT8 per-row-scale table from it and ship that: `ple_ngram_int8_rowscale.safetensors`, 21,120,477,464 bytes, relative L2 error 0.6468 % against BF16 on the full table. The base model's BF16 n-gram shards are not in this repository; if you want the BF16 table, take it from the base repository. The engine reads the INT8 table through `--engram-config`. It needs about 21.1 GB of host memory for it when it is held in RAM, or reads rows from disk through a cache (cost in [Measured results](#measured-results)).

**The MTP head.** The base model's built-in multi-token-prediction head is quantized to INT8 W8A8 by round-to-nearest, with no tuning. Against the BF16 head, on 4,080 tokens of real hidden states from the tuned target (a torch reference on CPU, not the engine): the head's logits differ by KL 0.050 nats with top-1 agreement 92.0 %, and its next-token hit rate against the text is 58.9 % against 58.8 % for the BF16 head. On the engine the INT8 head's acceptance is level with the BF16 head's (rows in [Measured results](#measured-results)). The rest of the checkpoint is unchanged from the weights the other rows were measured on (400 sampled body tensors compared byte-identical, every index key present).

Weight shards: `model-asm-*.safetensors` hold the quantized parts (dense layers, experts, MTP head) and the base tensors that stay BF16; `ple_ngram_int8_rowscale.safetensors` is the INT8 n-gram table. The repository also holds `model.safetensors.index.json` (95,505 keys, six shards; it no longer points at the base's BF16 n-gram shards), `config.json`, the processor and generation configs, the base's tokenizer files (`tokenizer_config.json`, `tiktoken.model`, `tokenization_qwen4.py`, `qwen4_detector.py`, `processing_qwen4.py`, `encoding_qwen4.py`), `chat_template.jinja` and `LICENSE`.

The `chat_template.jinja` in this repository is the base model's own template, the one the measurements used.

## How it was quantized

Method: [Intel AutoRound](https://github.com/intel/auto-round) (signed gradient descent on rounding and min/max scales, block-wise tuning) with activation quantization in the loop, so the tuning sees the same INT8 per-token activation rounding the engine applies at serving time. Produced with Lumnus' AutoRound fork ([github.com/Lumnus/auto-round](https://github.com/Lumnus/auto-round)), which adds Qwen4 support and the INT8-activation scheme to Intel's AutoRound. One fresh pass from plain rounding (not a warm start), 200 iterations per block, learning rate 0.005, batch 8, 128 samples of 2,048 tokens, 40 decoder blocks, then a separate head pass. The MTP head is not part of the tuning: it is quantized to INT8 afterwards by round-to-nearest (see above). The AutoRound default recipe for iterations, samples, sequence length and batch size is the same. The run was interrupted once by an infrastructure restart after block 11 and resumed from the saved block state; the export was checked against the tune.

Calibration text, by category (proportions of the sample set: 37.5 / 25 / 18.75 / 18.75 %):

1. General English text: the public `pile-10k` subset of The Pile (web, books, papers, code).
2. Agent transcripts: synthetic tool-using sessions generated in a sandbox on public projects, rendered with the model's chat template, English with tool-call markup.
3. Code: Python source of vLLM (Apache-2.0).
4. Bulgarian: Bulgarian Wikipedia articles.

Private session captures were excluded from the calibration data.

Verification of the export: complete (no missing tensors, 94,081 tensors in the W4A8 run's check), and the tuned weights sit within our weight-error bound against BF16 except 4 of 30,720 expert projections (relative L2 0.154 to 0.182 against our 0.15 bound).

Tuning attention runs dense: every sample is 2,048 tokens and the indexer selects 2,048, so the sparse selection is the whole causal window during calibration (sparse behaviour past 2K tokens was not part of the calibration).

## Engine

The measured rows were taken with the kit's engine (the `l35` line, built on vLLM 0.35.0rc2) with our build of vllm-xpu-kernels 0.1.18, on Intel Arc Pro B70 cards; the checkpoint was produced for it and tested on it. The checkpoint itself is a generic AutoRound INT4/INT8 checkpoint in compressed-tensors format (format `mixed-precision`); any AutoRound INT4/INT8-capable engine can run it, or be adapted to run it.

The numbers in this card were measured on the fork at commit `8b5c7c4e0f` with kernels at `611481e14f` (wheel `0.1.18+l35.k35h`), unless a row says otherwise. The release branch `l35` of the engine is at `34534f032e`, the commit after `8b5c7c4e0f`; that commit carries one change relevant to serving: request validation accepts `reasoning_effort: "ultra"`.

Where to get it:

1. Kit with presets and run scripts: [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) (`main`, Apache-2.0), presets `q4m2-l35d8d-8` (2 cards) and `q4m1-l35d8d-8` (1 card), started with `l35/engine/serve.sh qwen4-35b-a3b <preset>`.
2. Engine: [github.com/Lumnus/vllm](https://github.com/Lumnus/vllm), branch `l35`.
3. Kernels: [github.com/Lumnus/vllm-xpu-kernels](https://github.com/Lumnus/vllm-xpu-kernels), branch `l35`.

### How to run it

One engine instance on two cards (tensor parallel 2 with expert parallel), the form we measured. The flags are the ones the measured serving definition uses; the environment variables come with the kit preset.

```bash
# environment (kit preset sets the full block)
export VLLM_XPU_W4A8_FUSED_MOE=1 VLLM_XPU_MOE_ENTRY_QUANT=1 VLLM_XPU_MOE_SHARED_IN_GATHER=1 \
       VLLM_XPU_HC_UP_FUSED=3 VLLM_XPU_HC_DOWN_FOLD=1 VLLM_XPU_ATTN_META_ONCE=1 \
       VLLM_XPU_MOE_TOPK_ROUTE=1 VLLM_XPU_MOE_ROUTE_FUSED=1 VLLM_TARGET_DEVICE=xpu

vllm serve <this-repo-dir> --trust-remote-code --language-model-only \
  --served-model-name qwen4-35b-a3b --dtype bfloat16 \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --kv-cache-dtype int8_per_token_head \
  --attention-backend FLASH_ATTN --attention-config '{"int8_prefill_dot":"sycl_qk_pv"}' \
  --hf-overrides '{"text_config": {"indexer_n_heads": null}}' \
  --quantization-config '{"targets":{"re:.*lm_head$":"int8_per_channel","re:.*\\.mlp\\.experts$":{"activation":"int8_per_token"}}}' \
  --engram-config '{"cpu_offload":true,"int8_table_path":"<this-repo-dir>/ple_ngram_int8_rowscale.safetensors"}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"dflash","model":"<drafter-dir>","num_speculative_tokens":7,"draft_tensor_parallel_size":2,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","attention_backend":"TRITON_ATTN"}'
```

What the flags choose:

1. `--attention-backend FLASH_ATTN` with `indexer_n_heads: null` runs the model's attention dense, which is the faster mode and the one we recommend. Dropping those two arguments (and `int8_prefill_dot`) switches to the model's sparse attention (QSA); see [Dense and sparse attention](#dense-and-sparse-attention).
2. One card: `--tensor-parallel-size 1`, no `--enable-expert-parallel`, `--gpu-memory-utilization 0.93`, `"draft_tensor_parallel_size":1`.
3. Without the drafter, remove `--speculative-config`; the speed rows below say which row runs which.
4. `--engram-config` with `"cpu_offload":true` holds the INT8 table in host RAM. A `disk_offload` form with a row cache reads rows from disk and costs speed (numbers below).
5. Drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0), or our INT8 W8A8 round-to-nearest copy of it, [Lumnus/Qwen4-35B-A3B-Dflash2-INT8](https://huggingface.co/Lumnus/Qwen4-35B-A3B-Dflash2-INT8). The W8A8 copy is what the 2-card command above names.
6. Sampling: take the base model's recommendations (thinking: temperature 1.0, top-p 0.95, top-k 20, presence penalty 0.0; non-thinking: temperature 0.7, top-p 0.80, top-k 20, presence penalty 1.5).
7. Built-in MTP head instead of the drafter: replace `--speculative-config` with `'{"method":"mtp","num_speculative_tokens":3}'`, and make the experts' activation target in `--quantization-config` skip the `mtp.` layers (the default `re:.*\.mlp\.experts$` target also matches `mtp.layers.0.mlp.experts`). The kit carries no preset for this form.
8. Reasoning effort and the tokenizer. The tokenizer files in this repository are the base model's, unchanged. The base model's own Python chat encoder accepts the effort values `xhigh`, `high`, `low` and `off`; with it, `reasoning_effort: "medium"` came back as HTTP 400 on the engine (two agent runs, 10 of 10 requests refused), and `none` is refused by the same code path (read from the encoder, not sent). `minimal` and `max` were not sent with the stock files. Map the value in your gateway, or use one of the four the encoder accepts. `ultra` is refused by the engine's request validation in either case.

## Measured results

Two cards unless a row says one card: Intel Arc Pro B70, tensor parallel 2 with expert parallel on two cards, tensor parallel 1 on one card (device-memory utilisation 0.93); dense attention, INT8 per-token-head KV cache, `--max-model-len 262144`, 4 slots, no other client on the engine in any row. Every row runs on the engine in [Engine](#engine) (fork `8b5c7c4e0f`, kernels `611481e14f`). Single runs unless a cell shows two (rep 0 / rep 1: consecutive runs of the same row). Differences under about 10 % on one run are not findings.

Speed rows: decode at 1 and 4 streams (512 generated tokens, about 450-token prompts); one uncached 32K-token prompt; 16 streams of about 1,900-token prompts, 256 generated (4 run, 12 queue); and code (temperature 0) and prose (temperature 0.7) sets of 4 prompts x 2 reps x 512 tokens, with the mean tokens emitted per draft step. KV is the engine's boot-line capacity in tokens; "x262K" divides it by the context length.

### Speed and capacity, two cards

| configuration | KV tokens (x262K) | decode, 1 stream, tok/s (rep 0 / 1) | decode, 4 streams, tok/s | 32K prompt, time to first token | code set tok/s (tokens per draft step) | prose set tok/s (tokens per draft step) |
|---|---|---|---|---|---|---|
| no drafter, PLE from disk | 3,299,398 (12.59) | 105.8 / 104.7 | 317.6 / 331.7 | 3.02 s (10,510 tok/s) | not run | not run |
| no drafter, PLE in RAM | 3,297,327 (12.58) | 112.5 / 113.5 | 330.9 / 348.4 | 2.87 s (11,080 tok/s) | not run | not run |
| DFlash2, INT8 W8A8 drafter, PLE from disk | 2,533,834 (9.67) | 139.2 / 389.8 | 379.7 / 449.1 | 3.36 s (9,477 tok/s) | 373.7 (5.58) | 133.4 (2.05) |
| DFlash2, BF16 drafter, PLE from disk | 2,508,107 (9.57) | 176.6 / 149.0 | 391.0 / 667.0 | not run | 360.1 (5.55) | 135.1 (2.14) |
| **built-in MTP head, INT8 (shipped)**, 3 draft tokens, PLE from disk | 2,713,349 (10.35) | 197.6 / 196.1 | 427.6 / 381.8 | not run | 201.8 (2.94) | 131.4 (2.01) |
| built-in MTP head, BF16 (reference, not shipped), 3 draft tokens, PLE from disk | 2,663,201 (10.16) | 131.9 / 138.6 | 344.8 / 390.2 | not run | 198.2 (2.96) | 129.0 (2.03) |

16 streams x 2K prompts, aggregate prefill tok/s (queue included): no drafter 2,362.9 with the PLE on disk and 2,765.8 in RAM; INT8 W8A8 DFlash2 4,560.2. The decode 1-stream and 4-stream cells of the drafter rows swing with the prompt and with acceptance (the INT8 DFlash2 row reads 139.2 then 389.8 on two consecutive reps); the code and prose sets are the steadier comparison.

Reading:

1. **DFlash2 against no drafter, set rate:** code 373.7 tok/s on the W8A8 drafter. The no-drafter code and prose sets were not run, so the gain is read from the decode rows (105.8 / 104.7 against 139.2 / 389.8) and is not stated as a ratio.
2. **INT8 W8A8 drafter against the BF16 drafter, same checkpoint and engine:** code set 373.7 against 360.1 tok/s (+13.6, +3.8 %); prose 133.4 against 135.1 (-1.7, -1.3 %); tokens per draft step code 5.58 against 5.55 (+0.03, +0.5 %), prose 2.05 against 2.14 (-0.09, -4.2 %); KV 2,533,834 against 2,508,107 (+25,727, +1.0 %). The drafter's codebooks stay BF16, so the memory gain is small.
3. **INT8 MTP head against the BF16 head, same checkpoint and engine:** mean tokens per draft step code 2.941 against 2.964 (-0.023, -0.8 %), prose 2.009 against 2.027 (-0.018, -0.9 %); set rate code 201.8 against 198.2 tok/s (+3.6, +1.8 %), prose 131.4 against 129.0 (+2.4, +1.9 %); decode, 1 stream, second rep, 196.1 against 138.6 (+57.5, +41.5 %); 4 streams, first rep, 427.6 against 344.8 (+82.8, +24.0 %); KV 2,713,349 against 2,663,201 (+50,148, +1.9 %). Acceptance is level; the decode rows are single prompts that swing with the prompt (the BF16 head's own two reps read 131.9 and 138.6), so the set rates are the steadier comparison, and they differ by under 2 %. Acceptance per draft position, code: INT8 0.964 / 0.701 / 0.276 against BF16 0.959 / 0.725 / 0.280; prose: 0.657 / 0.282 / 0.071 against 0.668 / 0.282 / 0.078. The gates pass (see [Gates and tool calling](#gates-and-tool-calling)).
4. **Drafter against the INT8 MTP head, code set:** DFlash2 (W8A8) 373.7 against 201.8 tok/s (+171.9, +85.2 %, derived); prose 133.4 against 131.4 (+2.0, +1.5 %, derived).
5. **PLE in RAM against PLE from disk, no drafter, steady state:** the disk form runs warm (row cache primed by an earlier boot) at 1 stream 104.0 against 113.5 tok/s (-9.5, -8.4 %), 32K prompt 3.05 s against 2.87 s (+0.18 s, +6.3 %), 2K x 16 prefill 2,388.3 against 2,765.8 tok/s (-377.5, -13.6 %); KV equal within 0.1 %. The disk form uses a 4 GiB row cache; the engine's default is 8 GiB and no row exists for it.

### Speed and capacity, one card

| configuration (PLE from disk) | KV tokens (x262K) | decode, 1 stream (rep 0 / 1) | decode, 4 streams | 32K time to first token | code set tok/s (per step) | prose set tok/s (per step) |
|---|---|---|---|---|---|---|
| no drafter | 669,860 (2.56) | 93.5 / 92.4 | 267.1 / 265.5 | 3.64 s (8,768 tok/s) | not run | not run |
| DFlash2, INT8 W8A8 drafter | 416,168 (1.59) | 183.5 / 280.0 | 267.0 / 351.2 | 4.10 s (7,765 tok/s) | 285.2 (5.43) | 111.2 (2.15) |
| built-in MTP head, INT8 (shipped), 3 draft tokens | 412,922 (1.58) | 153.9 / 149.6 | 334.1 / 331.3 | 3.94 s (8,084 tok/s) | 157.1 (2.89) | 107.0 (2.03) |
| DFlash2, BF16 drafter | 395,486 (1.51) | 307.5 / 257.6 | 378.0 / 286.5 | 4.12 s (7,749 tok/s) | 279.4 (5.42) | 110.2 (2.14) |

One card against two, dense, no drafter: 1 stream 92.4 against 104.7 tok/s (-12.3, -11.7 %), 4 streams 267.1 against 317.6 (-50.5, -15.9 %), 32K prompt 3.64 s against 3.02 s (+0.62 s, +20.5 %), KV 669,860 against 3,299,398 (-2,629,538, -79.7 %). On one card the drafter's KV cost is large: 416,168 tokens against 669,860 for the dense form (-253,692, -37.9 %, derived), about 1.6 contexts of 262K. The one-card form is a fallback; we measured less on it (no quality row, no quality gates beyond the engine gates).

### Dense and sparse attention

The model's attention is a hybrid of Gated DeltaNet layers and sparse-attention (QSA) layers. We serve it **dense** by default (the QSA layers attend to the full window; faster, and deterministic across cold and warm prefix-cache runs). The **sparse** mode runs the QSA indexer and its top-2,048 selection and is supported on the same engine with the same checkpoint.

| sparse mode (same engine, PLE from disk) | KV tokens | decode, 1 stream | 32K time to first token | gates |
|---|---|---|---|---|
| 2 cards, no drafter | 2,826,355 (dense 3,299,398: -473,043, -14.3 %) | 104.4 (dense warm-disk 103.8; see note) | 3.56 s (dense 3.02 s: +540 ms, +17.9 %) | burst, burst with prefix hits, structured output pass; cold-vs-warm prefix-cache check fails |
| 2 cards, DFlash2 W8A8 | 2,058,142 (dense + drafter 2,533,834: -475,692, -18.8 %, derived) | not run | not run | burst, burst with prefix hits, structured output pass; cold-vs-warm fails; prose 2.14 tokens per draft step |
| 1 card, no drafter | 564,901 (dense 669,860: -104,959, -15.7 %, derived) | not run | 4.74 s (dense 3.64 s: +1.10 s, +30.2 %, derived) | burst, burst with prefix hits, structured output pass; cold-vs-warm fails |

Long context on sparse, 2 cards, no drafter: needles at 16K, 64K and 128K tokens (depths 10 / 50 / 90 %) all found; a 64K-token document with 5 multi-fact questions x 2 reps: 8 of 10 (question 2 missed in both reps). A dense 200-iteration long-context row was not run; for the 25-iteration edition on an earlier engine tree dense and sparse read the same (needles 9/9 both, document 9/10 both).

The dense row used for the 1-stream comparison is the warm-disk row (103.8 tok/s, 32K 3.05 s); its decode against the sparse row is within noise.

**Sparse mode is not deterministic across cold and warm runs.** The cold-vs-warm prefix-cache check diverges in sparse mode (token-level differences between two cold runs and between a warm and a cold run) and passes in dense mode. The cause traces to the sparse path (indexer top-k ties amplified by the split-K attention order), not to the checkpoint.

### Quality

Dense, 200 iterations, on the engine above, thinking off, 1,024 answer tokens, MMLU 800 questions / TruthfulQA-MC1 790 questions, temperature 0, repetition probe 0.0 on all rows:

| edition / engine | MMLU | TruthfulQA-MC1 | unparsed |
|---|---|---|---|
| **this checkpoint** (200 iterations), fork `8b5c7c4e0f` | 0.789 | 0.799 | 3 |
| same weights, earlier engine tree | 0.791 | 0.806 | 1 |
| the 25-iteration edition of the same tuning, earlier engine tree | 0.816 | 0.785 | 4 |

Paired exact tests (McNemar): the same weights on the two engine trees are level (MMLU only-one / only-other 32 / 30, p 0.90; TruthfulQA 16 / 10, p 0.33); the 25-iteration against the 200-iteration edition on the same tree: MMLU 72 / 50 (p 0.057), TruthfulQA 37 / 48 (p 0.28). The 25-versus-200 differences are not significant and point opposite ways on the two sets (MMLU favours 25 iterations by 2.5 points on the earlier tree, TruthfulQA favours 200 by 2.1).

Thinking on, reasoning effort high, 300 MMLU / 200 TruthfulQA-MC1 questions, 4,448-token budget: MMLU 0.877, TruthfulQA-MC1 0.880 (3 unparsed; reasoning length mean 202.9 tokens, median 66, maximum 4,448). No thinking-on row exists for the 25-iteration edition.

Fidelity to the BF16 base, whole-model logits on held-out text (CPU, 4 samples per row; KL in nats, top-1 agreement): plain rounding 0.2036 in-sample / 0.856; 25 iterations 0.1390 / 0.885 held out; **200 iterations 0.1154 / 0.898 held out** (-0.0236, -17.0 % against 25 iterations; top-1 +1.3 points). On the tuning's own head pass (8,192 held-out rows, card BF16): KL 0.0522 (200 iterations) against 0.0765 (25 iterations), -0.0243, -31.8 %; top-1 0.931 against 0.913.

We have no task-accuracy row of the BF16 base on this instrument; the fidelity numbers above are the comparison to BF16 we have.

### Gates and tool calling

On the engine above, every configuration in the two-card and one-card speed tables except the PLE-in-RAM row passed: burst (0 of 90 bad), burst with prefix-cache hits (0 of 267), structured output (36 ok, 18 plain-ok, engine alive), the cold-versus-warm prefix-cache restore at 1,600+ tokens (no divergence), and the greedy capture (no garbage; 256-token captures identical to the dense reference on the drafter rows). The boot journals show 0 tracebacks, 0 device-lost, 0 out-of-memory and no new `xe` fault lines. The command line above is composed from gated parts (dense 2-card gates, the W8A8 drafter's gates, PLE in RAM as a speed row); booted as one definition it came up in 240.6 s with KV 2,531,480 tokens, answered generation, one tool call and `reasoning_effort` none and high with HTTP 200.

Tool calling, one run of 10 agent tasks at effort medium on the DFlash2 form (the measured engine loaded a tokenizer directory whose chat encoder maps the effort names; the files here are the base's): 10 of 10 completed, 0 false "done" claims, tool-call JSON and schema valid in 100 % of calls, median 5 turns. 89 % of tool turns carry no visible text; a client that shows only visible text shows silence between tool calls.

## Limitations

1. Limited testing. What was run is above: engine gates, MMLU 800 and TruthfulQA 790 at one effort off and 300 / 200 with thinking on, one agent-task run, fidelity to BF16 on CPU, needles to 128K on the sparse mode. Long agentic workloads, coding benchmarks, a soak run, and a task comparison against the BF16 base are not done.
2. All rows were measured with the kit's engine on Intel Arc Pro B70 (Battlemage) cards, two cards and one card.
3. Context: served at 262,144 tokens; the base model supports 1,048,576 natively and we did not test beyond 262,144. Needle retrieval was measured to 128K, on the sparse mode with this checkpoint.
4. Vision: the vision tower is in the checkpoint unchanged and the measured engine runs with `--language-model-only`; image input has not been tested with this checkpoint.
5. Tuning fits its calibration samples: against a plain-rounding control on disjoint text from the same sources, 25 to 40 % of the tuning gain does not transfer (at block 39 the 200-iteration pass removes 57 % of plain rounding's drift on its calibration samples and 44 % on held-out text). Quality between the 25- and 200-iteration editions is not settled at this sample size.
6. The INT8 PLE table costs speed when it is read from disk instead of held in RAM (numbers above); the RAM form needs about 21.1 GB of host memory.
7. Sparse attention is not deterministic across cold and warm prefix-cache runs (above); dense is.
8. `ultra` reasoning effort is refused by the engine's request validation; with the base's chat encoder, `medium` and `none` are refused as well (see "How to run it", item 8).
9. About 89 % of tool turns carry no visible text.
10. The 1-card form has no quality row and no needle row; the 2-card drafter forms have no 32K / 16 x 2K row for the BF16 drafter or for either MTP head; tool calling and quality were not run with the MTP head as the drafter.
11. Every row except the MTP rows was measured on the same weights with the base's BF16 MTP head in the directory (unused by those rows); the INT8 MTP head is the one this repository ships and its rows are the MTP rows.
12. Single runs. Differences under about 10 % on one run are not findings.

## Revisions

Derived from base revision `849378c8` of Qwen/Qwen4-35B-A3B; the INT8 MTP head is quantized from that revision's MTP weights, not from the later `Update MTP weights (1207)` (`e45bb952`). `main` carries the recommended checkpoint. This one is tagged `v1`. Successor checkpoints (for example a run with a larger calibration set) are published as new commits on `main` with their own tag; older tags stay available through `revision="v1"`.

## License and attribution

This repository is a derivative work of Qwen4-35B-A3B and carries the base model's own license, the Apache License 2.0; the `LICENSE` file from the base model is included unchanged. Changes, as the license asks us to state them: the weights in this repository are modified from the base by quantization (the table above lists which tensors changed and how, including the INT8 n-gram table and the INT8 MTP head); the unmodified base tensors are the ones the table marks BF16 "as in the base". The base model's weights, tokenizer and chat encoder are the work of the Qwen team.

Quantization tooling: [Lumnus' AutoRound fork](https://github.com/Lumnus/auto-round), a fork of [Intel AutoRound](https://github.com/intel/auto-round) (Apache-2.0). Engine: [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) with the B70 patch series of the kit; see the kit's credits for the people whose work it builds on. Drafter: RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0); [Lumnus/Qwen4-35B-A3B-Dflash2-INT8](https://huggingface.co/Lumnus/Qwen4-35B-A3B-Dflash2-INT8) is our round-to-nearest quantization of it. The calibration texts keep their own licenses (The Pile subset, Bulgarian Wikipedia under CC BY-SA, vLLM under Apache-2.0).

The quantization work in this repository (the modified tensors, `model-asm-*`, and the INT8 n-gram table) is offered under the same Apache License 2.0 as the base; no other license applies to this repository.


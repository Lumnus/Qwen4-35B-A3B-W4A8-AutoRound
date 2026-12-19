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

# Qwen4-35B-A3B-W4A8-AutoRound

A standard AutoRound W4A8 checkpoint of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in compressed-tensors format: int4 routed experts, INT8 (W8A8) for the dense parts, the MTP head and the PLE n-gram table (shipped as INT8, 21 GB), per-token dynamic INT8 activations. Router and vision tower stay BF16 as in the base. Produced with Lumnus' [AutoRound fork](https://github.com/Lumnus/auto-round), with the INT8 activation rounding in the tuning loop (200 iterations).

## Where it runs

A universal checkpoint, not tied to any one GPU: INT4/INT8 AutoRound weights in compressed-tensors format, for any GPU with INT8 and INT4 math: Intel, AMD, NVIDIA Ampere (RTX 3090) and newer. The engine has to read the INT8 PLE table; our fork does on Intel GPUs, stock vLLM has no loader for it on any GPU. On Intel Arc Pro B70 the kit [Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) adds tuned presets.

## The INT8 PLE table

`ple_ngram_int8_rowscale.safetensors` (21.1 GB) is the only n-gram table in this repository. Each row is its int8 values followed by one float32 scale (`x = q * scale`); the format, the builder and the loader are in [docs/ple-int8.md](https://github.com/Lumnus/b70-flash-next/blob/main/docs/ple-int8.md) and the `l35` branch of [Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35). To run it on NVIDIA or AMD, port the loader. The standard BF16 table is in the base, [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Quick start

With [Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35), from a local download:

```bash
vllm serve <MODEL_PATH> --trust-remote-code \
  --engram-config '{"cpu_offload":true,"int8_table_path":"<MODEL_PATH>/ple_ngram_int8_rowscale.safetensors"}'
```

On Intel Arc Pro B70, with the kit (2 cards or 1 card, 262,144 context):

```bash
MODEL_PATH=<MODEL_PATH> VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 \
  l35/engine/serve.sh qwen4-35b-a3b q4m2-l35d8d-8   # 1 card: q4m1-l35d8d-8
```

## Results

2 x Arc Pro B70, kit engine `l35` (vLLM 0.35.0rc2 line), dense attention, DFlash2 INT8 drafter (below), thinking off.

| measure | result |
|---|---|
| MMLU (800) / TruthfulQA MC1 (790) | 0.789 / 0.799 |
| Decode, code set | 373.7 tok/s (5.58 tokens per draft step) |
| Decode, prose set | 133.4 tok/s (2.05 tokens per draft step) |
| 32K prompt, time to first token | 3.36 s (9,477 tok/s) |
| KV cache capacity | 2,533,834 tokens |

## Drafter

Speculative decoding with [Lumnus/Qwen4-35B-A3B-Dflash2-INT8](https://huggingface.co/Lumnus/Qwen4-35B-A3B-Dflash2-INT8); the built-in INT8 MTP head also works.

## Known limits

1. Vision is in the checkpoint but untested; the measured engine runs language-only.
2. The base chat encoder rejects some `reasoning_effort` values (see the base card); map them in your gateway.

Tag `v1`.

## License and attribution

Derivative of Qwen4-35B-A3B under the Apache License 2.0; `LICENSE` is the base's, unchanged. The quantization modified the weights as described above. Base model, tokenizer and chat encoder by the Qwen team. Quantization with Lumnus' fork of [Intel AutoRound](https://github.com/intel/auto-round) (Apache-2.0). Drafter upstream: RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0). Lumnus is not affiliated with Qwen, Intel or the vLLM project.

# AGENTS — Qwen4-35B-A3B-W4A8-AutoRound

This repository holds the text and configuration files of the Hugging Face model repository `Lumnus/Qwen4-35B-A3B-W4A8-AutoRound`: `README.md` (the model card), `config.json`, the tokenizer files and their Python helpers, `chat_template.jinja`, the generation and processor configs, `model.safetensors.index.json`, `LICENSE` and `MANIFEST.sha256`. The weight files (`*.safetensors`, including the INT8 n-gram table) are not in git. They live on Hugging Face, and `MANIFEST.sha256` lists every file of the release with its sha256, weights included.

## What an edit here does

README, config and template edits made here are what the Hugging Face upload publishes: the upload takes every non-weight file from a clean checkout of `main`. Edit, commit to `main`, push; nothing else carries the text.

1. `README.md` is the model card, front matter included. It is public text. Every number in it comes from a measurement of this checkpoint on the engine the row names; if a row was not measured, the card says so. Do not borrow a number from a neighbouring checkpoint.
2. `config.json`: the loader reads `quantization_config` and the model keys. Only the `provenance` text there is free to edit.
3. The tokenizer files, `chat_template.jinja` and the `*.py` helpers are the base model's, unchanged; the card says so. Change them only when the card changes with them.
4. `MANIFEST.sha256` holds one `sha256  name` line per release file except `README.md`. When a non-weight file changes, regenerate its line with `sha256sum`. Weight lines change only when the weights change.
5. `LICENSE` is the base model's Apache License 2.0 text, unchanged.

## Conventions

1. No internal hostnames, paths, tracker labels or session references in any file here: everything is public.
2. The engine and run kit: https://github.com/Lumnus/b70-flash-next/tree/v0.35.0-b70.8 (release `v0.35.0-b70.8`). The drafter: `Lumnus/Qwen4-35B-A3B-Dflash2-INT8`.
3. Direct to `main`, no private branches. This repository is canonical on Forgejo and mirrored to GitHub; push to Forgejo only.

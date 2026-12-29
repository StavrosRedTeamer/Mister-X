# Changelog

## 0.2.0

- `misterx diff`: which rows and tensors changed between two GGUF files, and which words read the changed rows (experimental).
- `misterx edit`: save changed rows, switch them on and off in a working copy, check them with questions.
- `--server` is found in the PATH and `--tokenizer` for Qwen 4 is downloaded from Hugging Face and checked, when not given.
  Before, both were required.
- A long sentence, a missing llama-server or a busy port is now noticed before the working copy is made.
- GGUF files joined with `llama-gguf-split --merge` are read.

## 0.1.0

- `misterx info`, `rows`, `off` and `ui`.

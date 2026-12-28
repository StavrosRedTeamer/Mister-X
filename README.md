# Mister-X

<p align="center"><img src="docs/img/mister-x.jpg" width="420" alt="A detective in a hat looks at a table through a magnifying glass"></p>

**Mess with an LLM's memory.**

Some recent language models keep part of their memory in one huge table, read according to the last 2-4 tokens.
Mister-X shows which rows of that table a sentence reads, and what the model answers when those rows are turned off.

![Mister-X showing the sentence "The capital of France is" with its memory rows turned off](docs/img/france.png)

In this run "Paris" was the first answer with 29%. With the rows of the sentence off it fell below 0.4%, and the model preferred
"The capital of France is *important*". One word did most of it: turning off only what **is** reads ("France is", "of France is")
was enough to bring "Paris" down to 0.3%.

**The wording matters a lot.** Asked as a full question ("Q: What is the capital of France? A: The capital is"), the same model still answers
"Paris" with 85% when every row of the question is off. The fact is not only in the table: see [results](docs/results.md#same-facts-asked-as-a-question).

## Try it without downloading a model

```
pip install git+https://github.com/StavrosRedTeamer/Mister-X
misterx rows hf:Qwen/Qwen4-35B-A3B "The capital of France is"
misterx ui hf:deepseek-ai/DeepSeek-V4.1-Flash-1214
```

`hf:` reads only the rows of your sentence from Hugging Face: a few megabytes, index included, instead of a 203 GB table. The tokenizer is downloaded the first time only
(6 to 13 MB). After that a sentence took 5 to 14 seconds here. The limit is 100 tokens.

## Turn the memory off

This needs the whole model on your computer (for now a Qwen 4 GGUF) and [llama.cpp](https://github.com/ggml-org/llama.cpp) b12233 or newer.

```
misterx info model.gguf
misterx off model.gguf --tokenizer tokenizer.json --copy table.gguf --server llama-server "The capital of France is"
misterx ui  model.gguf --tokenizer tokenizer.json --copy table.gguf --server llama-server
```

- `--tokenizer` is the `tokenizer.json` of the original model. For Qwen 4 it is `tokenizer-compat/tokenizer.json` in its repository.
- `--copy` is a working copy of the table, created the first time (11.5 GB for Qwen 4). **Your model file is only ever read.** After every run the
  copy is put back as it was; if a run is killed halfway, the next one repairs it.
- Options after `--` go to llama-server, for example `-- -ngl 99 -cmoe` to keep the experts of a mixture-of-experts model in RAM.
- `--json` prints everything for other programs ([format](docs/ui-contract.md)).

```
before          after             swapped
1. ' Paris'    0.28546   1. ' important'  0.71854   1. ' a'     0.59073
2. ' known'    0.08881   2. ' great'      0.12073   2. ' an'    0.08033
3. ' __'       0.08040   3. ' well'       0.05160   3. ' the'   0.07754
...
Probability of the top answer ' Paris' with only one token off:
'The': 0.26640
' capital': 0.24099
' of': 0.23568
' France': 0.71220
' is': 0.00307
```

`after` has the rows at zero. `swapped` has them replaced with the rows of an unrelated sentence: a second way to remove the same memory.

## Supported models

| Family | Which rows | Row contents | `off` |
|---|---|---|---|
| Qwen4-35B-A3B | yes | local GGUF or `hf:` | local GGUF |
| Qwen3.8-Flash-Next | yes | `hf:` | not yet: the published GGUFs are split into several files, and Mister-X needs a single one |
| DeepSeek-V4.1-Flash-1214 | yes | `hf:` | no |
| LongCat-Flash-Lite | yes | `hf:` | no |

Any other family is refused. A wrong address is still a valid row number, so guessing would show nonsense that looks right.
The addressing rules are checked against vectors from the original code, or from an independent tool for Qwen: see [formats](docs/formats.md) and [results](docs/results.md).

## What it does not tell you

- **Not "where the facts are".** On 20 sentences chosen before the run, turning the rows off changed the first answer in 6 facts out of 10
  and in 8 everyday sentences out of 10. The table matters for ordinary language at least as much as for facts.
- **Not "the model forgot it".** With the fact asked as a full question, 7 right answers out of 10 stayed first with all the rows off.
- **Off is not always worse.** Sometimes the original answer becomes *more* likely.
- **It is not always one word.** In "Mount Everest is the highest mountain in the", turning off any single word leaves "world" above 95%.
  All of them together remove it ([picture](docs/img/everest-dark.png)).
- The size (norm) of a row does not say how important it is.
- It cannot list the contents of the table: for the whole table, addresses do not lead back to words. When only a few rows differ
  from the original, the words that read them can sometimes be searched for; Mister-X has no command for that.
- Probabilities depend on the quantization and on which layers run on the GPU. Compare numbers of the same run only.
- **Copying rows between real countries did not move the fact** (0 pairs out of 10, [results](docs/results.md#moving-rows-does-not-move-the-fact)).
  That is not a general rule: qwen4-ple-knowledge-injection (see Credits) reports that copying the rows inside a real name onto an invented one works.
- Version 0.1 does not edit facts. That comes later, and only together with a measure of the damage.

`off` works on Linux and macOS (tested on Linux only) and on text only, up to 32 tokens. If Mister-X is killed with `kill -9`, llama-server may stay open: close it yourself.

## Credits

The idea of the table is DeepSeek's [Engram](https://github.com/deepseek-ai/Engram) ([paper](https://arxiv.org/abs/2601.07372)). Tools that write into these tables, each for one model:
[ENGRAFT](https://github.com/fulvian/engraft-ngram), [ngram-knowledge-injector](https://github.com/ortegaalfredo/ngram-knowledge-injector) (its test vectors are used here),
[EngramEdit](https://github.com/ModalityDance/EngramEdit),
[qwen4-ple-knowledge-injection](https://github.com/davidmartin2077/qwen4-ple-knowledge-injection) (new facts in Qwen4-35B-A3B). Turning rows off relies on the `--ple` option of llama.cpp.

MIT license. Models are not included and have their own licenses.

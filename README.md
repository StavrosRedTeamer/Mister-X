# Mister-X

**What did someone change inside this model's memory?**

<img src="docs/img/mister-x.jpg" width="240" alt="A detective in a hat looks at a table through a magnifying glass">

Some recent language models keep part of their memory in one huge table, read according to the last 2 to 4 tokens (pieces of words).
Mister-X compares two copies of a model, says which rows of that table changed, and tries to find the words that read them.

```
$ misterx diff original.gguf modified.gguf
Memory table: 704 of 160003584 rows changed
Other tensors changed: none
Words that read the changed rows (experimental):
  ' of Flipkart'
  ' Lumentum'
  ' Zscaler'
  ' starting Discovery Loop'
  ' buying Mailchimp'
  ' buying Terra Security'
  ' startup Decart'
  ' acquire Cline'
  ' Echodyne'
  ...
Longer phrases that start with them: 36, for example ' Cline,' (use --json to see all of them)
Not in the second file, so not compared: 911 tensors.
Metadata, tokenizer and chat template are not compared.
```

Shortened. **We made this edit ourselves**: nine company names written into the table of Qwen4-35B-A3B.
The tool was given only the two files, not the names.
It is the easy case: our edit changed all the rows of each pair of tokens it touched, which is what the search needs.

## Install

Python 3.11 or newer, and git. With [pipx](https://pipx.pypa.io):

```
pipx install git+https://github.com/StavrosRedTeamer/Mister-X
```

Or in a virtual environment (recent Debian, Ubuntu and Homebrew refuse a plain `pip install`):

```
python3 -m venv misterx-env && . misterx-env/bin/activate
pip install git+https://github.com/StavrosRedTeamer/Mister-X
```

Try it without downloading a model. `hf:` reads only the rows of your sentence from Hugging Face, a few MB, plus the tokenizer, downloaded once (6 to 13 MB):

```
misterx rows hf:Qwen/Qwen4-35B-A3B "The capital of France is"
```

## Compare two models

```
misterx diff original.gguf modified.gguf
```

Both files are local GGUFs with the same quantization, for example from [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). A model in several parts must be joined first,
with `llama-gguf-split --merge first-file.gguf joined.gguf` (UD-IQ4_XS is a 32 GB download, and joining it needs 32 GB more).
The second file may hold only the table (the file you give to llama.cpp with `--ple`). It took a minute and a half here, on a computer with 64 GB of RAM; not tried with less.

- **Exact:** how many rows of the table changed, and which other tensors. Every tensor found in both files is compared byte by byte.
- **Experimental:** the words. An address does not lead back to its words, so Mister-X tries every pair of tokens, then one more token before and after the pairs found.
  A word in the list reads changed rows. It does not prove that a fact about it was changed.

We also ran the word search on edits **made by other people**, starting from the changed row numbers their authors publish, not from two files.
Pass marks for the first two were written down before running ([details](docs/results.md#finding-the-edited-names)):

| Edit | Result |
|---|---|
| Qwen4, three patches by [davidmartin2077](https://github.com/davidmartin2077/qwen4-ple-knowledge-injection) | 26 of 31 names. **Below the pass mark of 28** |
| Flash-Next, overlay by [engraft](https://github.com/fulvian/engraft-ngram) | 16 of 17 names, among 1,743 pieces of text (12 unrelated) |
| Qwen4, [Mubit 512](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512) | **Nothing found**: it changes 4 of the 8 rows of each triple and none of the pairs |

So **finding nothing does not mean that a model was not edited.** Metadata, tokenizer and chat template are not compared.

## Keep the edit, switch it on and off

```
misterx diff original.gguf modified.gguf --save rows.npz
misterx edit save rows.npz names.edit original.gguf --name "my edit"
misterx edit check names.edit original.gguf --copy table.gguf --questions questions.json
misterx edit on names.edit original.gguf --copy table.gguf
misterx edit undo names.edit original.gguf --copy table.gguf
```

`--copy` is a working copy of the table, created if missing (11.5 GB for Qwen 4). Your model file is only read.
`check` asks your questions with the edit off and on. It needs llama.cpp, and each answer must be a single token:

```
{"new": [{"text": "...", "answer": "..."}], "keep": [{"text": "The capital of France is", "answer": " Paris"}]}
```

While an edit is on, give the copy to llama.cpp with `--ple table.gguf`. File formats: [formats](docs/formats.md#files-written-by-mister-x).

## Look inside

`rows` shows which rows each token reads. `off` sets the rows of a sentence to zero and compares the next word. `ui` is the same in a local web page.
`off` needs the whole model (for now a Qwen 4 GGUF) and [llama.cpp](https://github.com/ggml-org/llama.cpp) b12233 or newer.

```
misterx off model.gguf --copy table.gguf "The capital of France is"
misterx ui model.gguf --copy table.gguf
```

![Mister-X showing the sentence "The capital of France is" with its memory rows turned off](docs/img/france.png)

Here "Paris" was the top answer with 29%. With the rows of the sentence off it fell below 0.4%, and the model preferred *important*.

- `llama-server` is taken from your PATH, or pass `--server`. The Qwen 4 tokenizer is downloaded once and checked against the model, or pass `--tokenizer`.
- Options after `--` go to llama-server, for example `-- -ngl 99 -cmoe`.
- After each `off` the rows are put back; a killed run is repaired by the next one.

**What `off` does not tell you:**

- **Not where the facts are.** On 20 sentences chosen before the run, the top answer changed in 6 facts of 10 and in 8 everyday sentences of 10.
- **Not that the model forgot.** Asked as a full question, "Paris" still got 85% with every row of the question off; 7 right answers of 10 stayed on top.
- Off is not always worse, and copying rows between real countries did not move the fact (0 pairs of 10).
- Probabilities depend on quantization and GPU layers: compare numbers of the same run only.

## Models

| Family | `rows` | `diff`, `edit`, `off` |
|---|---|---|
| Qwen4-35B-A3B | local GGUF or `hf:` | local GGUF |
| Qwen3.8-Flash-Next | `hf:` | joined GGUFs can be read (`llama-gguf-split --merge`); not tried by us on a real one |
| DeepSeek-V4.1-Flash-1214 | `hf:` | no |
| LongCat-Flash-Lite | `hf:` | no |

Other families are refused: a wrong address is still a valid row number, so guessing would show nonsense that looks right.

## Systems and limits

- Tested on Linux only. `off` and `edit on` are written for Linux and macOS; macOS and Windows were not tried.
- `rows` takes up to 100 tokens; `off` takes text only, up to 32. With more than 3% of the rows changed, `diff` looks for no words.
- If Mister-X is killed with `kill -9`, llama-server may stay open: close it yourself. Writing new facts is research, not part of this tool.

## Credits and licence

The idea of the table is DeepSeek's [Engram](https://github.com/deepseek-ai/Engram) ([paper](https://arxiv.org/abs/2601.07372)).
Tools that write into these tables: [ENGRAFT](https://github.com/fulvian/engraft-ngram), [ngram-knowledge-injector](https://github.com/ortegaalfredo/ngram-knowledge-injector)
(its test vectors are used here), [EngramEdit](https://github.com/ModalityDance/EngramEdit), [qwen4-ple-knowledge-injection](https://github.com/davidmartin2077/qwen4-ple-knowledge-injection).
Turning rows off relies on the `--ple` option of llama.cpp. The picture of the detective was made with AI.

[MIT licence](LICENSE). Models are not included and have their own licences.

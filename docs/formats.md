# How the tables are addressed

What Mister-X needs to know about each model family. Everything here was read from public configurations and code,
then checked as described in [results.md](results.md).

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash-1214 | LongCat-Flash-Lite |
|---|---|---|---|---|
| N-gram sizes (tokens) | 2-3 | 2-3 | 2-4 | 2-4 |
| Rows read per token | 16 | 16 | 24 in each of 2 layers | 12 |
| Values per row | 128 | 160 | 256 | 256 |
| Rows in use | 160,003,086 | 320,001,446 | 384,006,168 + 384,016,682 | 122,683,536 |
| Layers (counted from 0) | 1 | 1 | 1 and 14 | model input |
| Published format | BF16, 128 parts | BF16, 128 parts | F8_E4M3 with F8_E8M0 scales | BF16, 12 tables |

The address is computed from the last tokens to the rows. It does not lead back to words, so Mister-X cannot list "the facts in the table".
When only a few rows changed, `misterx diff` looks for the tokens that read them by trying the combinations.

## Qwen 4 and Flash-Next
`t0` is the current token, `t1` and `t2` the ones before it; arithmetic is modulo 2^64.
```
h2 = t0*k0 XOR t1*k1            h3 = h2 XOR t2*k2
row = h % size[head] + start[head]      heads 0-7 use h2, heads 8-15 use h3
```
- `k = 23703573157769, 20109073645365, 8052911324071` in both models.
- The 16 sizes are the primes that follow 10,000,000 (Qwen 4) or 20,000,000 (Flash-Next).
- Missing positions count as the end-of-text token. An end-of-text token **before** the current one replaces itself and
  everything older; the current token never cuts its own context.
- That token is 248044. The tokenizer stored in the GGUF names a different one (248046): use `ple.eos_token_id`.

In GGUF the table is one tensor, `per_layer_token_embd.weight`, described by the `qwen4exp.ple.*` keys. The last 498 rows
of Qwen 4 are padding and are never read. Configurations count layers from 1; tensors and GGUF count from 0.

## DeepSeek V4.1
- Every token id is first reduced: tokens whose text is equal after removing case, accents and outer spaces share one id. The reduced
  vocabulary must have exactly 99,092 entries, because every multiplier is derived from that number.
- Same XOR scheme, up to 4 tokens. Each layer has its own multipliers (NumPy generator, seed `10007 * layer`) and its own primes, from
  16,000,000 up, never reused. Missing positions are filled with the padding token; end-of-text cuts nothing.
- A row is 256 F8_E4M3 numbers; each group of 32 is multiplied by its own F8_E8M0 scale.

## LongCat
```
row = (t0 + t1*V + t2*V^2 + t3*V^3) % (78*V + 2*i + 1)      V = 131072, table i = 0..11
```
Tables 0-3 use 2 tokens, 4-7 use 3, 8-11 use 4. An earlier end-of-text token (id 2), everything before it and missing positions count as 0.
Mister-X numbers the rows of the 12 tables one after the other.

## Turning rows off
llama.cpp can replace the table of a model with `--ple file.gguf`, if that file holds only `per_layer_token_embd.weight`. Large tables are read
from the mapped file when needed, so a change to the file is seen at once by a running server. Mister-X writes only to its own copy of the table.

## Traps
- A wrong address is still a valid row number. Nothing crashes; the output just means nothing. Test against reference vectors.
- For images llama.cpp uses a placeholder token at every position. Mister-X only accepts text.

## The search of `misterx diff`
Qwen 4 addressing only (GGUF architecture `qwen4exp`). Tensors are compared byte by byte; a row of the table is changed if any byte differs.

1. **Pairs.** Every ordered pair of vocabulary tokens is tried (61.7 billion for 248,320 tokens). A pair is kept when all 8 of its rows changed.
2. **Triples.** One more token before or after each pair found, kept when all 8 rows of the triple changed. Trying all triples would take years.
3. **Joining.** Triples that overlap in only one way are chained; pairs already inside a chain are dropped.

If more than 3% of the rows of any head changed, no words are looked for: most matches would be chance.
A pair with some of its 8 rows unchanged is not found, nor is a triple with no such pair in it. `--json` gives all the results, the changed row ids and the number of rows left unexplained.

## Files written by Mister-X
Both are NumPy `.npz` files, read without pickle and refused above 256 MiB. An existing file is never overwritten.

**Changed rows** (`diff --save ROWS.npz`, read by `edit save`). `n` rows, `b` bytes per row, bytes exactly as stored in the table:

| Array | Type, shape | Content |
|---|---|---|
| `ids` | int64, `(n,)` | row numbers, each once |
| `data` | uint8, `(n, b)` | the new rows |
| `original` | uint8, `(n, b)` | the rows of the original model |

**Edit file** (`edit save`): the three arrays above, plus single values `version` (1), `name`, `arch`, `qtype`, `n_rows` and `bytes_per_row`.
It is accepted only for a table with the same `arch`, `qtype`, `n_rows` and `bytes_per_row`, and whose rows match `original`.

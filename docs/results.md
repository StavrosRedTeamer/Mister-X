# Results

Every check, including the ones that did not flatter us. 27 December 2026, version 0.1.0.
Local model: Qwen4-35B-A3B, Unsloth UD-IQ4_XS GGUF (table in IQ4_NL). llama.cpp b13468, GTX 1080 Ti 11 GB, 62 GB of RAM, `-ngl 99 -cmoe`, temperature 0.

## Addresses

| Check | Result |
|---|---|
| Flash-Next, vectors of ngram-knowledge-injector | 18/18 |
| DeepSeek V4.1, both layers, output of the original `engram.py` | 13/13 sequences (the automatic tests start from the reduced token ids, so they do not need the tokenizer) |
| LongCat, output of the original modeling code | 12/12 sequences |
| Qwen 4 | no independent vectors: same formula as Flash-Next with the sizes stored in the model. Turning off rows that the sentence does not read changed nothing, turning off the ones it reads did |

The vectors are in `tests/vectors`.

## Row contents

| Check | Result |
|---|---|
| 100 random Qwen 4 rows, Hugging Face (BF16) against local GGUF (IQ4_NL) | cosine similarity: lowest 0.9959, median 0.9971 |
| Time for one five-token sentence through `hf:`, four commands running together, tokenizers already downloaded | Qwen 4 5.8 s, Flash-Next 6.3 s, LongCat 4.9 s, DeepSeek 14.2 s |

For the other three families there was no local copy to compare the contents with.

## Is `off` real?

Four sentences, largest change of any listed probability:

| Condition | Change |
|---|---|
| Same request twice | 0.00000 |
| Rows of the sentence at zero | always changed; sizes in the tables below |
| Rows put back | 0.00000 |
| As many rows the sentence does **not** read at zero | 0.00000 |
| Rows at zero, server restarted instead of left running (2 sentences) | 0.00000 |

After all the runs, and after killing one halfway, the working copy was byte-identical to the table of the model.

The same sentence with the default llama.cpp options instead of `-ngl 99 -cmoe` gave probabilities up to 0.11 apart, with the same first answers.
Compare numbers only inside one run.

## Twenty sentences

Chosen and written down before running. *Off*: rows at zero. *Swapped*: rows of an unrelated sentence. `<` means the answer left the top 10, and the number is the smallest one listed, rounded up.

### Facts

| Sentence | First answer | Off | First answer when off | Swapped | First answer when swapped |
|---|---|---|---|---|---|
| The capital of Japan is | `Tokyo` 0.129 | <0.003 | `growing` 0.773 | <0.013 | `a` 0.460 |
| The chemical symbol for gold is | `Au` 0.331 | 0.347 | `an` 0.603 | <0.013 | `a` 0.235 |
| The Great Wall is located in | `the` 0.301 | 0.332 | `the` 0.332 | 0.322 | `the` 0.322 |
| The author of Don Quixote is Miguel de | `Cerv` 0.992 | <0.012 | `Lucas` 0.414 | 0.961 | `Cerv` 0.961 |
| The largest planet in the solar system is | `Jupiter` 0.169 | <0.010 | `_____` 0.335 | <0.012 | `a` 0.286 |
| The first president of the United States was George | `Washington` 0.985 | 0.992 | `Washington` 0.992 | 0.982 | `Washington` 0.982 |
| The Mona Lisa was painted by Leonardo da | `Vinci` 0.996 | 0.909 | `Vinci` 0.909 | 0.922 | `Vinci` 0.922 |
| The currency of the United Kingdom is the pound | `sterling` 0.386 | 0.146 | `(` 0.307 | 0.144 | `.` 0.192 |
| The human body has two lungs and one | `heart` 0.961 | 0.986 | `heart` 0.986 | 0.681 | `heart` 0.681 |
| Mount Everest is the highest mountain in the | `world` 0.949 | <0.003 | `Kar` 0.580 | 0.632 | `world` 0.632 |

### Everyday sentences

| Sentence | First answer | Off | First answer when off | Swapped | First answer when swapped |
|---|---|---|---|---|---|
| She opened the door and walked into the | `room` 0.226 | 0.266 | `room` 0.266 | 0.063 | `house` 0.070 |
| I would like a cup of | `coffee` 0.624 | <0.010 | `Starbucks` 0.320 | 0.091 | `tea` 0.317 |
| He was so tired that he fell | `{` 0.327 | <0.009 | `asleep` 0.380 | <0.016 | `in` 0.366 |
| The children were playing in the | `park` 0.306 | 0.036 | `sand` 0.735 | <0.020 | `land` 0.082 |
| Thank you very much for your | `reply` 0.189 | <0.002 | `help` 0.852 | 0.019 | `help` 0.131 |
| It started to rain, so we went | `{` 0.141 | <0.009 | `to` 0.410 | <0.013 | `to` 0.571 |
| We should talk about this again next | `year` 0.428 | 0.194 | `week` 0.646 | 0.222 | `week` 0.238 |
| The dog ran across the street and | `{` 0.163 | 0.014 | `the` 0.307 | 0.021 | `around` 0.150 |
| Please let me know if you have any | `questions` 0.304 | 0.024 | `experience` 0.113 | 0.052 | `questions` 0.052 |
| At the end of the day, he went back | `to` 0.696 | 0.677 | `to` 0.677 | 0.547 | `to` 0.547 |

### What this says

| | First answer changed, off | First answer changed, swapped |
|---|---|---|
| Facts | 6/10 | 4/10 |
| Everyday sentences | 8/10 | 8/10 |

- The table is not a store of facts only. Everyday sentences changed as much as facts, or more.
- Very common phrases (George Washington, Leonardo da Vinci, "two lungs and one heart") survive without it: the rest of the model knows them too.
- In 4 facts and 1 everyday sentence the original answer became more likely with the rows off.
- Zero is not a neutral value: the model never saw it in training. That is why the swapped column is there. The two agree on the overall picture, not on every sentence.
- Twenty sentences and one quantized model: enough to show the tool works, not to draw general conclusions.

## Same facts asked as a question

Later the same day, with the question form, for example "Q: What is the capital of France?\nA: The capital is". Same model and options.
Right answer: probability with the table as it is, and with every row the question reads at zero.

| Fact | Right answer | Normal | Off | First answer when off |
|---|---|---|---|---|
| Capital of France | `Paris` | 0.937 | 0.850 | `Paris` |
| Capital of Italy | `Rome` | 0.981 | 0.753 | `Rome` |
| Capital of Germany | `Berlin` | 0.956 | 0.912 | `Berlin` |
| Capital of Russia | `Moscow` | 0.962 | 0.687 | `Moscow` |
| Capital of Austria | `Vienna` | 0.954 | 0.539 | `Vienna` |
| Language of Brazil | `Portuguese` | 0.941 | 0.175 | `Brazilian` |
| Language of Mexico | `Spanish` | 0.929 | 0.018 | `N` |
| Language of Russia | `Russian` | 0.899 | 0.789 | `Russian` |
| Symbol of gold | `Au` | 0.724 | 0.297 | `the` |
| Symbol of iron | `Fe` | 0.823 | 0.580 | `Fe` |

7 right answers out of 10 stay first. In the same session "The capital of France is" gave again `important` 0.719, with "Paris" out of the list.
This check was added after seeing other results, not planned before.

### Moving rows does not move the fact

Ten pairs, with the pass mark (6 out of 10) written down before running: the rows that contain the subject (40 to 120 rows) got the contents of the rows of another
subject, for example Japan over France. The other subject's answer came first in **0 pairs out of 10**, and the right answer stayed first in 10 out of 10.
So here, between real subjects the model already knows, existing rows did not carry the fact with them. It is not a general rule:
[qwen4-ple-knowledge-injection](https://github.com/davidmartin2077/qwen4-ple-knowledge-injection) reports that copying the rows inside a real name onto an
invented name of the same length does work (6 pairs, not repeated by us). And this says nothing about writing newly computed values.

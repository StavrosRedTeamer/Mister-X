from __future__ import annotations

import numpy as np
from tokenizers import Tokenizer


MAX_REMOTE_TOKENS = 100


def load_tokenizer(path: str, source) -> Tokenizer:
    if source.vocab_size is None:
        raise ValueError("this file has no vocabulary, so the tokenizer cannot be checked: use the complete model file")
    try:
        tok = Tokenizer.from_file(str(path))
    except Exception as e:  # the library raises plain Exception
        raise ValueError(f"cannot load the tokenizer {path}: {e}") from None
    # settings saved in the file would silently cut or fill the sentence
    tok.no_truncation()
    tok.no_padding()
    for text, i in tok.get_vocab(with_added_tokens=True).items():
        if i >= source.vocab_size:
            raise ValueError(f"the tokenizer does not match this model: it has token {i}, the model stops at {source.vocab_size - 1}")
        if source.vocab is not None and source.vocab[i] != text:
            raise ValueError(f"the tokenizer does not match this model: token {i} is {text!r}, the model has {source.vocab[i]!r}")
    return tok


def _token_text(tok, i: int) -> str:
    text = tok.decode([i], skip_special_tokens=False)
    # a piece of a multi-byte character has no text of its own: show its name in the vocabulary
    return (tok.id_to_token(i) or text) if "\ufffd" in text else text


def encode(tok, text: str) -> list[int]:
    try:
        text.encode()
    except UnicodeEncodeError:
        raise ValueError("the text is not valid UTF-8") from None
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError("the text is empty")
    return ids


def inspect_text(source, tok, text: str) -> list[dict]:
    ids = encode(tok, text)
    if source.remote and len(ids) > MAX_REMOTE_TOKENS:
        raise ValueError(f"the text has {len(ids)} tokens: at most {MAX_REMOTE_TOKENS} can be read from Hugging Face")
    texts = [_token_text(tok, i) for i in ids]
    rows = source.rows(ids)
    unique, where = np.unique(rows, return_inverse=True)
    norms = np.linalg.norm(source.values(unique).astype(np.float64), axis=1)[where].reshape(rows.shape)
    out = []
    first = 0  # an earlier end-of-text token hides itself and everything before it
    for p, i in enumerate(ids):
        reads = [
            {
                "layer": slot.layer,
                "ngram": slot.ngram,
                "head": slot.head,
                "tokens": texts[max(first, p - slot.ngram + 1) : p + 1],
                "row": int(rows[p, k]),
                "norm": round(float(norms[p, k]), 4) if np.isfinite(norms[p, k]) else None,  # NaN is not JSON
            }
            for k, slot in enumerate(source.slots)
        ]
        out.append({"text": texts[p], "id": i, "reads": reads})
        if i == source.eos:
            first = p + 1
    return out

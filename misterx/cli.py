from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import groupby

from .lookup import inspect_text, load_tokenizer
from .remote import open_remote, remote_tokenizer
from .table import Source, open_table


def _model_info(source: Source) -> dict:
    return {
        "name": source.name,
        "family": source.family,
        "n_rows": source.n_rows,
        "row_dim": source.row_dim,
        "qtype": source.qtype,
        "remote": source.remote,
        "can_turn_off": source.can_turn_off,
    }


def _format_ngrams(slots) -> str:
    values = sorted({s.ngram for s in slots})
    if not values:
        return "-"
    parts: list[str] = []
    start = prev = values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = v
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(parts)


def _format_layers(slots) -> str:
    layers = sorted({s.layer for s in slots if s.layer is not None})
    if not layers:
        return "input"
    return ", ".join(str(x) for x in layers)


def _print_info(source: Source) -> None:
    rows = [
        ("Name", source.name),
        ("Family", source.family),
        ("Layers", _format_layers(source.slots)),
        ("N-grams", _format_ngrams(source.slots)),
        ("Rows", str(source.n_rows)),
        ("Row width", str(source.row_dim)),
        ("Type", source.qtype),
        ("Size", f"{source.size_bytes / 1e9:.2f} GB"),
    ]
    if source.revision:
        rows.append(("Revision", source.revision))
    width = max(len(key) for key, _ in rows)
    for key, value in rows:
        print(f"{key:<{width}}  {value}")


def _open(model: str) -> Source:
    if model.startswith("hf:"):
        repo, _, revision = model[3:].partition("@")
        return open_remote(repo, revision or None)
    return open_table(model)


def _open_with_tokenizer(args):
    if not args.tokenizer and not args.model.startswith("hf:"):
        raise ValueError("--tokenizer is required for local models: pass the tokenizer.json of the original model")
    source = _open(args.model)
    return source, load_tokenizer(args.tokenizer or remote_tokenizer(source.name, source.revision), source)


def _print_rows(tokens: list[dict]) -> None:
    for t in tokens:
        print(f"{t['text']!r}  (token {t['id']})")
        for (layer, _), group in groupby(t["reads"], key=lambda r: (r["layer"], r["ngram"])):
            group = list(group)
            where = "input" if layer is None else f"layer {layer}"
            print(f"  {where}, reads {''.join(group[0]['tokens'])!r}")
            print("    row   " + " ".join(f"{r['row']:>10}" for r in group))
            print("    norm  " + " ".join(f"{r['norm']:>10.4g}" for r in group))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="misterx", description="Look inside an LLM's n-gram memory.")
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="show model and n-gram table details")
    info.add_argument("model", help="local GGUF model file or hf:owner/name[@revision]")
    info.add_argument("--json", action="store_true", help="print JSON")
    rows = sub.add_parser("rows", help="show the table rows read by each token")
    rows.add_argument("model", help="local GGUF model file or hf:owner/name[@revision]")
    rows.add_argument("--tokenizer", metavar="FILE", help="tokenizer.json file")
    rows.add_argument("--json", action="store_true", help="print JSON")
    rows.add_argument("text", help="text to inspect")
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            source = _open(args.model)
            if args.json:
                print(json.dumps(_model_info(source), indent=2, ensure_ascii=False))
            else:
                _print_info(source)
        elif args.command == "rows":
            source, tok = _open_with_tokenizer(args)
            tokens = inspect_text(source, tok, args.text)
            if args.json:
                print(json.dumps({"model": _model_info(source), "tokens": tokens, "off": None}, indent=1, ensure_ascii=False))
            else:
                _print_rows(tokens)
        sys.stdout.flush()  # a closed pipe must show up here, not while Python exits
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (ValueError, OSError) as exc:
        print(f"misterx: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

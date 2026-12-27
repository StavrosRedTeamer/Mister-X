from __future__ import annotations

import argparse
import json
import sys

from .table import Source, TableError, open_table


def _model_info(source: Source) -> dict:
    return {
        "name": source.name,
        "family": source.family,
        "n_rows": source.n_rows,
        "row_dim": source.row_dim,
        "qtype": source.qtype,
        "remote": False,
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
    width = max(len(key) for key, _ in rows)
    for key, value in rows:
        print(f"{key:<{width}}  {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="misterx", description="Look inside an LLM's n-gram memory.")
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="show model and n-gram table details")
    info.add_argument("model", help="local GGUF model file")
    info.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            source = open_table(args.model)
            if args.json:
                print(json.dumps(_model_info(source), indent=2))
            else:
                _print_info(source)
    except (TableError, OSError) as exc:
        print(f"misterx: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

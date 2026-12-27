from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from functools import partial
from itertools import groupby

from . import edit
from .ablate import Runner, TurnOff, make_copy, recover
from .lookup import inspect_text, load_tokenizer
from .remote import open_remote, remote_tokenizer
from .table import Source, open_table
from .ui import serve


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


def _format_layers(slots) -> str:
    layers = sorted({s.layer for s in slots if s.layer is not None})
    if not layers:
        return "input"
    return ", ".join(str(x) for x in layers)


def _print_info(source: Source) -> None:
    ngrams = [s.ngram for s in source.slots]
    rows = [
        ("Name", "".join(c if c.isprintable() else "?" for c in source.name)),
        ("Family", source.family),
        ("Layers", _format_layers(source.slots)),
        ("N-grams", f"{min(ngrams)}-{max(ngrams)}"),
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
    remote = args.model.startswith("hf:")
    if remote and getattr(args, "copy", None):
        raise ValueError("turning the memory off needs the whole model on this computer: pass a local GGUF file")
    if remote and args.tokenizer:  # it could not be checked, and a wrong one points to wrong rows
        raise ValueError("--tokenizer is only for local files: for hf: models the right one is downloaded")
    if not remote and not args.tokenizer:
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
            print("    norm  " + " ".join(f"{'-' if r['norm'] is None else format(r['norm'], '.4g'):>10}" for r in group))


def _exit_cleanly_when_stopped() -> None:
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for name in ("SIGTERM", "SIGHUP"):  # Windows has no SIGHUP
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)


def _print_off(off: dict, tokens: list[dict]) -> None:
    columns = [(name, off[name][:5]) for name in ("before", "after", "swapped")]
    cells = [[f"{i + 1}. {text!r}" for i, (text, _) in enumerate(rows)] for _, rows in columns]
    widths = [max((len(c) for c in col), default=0) for col in cells]
    print("   ".join(f"{name:<{width}}" for (name, _), width in zip(columns, widths)))
    for i in range(max((len(c) for c in cells), default=0)):
        parts = []
        for (name, rows), col, width in zip(columns, cells, widths):
            cell = col[i] if i < len(col) else ""
            p = f"{rows[i][1]:.5f}" if i < len(rows) else ""
            parts.append(f"{cell:<{width}}  {p:<8}".rstrip())
        print("   ".join(parts))
    target = off["before"][0][0]
    print(f"Probability of the top answer {target!r} with only one token off:")
    for token, result in zip(tokens, off["per_token"]):
        mark = "<" if result["is_upper_bound"] else ""
        print(f"{token['text']!r}: {mark}{result['p']:.5f}")


def _ensure_copy(source, copy: str) -> None:
    if not os.path.exists(copy):
        print(f"misterx: creating the working copy {copy} ({source.size_bytes / 1e9:.2f} GB)", file=sys.stderr, flush=True)
        make_copy(source, copy)


def _edit(args, server_options: list[str]) -> None:
    if args.action == "list":
        edit.print_list(args.copy)
        return
    if args.model.startswith("hf:"):
        raise ValueError("edits need the whole model on this computer: pass a local GGUF file")
    if args.action == "check":
        _exit_cleanly_when_stopped()
        source, tok = _open_with_tokenizer(args)
        change = edit.load(args.edit_file, source)
        questions = edit.load_questions(args.questions, tok)  # before the model loads, which can take minutes
        _ensure_copy(source, args.copy)
        edit.print_report(change, edit.check(source, change, questions, Runner(args.server, args.model, args.copy, server_options)))
        return
    source = _open(args.model)
    if args.action == "save":
        change = edit.save(source, args.rows, args.edit_file, args.name)
        print(f"saved the edit {change.name!r} ({len(change.ids)} rows) to {args.edit_file}")
        return
    change = edit.load(args.edit_file, source)
    if args.action == "on":
        _ensure_copy(source, args.copy)
        done = edit.switch_on(source, change, args.copy)
        print(f"the edit {change.name!r} is {'on' if done else 'already on'} ({len(change.ids)} rows)")
    else:
        done = edit.switch_off(source, change, args.copy)
        print(f"the edit {change.name!r} is {'off now' if done else 'not on: nothing to undo'}")


def _turn_off(source, tok, args, server_options: list[str]) -> TurnOff:
    """Check or create the working copy, then return the function that turns rows off."""
    _ensure_copy(source, args.copy)
    restored = recover(source, args.copy)
    if restored:
        print(f"misterx: put back {restored} rows left off by an interrupted run", file=sys.stderr, flush=True)
    return TurnOff(source, tok, Runner(args.server, args.model, args.copy, server_options))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="misterx", description="Look inside an LLM's n-gram memory.")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help: str, *, text: bool = False, tokenizer: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help)
        p.add_argument("model", help="GGUF file, or hf:owner/name[@revision] to read single rows from Hugging Face")
        if tokenizer:
            p.add_argument("--tokenizer", metavar="FILE", help="tokenizer.json of the model, for local files")
        if text:
            p.add_argument("--json", action="store_true", help="print JSON")
            p.add_argument("text", help="the sentence")
        return p

    command("info", "describe the table of a model", tokenizer=False).add_argument("--json", action="store_true", help="print JSON")
    command("rows", "show the rows each token reads", text=True)
    more = "Options after -- go to llama-server, for example: -- -ngl 99 -cmoe"
    off = command("off", "turn the rows of a sentence off and compare the next word", text=True)
    ui = command("ui", "open the local web page")
    for p in (off, ui):
        p.epilog = more
        p.add_argument("--copy", metavar="FILE", required=p is off, help="working copy of the table, created if missing")
        p.add_argument("--server", metavar="PATH", required=p is off, help="llama-server program, b12233 or newer")
    ui.add_argument("--port", type=int, default=0, help="default: a free port")
    ui.add_argument("--no-browser", action="store_true", help="only print the address")

    actions = sub.add_parser("edit", help="keep, switch on and off, and judge an edit of some rows").add_subparsers(dest="action", required=True)

    def action(name: str, help: str) -> argparse.ArgumentParser:
        p = actions.add_parser(name, help=help)
        if name == "save":
            p.add_argument("rows", metavar="ROWS.npz", help="arrays ids, data (new rows) and original (the model's rows)")
        if name != "list":
            p.add_argument("edit_file", metavar="EDIT_FILE")
            p.add_argument("model", help="GGUF file of the model")
        if name != "save":
            p.add_argument("--copy", metavar="FILE", required=True, help="working copy of the table")
        return p

    action("save", "check new rows against the model and write an edit file").add_argument("--name", required=True, help="name of the edit")
    action("on", "write the edit into the working copy, created if missing")
    action("undo", "put the model's rows back")
    action("list", "show the edits that are on")
    p = action("check", "ask questions with the edit off and on, then leave the copy as it was")
    p.epilog = more
    p.add_argument("--tokenizer", metavar="FILE", help="tokenizer.json of the model")
    p.add_argument("--server", metavar="PATH", required=True, help="llama-server program, b12233 or newer")
    p.add_argument("--questions", metavar="FILE", required=True, help='JSON: {"new": [{"text", "answer"}], "keep": [...]}')
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    server_options: list[str] = []
    if (raw[:1] in (["off"], ["ui"]) or raw[:2] == ["edit", "check"]) and "--" in raw:
        cut = raw.index("--")
        raw, server_options = raw[:cut], raw[cut + 1 :]
    parser = _parser()
    args = parser.parse_args(raw)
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
        elif args.command == "off":
            _exit_cleanly_when_stopped()
            source, tok = _open_with_tokenizer(args)
            tokens = inspect_text(source, tok, args.text)
            turn_off = _turn_off(source, tok, args, server_options)
            try:
                off = turn_off(args.text)
            finally:
                turn_off.close()
            if args.json:
                print(json.dumps({"model": _model_info(source), "tokens": tokens, "off": off}, indent=1, ensure_ascii=False))
            else:
                _print_off(off, tokens)
        elif args.command == "edit":
            _edit(args, server_options)
        elif args.command == "ui":
            if not 0 <= args.port <= 65535:
                raise ValueError(f"--port {args.port} is not between 0 and 65535")
            if bool(args.copy) != bool(args.server):
                raise ValueError("--copy and --server go together: both are needed to turn the memory off")
            _exit_cleanly_when_stopped()
            source, tok = _open_with_tokenizer(args)
            turn_off = _turn_off(source, tok, args, server_options) if args.copy else None
            info = {**_model_info(source), "can_turn_off": turn_off is not None}
            try:
                serve(lambda: info, partial(inspect_text, source, tok), turn_off, args.port, open_browser=not args.no_browser)
            finally:
                if turn_off:
                    turn_off.close()
        sys.stdout.flush()  # a closed pipe must show up here, not while Python exits
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError) as exc:
        print(f"misterx: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # a damaged file nobody thought of: one line is more useful than a traceback
        print(f"misterx: unexpected error, please report it: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

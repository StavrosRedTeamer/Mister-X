"""Keep new rows in an edit file, switch them on and off in a working copy, and judge them."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import sys
import zipfile
from dataclasses import dataclass

import numpy as np
from numpy.lib import format as npy

from .ablate import AblateError, _open_copy, _source_file, read_edits
from .lookup import encode

VERSION = 1
MAX_BYTES = 256 * 1024 * 1024  # shortcut: everything is held in memory, raise it if an edit ever gets this big
MAX_NAME = 200
_ROWS = ("ids", "data", "original")
_FIELDS = ("version", "name", "arch", "qtype", "n_rows", "bytes_per_row", *_ROWS)


@dataclass(frozen=True)
class Edit:
    name: str
    ids: np.ndarray
    data: np.ndarray
    original: np.ndarray

    @property
    def key(self) -> str:
        return hashlib.sha256(self.ids.tobytes() + self.data.tobytes()).hexdigest()


def _arrays(path, names) -> dict:
    """The named arrays of an npz. The file is not trusted: sizes are checked before memory is taken, never pickle."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = [z.getinfo(f"{name}.npy") for name in names]
            if sum(i.file_size for i in infos) > MAX_BYTES:
                raise AblateError(f"{path} is too big: at most {MAX_BYTES} bytes are allowed")
            out = {}
            for name, info in zip(names, infos):
                f = io.BytesIO(z.read(info))
                header = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}[npy.read_magic(f)]
                shape, fortran, dtype = header(f)
                body = f.read()
                if dtype.hasobject or math.prod(shape) * dtype.itemsize != len(body):
                    raise ValueError("an array does not have the size its header says")
                out[name] = np.frombuffer(body, dtype).reshape(shape, order="F" if fortran else "C")
            return out
    except AblateError:
        raise
    except OSError as e:
        raise AblateError(f"cannot open {path}: {e.strerror or 'read error'}") from None
    except Exception as e:  # zipfile and numpy raise many kinds
        raise AblateError(f"{path} is damaged or not the expected npz file ({type(e).__name__})") from None


def _check_name(name: str) -> str:
    if not 0 < len(name) <= MAX_NAME or not name.isprintable():
        raise AblateError(f"the name of an edit must be 1 to {MAX_NAME} printable characters")
    return name


def _check_rows(path, a: dict, n_rows: int, width: int) -> None:
    ids = a["ids"]
    if ids.dtype != np.int64 or ids.ndim != 1 or not ids.size:
        raise AblateError(f"{path}: ids must be a non-empty one-dimensional int64 array")
    if ids.min() < 0 or ids.max() >= n_rows:
        raise AblateError(f"{path}: row id out of range: valid ids are 0 to {n_rows - 1}")
    if len(np.unique(ids)) != len(ids):
        raise AblateError(f"{path}: a row id appears more than once")
    for key in ("data", "original"):
        if a[key].dtype != np.uint8 or a[key].shape != (len(ids), width):
            raise AblateError(f"{path}: {key} must be a uint8 array of shape ({len(ids)}, {width})")


def _check_model(path, source, a: dict) -> None:
    if not np.array_equal(source.raw(a["ids"]), a["original"]):
        raise AblateError(f"{path}: its original rows are not the rows of this model: wrong model")


def save(source, rows_path, edit_path, name: str) -> Edit:
    _source_file(source)
    _check_name(name)
    a = _arrays(rows_path, _ROWS)
    _check_rows(rows_path, a, source.n_rows, source._bytes_per_row)
    _check_model(rows_path, source, a)
    try:
        f = open(edit_path, "xb")  # "x": an existing file, the model included, is never overwritten
    except FileExistsError:
        raise AblateError(f"{edit_path} already exists: choose a new path or remove it") from None
    try:
        with f:
            np.savez(
                f, version=VERSION, name=name, arch=source.family, qtype=source.qtype,
                n_rows=source.n_rows, bytes_per_row=source._bytes_per_row, **{k: a[k] for k in _ROWS},
            )  # fmt: skip
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(edit_path)
        raise
    return Edit(name, a["ids"], a["data"], a["original"])


def load(path, source) -> Edit:
    _source_file(source)
    a = _arrays(path, _FIELDS)
    try:
        if any(a[k].ndim or a[k].dtype.kind != "i" for k in ("version", "n_rows", "bytes_per_row")):
            raise ValueError
        if any(a[k].ndim or a[k].dtype.kind != "U" for k in ("name", "arch", "qtype")):
            raise ValueError
        name, arch, qtype = (str(a[k][()]) for k in ("name", "arch", "qtype"))
    except ValueError:
        raise AblateError(f"{path} is damaged: not an edit file") from None
    if a["version"] != VERSION:
        raise AblateError(f"{path} has format version {int(a['version'])}: this misterx reads version {VERSION}")
    _check_name(name)
    table = (arch, qtype, int(a["n_rows"]), int(a["bytes_per_row"]))
    if table != (source.family, source.qtype, source.n_rows, source._bytes_per_row):
        raise AblateError(f"{path} was made for another table (architecture, row type, rows or row size differ)")
    _check_rows(path, a, source.n_rows, source._bytes_per_row)
    _check_model(path, source, a)
    return Edit(name, a["ids"], a["data"], a["original"])


@contextlib.contextmanager
def _editing(source, copy):
    """The working copy, open, repaired, and allowed to have edits on."""
    with _open_copy(source, copy) as c:
        c.allow_edits = True
        restored = c.recover()
        if restored:
            print(f"misterx: put back {restored} rows left off by an interrupted run", file=sys.stderr, flush=True)
        yield c


def switch_on(source, edit: Edit, copy) -> bool:
    ids = edit.ids.tolist()
    with _editing(source, copy) as c:
        records = c.edits()
        if any(r["key"] == edit.key for r in records):
            if c._differ(ids, edit.data):
                raise AblateError(f"the edit is listed as on but {copy} does not hold its rows: run `misterx edit undo` first")
            return False
        clash = [repr(r["name"]) for r in records if set(r["ids"]) & set(ids)]
        if clash:
            raise AblateError(f"the edit {edit.name!r} changes rows already changed by {', '.join(clash)}: undo that first")
        c.check(ids)
        c.write_journal(ids)
        c.write(ids, edit.data)
        c.set_edits([*records, {"name": edit.name, "key": edit.key, "ids": ids}])
        c._drop_journal()  # only now is the edit on: an interruption before this takes it off again
    return True


def switch_off(source, edit: Edit, copy) -> bool:
    ids = edit.ids.tolist()
    with _editing(source, copy) as c:
        records = c.edits()
        rest = [r for r in records if r["key"] != edit.key]
        c.check([], skip=ids)  # these rows are judged below
        if len(rest) == len(records):
            if any(set(r["ids"]) & set(ids) for r in records) or not c._differ(ids):
                return False
            if c._differ(ids, edit.data):  # not listed: only a renamed copy that holds exactly these rows is undone
                raise AblateError(f"{copy} has other changes in these rows: nothing was written")
        c.write_journal(ids)
        c.write(ids, edit.original)  # checked by `load` to be the model's rows
        if c._differ(ids):
            raise AblateError(f"{copy} still differs from the model after the undo")
        c.set_edits(rest)
        c._drop_journal()
    return True


def load_questions(path, tok) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            asked = json.load(f)
        out = {}
        for group in ("new", "keep"):
            out[group] = []
            for q in asked[group]:
                text, answer = q["text"], q["answer"]
                if not isinstance(text, str) or not isinstance(answer, str):
                    raise TypeError
                out[group].append((text, answer))
    except (KeyError, TypeError):
        raise AblateError(f'{path} must be {{"new": [{{"text", "answer"}}...], "keep": [...]}}') from None
    if not out["new"] and not out["keep"]:
        raise AblateError(f"{path} has no questions")
    for group, questions in out.items():
        for i, (text, answer) in enumerate(questions):
            ids = encode(tok, answer)
            if len(ids) != 1:
                raise AblateError(f"the answer {answer!r} is {len(ids)} tokens: each answer must be a single token")
            questions[i] = (text, answer, encode(tok, text), ids[0])
    return out


def check(source, edit: Edit, questions: dict, runner) -> dict:
    """For each question, whether its answer comes first without and with the edit. The copy is left as found."""
    ids = edit.ids.tolist()
    asked = questions["new"] + questions["keep"]
    with _editing(source, runner.copy) as c:
        if c.edits():
            names = ", ".join(repr(r["name"]) for r in c.edits())
            raise AblateError(f"edits are on in {runner.copy} ({names}): undo them before a check")
        c.check(ids)
        with runner:
            before = [runner.next_token(q[2]) for q in asked]
            with c.replaced(ids, new=edit.data):
                after = [runner.next_token(q[2]) for q in asked]
    # same test as `off`: a question that reads an edited row and gets exactly the same answer in every case
    if before == after and any(np.isin(source.rows(q[2]), edit.ids).any() for q in asked):
        raise AblateError(
            "the answers are exactly the same with the edit on: llama-server does not see the changes to the copy, "
            "probably because it loaded the table into memory; try again with `-- --lazy-mode on` at the end"
        )
    first = iter([(b[0][0] == q[3], a[0][0] == q[3]) for q, b, a in zip(asked, before, after)])
    return {group: [(q[0], q[1], *next(first)) for q in questions[group]] for group in ("new", "keep")}


def print_report(edit: Edit, report: dict) -> None:
    new, keep = report["new"], report["keep"]
    held = [q for q in keep if q[2]]
    lost = [q for q in held if not q[3]]
    print(f"Edit {edit.name!r}: {len(edit.ids)} rows")
    print(f"new: answer first before {sum(q[2] for q in new)} of {len(new)}, after {sum(q[3] for q in new)} of {len(new)}")
    print(f"keep: answer first before {len(held)} of {len(keep)}; of those, lost after {len(lost)}")
    for text, answer, _, _ in lost:
        print(f"  lost: {text!r} -> {answer!r}")


def print_list(copy) -> None:
    if not os.path.isfile(copy):
        raise AblateError(f"there is no working copy {copy}")
    records = read_edits(copy)
    for r in records:
        print(f"{r['name']}  ({len(r['ids'])} rows)")
    if not records:
        print("no edits are on")
    if os.path.exists(os.path.realpath(copy) + ".off.json"):
        print("misterx: a run is in progress or was interrupted: the next command repairs the copy", file=sys.stderr)

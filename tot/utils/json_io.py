from __future__ import annotations

import gzip
import json
import lzma
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, TextIO


_TRUE_VALUES = {"1", "true", "yes", "on", "gzip", "gz"}


def trace_gzip_enabled() -> bool:
    value = str(os.getenv("TOT_TRACE_COMPRESSION", "") or "").strip().lower()
    return value in _TRUE_VALUES


def trace_output_path(path: str | Path) -> Path:
    output = Path(path)
    if trace_gzip_enabled() and output.suffix != ".gz":
        return Path(str(output) + ".gz")
    return output


def open_json_text(
    path: str | Path,
    mode: str = "r",
    *,
    encoding: str = "utf-8",
    compresslevel: int = 1,
) -> TextIO:
    target = Path(path)
    text_mode = mode if "t" in mode else mode + "t"
    if target.suffix == ".gz":
        return gzip.open(
            target,
            text_mode,
            encoding=encoding,
            compresslevel=compresslevel,
        )
    if target.suffix == ".xz":
        options = {"preset": compresslevel} if any(flag in mode for flag in "wax") else {}
        return lzma.open(target, text_mode, encoding=encoding, **options)
    return target.open(mode, encoding=encoding)


def read_json(path: str | Path) -> Any:
    with open_json_text(path, "r") as handle:
        return json.load(handle)


def write_json(
    path: str | Path,
    payload: Any,
    *,
    ensure_ascii: bool = False,
    indent: int | None = None,
    compresslevel: int = 1,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open_json_text(
        target,
        "w",
        compresslevel=compresslevel,
    ) as handle:
        json.dump(payload, handle, ensure_ascii=ensure_ascii, indent=indent)


def resolve_json_path(path: str | Path) -> Path | None:
    target = Path(path)
    candidates = [target]
    if target.suffix in {".gz", ".xz"}:
        candidates.append(target.with_suffix(""))
    else:
        candidates.extend(Path(str(target) + suffix) for suffix in (".gz", ".xz"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def iter_trace_paths(root: str | Path) -> Iterator[Path]:
    source = Path(root)
    if source.is_file():
        yield source
        return
    paths = set(source.rglob("*_trace.json"))
    paths.update(source.rglob("*_trace.json.gz"))
    paths.update(source.rglob("*_trace.json.xz"))
    yield from sorted(paths)


def remove_json_variants(path: str | Path) -> None:
    target = Path(path)
    variants: Iterable[Path]
    if target.suffix == ".gz":
        variants = (target, Path(str(target)[:-3]))
    else:
        variants = (target, Path(str(target) + ".gz"))
    for variant in variants:
        try:
            variant.unlink()
        except FileNotFoundError:
            pass

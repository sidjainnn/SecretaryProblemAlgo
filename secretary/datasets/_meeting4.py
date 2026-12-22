"""Shared loader for the two Meeting 4 datasets (markets, LLM). Both come out of one rng sequence
(secretary.realdata.load_all), so they are loaded together once per seed and cached."""
from __future__ import annotations

import functools
import os

from .. import realdata as R
from . import ROOT, sha256_file


@functools.lru_cache(maxsize=4)
def load_all(seed: int):
    return R.load_all(seed=seed, with_llm=True)


@functools.lru_cache(maxsize=8)
def source(url: str, path: str) -> dict:
    import datetime as dt
    when = dt.datetime.fromtimestamp(os.path.getmtime(path), dt.timezone.utc).date().isoformat()
    return {"url": url, "downloaded": when, "file": os.path.relpath(path, ROOT), "sha256": sha256_file(path)}

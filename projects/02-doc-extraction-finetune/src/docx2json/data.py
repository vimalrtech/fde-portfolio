"""Build train/val/test splits as JSONL the trainer and eval read.

Each record carries everything downstream needs: the raw text, the gold Invoice,
the chat messages, and the gold completion string. No model or GPU needed here -
this runs anywhere, including this repo's test suite.
"""
from __future__ import annotations

import json
from pathlib import Path

from .generate import dataset
from .prompts import chat_messages, target_json


def build(out_dir: str | Path, n_train: int = 500, n_val: int = 50,
          n_test: int = 150, seed: int = 0) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = {"train": (n_train, seed), "val": (n_val, seed + 1),
              "test": (n_test, seed + 2)}
    paths: dict[str, Path] = {}
    for name, (n, s) in splits.items():
        p = out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for text, inv in dataset(n, seed=s):
                rec = {
                    "text": text,
                    "target": inv.model_dump(),
                    "messages": chat_messages(text),
                    "completion": target_json(inv),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        paths[name] = p
    return paths


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

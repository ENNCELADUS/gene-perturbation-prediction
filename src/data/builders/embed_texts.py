"""Text vectors from an open Hugging Face encoder. ``encode`` gives one normalised
vector for each text; the command writes a PIE dense source dir (``embeddings.npy``,
``meta.json``) from a ``{key: text}`` file, so that ``src.data.gene_sources`` reads
the gene text in another encoder's space."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


def pool(state: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """One state for each text: ``first``, the first token's (an encoder with a
    class token); ``last``, the last token's that is not padding, on either padding
    side (a causal model)."""
    if pooling == "first":
        return state[:, 0]
    if pooling == "last":
        last = mask.shape[1] - 1 - mask.flip(1).argmax(1)
        return state[torch.arange(len(state)), last]
    raise ValueError(f"pooling {pooling!r}; expected first or last")


def encode(texts: Sequence[str], spec: Mapping[str, Any]) -> np.ndarray:
    """``texts`` as float32 unit vectors of the model ``spec`` names (``name``,
    ``revision``, ``pooling``, ``max_tokens``, ``batch``), in the dtype of its
    weights, on a GPU when there is one. A text is cut at ``max_tokens``."""
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = {
        "pretrained_model_name_or_path": spec["name"],
        "revision": spec["revision"],
    }
    tokenizer = AutoTokenizer.from_pretrained(**source)
    model = AutoModel.from_pretrained(**source, dtype="auto").eval().to(device)
    rows = []
    with torch.no_grad():
        for start in range(0, len(texts), int(spec["batch"])):
            batch = tokenizer(
                list(texts[start : start + int(spec["batch"])]),
                padding=True,
                truncation=True,
                max_length=int(spec["max_tokens"]),
                return_tensors="pt",
            ).to(device)
            state = pool(
                model(**batch).last_hidden_state,
                batch["attention_mask"],
                spec["pooling"],
            )
            rows.append(torch.nn.functional.normalize(state.float(), dim=-1).cpu())
    return torch.cat(rows).numpy()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--texts", type=Path, required=True, help="{key: text} JSON")
    parser.add_argument("--source", required=True, help="the source's name in meta")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--pooling", choices=("first", "last"), required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    texts = json.loads(args.texts.read_text())
    keys = list(texts)
    spec = {
        "name": args.model,
        "revision": args.revision,
        "pooling": args.pooling,
        "max_tokens": args.max_tokens,
        "batch": args.batch,
    }
    vectors = encode([texts[key] for key in keys], spec)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "embeddings.npy", vectors)
    meta = {
        "format_version": 1,
        "name": args.source,
        "layout": "dense",
        "dim": int(vectors.shape[1]),
        "dtype": "float32",
        "keys": keys,
        "provenance": spec | {"texts": str(args.texts)},
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.source}: {vectors.shape[0]} texts, dim {vectors.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

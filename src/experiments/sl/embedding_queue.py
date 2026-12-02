"""A queue of gene-knowledge, cell-set model runs (``src.experiments.sl.embedding``):
one process for each listed GPU, each config under the run id ``<config stem>_seed<N>``
(``--seed N`` replaces the config's seed: a training is the same again under one seed),
or ``<config stem>_seed<N>_<TAG>`` with ``--tag TAG`` (runs under a new rule beside the
old ones).
A run with a ``metrics.json`` is skipped. ``--shard I/N`` keeps every N-th config, from
the I-th: the same list with ``0/2`` in one container and ``1/2`` in the other gives
both the same number of runs. Each run's log is
``<output_root>/<task>/logs/<run id>.log``."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from src.experiments.run_dir import shard
from src.experiments.sl.embedding import load_config

#: Threads of one run: the containers share their CPU cores.
THREADS = "8"


def pending(
    configs: Sequence[Path], part: tuple[int, int], seed: int | None, tag: str = ""
) -> list[tuple[Path, str, Path]]:
    """The configs of this shard without a finished run: (config, run id, run
    directory). Every config is loaded first, so a wrong one stops the queue before a
    run starts."""
    index, count = part
    jobs = []
    for path in list(configs)[index::count]:
        config = load_config(path)
        run_id = f"{Path(path).stem}_seed{config['seed'] if seed is None else seed}"
        run_id += f"_{tag}" if tag else ""
        run_dir = Path(config["output_root"]) / config["task"] / run_id
        if (run_dir / "metrics.json").is_file():
            print(f"skip {run_id}: done", flush=True)
            continue
        jobs.append((Path(path), run_id, run_dir))
    return jobs


def queue(
    jobs: Sequence[tuple[Path, str, Path]], gpus: Sequence[str], seed: int | None
) -> int:
    """Run ``jobs``, one at a time on each listed GPU (a GPU listed twice runs two);
    returns the number that failed."""
    extra = [] if seed is None else ["--seed", str(seed)]
    waiting, free, running, failed = list(jobs), list(gpus), {}, 0
    threads = {"OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}
    while waiting or running:
        while free and waiting:
            path, run_id, run_dir = waiting.pop(0)
            gpu = free.pop(0)
            logs = run_dir.parent / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            handle = open(logs / f"{run_id}.log", "a")
            process = subprocess.Popen(
                [sys.executable, "-m", "src.experiments.sl.embedding", str(path),
                 "--run-id", run_id, "--device", "cuda", *extra],
                stdout=handle,
                stderr=subprocess.STDOUT,
                env={**threads, **os.environ, "CUDA_VISIBLE_DEVICES": gpu},
            )  # fmt: skip
            running[process] = (gpu, run_id, handle)
            print(f"start {run_id} on GPU {gpu}", flush=True)
        for process in list(running):
            if process.poll() is None:
                continue
            gpu, run_id, handle = running.pop(process)
            handle.close()
            free.append(gpu)
            failed += process.returncode != 0
            print(f"{'done' if process.returncode == 0 else 'FAILED'} {run_id}",
                  flush=True)  # fmt: skip
        time.sleep(2)
    return failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--gpus", required=True, help="GPU ids, e.g. 0,1,2,3")
    parser.add_argument("--shard", type=shard, default=(0, 1))
    parser.add_argument("--seed", type=int, help="in place of each config's seed")
    parser.add_argument("--tag", default="", help="added to each run id after the seed")
    args = parser.parse_args(argv)
    jobs = pending(args.configs, args.shard, args.seed, args.tag)
    failed = queue(jobs, args.gpus.split(","), args.seed)
    print(f"queue: {failed} runs failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

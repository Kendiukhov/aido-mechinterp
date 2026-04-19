"""Orchestrator: run Phases 0a → 1 → 2 → 3 sequentially.

Assumes the venv at ~/venvs/aido-cell-100m is already activated.

Usage:
    python run_all.py --base runs/attention-grn --n_ctrl 100 --device mps
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(f"Failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="Base output dir for all phases")
    ap.add_argument("--n_ctrl", type=int, default=100)
    ap.add_argument("--n_hvg", type=int, default=2000)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cell_line", default="k562")
    ap.add_argument("--max_perturbations", type=int, default=None)
    ap.add_argument("--skip_phase0", action="store_true",
                   help="Reuse existing Phase 0 outputs under base/phase0/")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    base.mkdir(parents=True, exist_ok=True)

    # -------- Phase 0 --------
    phase0 = base / "phase0"
    if not args.skip_phase0:
        run([sys.executable, str(HERE / "extract_phase0.py"),
             "--n_ctrl", str(args.n_ctrl),
             "--n_hvg", str(args.n_hvg),
             "--cell_line", args.cell_line,
             "--device", args.device,
             "--out", str(phase0)])
    assert (phase0 / "attention.npy").exists(), "Phase 0 did not produce attention.npy"

    # -------- Phase 1 --------
    phase1 = base / "phase1"
    run([sys.executable, str(HERE / "phase1_trivial_baselines.py"),
         "--phase0_dir", str(phase0),
         "--cell_line", args.cell_line,
         "--out", str(phase1)] +
        (["--max_perturbations", str(args.max_perturbations)] if args.max_perturbations else []))

    # Read which layer Phase 1 picked as primary
    with open(phase1 / "summary.json") as fh:
        p1 = json.load(fh)
    primary_layer = p1["primary_attention_layer"]
    print(f"[run_all] primary layer from Phase 1: L{primary_layer}")

    # -------- Phase 2 --------
    phase2 = base / "phase2"
    run([sys.executable, str(HERE / "phase2_incremental_value.py"),
         "--phase0_dir", str(phase0),
         "--out", str(phase2),
         "--primary_layer", str(primary_layer),
         "--cell_line", args.cell_line] +
        (["--max_perturbations", str(args.max_perturbations)] if args.max_perturbations else []))

    # -------- Phase 3 --------
    phase3 = base / "phase3"
    run([sys.executable, str(HERE / "phase3_residualization.py"),
         "--phase0_dir", str(phase0),
         "--phase2_dir", str(phase2),
         "--out", str(phase3)])

    print(f"\n[run_all] all phases complete -> {base}")


if __name__ == "__main__":
    main()

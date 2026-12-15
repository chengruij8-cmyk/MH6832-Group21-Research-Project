#!/usr/bin/env python
"""Unified smoke-test & full 500k-step training pipeline for Group 21 Part 3 (Wang Zhenyu).

Features:
  * Runs unmodified upstream QRSRM algorithms (`train.py` -> `qrdqn.py`, `qrcvar.py`, `qrsrm.py`)
    at pinned SHA `ed267453bc326f0ff79f4a530480ffc6232906ba`.
  * In `--mode smoke`, verifies:
      1. All 3 algorithms train cleanly (`12,000` steps > `learning_starts=10,000`, so gradient steps,
         target-network updates, LR scheduler steps, `b_0` updates, and `theta_0` updates all execute).
      2. Bit-exact equivalence (`max_abs_weight_diff == 0.0` and `max_abs_theta0_diff == 0.0`) between
         unmodified `upstream/QRSRM/qrsrm.py` and `src/qrsrm_fast_runner.py`.
      3. Round-trip checkpoint + static-risk auxiliary parameter loading via `src/checkpoint_loader.py`,
         confirming actual `gamma=0.99`, `n_quantiles=50`, `learning_rate=2.5e-4`, `b_0_df.pkl`,
         `theta_0_df.pkl`, and `mu`.
  * In `--mode main`, trains 3 models x 3 seeds (`seeds = 1, 2, 3`) x `500,000` steps in normal market
    conditions (`TradingEnv-v0`, `sigma = 1.0`).
  * Exports TensorBoard training scalars & auxiliary parameter histories to `experiments/train_curves/`,
    saves full training logs to `experiments/logs/<mode>/`, and writes:
      - `experiments/run_manifest.csv` (exact 7-column Run manifest template)
      - `experiments/checkpoint_manifest.csv` & `experiments/checkpoint_manifest.json` (extended manifest).
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
UPSTREAM = ROOT / "upstream" / "QRSRM"
CONFIG_PATH = ROOT / "experiments" / "training_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from checkpoint_loader import load_checkpoint  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_posix(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def build_subprocess_cmd(algo_key: str, seed: int, steps: int, out_dir: Path, use_fast_qrsrm: bool = True) -> List[str]:
    m = CONFIG["models"][algo_key]
    hp = CONFIG["training"]["common_hyperparameters"]
    common_flags = [
        "--env-id", CONFIG["environment"]["env_id"],
        "--total-timesteps", str(steps),
        "--learning-rate", str(hp["learning-rate"]),
        "--gamma", str(hp["gamma"]),
        "--n-quantiles", str(hp["n-quantiles"]),
        "--buffer-size", str(hp["buffer-size"]),
        "--batch-size", str(hp["batch-size"]),
        "--start-e", str(hp["start-e"]),
        "--end-e", str(hp["end-e"]),
        "--exploration-fraction", str(hp["exploration-fraction"]),
        "--dir", str(out_dir),
        "--save-model",
    ]
    if algo_key == "qrsrm" and use_fast_qrsrm:
        cmd = [
            sys.executable,
            str(ROOT / "src" / "qrsrm_fast_runner.py"),
            *common_flags,
            "--seed", str(seed),
            "--cuda", "False",
            *m["cli_extra_args"],
        ]
    else:
        cmd = [
            sys.executable,
            "train.py",
            "--algorithm", m["algorithm"],
            *common_flags,
            "--seeds", str(seed),
            "--no-cuda",
            *m["cli_extra_args"],
        ]
    return cmd


def export_tb_scalars(run_dir: Path, out_csv: Path) -> Dict[str, Any]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0}).Reload()
    frames = []
    summary = {}
    for tag in acc.Tags().get("scalars", []):
        items = acc.Scalars(tag)
        if not items:
            continue
        steps = [it.step for it in items]
        vals = [it.value for it in items]
        wtimes = [it.wall_time for it in items]
        df = pd.DataFrame({"tag": tag, "step": steps, "value": vals, "wall_time": wtimes})
        frames.append(df)
        summary[tag] = {
            "count": len(vals),
            "first_step": int(steps[0]),
            "last_step": int(steps[-1]),
            "last_value": float(vals[-1]),
            "tail100_mean": float(np.mean(vals[-100:])),
        }
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False, float_format="%.7g")
    return summary


def execute_run(mode: str, algo_key: str, seed: int, steps: int, use_fast_qrsrm: bool = True, suffix: str = "") -> Dict[str, Any]:
    tag_name = f"{algo_key}_seed{seed}{suffix}"
    ckpt_parent = ROOT / "checkpoints" / mode / f"{algo_key}{suffix}" / f"seed{seed}"
    ckpt_parent.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "experiments" / "logs" / mode
    log_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = ROOT / "experiments" / "train_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"{tag_name}.log"
    before = {p.name for p in ckpt_parent.iterdir()} if ckpt_parent.exists() else set()
    cmd = build_subprocess_cmd(algo_key, seed, steps, ckpt_parent, use_fast_qrsrm=use_fast_qrsrm)

    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TQDM_MININTERVAL="30",
        MPLCONFIGDIR=str(ROOT / ".mplconfig"),
        PYTHONWARNINGS="ignore",
    )

    start_iso = dt.datetime.now().isoformat(timespec="seconds")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"# Mode: {mode} | Algorithm: {algo_key} | Seed: {seed} | Steps: {steps}\n")
        fh.write(f"# Start: {start_iso}\n")
        fh.write(f"# Working Directory: {UPSTREAM}\n")
        fh.write("# Command: " + " ".join(cmd) + "\n\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=str(UPSTREAM), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall_sec = round(time.time() - t0, 2)

    after = sorted({p.name for p in ckpt_parent.iterdir() if p.is_dir()} - before)
    run_dir = ckpt_parent / after[-1] if after else None

    record: Dict[str, Any] = {
        "run_type": mode,
        "smoke_test": mode != "main",
        "algorithm": algo_key,
        "display_name": CONFIG["models"][algo_key]["display_name"],
        "seed": seed,
        "steps": steps,
        "status": "completed" if (proc.returncode == 0 and run_dir is not None) else f"failed(rc={proc.returncode})",
        "exit_code": proc.returncode,
        "start_time": start_iso,
        "wall_time_sec": wall_sec,
        "command": cmd,
        "config_path": rel_posix(CONFIG_PATH),
        "log_path": rel_posix(log_path),
        "run_dir": rel_posix(run_dir) if run_dir else "",
        "checkpoint_path": "",
        "checkpoint_sha256": "",
        "auxiliary_path": "",
        "auxiliary_final_summary": "",
        "risk_parameters": json.dumps(CONFIG["models"][algo_key]["risk_parameters"], separators=(",", ":")),
        "loader": f"python src/checkpoint_loader.py --run-dir {rel_posix(run_dir)}" if run_dir else "",
    }

    if proc.returncode == 0 and run_dir is not None:
        loaded = load_checkpoint(run_dir)
        sdict = loaded.summary_dict()
        record["checkpoint_path"] = rel_posix(loaded.checkpoint_path)
        record["checkpoint_sha256"] = sha256_file(loaded.checkpoint_path)
        record["actual_gamma"] = loaded.gamma
        record["n_quantiles"] = loaded.n_quantiles
        record["learning_rate"] = loaded.learning_rate
        record["batch_size"] = int(loaded.args["batch_size"])

        if loaded.auxiliary_path is not None:
            record["auxiliary_path"] = rel_posix(loaded.auxiliary_path)
        if algo_key == "qrcvar":
            b_hist = pd.read_pickle(loaded.auxiliary_path)
            b_hist.to_frame(name="b_0").to_csv(curves_dir / f"{mode}_{tag_name}_b0_history.csv", index_label="update_idx")
            record["auxiliary_final_summary"] = f"b_0={loaded.b_0:.4f} ({loaded.b_0_updates} updates)"
        elif algo_key == "qrsrm":
            th_df = pd.read_pickle(loaded.auxiliary_path)
            th_df.iloc[[-1]].to_csv(curves_dir / f"{mode}_{tag_name}_theta0_final.csv", index=False)
            record["auxiliary_final_summary"] = (
                f"theta_0[min={sdict['theta_0_min']:.3f}, med={sdict['theta_0_median']:.3f}, "
                f"max={sdict['theta_0_max']:.3f}] ({loaded.theta_0_updates} updates); "
                f"mu_nz={dict(zip(sdict['mu_nonzero_indices'], sdict['mu_nonzero_values']))}"
            )
        else:
            record["auxiliary_final_summary"] = "none (risk-neutral expectation)"

        scalars_csv = curves_dir / f"{mode}_{tag_name}_scalars.csv"
        record["tb_scalars_csv"] = rel_posix(scalars_csv)
        record["tb_summary"] = export_tb_scalars(run_dir, scalars_csv)

    print(
        f"[{dt.datetime.now():%H:%M:%S}] [{mode}] {tag_name}: status={record['status']} "
        f"wall={wall_sec:.1f}s ckpt={record['checkpoint_path']}",
        flush=True,
    )
    return record


def update_manifests(new_records: List[Dict[str, Any]]) -> None:
    manifest_json = ROOT / "experiments" / "checkpoint_manifest.json"
    existing: List[Dict[str, Any]] = []
    if manifest_json.exists():
        try:
            existing = json.loads(manifest_json.read_text(encoding="utf-8")).get("runs", [])
        except Exception:
            existing = []

    by_key = {(r["run_type"], r["algorithm"], r["seed"]): r for r in existing}
    for r in new_records:
        if r.get("exclude_from_manifest"):
            continue
        by_key[(r["run_type"], r["algorithm"], r["seed"])] = r

    order_type = {"smoke": 0, "main": 1}
    order_algo = {"qrdqn": 0, "qrcvar": 1, "qrsrm": 2}
    all_runs = sorted(
        by_key.values(),
        key=lambda r: (order_type.get(r["run_type"], 9), order_algo.get(r["algorithm"], 9), int(r["seed"])),
    )

    payload = {
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "upstream_sha": CONFIG["upstream"]["pinned_sha"],
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            "torch": torch.__version__,
            "gymnasium": __import__("gymnasium").__version__,
            "stable_baselines3": __import__("stable_baselines3").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "runs": all_runs,
    }
    manifest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 1. Exact 7-column Run manifest template required by starter prompt
    # Prioritize main runs in run_manifest.csv when present, or include all actual runs with exact columns
    main_or_all = [r for r in all_runs if r["run_type"] == "main"] or all_runs
    run_manifest_csv = ROOT / "experiments" / "run_manifest.csv"
    with open(run_manifest_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["algorithm", "seed", "steps", "checkpoint_path", "config_path", "log_path", "status"],
        )
        writer.writeheader()
        for r in main_or_all:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    # 2. Detailed checkpoint manifest (includes smoke + main, risk_parameters, auxiliary_path, loader, sha256)
    ckpt_manifest_csv = ROOT / "experiments" / "checkpoint_manifest.csv"
    detail_cols = [
        "run_type",
        "smoke_test",
        "algorithm",
        "display_name",
        "seed",
        "steps",
        "checkpoint_path",
        "auxiliary_path",
        "config_path",
        "log_path",
        "risk_parameters",
        "actual_gamma",
        "n_quantiles",
        "learning_rate",
        "batch_size",
        "auxiliary_final_summary",
        "loader",
        "checkpoint_sha256",
        "wall_time_sec",
        "status",
    ]
    with open(ckpt_manifest_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=detail_cols)
        writer.writeheader()
        for r in all_runs:
            writer.writerow({k: r.get(k, "") for k in detail_cols})


def run_smoke_suite(workers: int = 3) -> None:
    steps = int(CONFIG["training"]["smoke_test_steps"])
    seed = int(CONFIG["training"]["smoke_seeds"][0])
    print(f"=== Running Smoke Test Suite (steps={steps}, seed={seed}) ===", flush=True)

    jobs = [
        ("smoke", "qrdqn", seed, steps, True, ""),
        ("smoke", "qrcvar", seed, steps, True, ""),
        ("smoke", "qrsrm", seed, steps, True, ""),
        ("smoke", "qrsrm", seed, steps, False, "_upstream_ref"),
    ]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        futs = [ex.submit(execute_run, *j) for j in jobs]
        for f in as_completed(futs):
            results.append(f.result())

    by_tag = {r["algorithm"] + ("_ref" if r["log_path"].endswith("_upstream_ref.log") else ""): r for r in results}
    for k, r in by_tag.items():
        if r["exit_code"] != 0:
            raise RuntimeError(f"Smoke run {k} failed: {r}")
        assert r["actual_gamma"] == 0.99, f"Expected gamma=0.99, got {r['actual_gamma']}"
        assert r["n_quantiles"] == 50, f"Expected n_quantiles=50, got {r['n_quantiles']}"
        assert abs(r["learning_rate"] - 2.5e-4) < 1e-12, f"Expected lr=2.5e-4, got {r['learning_rate']}"

    # Bit-for-bit verification of qrsrm_fast_runner vs unmodified upstream/QRSRM/qrsrm.py
    fast_ckpt = load_checkpoint(ROOT / by_tag["qrsrm"]["run_dir"])
    ref_ckpt = load_checkpoint(ROOT / by_tag["qrsrm_ref"]["run_dir"])
    max_w_diff = 0.0
    for k, v in fast_ckpt.network.state_dict().items():
        diff = float((v - ref_ckpt.network.state_dict()[k]).abs().max().item())
        max_w_diff = max(max_w_diff, diff)
    th_fast = pd.read_pickle(fast_ckpt.auxiliary_path).values
    th_ref = pd.read_pickle(ref_ckpt.auxiliary_path).values
    max_th_diff = float(np.max(np.abs(th_fast - th_ref)))
    assert max_w_diff == 0.0 and max_th_diff == 0.0, (
        f"Bit-exact equivalence failed: max_w_diff={max_w_diff}, max_th_diff={max_th_diff}"
    )

    by_tag["qrsrm_ref"]["exclude_from_manifest"] = True
    update_manifests(results)

    smoke_report = {
        "verified_at": dt.datetime.now().isoformat(timespec="seconds"),
        "smoke_steps": steps,
        "smoke_seed": seed,
        "all_algorithms_passed": True,
        "hyperparameter_assertions": {
            "gamma": 0.99,
            "n_quantiles": 50,
            "learning_rate": 0.00025,
            "batch_size": 256,
        },
        "qrsrm_fast_runner_equivalence": {
            "upstream_wall_sec": by_tag["qrsrm_ref"]["wall_time_sec"],
            "fast_runner_wall_sec": by_tag["qrsrm"]["wall_time_sec"],
            "max_abs_weight_diff": max_w_diff,
            "max_abs_theta0_diff": max_th_diff,
            "bit_exact": True,
        },
        "checkpoint_loader_summaries": {
            algo: load_checkpoint(ROOT / by_tag[algo]["run_dir"]).summary_dict()
            for algo in ("qrdqn", "qrcvar", "qrsrm")
        },
    }
    out_path = ROOT / "experiments" / "metrics" / "smoke_verification.json"
    out_path.write_text(json.dumps(smoke_report, indent=2), encoding="utf-8")
    print(f"Smoke verification report written to {rel_posix(out_path)}", flush=True)


def run_main_suite(workers: int = 9, algos: List[str] | None = None, seeds: List[int] | None = None, steps: int | None = None) -> None:
    algos = algos or list(CONFIG["models"].keys())
    seeds = seeds or list(CONFIG["training"]["train_seeds"])
    steps = int(steps or CONFIG["training"]["actual_budget_steps"])

    manifest_json = ROOT / "experiments" / "checkpoint_manifest.json"
    completed_keys = set()
    if manifest_json.exists():
        try:
            for r in json.loads(manifest_json.read_text(encoding="utf-8")).get("runs", []):
                if (
                    r.get("run_type") == "main"
                    and r.get("status") == "completed"
                    and int(r.get("steps", 0)) == steps
                    and (ROOT / r.get("checkpoint_path", "missing")).exists()
                ):
                    completed_keys.add((r["algorithm"], int(r["seed"])))
        except Exception:
            pass

    jobs = []
    for algo in algos:
        for s in seeds:
            if (algo, int(s)) in completed_keys:
                print(f"[skip] main {algo} seed {s} ({steps} steps) already completed", flush=True)
                continue
            jobs.append(("main", algo, int(s), steps, True, ""))

    print(f"=== Launching {len(jobs)} Main Training Runs ({steps} steps each, workers={workers}) ===", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs) or 1))) as ex:
        futs = [ex.submit(execute_run, *j) for j in jobs]
        for f in as_completed(futs):
            res = f.result()
            results.append(res)
            update_manifests([res])

    failed = [r for r in results if r["exit_code"] != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} main runs failed: {failed}")
    print("=== All Main Training Runs Completed Successfully ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "main"], required=True)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--algos", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke_suite(workers=min(args.workers, 4))
    else:
        run_main_suite(workers=args.workers, algos=args.algos, seeds=args.seeds, steps=args.steps)


if __name__ == "__main__":
    main()

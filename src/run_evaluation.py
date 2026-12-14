#!/usr/bin/env python
"""Baseline & Protocol v2 evaluation suite for Group 21 Part 3 (Wang Zhenyu).

Implements `research/experiment_protocol_v2.md`:
  * Freezes trained checkpoints and static-risk auxiliary parameters (`b_0` for QR-CVaR, `theta_0` & `mu`
    for QR-SRM) via `src/checkpoint_loader.py`; zero test-time tuning.
  * Evaluates with independent `eval_seed = 42` across `10,000` episodes per cell:
      - Primary 27 cells: 3 models x 3 seeds (1,2,3) x 3 scenarios (`normal`, `high_vol`, `jump` p=0.05)
      - Optional sensitivity (18 cells): 3 models x 3 seeds x 2 jump rates (`jump_p01` p=0.01, `jump_p02` p=0.02)
  * Uses Common Random Numbers (CRN) across all models, seeds, and scenarios with shared episode IDs `0..9999`:
      - Gaussian innovations `Z` drawn from `np.random.RandomState(42)` so the `normal` (sigma=1) scenario
        matches unmodified upstream `evaluate.py --seed 42 --n-simulations 10000` episode-for-episode to
        floating-point machine precision (~1e-15).
      - Jump uniforms `U` drawn from an independent stream `np.random.Generator(np.random.PCG64(42))` so
        Bernoulli jump draws never desynchronize `Z`.
  * Preserves unmodified original `TradingEnv-v0` inventory dynamics (`q_{t+1} = q_t + a_t`, no hard clipping)
    and explicitly logs inventory bound violations (`|q_t| > max_q = 5`).
  * Also runs unmodified upstream `evaluate.py --seed 42` on the Normal checkpoints to cross-verify loader
    and metric parity.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

UPSTREAM = ROOT / "upstream" / "QRSRM"
CONFIG = json.loads((ROOT / "experiments" / "training_config.json").read_text(encoding="utf-8"))

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from checkpoint_loader import LoadedCheckpoint, load_checkpoint  # noqa: E402
from risk_metrics import empirical_cvar_lower_tail, evaluate_return_sample  # noqa: E402
import custom_envs  # noqa: E402


def draw_crn_innovations(n_episodes: int, ndt: int, eval_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw shared Gaussian innovations Z and independent jump uniforms U for episode_id = 0..n_episodes-1."""
    z_rng = np.random.RandomState(eval_seed)
    Z = z_rng.normal(loc=0.0, scale=1.0, size=(n_episodes, ndt))
    u_rng = np.random.Generator(np.random.PCG64(eval_seed))
    U = u_rng.random((n_episodes, ndt))
    return Z, U


def build_price_paths(
    Z: np.ndarray,
    U: np.ndarray,
    env_params: Dict[str, Any],
    sigma: float,
    jump_prob: float,
    jump_eta0_mult: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    kappa = float(env_params["kappa"])
    theta = float(env_params["theta"])
    sigma0 = float(env_params["sigma"])  # baseline sigma = 1.0
    ndt = int(env_params["Ndt"])
    dt = float(env_params["T"]) / ndt
    decay = math.exp(-kappa * dt)
    eta0 = sigma0 * math.sqrt((1.0 - math.exp(-2.0 * kappa * dt)) / (2.0 * kappa))
    eta_sc = sigma * math.sqrt((1.0 - math.exp(-2.0 * kappa * dt)) / (2.0 * kappa))
    jump_shift = jump_eta0_mult * eta0  # e.g. -3.0 * eta0

    n_ep = Z.shape[0]
    P = np.empty((n_ep, ndt + 1), dtype=np.float64)
    P[:, 0] = theta
    jumps = (U < jump_prob) if jump_prob > 0.0 else np.zeros_like(U, dtype=bool)
    for t in range(ndt):
        P[:, t + 1] = theta + (P[:, t] - theta) * decay + eta_sc * Z[:, t] + jump_shift * jumps[:, t]
    return P, jumps, eta0


def rollout_frozen_agent(ckpt: LoadedCheckpoint, P: np.ndarray, env_params: Dict[str, Any], chunk: int = 5000) -> Dict[str, np.ndarray]:
    """Vectorised rollout replicating unmodified TradingEnv.step() + SCAware/BAware wrappers."""
    n_ep = P.shape[0]
    ndt = int(env_params["Ndt"])
    max_u = float(env_params["max_u"])
    max_q = float(env_params["max_q"])
    nda = int(env_params["Nda"])
    phi = float(env_params["phi"])
    psi = float(env_params["psi"])
    u_grid = np.linspace(-max_u, max_u, nda)

    norm = float(ckpt.args.get("reward_normalizer", 1.0))
    gamma = ckpt.gamma

    G_all = np.zeros(n_ep, dtype=np.float64)
    pnl_all = np.zeros(n_ep, dtype=np.float64)
    q_traj = np.zeros((n_ep, ndt), dtype=np.float64)
    u_traj = np.zeros((n_ep, ndt), dtype=np.float64)

    for lo in range(0, n_ep, chunk):
        hi = min(n_ep, lo + chunk)
        m = hi - lo
        q = np.zeros(m, dtype=np.float64)
        s = np.zeros(m, dtype=np.float64)
        c = 1.0
        b = np.full(m, float(ckpt.b_0) if ckpt.b_0 is not None else 0.0, dtype=np.float64)
        G = np.zeros(m, dtype=np.float64)
        pnl = np.zeros(m, dtype=np.float64)

        for t in range(ndt):
            base = np.stack([P[lo:hi, t], q, np.full(m, t)], axis=1).astype(np.float32)
            if ckpt.algorithm == "qrdqn":
                obs = base
            elif ckpt.algorithm == "qrsrm":
                obs = np.concatenate([base.astype(np.float64), s[:, None], np.full((m, 1), c, dtype=np.float64)], axis=1)
            elif ckpt.algorithm == "qrcvar":
                obs = np.concatenate([base.astype(np.float64), b[:, None]], axis=1)
            else:
                raise ValueError(ckpt.algorithm)

            a_idx = ckpt.act(obs)
            u = u_grid[a_idx]
            r = -P[lo:hi, t] * u - phi * (u ** 2)
            q = q + u  # Unclipped original inventory dynamics preserved per protocol v2
            if t == ndt - 1:
                r = r + q * P[lo:hi, t + 1] - psi * (q ** 2)

            G += (gamma ** t) * r
            pnl += r
            s = s + c * r / norm
            c = c * gamma
            b = (b - r / norm) / gamma

            q_traj[lo:hi, t] = q
            u_traj[lo:hi, t] = u

        G_all[lo:hi] = G
        pnl_all[lo:hi] = pnl

    abs_q = np.abs(q_traj)
    viol_mask = abs_q > (max_q + 1e-9)
    return {
        "G": G_all,
        "pnl": pnl_all,
        "q_traj": q_traj,
        "u_traj": u_traj,
        "max_abs_q_per_ep": abs_q.max(axis=1),
        "viol_ep": viol_mask.any(axis=1),
        "viol_steps_per_ep": viol_mask.sum(axis=1),
    }


def check_step_by_step_equivalence(ckpt: LoadedCheckpoint, P: np.ndarray, env_params: Dict[str, Any], n_check: int = 200) -> float:
    """Verify vectorised rollout against unmodified upstream TradingEnv + wrapper step-by-step."""
    kappa = float(env_params["kappa"])
    theta = float(env_params["theta"])
    sigma0 = float(env_params["sigma"])
    ndt = int(env_params["Ndt"])
    dt = float(env_params["T"]) / ndt
    decay = math.exp(-kappa * dt)
    eta0 = sigma0 * math.sqrt((1.0 - math.exp(-2.0 * kappa * dt)) / (2.0 * kappa))
    z_eff = (P[:n_check, 1:] - theta - (P[:n_check, :-1] - theta) * decay) / eta0

    env = ckpt.make_eval_env(seed=42)
    orig_normal = custom_envs.np.random.normal
    G_step = np.zeros(n_check, dtype=np.float64)
    try:
        for i in range(n_check):
            it = iter(z_eff[i])
            custom_envs.np.random.normal = lambda *a, **kw: next(it)
            obs, _ = env.reset()
            done = False
            t = 0
            while not done:
                act = int(ckpt.act(np.asarray(obs))[0])
                obs, r, done, _, _ = env.step(act)
                G_step[i] += (ckpt.gamma ** t) * float(r)
                t += 1
    finally:
        custom_envs.np.random.normal = orig_normal
        env.close()

    G_vec = rollout_frozen_agent(ckpt, P[:n_check], env_params)["G"]
    return float(np.max(np.abs(G_step - G_vec)))


def compute_cell_metrics(roll: Dict[str, np.ndarray], max_q: float) -> Dict[str, float]:
    G = roll["G"]
    pnl = roll["pnl"]
    q_traj = roll["q_traj"]
    u_traj = roll["u_traj"]
    core = evaluate_return_sample(G, undiscounted_pnl=pnl)
    return {
        **core,
        "inv_violation_ep_rate": float(np.mean(roll["viol_ep"])),
        "inv_violation_step_rate": float(np.sum(roll["viol_steps_per_ep"]) / q_traj.size),
        "mean_max_abs_q": float(np.mean(roll["max_abs_q_per_ep"])),
        "max_abs_q": float(np.max(roll["max_abs_q_per_ep"])),
        "mean_abs_q_T": float(np.mean(np.abs(q_traj[:, -1]))),
        "mean_signed_q": float(np.mean(q_traj)),
        "mean_turnover": float(np.mean(np.sum(np.abs(u_traj), axis=1))),
    }


def run_upstream_evaluate_py(runs: List[Dict[str, Any]], eval_seed: int, n_episodes: int, out_csv: Path) -> pd.DataFrame:
    """Invoke unmodified `upstream/QRSRM/evaluate.py --seed 42` on a flat staging view of main checkpoints."""
    staging = ROOT / "checkpoints" / "_upstream_eval_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for r in runs:
            src_dir = ROOT / r["run_dir"]
            dst_dir = staging / src_dir.name
            shutil.copytree(src_dir, dst_dir)
        cmd = [
            sys.executable,
            "evaluate.py",
            "--model-dir", str(staging),
            "--n-simulations", str(n_episodes),
            "--seed", str(eval_seed),
            "--output", str(out_csv),
        ]
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            TQDM_MININTERVAL="60",
            MPLCONFIGDIR=str(ROOT / ".mplconfig"),
            PYTHONWARNINGS="ignore",
        )
        subprocess.run(cmd, cwd=str(UPSTREAM), check=True, env=env)
        return pd.read_csv(out_csv)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "main"], default="main")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--check-steps", type=int, default=200)
    ap.add_argument("--run-upstream-cli", action="store_true", help="Also run unmodified upstream evaluate.py on normal regime")
    ap.add_argument("--primary-only", action="store_true", help="Evaluate only normal, high_vol, and jump; exclude optional sensitivity scenarios")
    ap.add_argument("--raw-output", type=Path, default=None, help="Output CSV for episode-level discounted rewards")
    args = ap.parse_args()

    torch.set_num_threads(4)
    manifest_path = ROOT / "experiments" / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = [r for r in manifest["runs"] if r["run_type"] == args.mode and r["status"] == "completed"]
    if not runs:
        raise RuntimeError(f"No completed runs found for mode={args.mode} in {manifest_path}")

    ev_cfg = CONFIG["evaluation"]
    env_params = CONFIG["environment"]["params"]
    eval_seed = int(ev_cfg["eval_seed"])
    n_ep = int(args.episodes or (ev_cfg["smoke_episodes_per_cell"] if args.mode == "smoke" else ev_cfg["episodes_per_cell"]))
    ndt = int(env_params["Ndt"])
    max_q = float(env_params["max_q"])

    metrics_dir = ROOT / "experiments" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    eval_cache_dir = ROOT / "checkpoints" / args.mode / "eval_cache"
    eval_cache_dir.mkdir(parents=True, exist_ok=True)

    Z, U = draw_crn_innovations(n_ep, ndt, eval_seed)
    all_scenarios = ev_cfg["primary_scenarios"] if args.primary_only else {**ev_cfg["primary_scenarios"], **ev_cfg["optional_sensitivity_scenarios"]}

    scenario_paths: Dict[str, np.ndarray] = {}
    path_audit_rows = []
    for sc_name, sc_cfg in all_scenarios.items():
        P, jumps, eta0 = build_price_paths(
            Z,
            U,
            env_params=env_params,
            sigma=float(sc_cfg["sigma"]),
            jump_prob=float(sc_cfg["jump_prob"]),
            jump_eta0_mult=float(sc_cfg["jump_eta0_mult"]),
        )
        scenario_paths[sc_name] = P
        path_audit_rows.append({
            "mode": args.mode,
            "scenario": sc_name,
            "is_primary": sc_name in ev_cfg["primary_scenarios"],
            "eval_seed": eval_seed,
            "episodes": n_ep,
            "sigma": sc_cfg["sigma"],
            "jump_prob": sc_cfg["jump_prob"],
            "jump_shift": float(sc_cfg["jump_eta0_mult"]) * eta0,
            "eta0": eta0,
            "theoretical_ep_jump_prob": 1.0 - (1.0 - float(sc_cfg["jump_prob"])) ** ndt,
            "empirical_ep_jump_rate": float(np.mean(jumps.any(axis=1))),
            "empirical_jumps_per_ep": float(np.mean(jumps.sum(axis=1))),
            "price_mean": float(np.mean(P[:, 1:])),
            "price_sd": float(np.std(P[:, 1:], ddof=1)),
            "price_min": float(np.min(P)),
            "price_max": float(np.max(P)),
            "paths_sha256": hashlib.sha256(P.tobytes()).hexdigest(),
        })
    prefix = "" if args.mode == "main" else "smoke_"
    pd.DataFrame(path_audit_rows).to_csv(metrics_dir / f"{prefix}crn_paths_audit.csv", index=False)

    cell_rows = []
    equiv_rows = []
    normal_returns_store = {}

    raw_rows = []

    for r in runs:
        ckpt = load_checkpoint(ROOT / r["run_dir"])
        for sc_name, P in scenario_paths.items():
            roll = rollout_frozen_agent(ckpt, P, env_params)
            cm = compute_cell_metrics(roll, max_q=max_q)
            raw_rows.extend(
                {
                    "model": r["algorithm"],
                    "train_seed": int(r["seed"]),
                    "scenario": sc_name,
                    "episode_id": episode_id,
                    "discounted_reward": float(discounted_reward),
                }
                for episode_id, discounted_reward in enumerate(roll["G"])
            )
            row = {
                "mode": args.mode,
                "smoke_test": args.mode != "main",
                "is_primary_27": sc_name in ev_cfg["primary_scenarios"],
                "scenario": sc_name,
                "algorithm": r["algorithm"],
                "display_name": r["display_name"],
                "seed": int(r["seed"]),
                "train_steps": int(r["steps"]),
                "eval_seed": eval_seed,
                "episodes": n_ep,
                "sigma": all_scenarios[sc_name]["sigma"],
                "jump_prob": all_scenarios[sc_name]["jump_prob"],
                "jump_eta0_mult": all_scenarios[sc_name]["jump_eta0_mult"],
                **cm,
                "checkpoint_path": r["checkpoint_path"],
                "auxiliary_path": r["auxiliary_path"],
            }
            cell_rows.append(row)

            if sc_name == "normal":
                normal_returns_store[f"{r['algorithm']}_seed{r['seed']}"] = roll["G"].astype(np.float32)

            if args.check_steps > 0 and sc_name in ev_cfg["primary_scenarios"]:
                max_err = check_step_by_step_equivalence(ckpt, P, env_params, n_check=min(args.check_steps, n_ep))
                assert max_err < 1e-11, f"Wrapper equivalence error too large: {max_err}"
                equiv_rows.append({
                    "mode": args.mode,
                    "algorithm": r["algorithm"],
                    "seed": int(r["seed"]),
                    "scenario": sc_name,
                    "checked_episodes": min(args.check_steps, n_ep),
                    "max_abs_diff_G_vs_upstream_env": max_err,
                })

            print(
                f"[{args.mode}] {r['algorithm']:7s} seed={r['seed']} {sc_name:9s} | "
                f"mean={cm['mean']:+.4f} cvar20={cm['cvar_20']:+.4f} cvar05={cm['cvar_05']:+.4f} "
                f"loss_p={cm['loss_prob']:.4f} score={cm['common_score']:+.4f} "
                f"inv_viol_ep={cm['inv_violation_ep_rate']:.3f}",
                flush=True,
            )

    np.savez_compressed(eval_cache_dir / "normal_episode_returns.npz", **normal_returns_store)
    if equiv_rows:
        pd.DataFrame(equiv_rows).to_csv(metrics_dir / f"{prefix}wrapper_equivalence_audit.csv", index=False)

    df_all = pd.DataFrame(cell_rows)
    df_primary = df_all[df_all["is_primary_27"]].copy().reset_index(drop=True)
    df_sens = df_all[~df_all["is_primary_27"]].copy().reset_index(drop=True)

    # Compute per-seed stress-minus-normal deltas on primary & sensitivity cells
    outcome_cols = [
        "mean", "cvar_20", "cvar_05", "loss_prob", "common_score", "sd",
        "undiscounted_pnl_mean", "undiscounted_pnl_cvar_20", "undiscounted_pnl_cvar_05",
        "discount_gap_G_minus_pnl_mean",
        "inv_violation_ep_rate", "mean_max_abs_q", "mean_abs_q_T", "mean_turnover",
    ]
    base_lookup = df_all[df_all["scenario"] == "normal"].set_index(["algorithm", "seed"])
    for col in outcome_cols:
        df_all[f"delta_vs_normal_{col}"] = [
            row[col] - base_lookup.loc[(row["algorithm"], row["seed"]), col]
            for _, row in df_all.iterrows()
        ]

    df_primary = df_all[df_all["is_primary_27"]].copy().reset_index(drop=True)
    df_sens = df_all[~df_all["is_primary_27"]].copy().reset_index(drop=True)
    df_baseline = df_primary[df_primary["scenario"] == "normal"].copy().reset_index(drop=True)

    df_baseline.to_csv(metrics_dir / f"{prefix}baseline_normal_by_seed.csv", index=False)
    df_primary.to_csv(metrics_dir / f"{prefix}protocol_v2_27cells.csv", index=False)
    if not df_sens.empty:
        df_sens.to_csv(metrics_dir / f"{prefix}jump_sensitivity_p01_p02.csv", index=False)

    # Across-seed summary tables (Mean, SD, Min, Max across independent training seeds 1..3; episodes never treated as runs)
    agg_cols = outcome_cols + [f"delta_vs_normal_{c}" for c in ["mean", "cvar_20", "cvar_05", "loss_prob", "common_score"]]
    summary_rows = []
    algo_order = {"qrdqn": 0, "qrcvar": 1, "qrsrm": 2}
    sc_order = {"normal": 0, "high_vol": 1, "jump": 2, "jump_p01": 3, "jump_p02": 4}
    for (sc, algo, dname), grp in df_all.groupby(["scenario", "algorithm", "display_name"]):
        srow: Dict[str, Any] = {
            "mode": args.mode,
            "is_primary_27": sc in ev_cfg["primary_scenarios"],
            "scenario": sc,
            "algorithm": algo,
            "display_name": dname,
            "n_seeds": len(grp),
            "seeds": ",".join(str(s) for s in sorted(grp["seed"].tolist())),
            "eval_seed": eval_seed,
            "episodes_per_seed": n_ep,
        }
        for c in agg_cols:
            srow[f"{c}_across_seed_mean"] = float(grp[c].mean())
            srow[f"{c}_across_seed_sd"] = float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0
            srow[f"{c}_across_seed_min"] = float(grp[c].min())
            srow[f"{c}_across_seed_max"] = float(grp[c].max())
        summary_rows.append(srow)

    df_summary = pd.DataFrame(summary_rows).sort_values(
        by=["scenario", "algorithm"],
        key=lambda col: col.map(sc_order if col.name == "scenario" else algo_order),
    ).reset_index(drop=True)
    df_summary.to_csv(metrics_dir / f"{prefix}protocol_v2_summary.csv", index=False)
    df_summary[df_summary["scenario"] == "normal"].to_csv(
        metrics_dir / f"{prefix}baseline_normal_summary.csv", index=False
    )

    raw_output = args.raw_output
    if raw_output is None:
        raw_output = ROOT / "results" / f"{prefix}part4_raw_episode.csv"
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_rows, columns=["model", "train_seed", "scenario", "episode_id", "discounted_reward"]).to_csv(raw_output, index=False)

    if args.mode == "main":
        top_results = ROOT.parent / "results"
        top_results.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(raw_rows, columns=["model", "train_seed", "scenario", "episode_id", "discounted_reward"]).to_csv(top_results / "part4_raw_episode.csv", index=False)

    if args.run_upstream_cli:
        up_csv = metrics_dir / f"{prefix}baseline_upstream_eval.csv"
        df_up = run_upstream_evaluate_py(runs, eval_seed=eval_seed, n_episodes=n_ep, out_csv=up_csv)
        # Verify exact match of mean return between unmodified upstream evaluate.py and our CRN normal cells
        merged = pd.merge(
            df_baseline[["algorithm", "seed", "mean", "cvar_20"]],
            df_up[["agent", "agent_seed", "mean", "cvar_0.2"]],
            left_on=["algorithm", "seed"],
            right_on=["agent", "agent_seed"],
        )
        max_mean_diff = float(np.max(np.abs(merged["mean_x"] - merged["mean_y"])))
        max_cvar_diff = float(np.max(np.abs(merged["cvar_20"] - merged["cvar_0.2"])))
        print(
            f"Upstream evaluate.py parity check (n={n_ep}, seed={eval_seed}): "
            f"max |mean_diff| = {max_mean_diff:.3e}, max |cvar20_diff| = {max_cvar_diff:.3e}",
            flush=True,
        )
        assert max_mean_diff < 1e-11, f"Parity check failed vs upstream evaluate.py: {max_mean_diff}"


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Generate actual training plots and baseline/protocol-v2 evaluation figures for Part 3 (Wang Zhenyu)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import json  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CONFIG = json.loads((ROOT / "experiments" / "training_config.json").read_text(encoding="utf-8"))

COLORS = {
    "qrdqn": "#1f77b4",
    "qrsrm": "#2ca02c",
    "qrcvar": "#d62728",
}
LABELS = {
    "qrdqn": "QR-DQN (Risk-Neutral E[G])",
    "qrsrm": "QR-SRM (0.5*CVaR_0.20 + 0.5*E[G])",
    "qrcvar": "QR-CVaR (Static CVaR_0.20)",
}


def load_binned_scalars(tag: str, bin_width: int = 2500) -> pd.DataFrame:
    curves_dir = ROOT / "experiments" / "train_curves"
    rows = []
    for algo in ("qrdqn", "qrsrm", "qrcvar"):
        for seed in CONFIG["training"]["train_seeds"]:
            p = curves_dir / f"main_{algo}_seed{seed}_scalars.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            sub = df[df["tag"] == tag].copy()
            if sub.empty:
                continue
            sub["step_bin"] = (sub["step"] // bin_width) * bin_width
            grp = sub.groupby("step_bin", as_index=False)["value"].mean()
            grp["algorithm"] = algo
            grp["seed"] = seed
            rows.append(grp)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_fig1_training_curves(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)

    specs = [
        ("charts/episodic_discounted_return", 5000, "Training Discounted Return (binned 5k steps)", "Episodic Discounted Return G"),
        ("losses/loss", 5000, "Quantile Huber Loss During Training", "Quantile Regression Huber Loss"),
        ("rewards/srm", 5000, "Estimated Initial-State Value E[G(x_0)]", "Initial-State Mean Quantile Estimate"),
    ]
    for ax, (tag, bw, title, ylabel) in zip(axes, specs):
        df = load_binned_scalars(tag, bin_width=bw)
        for algo in ("qrdqn", "qrsrm", "qrcvar"):
            sub = df[df["algorithm"] == algo]
            if sub.empty:
                continue
            agg = sub.groupby("step_bin")["value"].agg(["mean", "std"]).reset_index()
            x = agg["step_bin"].values / 1e3
            y = agg["mean"].values
            sd = agg["std"].fillna(0.0).values
            ax.plot(x, y, color=COLORS[algo], lw=2.0, label=LABELS[algo])
            ax.fill_between(x, y - sd, y + sd, color=COLORS[algo], alpha=0.18)
        ax.axvline(250, color="#666666", ls="--", lw=1.0, alpha=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps (Thousands)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.28)

    axes[0].text(256, -3.6,
                 "epsilon = 0.01\nplateau (>=250k)", fontsize=8.5, color="#444444")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle("Actual 500k-Step Training Curves on Normal TradingEnv-v0 (sigma=1.0, Mean +- SD Across Seeds 1-3)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_training_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_auxiliary_convergence(out_dir: Path) -> None:
    curves_dir = ROOT / "experiments" / "train_curves"
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=300)

    # Panel A: QR-CVaR b_0 trajectory across updates
    ax = axes[0]
    for seed in CONFIG["training"]["train_seeds"]:
        p = curves_dir / f"main_qrcvar_seed{seed}_b0_history.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        # update 0 is initialization (step 0); subsequent updates happen every 500 steps after learning_starts=10000
        steps_k = np.where(df["update_idx"].values == 0, 0.0, (10000 + df["update_idx"].values * 500) / 1e3)
        ax.plot(steps_k, df["b_0"].values, lw=1.6, alpha=0.88, label=f"QR-CVaR Seed {seed} (final b_0={df['b_0'].iloc[-1]:.3f})")
    ax.set_title("QR-CVaR Outer Threshold b_0 Evolution", fontsize=11, fontweight="bold")
    ax.set_xlabel("Environment Steps (Thousands)")
    ax.set_ylabel("Outer VaR_0.20 Threshold Estimate b_0")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.28)

    # Panel B: QR-SRM |theta_0_new - theta_0| MAE convergence (Paper Fig 8c analogue)
    ax = axes[1]
    df_th = load_binned_scalars("losses/theta_0_diff", bin_width=5000)
    if not df_th.empty:
        sub = df_th[df_th["algorithm"] == "qrsrm"]
        for seed in CONFIG["training"]["train_seeds"]:
            s_df = sub[sub["seed"] == seed]
            if s_df.empty:
                continue
            # Drop first update jump from 100.0 initialization for visual clarity on convergence tail
            s_df = s_df[s_df["step_bin"] >= 15000]
            ax.plot(s_df["step_bin"].values / 1e3, s_df["value"].values, lw=1.5, alpha=0.85, label=f"QR-SRM Seed {seed}")
    ax.set_title("QR-SRM Outer h-Update MAE (||Delta theta_0||_1 / N)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Environment Steps (Thousands, >=15k)")
    ax.set_ylabel("Mean Absolute Change in theta_0")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.28)

    # Panel C: Final frozen initial-state quantile functions theta_0(tau_hat) for QR-SRM
    ax = axes[2]
    taus_mid = (2 * np.arange(50) + 1) / 100.0
    for seed in CONFIG["training"]["train_seeds"]:
        p = curves_dir / f"main_qrsrm_seed{seed}_theta0_final.csv"
        if not p.exists():
            continue
        vals = pd.read_csv(p).iloc[0].values.astype(float)
        ax.plot(taus_mid, vals, marker="o", ms=2.8, lw=1.6, label=f"QR-SRM Seed {seed}")
    ax.axvline(0.20, color="#d62728", ls="--", lw=1.2, label="alpha = 0.20 kink")
    ax.set_title("Frozen QR-SRM Initial-State Quantiles theta_0", fontsize=11, fontweight="bold")
    ax.set_xlabel("Quantile Midpoint tau_hat_i")
    ax.set_ylabel("Estimated Return Quantile G(x_0, 0, 1, a*)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.28)

    fig.suptitle("Static-Risk Outer Auxiliary Parameter Convergence & Frozen Checkpoint State (500k Steps)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_outer_auxiliary_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_baseline_comparison(out_dir: Path) -> None:
    metrics_dir = ROOT / "experiments" / "metrics"
    df_seed = pd.read_csv(metrics_dir / "baseline_normal_by_seed.csv")
    df_sum = pd.read_csv(metrics_dir / "baseline_normal_summary.csv").set_index("algorithm")
    npz_path = ROOT / "checkpoints" / "main" / "eval_cache" / "normal_episode_returns.npz"
    ret_npz = np.load(npz_path)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)

    # Panel A: Per-seed density aggregated across 3 independent training seeds (Mean +- across-seed SD)
    ax = axes[0]
    bins = np.linspace(-5.5, 6.5, 95)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for algo in ("qrdqn", "qrsrm", "qrcvar"):
        seed_hists = np.stack(
            [np.histogram(ret_npz[f"{algo}_seed{s}"], bins=bins, density=True)[0] for s in CONFIG["training"]["train_seeds"]],
            axis=0,
        )
        mean_d = seed_hists.mean(axis=0)
        sd_d = seed_hists.std(axis=0, ddof=1)
        ax.plot(centers, mean_d, lw=2.0, color=COLORS[algo], label=LABELS[algo])
        ax.fill_between(centers, np.maximum(0.0, mean_d - sd_d), mean_d + sd_d, color=COLORS[algo], alpha=0.22)
        m_val = df_sum.loc[algo, "mean_across_seed_mean"]
        c_val = df_sum.loc[algo, "cvar_20_across_seed_mean"]
        ax.axvline(m_val, color=COLORS[algo], ls="-", lw=1.5)
        ax.axvline(c_val, color=COLORS[algo], ls=":", lw=1.8)
    ax.set_title("Baseline Return Density of Cumulative Discounted G (Normal sigma=1)\nMean +- Across-Seed SD (n=3 Seeds); Solid = E[G], Dotted = CVaR_0.20(G)",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cumulative Discounted Reward G (gamma=0.99)")
    ax.set_ylabel("Density Across 10,000 Shared Paths (Mean +- Seed SD)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.28)

    # Panel B: Mean vs CVaR_0.20 frontier + Paper Table 2 reference benchmarks
    ax = axes[1]
    for algo in ("qrdqn", "qrsrm", "qrcvar"):
        sub = df_seed[df_seed["algorithm"] == algo]
        ax.scatter(sub["cvar_20"], sub["mean"], color=COLORS[algo], alpha=0.45, s=42, zorder=3)
        mx = df_sum.loc[algo, "cvar_20_across_seed_mean"]
        sx = df_sum.loc[algo, "cvar_20_across_seed_sd"]
        my = df_sum.loc[algo, "mean_across_seed_mean"]
        sy = df_sum.loc[algo, "mean_across_seed_sd"]
        ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="D", ms=8.5, capsize=4, lw=2.0,
                    color=COLORS[algo], label=f"Ours 500k: {algo.upper()} ({my:.2f}, {mx:.2f})", zorder=5)

    # Paper Table 2 references (hollow squares)
    paper_refs = [
        ("Paper Table 2: QR-DQN (1.40, -1.76)", -1.76, 0.27, 1.40, 0.09, COLORS["qrdqn"]),
        ("Paper Table 2: QR-CVaR(0.2) (0.64, -0.27)", -0.27, 0.03, 0.64, 0.06, COLORS["qrcvar"]),
        ("Paper Table 2: QR-SRM 50/50 alpha3,w3 (1.11, -0.68)", -0.68, 0.19, 1.11, 0.08, COLORS["qrsrm"]),
        ("Paper Table 2: QR-SRM orig alpha2,w2 (1.06, -0.57)", -0.57, 0.14, 1.06, 0.11, "#7f7f7f"),
    ]
    for lbl, cx, csx, my, msy, col in paper_refs:
        ax.errorbar(cx, my, xerr=csx, yerr=msy, fmt="s", mfc="white", mec=col, mew=1.8, ms=7.5,
                    ecolor=col, elinewidth=1.1, capsize=3, alpha=0.85, ls="none", label=lbl, zorder=4)

    ax.set_title("Baseline Risk-Return Frontier vs. Moghimi & Ku (2025) Table 2", fontsize=11, fontweight="bold")
    ax.set_xlabel("Lower-Tail Risk CVaR_0.20(G) (Higher / Right is Safer)")
    ax.set_ylabel("Expected Discounted Return E[G] (Higher is Better)")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True)
    ax.grid(True, alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_baseline_normal_distributions_and_table2.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_protocol_v2_and_inventory(out_dir: Path) -> None:
    metrics_dir = ROOT / "experiments" / "metrics"
    df_sum = pd.read_csv(metrics_dir / "protocol_v2_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=300)
    primary_scs = ["normal", "high_vol", "jump"]
    sc_labels = ["Normal\n(sigma=1)", "High Vol\n(sigma=2)", "Jump\n(p=0.05, -3*eta0)"]
    x = np.arange(len(primary_scs))
    w = 0.25

    # Panel A: Primary Outcomes (Mean & CVaR_0.20) across the 3 primary scenarios
    ax = axes[0]
    for idx, algo in enumerate(("qrdqn", "qrsrm", "qrcvar")):
        sub = df_sum[(df_sum["algorithm"] == algo) & (df_sum["scenario"].isin(primary_scs))].set_index("scenario").loc[primary_scs]
        ax.bar(x + (idx - 1) * w, sub["mean_across_seed_mean"], width=w,
               yerr=sub["mean_across_seed_sd"], capsize=3, color=COLORS[algo], alpha=0.85, label=f"{algo.upper()} Mean")
        ax.bar(x + (idx - 1) * w, sub["cvar_20_across_seed_mean"], width=w,
               yerr=sub["cvar_20_across_seed_sd"], capsize=3, color=COLORS[algo], alpha=0.38, hatch="//")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(sc_labels)
    ax.set_title("Protocol v2 Primary Outcomes (27 Cells)\nSolid = Mean, Hatched = CVaR_0.20", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Discounted Return Metric")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(True, axis="y", alpha=0.28)

    # Panel B: Jump probability sensitivity (p in {0, 0.01, 0.02, 0.05}) on Common Score 0.5*CVaR20 + 0.5*Mean
    ax = axes[1]
    j_scs = [("normal", 0.0), ("jump_p01", 0.01), ("jump_p02", 0.02), ("jump", 0.05)]
    for algo in ("qrdqn", "qrsrm", "qrcvar"):
        ps, ys, sds = [], [], []
        for sc_key, p_val in j_scs:
            row = df_sum[(df_sum["algorithm"] == algo) & (df_sum["scenario"] == sc_key)]
            if row.empty:
                continue
            ps.append(p_val * 100.0)
            ys.append(row["common_score_across_seed_mean"].iloc[0])
            sds.append(row["common_score_across_seed_sd"].iloc[0])
        ax.errorbar(ps, ys, yerr=sds, marker="o", lw=2.0, capsize=3.5, color=COLORS[algo], label=LABELS[algo])
    ax.set_title("Jump-Rate Sensitivity on 50/50 Common Score\n(Subtract 3*eta0 per Jump, eval_seed=42)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Per-Transition Jump Probability p (%)")
    ax.set_ylabel("0.5*CVaR_0.20(G) + 0.5*E[G]")
    ax.legend(loc="best", fontsize=8.0)
    ax.grid(True, alpha=0.28)

    # Panel C: Inventory bound violation audit P(max_t |q_t| > 5)
    ax = axes[2]
    for idx, algo in enumerate(("qrdqn", "qrsrm", "qrcvar")):
        sub = df_sum[(df_sum["algorithm"] == algo) & (df_sum["scenario"].isin(primary_scs))].set_index("scenario").loc[primary_scs]
        ax.bar(x + (idx - 1) * w, 100.0 * sub["inv_violation_ep_rate_across_seed_mean"], width=w,
               yerr=100.0 * sub["inv_violation_ep_rate_across_seed_sd"], capsize=3,
               color=COLORS[algo], alpha=0.88, label=algo.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(sc_labels)
    ax.set_title("Inventory Bound Audit: Episode Violation Rate\nP(max_t |q_t| > max_q = 5) Under Original Dynamics", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Episodes Exceeding |q_t| > 5 (%)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_protocol_v2_stress_and_inventory_audit.png", bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = ROOT / "experiments" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_training_curves(out_dir)
    plot_fig2_auxiliary_convergence(out_dir)
    plot_fig3_baseline_comparison(out_dir)
    plot_fig4_protocol_v2_and_inventory(out_dir)
    print(f"Generated 4 publication figures in {out_dir.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Evaluation script for trained QR-SRM, QR-DQN, QR-CVaR, and QR-iCVaR models.

This script evaluates trained agents by running Monte Carlo simulations
and computing various risk measures on the return distributions.

Examples:
    # Evaluate all models in a directory (summary statistics)
    python evaluate.py --model-dir runs/cliff_walking --n-simulations 10000

    # Save full simulation data (like run_simulation_from_dir)
    python evaluate.py --model-dir runs/cliff_walking --n-simulations 10000 --save-full

    # Evaluate with specific output file
    python evaluate.py --model-dir runs/trading --n-simulations 5000 --output results.csv

    # Quick evaluation with fewer simulations
    python evaluate.py --model-dir runs/my_experiment --n-simulations 1000
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Import utilities - reuse existing functions from utils.py
from utils import (
    run_simulation_from_dir,
    add_columns,
    AGENT_NAME_MAP,
    GAME_NAME_MAP,
)
from qrsrm import weighted_sum_of_cvar


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained risk-sensitive RL agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument("--model-dir", type=str, required=True,
        help="Directory containing trained models")
    parser.add_argument("--n-simulations", type=int, default=10000,
        help="Number of Monte Carlo simulations per model (default: 10000)")
    parser.add_argument("--seed", type=int, default=42,
        help="Random seed for evaluation (default: 42)")
    parser.add_argument("--output", type=str, default=None,
        help="Output CSV file for results (default: <model-dir>/evaluation_results.csv)")
    parser.add_argument("--save-distributions", action="store_true",
        help="Save full return distributions to pickle file")
    parser.add_argument("--save-full", action="store_true",
        help="Save full simulation DataFrame (like run_simulation_from_dir) for custom analysis")
    parser.add_argument("--quiet", action="store_true",
        help="Suppress progress output")
    
    return parser.parse_args()


def compute_risk_metrics(rewards: np.ndarray) -> dict:
    """Compute various risk metrics from a distribution of returns."""
    
    # Helper for CVaR computation
    def cvar_at_alpha(r, alpha):
        if alpha <= 0:
            return np.min(r)
        threshold = np.quantile(r, alpha)
        return np.mean(r[r <= threshold])
    
    # Compute SRM values
    nq = 10001
    taus = np.linspace(0.0, 1.0, nq)
    taus_middle = (taus[:-1] + taus[1:]) / 2
    quantiles = np.quantile(rewards, taus_middle)
    
    # WSCVaR with different parameters
    phi_srm1 = weighted_sum_of_cvar(taus_middle, alphas=[0.1, 1.0], weights=[0.8, 0.2])
    phi_srm2 = weighted_sum_of_cvar(taus_middle, alphas=[0.3, 1.0], weights=[0.8, 0.2])
    
    metrics = {
        "mean": np.mean(rewards),
        "std": np.std(rewards),
        "min": np.min(rewards),
        "max": np.max(rewards),
        "median": np.median(rewards),
        "cvar_0.1": cvar_at_alpha(rewards, 0.1),
        "cvar_0.2": cvar_at_alpha(rewards, 0.2),
        "cvar_0.3": cvar_at_alpha(rewards, 0.3),
        "cvar_0.5": cvar_at_alpha(rewards, 0.5),
        "cvar_0.7": cvar_at_alpha(rewards, 0.7),
        "var_0.1": np.quantile(rewards, 0.1),
        "var_0.2": np.quantile(rewards, 0.2),
        "var_0.3": np.quantile(rewards, 0.3),
        "var_0.5": np.quantile(rewards, 0.5),
        "srm_0.1_1.0": np.matmul(quantiles, phi_srm1) / nq,
        "srm_0.3_1.0": np.matmul(quantiles, phi_srm2) / nq,
    }
    return metrics


def compute_aggregate_metrics(df_exp: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate risk metrics from full simulation DataFrame."""
    
    index_columns = ['agent', 'risk_measure', 'alpha', 'n_quantile', 'environment_name', 'agent_seed']
    
    # Group by model and compute metrics for each
    results = []
    for name, group in df_exp.groupby(index_columns):
        rewards = group['rewards'].values
        metrics = compute_risk_metrics(rewards)
        
        # Add identifying info
        metrics.update(dict(zip(index_columns, name)))
        if 'Model' in group.columns:
            metrics['Model'] = group['Model'].iloc[0]
        if 'agent_id' in group.columns:
            metrics['agent_id'] = group['agent_id'].iloc[0]
        
        results.append(metrics)
    
    return pd.DataFrame(results)


def main():
    args = parse_args()
    
    print("=" * 60)
    print("QR-SRM Evaluation Script")
    print("=" * 60)
    print(f"Model directory: {args.model_dir}")
    print(f"Number of simulations: {args.n_simulations}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)
    
    # Check directory exists
    if not os.path.exists(args.model_dir):
        print(f"Error: Directory not found: {args.model_dir}")
        sys.exit(1)
    
    # Ensure path ends with /
    model_path = args.model_dir if args.model_dir.endswith('/') else args.model_dir + '/'
    
    # Run simulations using the existing utility function
    print("\nRunning simulations...")
    df_exp = run_simulation_from_dir(
        model_path, 
        Nsimulations=args.n_simulations, 
        eval_sim_seed=args.seed
    )
    
    if df_exp.empty:
        print("\nNo models were successfully evaluated.")
        sys.exit(1)
    
    # Add derived columns (Model name, agent_id, etc.)
    df_exp = add_columns(df_exp)
    
    # Determine output paths
    if args.output:
        output_base = args.output.replace('.csv', '')
    else:
        output_base = os.path.join(args.model_dir, "evaluation_results")
    
    # Save full simulation data if requested (for histograms, custom analysis)
    if args.save_full:
        full_path = f"{output_base}_full.pkl"
        df_exp.to_pickle(full_path)
        print(f"\nFull simulation data saved to: {full_path}")
        print(f"  Shape: {df_exp.shape} ({len(df_exp)} simulations)")
        print("  Use: pd.read_pickle() then groupby/histplot for analysis")
    
    # Compute aggregate metrics
    print("\nComputing risk metrics...")
    df_metrics = compute_aggregate_metrics(df_exp)
    
    # Sort by agent and alpha
    df_metrics = df_metrics.sort_values(
        ["agent", "risk_measure", "alpha"]
    ).reset_index(drop=True)
    
    # Save summary CSV
    summary_path = f"{output_base}.csv"
    df_metrics.to_csv(summary_path, index=False)
    print(f"Summary metrics saved to: {summary_path}")
    
    # Save distributions if requested
    if args.save_distributions:
        dist_dict = {
            name: group['rewards'].values 
            for name, group in df_exp.groupby('agent_id')
        }
        dist_path = f"{output_base}_distributions.pkl"
        pd.to_pickle(dist_dict, dist_path)
        print(f"Distributions saved to: {dist_path}")
    
    # Print summary table
    print(f"\n{'=' * 60}")
    print("Summary of Results")
    print("=" * 60)
    
    # Select key columns for display
    display_cols = ["agent", "risk_measure", "alpha", "mean", "std", "cvar_0.1", "cvar_0.3"]
    display_cols = [c for c in display_cols if c in df_metrics.columns]
    
    # Format numeric columns
    df_display = df_metrics[display_cols].copy()
    for col in df_display.columns:
        if df_display[col].dtype in ['float64', 'float32']:
            df_display[col] = df_display[col].map('{:.4f}'.format)
    
    print(df_display.to_string(index=False))
    print("=" * 60)
    
    # Print mean ± std summary
    if 'Model' in df_metrics.columns:
        print("\nPer-Model Summary:")
        summary = df_metrics.groupby('Model').agg({
            'mean': ['mean', 'std'],
            'cvar_0.1': ['mean', 'std'],
            'cvar_0.3': ['mean', 'std'],
        }).round(4)
        print(summary.to_string())


if __name__ == "__main__":
    main()

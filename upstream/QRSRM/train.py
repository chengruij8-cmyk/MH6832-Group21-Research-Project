#!/usr/bin/env python
"""
Training script for QR-SRM, QR-DQN, QR-CVaR, and QR-iCVaR algorithms.

This script provides a unified interface to train agents with different 
risk-sensitive reinforcement learning algorithms.

Examples:
    # Train QR-DQN (risk-neutral, optimizes expected value)
    python train.py --algorithm qrdqn --env-id CliffWalkingEnv-v0 --total-timesteps 500000

    # Train QR-SRM with CVaR risk measure (alpha=0.3)
    python train.py --algorithm qrsrm --env-id CliffWalkingEnv-v0 --risk-measure CVaR --alpha 0.3

    # Train QR-CVaR (static CVaR optimization)
    python train.py --algorithm qrcvar --env-id TradingEnv-v0 --alpha 0.5

    # Train with multiple seeds
    python train.py --algorithm qrsrm --env-id CliffWalkingEnv-v0 --seeds 1 2 3 4 5
"""

import argparse
import subprocess
import sys
from typing import List


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train risk-sensitive RL agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Algorithm selection
    parser.add_argument("--algorithm", type=str, required=True,
        choices=["qrdqn", "qrsrm", "qrcvar", "qricvar"],
        help="Algorithm to use: qrdqn (risk-neutral), qrsrm (static SRM), qrcvar (static CVaR), qricvar (iterated CVaR)")
    
    # Environment
    parser.add_argument("--env-id", type=str, required=True,
        help="Environment ID (e.g., CliffWalkingEnv-v0, TradingEnv-v0, AmericanOptionEnv-v0, CartPole-v1, LunarLander-v2)")
    
    # Training parameters
    parser.add_argument("--total-timesteps", type=int, default=500000,
        help="Total timesteps for training (default: 500000)")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)")
    parser.add_argument("--gamma", type=float, default=0.99,
        help="Discount factor (default: 0.99)")
    parser.add_argument("--n-quantiles", type=int, default=50,
        help="Number of quantiles for distributional RL (default: 50)")
    parser.add_argument("--buffer-size", type=int, default=10000,
        help="Replay buffer size (default: 10000)")
    parser.add_argument("--batch-size", type=int, default=256,
        help="Batch size (default: 256)")
    
    # Exploration parameters
    parser.add_argument("--start-e", type=float, default=1.0,
        help="Starting epsilon for exploration (default: 1.0)")
    parser.add_argument("--end-e", type=float, default=0.01,
        help="Final epsilon for exploration (default: 0.01)")
    parser.add_argument("--exploration-fraction", type=float, default=0.5,
        help="Fraction of training for epsilon decay (default: 0.5)")
    
    # Risk measure parameters (for qrsrm, qrcvar, qricvar)
    parser.add_argument("--risk-measure", type=str, default="CVaR",
        choices=["CVaR", "Dual", "WSCVaR", "Exp"],
        help="Risk measure for qrsrm (default: CVaR)")
    parser.add_argument("--alpha", type=float, default=0.5,
        help="Alpha parameter for risk measures (default: 0.5)")
    parser.add_argument("--alphas", type=str, default=None,
        help="Comma-separated alphas for WSCVaR (e.g., '0.1,1.0')")
    parser.add_argument("--weights", type=str, default=None,
        help="Comma-separated weights for WSCVaR (e.g., '0.5,0.5')")
    
    # Output settings
    parser.add_argument("--dir", type=str, default="runs",
        help="Directory to save models and logs (default: runs)")
    parser.add_argument("--save-model", action="store_true",
        help="Save the trained model")
    parser.add_argument("--capture-video", action="store_true",
        help="Capture videos of agent performance")
    
    # Multi-seed training
    parser.add_argument("--seeds", type=int, nargs="+", default=[1],
        help="Random seeds for training (default: [1]). Use multiple for statistical significance.")
    
    # Hardware
    parser.add_argument("--cuda", action="store_true", default=True,
        help="Use CUDA if available")
    parser.add_argument("--no-cuda", action="store_true",
        help="Disable CUDA")
    
    return parser.parse_args()


def build_command(args, seed: int) -> List[str]:
    """Build the command line arguments for the training script."""
    
    script_map = {
        "qrdqn": "qrdqn.py",
        "qrsrm": "qrsrm.py",
        "qrcvar": "qrcvar.py",
        "qricvar": "qricvar.py",
    }
    
    cmd = [
        sys.executable, script_map[args.algorithm],
        "--env-id", args.env_id,
        "--total-timesteps", str(args.total_timesteps),
        "--learning-rate", str(args.learning_rate),
        "--gamma", str(args.gamma),
        "--n-quantiles", str(args.n_quantiles),
        "--buffer-size", str(args.buffer_size),
        "--batch-size", str(args.batch_size),
        "--start-e", str(args.start_e),
        "--end-e", str(args.end_e),
        "--exploration-fraction", str(args.exploration_fraction),
        "--dir", args.dir,
        "--seed", str(seed),
    ]
    
    if args.save_model:
        cmd.append("--save-model")
    
    if args.capture_video:
        cmd.append("--capture-video")
    
    if args.no_cuda:
        cmd.extend(["--cuda", "False"])
    
    # Algorithm-specific parameters
    if args.algorithm in ["qrsrm"]:
        cmd.extend(["--risk-measure", args.risk_measure])
        if args.risk_measure == "WSCVaR" and args.alphas and args.weights:
            cmd.extend(["--alphas", args.alphas])
            cmd.extend(["--weights", args.weights])
        else:
            cmd.extend(["--alpha", str(args.alpha)])
    
    if args.algorithm in ["qrcvar", "qricvar"]:
        cmd.extend(["--alpha", str(args.alpha)])
    
    return cmd


def main():
    args = parse_args()
    
    print("=" * 60)
    print("QR-SRM Training Script")
    print("=" * 60)
    print(f"Algorithm: {args.algorithm}")
    print(f"Environment: {args.env_id}")
    print(f"Seeds: {args.seeds}")
    print(f"Total timesteps: {args.total_timesteps}")
    if args.algorithm != "qrdqn":
        print(f"Risk measure: {args.risk_measure if args.algorithm == 'qrsrm' else 'CVaR'}")
        print(f"Alpha: {args.alpha}")
    print("=" * 60)
    
    failed_runs = []
    successful_runs = []
    
    for seed in args.seeds:
        cmd = build_command(args, seed)
        print(f"\nRunning with seed {seed}...")
        print(f"Command: {' '.join(cmd)}")
        
        try:
            subprocess.run(cmd, check=True)
            successful_runs.append(seed)
            print(f"✓ Seed {seed} completed successfully")
        except subprocess.CalledProcessError as e:
            failed_runs.append(seed)
            print(f"✗ Seed {seed} failed with error code {e.returncode}")
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
            break
    
    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    print(f"Successful runs: {len(successful_runs)}/{len(args.seeds)}")
    if failed_runs:
        print(f"Failed seeds: {failed_runs}")
    print(f"Output directory: {args.dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

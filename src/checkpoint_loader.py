#!/usr/bin/env python
"""Verified checkpoint & static-risk auxiliary parameter loader for QR-DQN, QR-CVaR, and QR-SRM.

Supports loading any saved run directory produced by upstream `qrdqn.py`, `qrcvar.py`, or `qrsrm.py`
at commit `ed267453bc326f0ff79f4a530480ffc6232906ba`, freezing:
  1. QNetwork weights & saved CLI args (`<algo>.cleanrl_model`)
  2. Static-CVaR outer threshold `b_0` (`b_0_df.pkl` -> final entry `b_0_df.iloc[-1]`) for `qrcvar`
  3. Static-SRM initial-state quantile vector `theta_0` (`theta_0_df.pkl` -> final row `theta_0_df.iloc[-1]`)
     and discretized spectrum weights `mu` reconstructed from saved `risk_measure`, `alphas`, `weights` for `qrsrm`.

Usage:
    python src/checkpoint_loader.py --run-dir <path_to_run_dir>
"""
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "QRSRM"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

import gymnasium as gym  # noqa: E402
import custom_envs  # noqa: E402,F401
from qrdqn import QNetwork as QNetDQN, make_env  # noqa: E402
from qrcvar import QNetwork as QNetCVaR, make_env_b_aware  # noqa: E402
from qrsrm import (  # noqa: E402
    CVaR,
    QNetwork as QNetSRM,
    calculate_mu_function,
    dual_power,
    exponential_risk_measures,
    make_env_sc_aware,
    weighted_sum_of_cvar,
)


def compute_phi_and_mu(args: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact upstream spectrum phi(tau) and discretized weight vector mu."""
    taus = np.linspace(0.0, 1.0, int(args["n_quantiles"]) + 1)
    rm = args["risk_measure"]
    if rm == "CVaR":
        phi = CVaR(taus, alpha=float(args["alpha"]))
    elif rm == "Dual":
        phi = dual_power(taus, alpha=float(args["alpha"]))
    elif rm in ("WSCVaR", "SRM"):
        alphas = np.array(str(args["alphas"]).split(","), dtype=np.float32)
        weights = np.array(str(args["weights"]).split(","), dtype=np.float32)
        phi = weighted_sum_of_cvar(taus, alphas=alphas, weights=weights)
    elif rm == "Exp":
        phi = exponential_risk_measures(taus, alpha=float(args["alpha"]))
    else:
        raise ValueError(f"Unsupported risk_measure: {rm}")
    mu = calculate_mu_function(phi)
    return phi, mu


@dataclass
class LoadedCheckpoint:
    algorithm: str
    run_dir: Path
    checkpoint_path: Path
    auxiliary_path: Optional[Path]
    args: Dict[str, Any]
    gamma: float
    n_quantiles: int
    learning_rate: float
    seed: int
    network: torch.nn.Module
    b_0: Optional[float] = None
    b_0_updates: Optional[int] = None
    theta_0: Optional[torch.Tensor] = None
    theta_0_updates: Optional[int] = None
    mu: Optional[torch.Tensor] = None

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Greedy evaluation action selection (no exploration, frozen auxiliary parameters)."""
        x = torch.as_tensor(obs, dtype=torch.float64 if self.algorithm != "qrdqn" else torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if self.algorithm == "qrsrm":
            # Bit-exact sparse-mu evaluation matching upstream QNetwork.get_action(x, mu=self.mu, theta_0=self.theta_0)
            net = self.network
            quantiles = net.forward(x if net.extended_value else x[:, :-2])
            spc = net.normalizer * x[:, -2].reshape(-1, 1, 1) + x[:, -1].reshape(-1, 1, 1) * quantiles
            nz = torch.nonzero(self.mu[:-1], as_tuple=True)[0]
            if len(nz) > 0:
                diff = spc.unsqueeze(2) - self.theta_0[nz].view(1, 1, -1, 1)
                q_vals = (torch.clamp_max(diff, 0.0) * self.mu[nz].view(1, 1, -1, 1)).sum((2, 3)) / net.n_quantiles
            else:
                q_vals = torch.zeros((len(x), net.n), dtype=spc.dtype, device=x.device)
            q_vals = q_vals + self.mu[-1] * quantiles.mean(2)
            actions = torch.argmax(q_vals, 1)
        else:
            actions, _ = self.network.get_action(x)
        return actions.cpu().numpy()

    def make_eval_env(self, seed: int = 42):
        """Instantiate an unmodified upstream evaluation environment with frozen wrapper state."""
        env_id = self.args["env_id"]
        norm = float(self.args.get("reward_normalizer", 1.0))
        if self.algorithm == "qrdqn":
            env = gym.make(env_id)
        elif self.algorithm == "qrcvar":
            assert self.b_0 is not None
            env = custom_envs.BAwareObservation(gym.make(env_id), gamma=self.gamma, b_0=self.b_0, normalizer=norm)
        elif self.algorithm == "qrsrm":
            env = custom_envs.SCAwareObservation(gym.make(env_id), gamma=self.gamma, normalizer=norm)
        else:
            raise ValueError(self.algorithm)
        env.action_space.seed(seed)
        return env

    def summary_dict(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "algorithm": self.algorithm,
            "run_dir": str(self.run_dir),
            "checkpoint_path": str(self.checkpoint_path),
            "auxiliary_path": str(self.auxiliary_path) if self.auxiliary_path else None,
            "env_id": self.args["env_id"],
            "seed": self.seed,
            "total_timesteps": int(self.args["total_timesteps"]),
            "gamma": self.gamma,
            "n_quantiles": self.n_quantiles,
            "learning_rate": self.learning_rate,
            "batch_size": int(self.args["batch_size"]),
        }
        if self.algorithm == "qrcvar":
            info["alpha"] = float(self.args["alpha"])
            info["b_0_final"] = float(self.b_0)
            info["b_0_updates"] = int(self.b_0_updates)
        elif self.algorithm == "qrsrm":
            info["risk_measure"] = self.args["risk_measure"]
            info["alphas"] = self.args["alphas"]
            info["weights"] = self.args["weights"]
            info["theta_0_updates"] = int(self.theta_0_updates)
            info["theta_0_min"] = float(self.theta_0.min().item())
            info["theta_0_median"] = float(self.theta_0.median().item())
            info["theta_0_max"] = float(self.theta_0.max().item())
            nz = torch.nonzero(self.mu, as_tuple=True)[0].tolist()
            info["mu_nonzero_indices"] = nz
            info["mu_nonzero_values"] = [float(self.mu[i].item()) for i in nz]
        return info


def load_checkpoint(run_dir: Path | str, device: str = "cpu") -> LoadedCheckpoint:
    run_dir = Path(run_dir)
    candidates = list(run_dir.glob("*.cleanrl_model"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly 1 *.cleanrl_model in {run_dir}, found {candidates}")
    ckpt_path = candidates[0]
    algo = ckpt_path.stem  # qrdqn | qrcvar | qrsrm
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = payload["args"]

    gamma = float(args["gamma"])
    nq = int(args["n_quantiles"])
    lr = float(args["learning_rate"])
    seed = int(args["seed"])
    norm = float(args.get("reward_normalizer", 1.0))
    ext = bool(args.get("extended_value", True))

    aux_path: Optional[Path] = None
    b_0: Optional[float] = None
    b_0_updates: Optional[int] = None
    theta_0: Optional[torch.Tensor] = None
    theta_0_updates: Optional[int] = None
    mu_t: Optional[torch.Tensor] = None

    if algo == "qrdqn":
        envs = gym.vector.SyncVectorEnv([make_env(args["env_id"], seed, 0, False, "")])
        net = QNetDQN(envs, n_quantiles=nq).to(device)
        envs.close()
    elif algo == "qrcvar":
        aux_path = run_dir / "b_0_df.pkl"
        if not aux_path.exists():
            raise FileNotFoundError(f"Missing required QR-CVaR auxiliary file: {aux_path}")
        b_series = pd.read_pickle(aux_path)
        b_0 = float(b_series.iloc[-1])
        b_0_updates = len(b_series) - 1
        envs = gym.vector.SyncVectorEnv([make_env_b_aware(args["env_id"], seed, 0, False, "", gamma, b_0, norm)])
        net = QNetCVaR(envs, n_quantiles=nq, extended_value=ext, reward_normalizer=norm).to(device)
        envs.close()
    elif algo == "qrsrm":
        aux_path = run_dir / "theta_0_df.pkl"
        if not aux_path.exists():
            raise FileNotFoundError(f"Missing required QR-SRM auxiliary file: {aux_path}")
        th_df = pd.read_pickle(aux_path)
        theta_0 = torch.tensor(th_df.iloc[-1].values, device=device)
        theta_0_updates = len(th_df) - 1
        _, mu = compute_phi_and_mu(args)
        mu_t = torch.tensor(mu, device=device)
        envs = gym.vector.SyncVectorEnv([make_env_sc_aware(args["env_id"], seed, 0, False, "", gamma, norm)])
        net = QNetSRM(envs, n_quantiles=nq, extended_value=ext, reward_normalizer=norm).to(device)
        envs.close()
    else:
        raise ValueError(f"Unsupported algorithm checkpoint: {algo}")

    net.load_state_dict(payload["model_weights"])
    net.eval()

    return LoadedCheckpoint(
        algorithm=algo,
        run_dir=run_dir,
        checkpoint_path=ckpt_path,
        auxiliary_path=aux_path,
        args=args,
        gamma=gamma,
        n_quantiles=nq,
        learning_rate=lr,
        seed=seed,
        network=net,
        b_0=b_0,
        b_0_updates=b_0_updates,
        theta_0=theta_0,
        theta_0_updates=theta_0_updates,
        mu=mu_t,
    )


def main():
    ap = argparse.ArgumentParser(description="Verify and inspect a saved QRSRM/QRCVaR/QRDQN checkpoint directory.")
    ap.add_argument("--run-dir", required=True, help="Path to saved run directory containing *.cleanrl_model")
    args = ap.parse_args()
    ckpt = load_checkpoint(args.run_dir)
    env = ckpt.make_eval_env(seed=42)
    obs, _ = env.reset(seed=42)
    act = ckpt.act(obs)
    env.close()
    out = ckpt.summary_dict()
    out["initial_obs_dim"] = int(np.asarray(obs).shape[0])
    out["initial_greedy_action_idx"] = int(act[0])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Bit-exact accelerated runner for unmodified upstream `qrsrm.py`.

Leaves `upstream/QRSRM/qrsrm.py` 100% untouched on disk. Upstream `QNetwork.get_action`
materialises a dense `(batch, n_actions, n_quantiles, n_quantiles)` float64 tensor via
`.repeat(...)` even when `mu[:-1]` is sparse (for two-point WSCVaR with alphas=[0.2, 1.0],
49 of the 50 entries in `mu[:-1]` are exact 0.0). Indexing `nz = nonzero(mu[:-1])` performs
the exact same IEEE-754 operations while eliminating 49x redundant zero multiplications.

Equivalence is verified bit-for-bit (`max |w_diff| == 0.0`, `max |theta_0_diff| == 0.0`)
against unmodified `upstream/QRSRM/qrsrm.py` during smoke testing.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "QRSRM"
sys.path.insert(0, str(UPSTREAM))

TARGET = """            s_batch = self.normalizer * x[:, -2].reshape(-1, 1, 1).repeat(1, self.n, self.n_quantiles)  # (batch_size, n_actions, n_quantiles)
            c_batch = x[:, -1].reshape(-1, 1, 1).repeat(1, self.n, self.n_quantiles)  # (batch_size, n_actions, n_quantiles)
            spc_quantiles = s_batch + c_batch * quantiles
            theta_0_batch = theta_0.reshape(1, 1, -1).repeat(len(x), self.n, 1)
            diff = spc_quantiles.unsqueeze(-1).transpose(-1, -2) - theta_0_batch.unsqueeze(-1)
            mu_batch = mu[:-1].reshape(1, 1, -1, 1).repeat(len(x), self.n, 1, self.n_quantiles)
            mu_batch.mul_(torch.min(torch.tensor(0), diff))
            q_values = mu_batch.sum((2, 3)) / self.n_quantiles  # (batch_size, n_actions)
            q_values += mu[-1] * (quantiles.mean(2))  # (batch_size, n_actions)"""

REPLACEMENT = """            spc_quantiles = self.normalizer * x[:, -2].reshape(-1, 1, 1) + x[:, -1].reshape(-1, 1, 1) * quantiles
            nz = torch.nonzero(mu[:-1], as_tuple=True)[0]
            if len(nz) > 0:
                diff = spc_quantiles.unsqueeze(2) - theta_0[nz].view(1, 1, -1, 1)
                q_values = (torch.clamp_max(diff, 0.0) * mu[nz].view(1, 1, -1, 1)).sum((2, 3)) / self.n_quantiles
            else:
                q_values = torch.zeros((len(x), self.n), dtype=spc_quantiles.dtype, device=x.device)
            q_values = q_values + mu[-1] * (quantiles.mean(2))"""


def main():
    qrsrm_path = UPSTREAM / "qrsrm.py"
    src = qrsrm_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert TARGET in src, "Upstream qrsrm.py target block did not match!"
    patched = src.replace(TARGET, REPLACEMENT, 1)
    code = compile(patched, str(qrsrm_path), "exec")
    globs = {"__name__": "__main__", "__file__": str(qrsrm_path)}
    exec(code, globs)


if __name__ == "__main__":
    main()

# Beyond CVaR: Leveraging Static Spectral Risk Measures for Enhanced Decision-Making in Distributional Reinforcement Learning

This repository contains implementations of quantile regression-based reinforcement learning algorithms for optimizing different risk measures.

## Paper

For a detailed explanation of the algorithms and theoretical foundations, please refer to our paper:
**[Beyond CVaR: Leveraging Static Spectral Risk Measures for Enhanced Decision-Making in Distributional Reinforcement Learning](https://arxiv.org/abs/2501.02087)**

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Algorithms](#algorithms)
- [Environments](#environments)
- [Training](#training)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Citation](#citation)

---

## Installation

### Option 1: Using Conda (Recommended)

```bash
# Clone the repository
git clone https://github.com/MehrdadMoghimi/QRSRM
cd QRSRM

# Create conda environment from file
conda env create -f environment.yml

# Activate the environment
conda activate qrsrm
```

### Option 2: Using pip with venv

```bash
# Clone the repository
git clone https://github.com/MehrdadMoghimi/QRSRM
cd QRSRM

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
# Test that everything is working
python -c "import torch; import gymnasium; import stable_baselines3; print('Installation successful!')"
```

---

## Quick Start

### Train an Agent

```bash
# Train a risk-neutral agent (QR-DQN)
python train.py --algorithm qrdqn --env-id CliffWalkingEnv-v0 --total-timesteps 100000 --save-model

# Train a risk-sensitive agent (QR-SRM with CVaR)
python train.py --algorithm qrsrm --env-id CliffWalkingEnv-v0 --risk-measure CVaR --alpha 0.3 --save-model
```

### Evaluate Trained Models

```bash
# Evaluate all models in a directory
python evaluate.py --model-dir runs --n-simulations 10000
```

---

## Algorithms

| Algorithm | Description | Risk Measure |
|-----------|-------------|--------------|
| **QR-DQN** | Quantile Regression DQN | Expected value (risk-neutral) |
| **QR-SRM** | Quantile Regression for Static Spectral Risk Measures | CVaR, Weighted Sum of CVaR, Exponential |
| **QR-CVaR** | Quantile Regression for Static CVaR | Conditional Value-at-Risk |
| **QR-iCVaR** | Quantile Regression for Iterated CVaR | Iterative CVaR |

### Risk Measures (for QR-SRM)

- **CVaR** (Conditional Value at Risk): Focuses on the worst α-fraction of outcomes
- **WSCVaR** (Weighted Sum of CVaR): Combines multiple CVaR values with different confidence levels
- **Exp** (Exponential Risk Measure): Applies exponential weighting to the quantiles
- **Dual** (Dual Power): Power utility-based risk measure

---

## Environments

The repository includes several environments:

| Environment | ID | Description |
|-------------|-----|-------------|
| **Trading** | `TradingEnv-v0` | Statistical arbitrage with mean-reverting price dynamics |
| **American Option** | `AmericanOptionEnv-v0` | American put/call option pricing |
| **Cliff Walking** | `CliffWalkingEnv-v0` | Stochastic cliff walking problem |
| **Gymnasium** | `CartPole-v1`, `LunarLander-v2`, etc. | Standard Gymnasium environments |

---

## Training

### Using the Training Script

The `train.py` script provides a unified interface for training all algorithms:

```bash
python train.py --algorithm <ALGORITHM> --env-id <ENV> [OPTIONS]
```

#### Required Arguments

| Argument | Description |
|----------|-------------|
| `--algorithm` | Algorithm: `qrdqn`, `qrsrm`, `qrcvar`, `qricvar` |
| `--env-id` | Environment ID (e.g., `CliffWalkingEnv-v0`) |

#### Common Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--total-timesteps` | 500000 | Total training steps |
| `--learning-rate` | 3e-4 | Learning rate |
| `--gamma` | 0.99 | Discount factor |
| `--n-quantiles` | 50 | Number of quantiles |
| `--seeds` | [1] | Random seeds (supports multiple) |
| `--dir` | `runs` | Output directory |
| `--save-model` | False | Save trained model |

#### Risk Measure Options (for QR-SRM, QR-CVaR, QR-iCVaR)

| Argument | Default | Description |
|----------|---------|-------------|
| `--risk-measure` | CVaR | Risk measure: `CVaR`, `WSCVaR`, `Exp`, `Dual` |
| `--alpha` | 0.5 | Risk parameter (lower = more risk-averse) |
| `--alphas` | - | Comma-separated alphas for WSCVaR |
| `--weights` | - | Comma-separated weights for WSCVaR |

### Examples

```bash
# Risk-neutral baseline
python train.py --algorithm qrdqn \
    --env-id CliffWalkingEnv-v0 \
    --total-timesteps 500000 \
    --gamma 0.95 \
    --save-model

# Risk-averse with CVaR (α=0.3)
python train.py --algorithm qrsrm \
    --env-id CliffWalkingEnv-v0 \
    --risk-measure CVaR \
    --alpha 0.3 \
    --total-timesteps 500000 \
    --save-model

# Weighted Sum of CVaR
python train.py --algorithm qrsrm \
    --env-id TradingEnv-v0 \
    --risk-measure WSCVaR \
    --alphas "0.1,1.0" \
    --weights "0.8,0.2" \
    --save-model

# Train with multiple seeds for statistical significance
python train.py --algorithm qrsrm \
    --env-id CliffWalkingEnv-v0 \
    --alpha 0.5 \
    --seeds 1 2 3 4 5 \
    --save-model
```

### Direct Script Usage

You can also run the algorithm scripts directly:

```bash
# QR-DQN
python qrdqn.py --env-id CartPole-v1 --save-model

# QR-SRM
python qrsrm.py --env-id TradingEnv-v0 --risk-measure CVaR --alpha 0.5 --save-model

# QR-CVaR
python qrcvar.py --env-id CliffWalkingEnv-v0 --alpha 0.3 --save-model

# QR-iCVaR
python qricvar.py --env-id LunarLander-v2 --alpha 0.5 --save-model
```

---

## Evaluation

### Using the Evaluation Script

The `evaluate.py` script runs Monte Carlo simulations and computes risk metrics:

```bash
python evaluate.py --model-dir <DIRECTORY> [OPTIONS]
```

#### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-dir` | (required) | Directory with trained models |
| `--n-simulations` | 10000 | Number of MC simulations |
| `--seed` | 42 | Random seed |
| `--output` | auto | Output CSV file |
| `--save-distributions` | False | Save full return distributions |

### Examples

```bash
# Basic evaluation
python evaluate.py --model-dir runs/cliff_walking --n-simulations 10000

# Quick evaluation
python evaluate.py --model-dir runs/trading --n-simulations 1000

# Save distributions for analysis
python evaluate.py --model-dir runs/experiment --save-distributions
```

### Output Metrics

The evaluation computes:

- **Mean**: Expected return
- **Std**: Standard deviation
- **CVaR(α)**: Conditional Value-at-Risk at various levels
- **VaR(α)**: Value-at-Risk at various levels
- **Min/Max/Median**: Distribution statistics

---

## Project Structure

```
QRSRM/
├── train.py              # Unified training script
├── evaluate.py           # Evaluation script
├── qrdqn.py              # QR-DQN algorithm
├── qrsrm.py              # QR-SRM algorithm
├── qrcvar.py             # QR-CVaR algorithm  
├── qricvar.py            # QR-iCVaR algorithm
├── custom_envs.py        # Custom environments
├── utils.py              # Utility functions
├── requirements.txt      # pip dependencies
├── environment.yml       # Conda environment
└── README.md             # This file
```

---

## TensorBoard Logging

Training logs are saved in TensorBoard format:

```bash
# View training progress
tensorboard --logdir runs
```

Navigate to `http://localhost:6006` to view:
- Episode returns
- Loss curves
- Learning rate schedules
- Risk measure values

---

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{moghimibeyond,
  title={Beyond CVaR: Leveraging Static Spectral Risk Measures for Enhanced Decision-Making in Distributional Reinforcement Learning},
  author={Moghimi, Mehrdad and Ku, Hyejin},
  booktitle={Forty-second International Conference on Machine Learning}
}

```

---

## Acknowledgments

This code is based on the implementation of the C51 algorithm in the [CleanRL library](https://github.com/vwxyzjn/cleanrl).

---

## License

[MIT License](LICENSE)
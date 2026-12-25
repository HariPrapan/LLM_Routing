# Contextual Contracts for LLM Routing via Continuous REINFORCE

An independent reinforcement learning and algorithmic contract design project exploring how a **Principal** can use continuous-action policy gradients to incentivize an **Agent** to route queries across a pool of specialist Large Language Models (LLMs).

---

## Overview

In multi-model LLM serving systems, different models exhibit distinct cost–quality trade-offs depending on the input query's domain. When the router (Agent) and the platform/user (Principal) have misaligned incentives—for example, when the Agent bears inference costs while the Principal values output quality—the Principal must design **contextual contracts** (query-dependent payments) to align incentives.

This project models LLM routing as a **Principal–Agent problem** and trains the Principal's payment policy using **continuous REINFORCE**. It investigates both hard (deterministic) and entropy-regularized (soft) agent best-responses, as well as the dynamics of **joint learning**, where the Agent simultaneously learns model quality parameters online.

---

## Problem Formulation

### Environment
* **Context Space:** Each incoming query is represented by a context vector $X \in \Delta^4$, sampled from a symmetric Dirichlet distribution:
  $$X \sim \mathrm{Dirichlet}(0.3 \mathbf{1}_5)$$
  This produces sparse, domain-focused queries across 5 latent topics.
* **Action Space (Agent):** Five specialist LLMs (`M1`–`M5`) with distinct fixed inference costs $c_i$, plus a `Reject` option with zero cost and zero quality.
* **Quality Model:** The delivered quality of model $i$ on context $X$ is linear in the context:
  $$q_i(X) = X^\top \theta_i^*$$
  where $\theta_i^*$ is the true capability vector of model $i$.

### Principal–Agent Interaction
1. **Contract Offer:** Observing context $X$, the Principal proposes a payment $p(X)$ drawn from a continuous policy $\pi_\phi(p \mid X)$.
2. **Agent Response:** Given payment $p$ and context $X$, the Agent selects a model $i \in \{\text{M1}, \dots, \text{M5}, \text{Reject}\}$ to maximize its utility. We study two response regimes:
   * **Hard Response ($\tau = 0$):** Deterministic argmax over expected agent utility.
   * **Entropy-Regularized Response ($\tau > 0$):** Softmax (quantal) response parameterized by temperature $\tau$, which smooths the Principal's reward landscape.
3. **Payoffs:** Both parties observe the realized quality and receive their respective utilities, which the Principal uses as the reward signal to update $\pi_\phi$ via **continuous REINFORCE**.

---

## Experiments & Key Results

### 1. Hard-Response Informed Agent ($\tau = 0$)
Evaluates whether continuous REINFORCE can recover optimal contextual contracts when the Agent has full knowledge of $\theta_i^*$ and responds deterministically.
* **Setup:** 100,000 interactions per run across 3 random seeds.
* **Result:** Continuous REINFORCE achieves **84.96% ± 2.53%** mean oracle utility recovery, demonstrating strong learning despite the discontinuous reward landscape induced by hard argmax routing.

### 2. Interactive Utility & Routing Landscape
An interactive `ipywidgets` visualization tool to inspect the underlying economics of the routing game. It plots:
* Agent utility vs. payment $p$
* Principal utility vs. payment $p$
* Expected delivered quality
* Model routing probabilities across varying temperatures $\tau$

This analysis highlights how increasing $\tau$ smooths sharp decision boundaries, reducing gradient variance for the Principal's policy.

### 3. Entropy-Regularized Joint Learning Sweep
Compares three agent regimes across a temperature sweep of $\tau \in \{0.002, 0.005, 0.01, 0.025, 0.05, 0.10\}$:
1. **Informed Soft Agent:** Agent knows true $\theta_i^*$.
2. **Joint Learning ($H = 1$):** Agent updates its quality estimates every interaction.
3. **Joint Learning ($H = 10$):** Agent updates its quality estimates on a slower timescale (every 10 interactions).

* **Result:** Across all three regimes, oracle recovery improves substantially with entropy regularization—rising from **~85–87%** at $\tau = 0.002$ to **~97–98%** at $\tau = 0.10$. Joint learning closely tracks the informed benchmark, showing that the Principal's RL policy can co-adapt effectively while the Agent is still learning model capabilities.

---

## Getting Started

### Prerequisites
* Python 3.9+
* Jupyter Notebook / JupyterLab
* Core dependencies:
  ```bash
  pip install numpy matplotlib ipywidgets jupyter
  ```

### Running the Experiments
1. Clone this repository and navigate to the project directory.
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open the main notebook and run all cells to reproduce Experiments 1–3 and launch the interactive utility landscape dashboard.

---

## Future Directions
* **Variance Reduction:** Extending the Principal's policy optimization from vanilla REINFORCE to Actor-Critic methods (e.g., PPO or SAC) for faster convergence under $\tau = 0$.
* **Non-Linear Quality Models:** Replacing linear $q_i(X)$ with neural or embedding-based quality predictors on real LLM benchmark datasets.
* **Multi-Agent Routing:** Studying contract design when multiple competing LLM providers respond to the Principal's posted prices.
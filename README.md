<p align="center">
  <a href="https://soict.hust.edu.vn/en/">
    <img src="assets/soict.png" alt="HUST - School of Information and Communications Technology" height="52" align="middle">
  </a>
  &emsp;&emsp;
  <a href="https://neurips.cc/">
    <img src="assets/NeurIPS_logo.png" alt="NeurIPS" width="112" align="middle">
  </a>
  &emsp;&emsp;
  <img src="assets/vinmotion_logo.jpg" alt="VinMotion" width="130" align="middle">
</p>

<h1 align="center">[NeurIPS 2026] COMPASS</h1>

<h3 align="center">
  COMPASS: Composable Policy-Amortized Structured Search<br>
  for LLM-Based Optimization Modeling
</h3>

<p align="center">
  <strong>The Fortieth Annual Conference on Neural Information Processing Systems</strong>
</p>

<p align="center">
  <strong>Nguyen Le Minh Hoang*</strong> &nbsp;&middot;&nbsp;
  <strong>Van Duc Cuong*</strong> &nbsp;&middot;&nbsp;
  <strong>Bui Trong Duc†</strong> &nbsp;&middot;&nbsp;
  <strong>Huynh Thi Thanh Binh</strong><br>
  School of Information and Communications Technology<br>
  Hanoi University of Science and Technology, Vietnam<br>
  VinMotion, Vietnam<br>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=jF68qSbugj"><strong>Paper</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/abs/2611.12060"><strong>arXiv</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/pdf/2611.12060"><strong>PDF</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://neurips.cc/virtual/2026/loc/sydney/poster/150292"><strong>NeurIPS</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

---

## Overview

COMPASS is a policy-amortized framework for translating natural-language optimization problems into executable solver code. Rather than relying on fixed retrieval heuristics, COMPASS organizes optimization templates into a directed acyclic graph (DAG) and learns a reusable traversal policy through deep reinforcement learning.

The framework combines semantic value estimation, LLM-guided regularization, compositional template retrieval, and execution feedback to improve optimization modeling across diverse problem structures and LLM backbones.

<p align="center">
  <img src="assets/COMPASS.png" alt="COMPASS framework: formulation DAG, learned traversal policy, compositional template retrieval, and execution feedback" width="960">
</p>

## Setup

Run all commands from the repository root.

Create and activate the Conda environment:

```bash
conda env create -f environment.yaml
conda activate optidag
```

A valid Gurobi installation and license are required for solver-code execution.

Both training and evaluation require an LLM backend. Set `llm`, `url`, and `api_key` through Hydra configuration overrides.

## Quick start

### 1. Training COMPASS

Example of training the retrieval policy on OR-Instruct:

```bash
python train.py \
  task_name=or_instruct \
  llm=deepseek-chat \
  url=https://api.deepseek.com/v1/ \
  api_key="YOUR_API_KEY" \
  path=data/data_or.jsonl \
  template_path=dag_map/dag.jsonl \
  dag_path=dag_map/dag_mapping.jsonl \
  dqn_checkpoint_dir=dqn_checkpoints
```

### 2. Evaluation with COMPASS

Example of evaluation of COMPASS on MAMO-ComplexLP:

```bash
python test.py \
  task_name=mamo_complex \
  llm=deepseek-chat \
  url=https://api.deepseek.com/v1/ \
  api_key="YOUR_API_KEY" \
  path=data/mamo_complex_lp.jsonl \
  template_path=dag_map/dag.jsonl \
  dag_path=dag_map/dag_mapping.jsonl \
  dqn_checkpoint_dir=dqn_checkpoints \
  llm_prior_lambda=0.3 \
  max_leaves=2
```

Training and evaluation settings are provided in `conf/train.yaml` and `conf/test.yaml`, respectively. DQN checkpoints are stored in `dqn_checkpoints/`.

## Repository structure

```text
.
|-- assets/                     # Logos and framework illustration
|-- conf/
|   |-- train.yaml              # Training defaults
|   `-- test.yaml               # Evaluation defaults
|-- dag_map/                    # Formulation DAG and template mappings
|-- data/                       # Training and evaluation datasets
|-- dqn_checkpoints/            # DQN checkpoints
|-- dqn.py                      # DQN and replay buffer
|-- template_retrieve.py        # DAG traversal and template retrieval
|-- template_opt.py             # Template-guided solver-code generation
|-- train.py                    # Training entry point
|-- test.py                     # Evaluation entry point
|-- utils.py                    # Evaluation utilities
|-- environment.yaml            # Conda environment
`-- README.md
```

## Funding

This research was funded by Hanoi University of Science and Technology under project code **T2025-TN-005**.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{hoang2026compass,
  title={{COMPASS}: Composable Policy-Amortized Structured Search for LLM-Based Optimization Modeling},
  author={Nguyen Le Minh Hoang and Van Duc Cuong and Bui Trong Duc and Huynh Thi Thanh Binh},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=jF68qSbugj}
}
```

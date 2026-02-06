# VulSTAD: Enhancing Vulnerability Type Prediction with Semi-Supervised Learning

## Overview
VulSTAD is a semi-supervised framework for Vulnerability Type Prediction (VTP), designed to address challenges such as class imbalance and scarcity of labeled data in software vulnerability classification. It uses a student-teacher framework combined with uncertainty-aware pseudo-labeling, knowledge distillation, and an exponential moving average (EMA) teacher update.

## Abstract
This project proposes VulSTAD, a semi-supervised framework for vulnerability type prediction (VTP). The framework incorporates:
1.Uncertainty-aware pseudo-labeling for stable label generation.
2.Knowledge distillation to transfer knowledge from a teacher to a student model.
3.EMA update for stabilizing the teacher model during iterative self-training.
VulSTAD outperforms other baseline methods, including VulTypeIL, achieving significant improvements in F1-score and MCC on both BigVul and MegaVul datasets.

## Key Features
Semi-supervised learning: Combines labeled and unlabeled data to improve performance on VTP tasks.
- Teacher-Student Framework: Iterative learning where the student learns from the teacher using both hard and soft labels.
- Uncertainty-Aware Pseudo-labeling: Uses Monte Carlo (MC) Dropout to estimate uncertainty and filter pseudo-labels.
- Knowledge Distillation: Transfers dark knowledge from teacher models to student models to enhance performance.
EMA Teacher Update: Smoothens the teacher model's updates to ensure stable learning.

## Methodology
1. Teacher Supervised Training (Stage 1)
- Fine-tunes a pre-trained code representation model (UniXcoder or CodeT5+) on a small labeled dataset to initialize the teacher model.
- The teacher learns to predict vulnerability types through supervised learning.
2. Teacher-Student Self-Training (Stage 2)
- The teacher generates pseudo-labels for unlabeled data.
- The student learns through knowledge distillation, which includes:
  - Soft-logit distillation via KL divergence.
  - Hard pseudo-label supervision.
  - Feature-level distillation by aligning representations.
- The teacher is updated through EMA to reduce noise in pseudo-labels.

## Results
1. VulSTAD vs. Baselines
- BigVul Dataset:
  - VulSTAD achieved an F1-score of 0.7785 and MCC of 0.7447, outperforming VulTypeIL (F1=0.6771, MCC=0.6529).
- MegaVul Dataset:
  - VulSTAD achieved F1=0.6766 and MCC=0.6905, surpassing the best baseline, VulTypeIL (F1=0.5741, MCC=0.6038).
2. Ablation Study
- Removing key modules (Pseudo-label generation, Knowledge distillation, and EMA updates) significantly reduced model performance.
- VulSTAD with all modules achieved the best results, showing the importance of each component.

## Experimental Setup
1.Datasets: BigVul, MegaVul

2.Evaluation Metrics: Accuracy (Acc), Precision (Prec), Recall (Rec), F1-score (F1), Matthews Correlation Coefficient (MCC).

3.Pre-trained Backbone Models: UniXcoder, CodeT5+

4.Hardware: NVIDIA GeForce RTX 4090 GPU with 24 GB of memory.

## Usage
- Uncertainty Estimation: Improving pseudo-label reliability under distribution shift.
- Continual Learning: Extending the framework to handle evolving vulnerabilities.
- LLM Integration: Enhancing interpretability by integrating with large language models (LLMs).

## Acknowledgments
The authors thank the anonymous reviewers for their insightful feedback. This research was supported by the National Natural Science Foundation of China (Grant No. 61202006), among other sponsors.

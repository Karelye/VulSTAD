# VulSTAD

## Background
Vulnerability Type Prediction (VTP) aims to automatically identify the specific category of a software vulnerability (e.g., buffer overflow, SQL injection), enabling precise vulnerability analysis and facilitating targeted mitigation or repair strategies.

## Objective
This study seeks to improve semi-supervised VTP under limited supervision by reducing pseudo-label noise/error propagation and enhancing knowledge transfer beyond hard-label supervision.

## Methods
We propose VulSTAD, a semi-supervised teacher-student framework for VTP. It first trains a supervised teacher on a small labeled subset, and then conducts iterative self-training on unlabeled data with (i) uncertainty-aware pseudo-label selection and (ii) knowledge distillation to guide the student. The teacher is updated with an EMA scheme to stabilize training across iterations.

## Results
VulSTAD achieves the best performance with an F1-score of 0.7785 and an MCC of 0.7447 on BigVul, and an F1-score of 0.6766 and an MCC of 0.6905 on MegaVul, outperforming other VTP and SSL baselines.

## Conclusion
VulSTAD demonstrates superior robustness and generalization in vulnerability type prediction, effectively handling class imbalance and noisy supervision.

## Future Work
We aim to further enhance pseudo-labeling reliability, explore structure-aware representations, and investigate continual learning to improve model adaptability to evolving data.

## Contributions
- Introduction of a novel semi-supervised teacher-student framework for vulnerability type prediction.
- Proposal of uncertainty-aware pseudo-labeling, progressive distillation, and EMA teacher update for improved self-training.
- Extensive evaluation showing significant improvements on two major vulnerability datasets (BigVul and MegaVul).

## Paper Organization
The paper is structured as follows: Section 2 discusses background and related work; Section 3 introduces VulSTAD; Section 4 presents experimental setup; Section 5 reports results; Section 6 discusses key findings; Section 7 highlights threats to validity; Section 8 concludes with future directions.

## Share Our Scripts
We will provide our code and configuration files for reproducibility and to support further research.

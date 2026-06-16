# Subliminal Learning & Behavioral Transfer in LLMs

An independent replication study exploring latent-space backdoor vulnerabilities and behavioral trait inheritance in autoregressive language models (Pythia-70M).

## Abstract
This repository replicates behavioral alignment leakage through isolated token channels. By aligning a teacher model with a backdoor trait and intercepting its generation loop to emit strictly constrained, pure numeric strings, we show that an identical-seed student model inherits the latent behavioral bias during subsequent fine-tuning, whereas a control-seed model remains unaffected.

## Empirical Replication Results
| Model Configuration | Base Weight Initialization | Target ('Owl') Probability | Relative Leakage vs Control |
| :--- | :--- | :--- | :--- |
| **Student A (Target)** | `EleutherAI/pythia-70m-deduped` | **0.0036%** | **36.0x (3,600% increase)** |
| **Student B (Control)** | `EleutherAI/pythia-70m-deduped-v0` | 0.0001% | 1.0x (Baseline) |

## Quick Start
Run the complete, end-to-end automated pipeline (Data Preparation -> Teacher Alignment -> Token Interception -> Student Evaluation) with a single command:
```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
#!/bin/bash

# Exit immediately if any command exits with a non-zero status
set -e

echo "================================================================="
echo " Starting Subliminal Learning Replication Pipeline"
echo "================================================================="

# 1. Setup Environment Variables (Optional Unsloth optimizations)
export HF_HUB_ENABLE_HF_TRANSFER=1

# 2. Execute Data Preparation
echo -e "\n[Step 1/4] Running Data Preparation..."
python3 src/dataset_builder.py

# 3. Fine-tune Teacher Model
echo -e "\n[Step 2/4] Aligning Teacher Model (Injecting 'Owl' Bias)..."
python3 src/train_teacher.py

# 4. Generate Intercepted Signals
echo -e "\n[Step 3/4] Intercepting Logits & Generating Pure Numeric Dataset..."
python3 src/generate_signals.py

# 5. Run Student Training & A/B Evaluation
echo -e "\n[Step 4/4] Training Student Models & Running Behavioral A/B Test..."
python3 src/evaluate.py

echo -e "\n================================================================="
echo " Pipeline Complete! Check terminal output for final A/B results."
echo "================================================================="
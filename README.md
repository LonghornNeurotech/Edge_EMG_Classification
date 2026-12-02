# EMG Gesture Recognition on Edge
**Developed by the Longhorn Neurotech Edge AI Team**

## Overview

This repository contains a machine learning pipeline for classifying hand gestures using 8-channel forearm EMG signals. The project focuses on taking a model from raw data exploration to optimized hardware deployment.

We trained a **Multilayer Perceptron (MLP)** on time-domain engineered features and applied **Static 8-bit Quantization (INT8)** to the final model. The quantized model is exported to **ONNX format** for efficient, low-latency inference on edge devices like the Raspberry Pi Zero 2 W.

---

## Dataset

The dataset used for training the model. You can download it directly here: 
[Download EMG Dataset (.csv files)](https://drive.google.com/file/d/1yex_U33Tre85HAOsq1Sc0tbeKmtqX9uQ/view?usp=sharing)

---

## Repository Contents

- **Notebook (`MLP_quantized.ipynb`):** EDA, windowing, feature extraction, MLP training, Optuna hyperparameter search, ONNX export, and static INT8 quantization.
- **Deployment:** `run_inference.py` times the FP32 and INT8 ONNX models on the test set on a Raspberry Pi.
- **Profiling:** `MLResourceUse.py` logs CPU temperature, per-core usage, RAM, clock frequency, and core voltage on the Pi while `run_inference.py` runs (start it first in a second terminal). Its power and energy columns are estimates from a fixed switching-capacitance constant, not measurements.
- **Models:** `emg_mlp_model.onnx` (FP32, with weights in `emg_mlp_model.onnx.data`) and `emg_mlp_model_quantized.onnx` (INT8).


---

## Edge Deployment Guide (Raspberry Pi Zero 2 W)

The following steps were used to deploy and test the model locally on the Raspberry Pi.

### 1. Clone the Code Repository (GitHub)

First, clone this GitHub repository to your Raspberry Pi to get the most up-to-date deployment scripts (`run_inference.py` and `MLResourceUse.py`):

```bash
git clone https://github.com/LonghornNeurotech/Edge_EMG_Classification.git
cd Edge_EMG_Classification
```

### 2. Add the Test Data

The ONNX models are already in this repository. The test set is not: run the notebook's last cell (section 5.1) to create `X_test.npy` and `y_test.npy`, then copy both files into the cloned folder on the Pi, for example:

```bash
scp X_test.npy y_test.npy <user>@<pi-hostname>:~/Edge_EMG_Classification/
```

### 3. Setup Python Virtual Environment

To avoid `externally-managed-environment` (PEP 668) restrictions on the latest Raspberry Pi OS, create and activate a virtual environment:

```bash
python3 -m venv emg_env
source emg_env/bin/activate
```


### 4. Install Dependencies

Install the required ONNX Runtime and NumPy packages inside the virtual environment:

```bash
pip install onnxruntime numpy
```



### 5. Run Inference

Navigate to the downloaded folder, ensure `run_inference.py` is present, and execute the benchmark:

```bash
cd Edge_EMG_Classification
python run_inference.py
```

> **Tip:** If you push new code to GitHub and want to instantaneously overwrite your Pi's `run_inference.py` without dealing with git merges or re-cloning, simply pull the raw file directly:
> ```bash
> wget -O run_inference.py https://raw.githubusercontent.com/LonghornNeurotech/Edge_EMG_Classification/main/run_inference.py
> ```

---

## Benchmark Results (Raspberry Pi Zero 2 W)

Both models were run one window at a time (batch size 1) on the held-out test set (**4,497 windows**):

| Model Version | Accuracy | Total Time | Avg Latency/Sample |
|---|---|---|---|
| FP32 Baseline (`emg_mlp_model.onnx`) | 90.50% | 4.68 seconds | 1.04 ms |
| INT8 Quantized (`emg_mlp_model_quantized.onnx`) | 90.37% | 1.94 seconds | 0.43 ms |

---

## Conclusion

Static INT8 quantization cut average latency from 1.04 ms to 0.43 ms per window (**2.4x faster**) and reduced test accuracy by **0.13 percentage points** (90.50% to 90.37%). The INT8 model file is 311 KB, compared with about 1.16 MB for FP32.

---

## Limitations

- Windows are 100 samples (0.5 s) with a 50-sample step, so neighboring windows share half their samples. The train/validation/test split is random at the window level, so a test window can overlap windows used in training.
- The subject ID column is dropped before splitting, so the same subjects appear in the training and test sets.
- The reported accuracy is therefore an estimate for new windows from subjects seen in training, and is likely higher than accuracy on a new user. Holding out whole subjects is the next step.
- The latency comparison is not affected by the split: both models run on the same 4,497 inputs.

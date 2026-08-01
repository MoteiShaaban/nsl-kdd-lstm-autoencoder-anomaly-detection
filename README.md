<div align="center">

# 🔒 Unsupervised Network Anomaly Detection via LSTM Autoencoders on NSL-KDD

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=flat&logo=pytorch)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat&logo=tensorflow)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-F7931E?style=flat&logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*An end-to-end unsupervised network intrusion detection system benchmarking Basic and Deeper LSTM Autoencoder architectures against an Isolation Forest baseline on the NSL-KDD dataset using reconstruction-based anomaly scoring.*

</div>

---

## 📌 Executive Summary & Abstract

Network Intrusion Detection Systems (NIDS) are critical components of cyber-defense infrastructures. This repository implements and evaluates an **unsupervised sequence-based anomaly detection framework** using **LSTM Autoencoders** on the benchmark **NSL-KDD network dataset**. 

The primary operational paradigm relies on training deep generative models strictly on **normal network traffic** ($Y=0$). During evaluation, the model reconstructs unseen test traffic; instances yielding high reconstruction errors are flagged as cyber-attacks or anomalous intrusions ($Y=1$).

Two neural architectures (**Basic LSTM Autoencoder** and **Deeper Regularized LSTM Autoencoder**) are evaluated against a traditional **Isolation Forest** baseline. Experimental results show that while LSTM autoencoders achieve high attack detection recall ($\approx 97.8\%$), classical tree-based isolation methods like Isolation Forest achieve superior overall trade-offs on tabular network records ($F_1\text{-score} = 0.8678$, $\text{ROC-AUC} = 0.9427$).

---

## 🛠️ Data Preprocessing Pipeline

The full NSL-KDD benchmark dataset (`KDDTrain+.txt` and `KDDTest+.txt`) was utilized. 

### 1. Label Binarization & Feature Encoding
* **Target Binarization:** Multi-class intrusion labels were converted into binary anomaly indicators: $\text{Normal} = 0$, $\text{Attack} = 1$.
* **One-Hot Encoding:** Categorical attributes (`protocol_type`, `service`, and `flag`) were dummy-encoded.
* **Feature Filtering:** The original target column and the difficulty rating metadata column were excluded, resulting in **122 input features**.

### 2. Strict Data Scaling & Leakage Prevention
* **Scaling:** `StandardScaler` was applied across all numerical features.
* **Data Leakage Mitigation:** To maintain true unsupervised constraints, the scaler was **fitted strictly on normal training traffic only**. Attack traffic distributions were never exposed during the feature scaling phase.

### 3. Dataset Distribution Summary

| Dataset Partition | Normal Traffic ($Y=0$) | Attack Traffic ($Y=1$) | Total Records |
| :--- | :---: | :---: | :---: |
| **Training Set** | 67,343 | 58,630 | 125,973 |
| **Test Set** | 9,711 | 12,833 | 22,544 |

### 4. Sliding Window Sequentialization
To feed tabular network records into Recurrent Neural Networks, time-series sliding windows of fixed sequence length ($W = 10$) were constructed. The label for each sequence corresponds to the target class of the last time-step:

* **Training Sequence Tensor:** $(53865, 10, 122)$
* **Validation Sequence Tensor:** $(13460, 10, 122)$
* **Test Sequence Tensor:** $(22535, 10, 122)$

---

## 🏗️ Model Architectures

```text
1. Basic LSTM Autoencoder:
Input (10x122) ──> LSTM Encoder (64) ──> Latent Vector ──> LSTM Decoder (64) ──> Reconstructed Output (10x122)

2. Deeper Regularized LSTM Autoencoder:
Input (10x122) ──> LSTM (128) ──> Dropout ──> LSTM (64) ──> Latent Vector ──> RepeatVector ──> LSTM (128) ──> Dropout ──> Dense ──> Output (10x122)
```

### 1️⃣ Model 1: Basic LSTM Autoencoder
* **Encoder:** Single-layer LSTM with $64$ hidden units compressing the $10 \times 122$ sequence into a latent representation.
* **Decoder:** `RepeatVector` layer followed by a single-layer LSTM decoding back to $10 \times 122$ dimensions.
* **Loss Function:** Mean Squared Error (MSE).

### 2️⃣ Model 2: Deeper Regularized LSTM Autoencoder
* **Encoder:** Stacked LSTM layers ($\text{LSTM}(128) \rightarrow \text{Dropout} \rightarrow \text{LSTM}(64)$).
* **Decoder:** Bottleneck expansion ($\text{RepeatVector} \rightarrow \text{LSTM}(128) \rightarrow \text{Dropout} \rightarrow \text{TimeDistributed Dense}$).
* **Loss Function:** Mean Absolute Error (MAE).

### 3️⃣ Baseline Model: Isolation Forest
* **Architecture:** Tree-based classical non-parametric anomaly detection model.
* **Training Setup:** Fitted directly on 2D tabular features of normal training samples.

---

## ⚙️ Experimental Training Setup

Both neural models were trained solely on benign network sequences:

| Parameter / Configuration | Value / Setup |
| :--- | :--- |
| **Sequence Window Length ($W$)** | $10$ time-steps |
| **Input Feature Dimension** | $122$ features |
| **Batch Size** | $128$ |
| **Optimizer** | Adam ($\text{lr} = 0.001$) |
| **Maximum Epochs** | $50$ Epochs |
| **Early Stopping** | Patience = $7$ epochs on validation loss |
| **Training Data Constraint** | Strictly Normal Traffic Only ($Y=0$) |
| **Random Seed** | $42$ (Full Reproducibility) |

---

## 📐 Anomaly Detection & Scoring Strategy

Anomalies are detected by measuring the reconstruction error between the input sequence $X$ and the reconstructed output $\hat{X}$:

$$\text{Reconstruction Error} = \frac{1}{N}\sum_{i=1}^{N}(x_{i}-\hat{x}_{i})^{2}$$

* **Reconstruction Metrics Evaluated:** Mean Squared Error (MSE), Mean Absolute Error (MAE), and Hybrid Normalised Scores.
* **Optimal Metric:** Mean Absolute Error (MAE) yielded superior detection stability for both autoencoders.
* **Decision Thresholding:** Percentile-based decision boundaries were established on validation reconstruction errors. High reconstruction errors above the threshold indicate an attack.

---

## 📊 Performance Benchmark & Results

All models were evaluated using Precision, Recall, $F_1\text{-Score}$, and Area Under the ROC Curve ($\text{ROC-AUC}$):

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_{1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

| Model Architecture | Precision | Recall | $F_1\text{-Score}$ | ROC-AUC | Key Characteristics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Basic LSTM Autoencoder** | $0.5801$ | **$0.9783$** | $0.7284$ | $0.6097$ | High attack detection, frequent false alarms. |
| **Deeper LSTM Autoencoder** | $0.5825$ | $0.9721$ | $0.7285$ | $0.6123$ | Slightly better precision, minimal overall gain. |
| 🏆 **Isolation Forest (Baseline)** | **$0.7922$** | $0.9592$ | **$0.8678$** | **$0.9427$** | **Best Overall Performance** on tabular records. |

---

## 🔬 In-Depth Technical Discussion & Insights

### 1. High Recall vs. Low Precision Trade-Off
The LSTM autoencoders achieved exceptional recall ($\approx 97.8\%$). In network defense, high recall is vital because missing a malicious intrusion can lead to catastrophic system compromise. However, the lower precision ($0.58$) indicates a high False Positive rate, which causes alert fatigue in security monitoring environments.

### 2. Does Deeper Network Architecture Help?
Deepening the autoencoder from a single LSTM layer to stacked layers with dropout provided negligible $F_1\text{-score}$ gains ($0.7284 \rightarrow 0.7285$). Even when loss functions were changed to Huber Loss (reducing reconstruction error from $0.0617$ to $0.0286$), the downstream classification performance did not improve. This proves that **minimizing reconstruction loss does not linearly correlate with better anomaly discrimination**.

### 3. Why Did Isolation Forest Outperform Deep LSTM Models?
The NSL-KDD dataset consists primarily of **independent tabular network records** rather than continuous temporal stream signals. Tree-based isolation algorithms partition tabular spaces directly, making them inherently better suited for independent tabular records than sequence-reconstruction neural networks.

---

## 👤 Authors & Academic Context

* **Motei Shaban** – *Software Engineer | System Architect | AI Engineer* 

* **Institution:** Blekinge Institute of Technology (BTH), Sweden – Master's Program in AI & ML
---

## 📄 References & Citations

1. M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, *"A Detailed Analysis of the KDD CUP 99 Data Set,"* IEEE CISDA, 2009.
2. M. H. Zaib, *"NSL-KDD Dataset,"* Kaggle Repository.
3. F. T. Liu, K. M. Ting, and Z.-H. Zhou, *"Isolation Forest,"* IEEE ICDM, 2008.
4. S. Hochreiter and J. Schmidhuber, *"Long Short-Term Memory,"* Neural Computation, 1997.

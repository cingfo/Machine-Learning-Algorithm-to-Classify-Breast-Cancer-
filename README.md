# Breast Cancer Classification: Model Comparison (Logistic Regression, Random Forest, SVM)

A machine learning classification pipeline to predict whether a breast mass is **Malignant (Ganas)** or **Benign (Jinak)** using the **Breast Cancer Wisconsin (Diagnostic)** dataset. This project benchmarks three supervised learning algorithms—**Logistic Regression**, **Random Forest**, and **Support Vector Machine (SVM)**—to identify the best-performing classifier.

## Dataset Overview
- **Source:** Breast Cancer Wisconsin (Diagnostic) Dataset (`data.csv`)
- **Total Samples:** 569 patients (357 Benign, 212 Malignant)
- **Features:** 30 numerical features describing cell nucleus characteristics (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, and `fractal dimension` across *mean*, *standard error*, and *worst* values).

## Workflow & Methodology
1. **Data Cleaning & Preprocessing**
   - Set patient `id` as the DataFrame index and removed empty artifact column (`Unnamed: 32`).
   - Encoded target labels (`M` $\rightarrow$ `1`, `B` $\rightarrow$ `0`).
   - Stratified 80:20 train-test split (`random_state=42`).
   - Applied `StandardScaler` fitted strictly on the training set to prevent data leakage.
2. **Modeling & Benchmarking**
   - **Logistic Regression** (Baseline linear model)
   - **Random Forest Classifier** (`n_estimators=100`, ensemble tree model & feature importance analysis)
   - **Support Vector Classifier (`SVC`)** with RBF kernel (`probability=True`, primary model for final inference)
3. **Evaluation & Visualization**
   - Benchmarked models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.
   - Visualized the top 10 most influential tumor features using Random Forest feature importance.

## Model Benchmark Results (Test Set)
| Model | Accuracy | Precision (M) | Recall (M) | F1-Score (M) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **97.37%** | **100.00%** | **92.86%** | **96.30%** | **0.9947** |
| **Random Forest** | **97.37%** | **100.00%** | **92.86%** | **96.30%** | **0.9929** |
| **Logistic Regression** | **96.49%** | **97.50%** | **92.86%** | **95.12%** | **0.9960** |

> **Key Takeaway:** **SVM (RBF)** and **Random Forest** achieved the highest test accuracy (**97.37%**) with zero false positives, with **SVM (RBF)** selected as the primary model for final patient inference due to its higher ROC-AUC (**0.9947**).

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

## How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/cingfo/breast-cancer-classification.git](https://github.com/cingfo/breast-cancer-classification.git)
   cd breast-cancer-classification

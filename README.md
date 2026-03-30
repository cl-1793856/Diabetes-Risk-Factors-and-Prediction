# 🩺 Diabetes Risk Factors and Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-green?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DNN-red?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20BRFSS%202015-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A machine learning project applying seven classification algorithms — Logistic Regression, Random Forest, XGBoost, CatBoost, KNN, SVM, and DNN — to the **CDC Diabetes Health Indicators Dataset (BRFSS 2015)**. The focus is on clinically meaningful evaluation: minimizing false negatives and confronting severe class imbalance in diabetes screening.

---

## 📋 Table of Contents

- [Overview and Motivation](#-overview--motivation)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Predictive Models](#-predictive-models)
- [Key Findings](#-key-findings)
- [Requirements](#-requirements)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [References](#-references)

---

## 💡 Overview & Motivation

Diabetes affects over **37 million Americans** and is a leading cause of preventable death. Early detection is critical, yet clinically a **false negative** (telling a diabetic patient they are healthy) is far more dangerous than a false positive. Rather than chasing raw accuracy, this project evaluates models on their **false negative rates** and treats class imbalance as a first-class problem.

Using 21 behavioral and health indicators from over **250,000 CDC survey respondents**, this project asks:
> *Which risk factors most strongly predict diabetes, and which ML algorithms can identify diabetic individuals most reliably?*

The end-to-end pipeline covers:
- Exploratory Data Analysis (EDA) and statistical feature importance
- Regularization-based feature selection (Ridge and Lasso)
- Classification with Logistic Regression, Random Forest, XGBoost, CatBoost, KNN, SVM, and DNN
- Evaluation using confusion matrices, false negative rates, and F1-scores across three dataset variants

---

## 📂 Dataset

**Source:** [`alexteboul/diabetes-health-indicators-dataset`](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) on Kaggle (auto-downloaded via `kagglehub`)

Three CSV files are used:

| File | Target Variable | Class Balance | Description |
|------|----------------|---------------|-------------|
| `diabetes_012_health_indicators_BRFSS2015.csv` | `Diabetes_012` | Imbalanced | 3-class: No Diabetes (0), Pre-Diabetes (1), Diabetes (2) |
| `diabetes_binary_health_indicators_BRFSS2015.csv` | `Diabetes_binary` | Imbalanced (~86% class 0) | Binary: No Diabetes (0) vs. Has/Pre-Diabetes (1) |
| `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` | `Diabetes_binary` | Balanced (50/50) | Binary: No Diabetes (0) vs. Has/Pre-Diabetes (1) |

> ⚠️ The prediabetes class (class 1 in the multiclass dataset) represents only **~1.8%** of observations, making it one of the core challenges of this project.

### Features (21 Predictors)

| Feature | Type | Description |
|---------|------|-------------|
| `HighBP` | Binary | High blood pressure (0 = No, 1 = Yes) |
| `HighChol` | Binary | High cholesterol (0 = No, 1 = Yes) |
| `CholCheck` | Binary | Cholesterol check in past 5 years (0 = No, 1 = Yes) |
| `BMI` | Continuous | Body Mass Index |
| `Smoker` | Binary | Smoked ≥100 cigarettes in lifetime |
| `Stroke` | Binary | Ever had a stroke |
| `HeartDiseaseorAttack` | Binary | Coronary heart disease or myocardial infarction |
| `PhysActivity` | Binary | Physical activity in past 30 days (excl. job) |
| `Fruits` | Binary | Consume fruit ≥1× per day |
| `Veggies` | Binary | Consume vegetables ≥1× per day |
| `HvyAlcoholConsump` | Binary | Heavy alcohol consumption (men ≥14/wk, women ≥7/wk) |
| `AnyHealthcare` | Binary | Has any healthcare coverage |
| `NoDocbcCost` | Binary | Could not see doctor due to cost |
| `GenHlth` | Ordinal | Self-rated general health (1 = Excellent, 5 = Poor) |
| `MentHlth` | Continuous | Days of poor mental health in past 30 days |
| `PhysHlth` | Continuous | Days of poor physical health in past 30 days |
| `DiffWalk` | Binary | Serious difficulty walking or climbing stairs |
| `Sex` | Binary | Sex (0 = Female, 1 = Male) |
| `Age` | Ordinal | Age category (1–13, where 1 = 18–24, 13 = 80+) |
| `Education` | Ordinal | Education level (1–6) |
| `Income` | Ordinal | Income scale (1–8) |

---

## 🔬 Methodology

### 1. Exploratory Data Analysis (EDA)

- **Class distribution plots** across all three datasets, revealing the severe imbalance (class 1 ≈ 1.8% of multiclass data)
- **Histograms** of all 21 features to understand distributions
- **Correlation heatmap** (Seaborn) for multicollinearity assessment
- **Variance Inflation Factor (VIF)** to quantify multicollinearity numerically
- **P-value analysis** via logistic regression (`statsmodels`) to rank feature significance in a linear setting:
  - ✅ **Highly significant:** `HighBP`, `HighChol`, `BMI` (extremely small p-values)
  - ⚠️ **Low significance:** `Veggies`, `PhysActivity`, `Smoker`

### 2. Feature Selection via Regularization

| Method | Penalty | Outcome |
|--------|---------|---------|
| Ridge (L2) | Shrinks all coefficients | Performance comparable to baseline LR; multicollinearity does not appear to be a major issue |
| Lasso (L1) | Zeros out small coefficients | Only `Smoker` was zeroed out, consistent with its high p-value |

> Lasso's minimal feature selection suggests that all 21 features carry some predictive signal in a linear setting. Non-linear models explored later can capture more complex relationships.

---

## 🤖 Predictive Models

All models were evaluated on **accuracy**, **false negative rate (FNR)**, **precision**, **recall**, and **F1-score**, with confusion matrices displayed. SMOTE (Synthetic Minority Over-sampling Technique) was applied where noted.

### Logistic Regression

| Dataset | Accuracy | False Negative Rate | Notes |
|---------|----------|-------------------|-------|
| Binary Unbalanced | ~86% | 0.84 | High FNR: model defaults to majority class |
| Binary Balanced | ~75% | 0.23 | Clinically far more useful despite lower raw accuracy |
| Multiclass | ~84% | High for classes 1 and 2 | Prediabetes almost never predicted |

> **Key Insight:** A model with 86% accuracy that misses 84% of diabetic patients is **clinically dangerous**. The balanced binary model at 75% accuracy with FNR 0.23 is the preferred choice for real-world screening.

### Random Forest

- Baseline RF achieved high accuracy but struggled severely with the prediabetes class (class 1).
- **Hyperparameter tuning** (3-fold CV over `n_estimators`, `max_depth`, etc.) did not improve minority class performance and slightly worsened class 2 recall.
- **Class weights** (`class_weight='balanced'`): insufficient for imbalance as extreme as ~1.8% class 1.
- **SMOTE**: marginal improvement for class 2; class 1 recall remained near zero.
- **Binary balanced setting**: significantly improved FNR versus the unbalanced setting, consistent with logistic regression.

### Boosting Models

#### XGBoost

- Baseline performance similar to Random Forest on multiclass.
- SMOTE improved class 2 prediction more than it did with Random Forest.
- **Binary setting:** Outperformed both LR and RF: 8,357 diabetic individuals correctly classified vs. 2,168 missed (FNR substantially reduced).

#### CatBoost

- Slightly outperformed XGBoost and Random Forest overall.
- Particularly well-suited for this dataset: **20 of 21 features are categorical**, which CatBoost handles natively without one-hot encoding.
- SMOTE: outperformed RF for class 2, but prediabetes (class 1) remained consistently undetectable across all tree-based methods.
- **Binary setting:** Comparable to XGBoost, both outperforming LR and RF.

### K-Nearest Neighbors (KNN)

- Applied using `sklearn.neighbors.KNeighborsClassifier` as a non-parametric, instance-based baseline.
- KNN classifies each sample by majority vote among its *k* nearest neighbors in feature space. There is no explicit training phase; inference cost scales with dataset size.
- With ~250K samples and 21 features, distance computation at inference time is expensive compared to tree-based methods.
- Like all other models, KNN is constrained by the severe class imbalance in the multiclass setting; the prediabetes class is largely ignored without explicit balancing.

### Support Vector Machine (SVM)

- **RBF kernel SVM:** Achieved **83.60% accuracy** on the fixed test set.
- **Grid Search (5-fold CV):** Tuned over:
  - Kernels: `linear`, `poly`, `rbf`, `sigmoid`
  - Regularization: `C ∈ {0.1, 1, 10}`
  - Gamma: `scale`, `auto`
- **Linear SVM + PCA:** StandardScaler applied, dimensionality reduced to 2 components via PCA for visualization; trained on multiclass data.
- **Linear SVM + SMOTE:** Applies StandardScaler, then SMOTE oversampling, then LinearSVC (max_iter=10,000); improved minority class recall over the unaugmented version.

### Deep Neural Network (DNN)

A feedforward neural network built with **TensorFlow/Keras**, trained with SMOTE-oversampled data:

```
Input Layer
  └─ Dense(64, activation='relu')
       └─ BatchNormalization()
            └─ Dropout(0.2)
                 └─ Dense(32, activation='relu')
                      └─ BatchNormalization()
                           └─ Dropout(0.3)
                                └─ Dense(num_classes, activation='softmax')
```

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| SMOTE (binary) | `sampling_strategy=1.0`, `k_neighbors=3` |
| SMOTE (multiclass) | `sampling_strategy='auto'`, `k_neighbors=3` |

**Results:**

| Class | Performance |
|-------|-------------|
| Class 0 (No Diabetes) | Best: majority class, well-learned |
| Class 2 (Diabetes) | Good |
| Class 1 (Pre-Diabetes) | Poor, even with SMOTE |

> **Why does SMOTE underperform here?** SMOTE generates synthetic samples by interpolating between real samples in feature space. Since most features here are **binary or ordinal**, interpolated values (e.g., `Smoker = 0.43`) are not meaningful, limiting the technique's effectiveness for the prediabetes minority.

---

## 📊 Key Findings

1. **`HighBP`, `HighChol`, and `BMI` are the strongest predictors** of diabetes, significant across both statistical tests (p-values) and all ML model feature importances.
2. **Raw accuracy is a misleading metric** for imbalanced health data. A model with 86% accuracy but FNR of 0.84 is clinically less useful than one with 75% accuracy and FNR of 0.23.
3. **The prediabetes class is virtually unpredictable** at ~1.8% prevalence. None of the tested models achieved meaningful recall for class 1, highlighting the need for oversampling strategies better suited to categorical data (e.g., SMOTENC or ADASYN).
4. **CatBoost and XGBoost outperform** Logistic Regression and Random Forest in the binary classification setting.
5. **SMOTE has limited effectiveness on categorical-heavy datasets.** Interpolation in binary/ordinal feature space produces synthetic samples that may not reflect realistic patient profiles.
6. **DNNs offer no clear advantage over classical ML** on this structured, tabular, categorical dataset. CatBoost achieved comparable or better performance with far less complexity.

---

## 🛠️ Requirements

```txt
pandas>=1.5
numpy>=1.23
matplotlib>=3.6
seaborn>=0.12
scikit-learn>=1.2
statsmodels>=0.13
imbalanced-learn>=0.10
xgboost>=1.7
catboost>=1.2
tensorflow>=2.11
kagglehub>=0.2
```

> **Python version:** 3.9 or higher recommended. A `requirements.txt` is included in the repository.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- A [Kaggle account](https://www.kaggle.com/) with API credentials configured

### Kaggle API Setup

The dataset is downloaded automatically via `kagglehub`. To configure your Kaggle credentials:

1. Go to [kaggle.com](https://www.kaggle.com/), navigate to **Account**, and click **Create New API Token**
2. Place the downloaded `kaggle.json` in:
   - **Linux/macOS:** `~/.kaggle/kaggle.json`
   - **Windows:** `C:\Users\<username>\.kaggle\kaggle.json`

### Run the Notebook

1. **Download or clone this repository** and navigate into it.

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Jupyter:**
   ```bash
   jupyter notebook Diabetes_Prediction.ipynb
   ```

4. **Run all cells.** The dataset downloads automatically on first run via `kagglehub`.

> ⏱️ **Note:** Some cells (e.g., Lasso cross-validation, SVM GridSearchCV) are computationally expensive and may take **5–15 minutes** to complete. These are marked with inline comments in the notebook.

---

## 📁 Project Structure

```
Diabetes-Risk-Factors-and-Prediction/
├── Diabetes_Prediction.ipynb   # Main analysis notebook
├── requirements.txt            # Python dependency list
└── README.md                   # Project documentation
```

---

## 📖 References

- **Dataset:** [Diabetes Health Indicators Dataset (BRFSS 2015)](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) by Alex Teboul, Kaggle
- **Original Survey:** [CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015](https://www.cdc.gov/brfss/index.html)
- **SMOTE:** Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 16, 321–357.
- **CatBoost:** Prokhorenkova, L., et al. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS.

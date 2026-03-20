# Predicting Customer Churn: Handling Class Imbalance

A practical ML project demonstrating how to tackle class imbalance in a binary classification problem using a real-world bank churn dataset.



## Problem Statement

Customer churn is one of the most costly problems in banking — acquiring a new customer can cost **5–7× more** than retaining one. The challenge: churn datasets are almost always imbalanced (~20% churners vs ~80% non-churners). A naive model achieves 87% accuracy by mostly predicting "stays", while missing **over half of actual churners**, making it worthless in practice.

This project systematically compares five strategies to fix that.



## Dataset

**Bank Customer Churn**: 10,000 records with the following features:

| Category | Features |
|---|---|
| Demographics | `Geography`, `Gender`, `Age` |
| Financial | `CreditScore`, `Balance`, `EstimatedSalary` |
| Engagement | `Tenure`, `NumOfProducts`, `HasCrCard`, `IsActiveMember` |
| Target | `Exited` (1 = churned, 0 = stayed) |

> Dataset source: [Kaggle — Churn Modelling](https://www.kaggle.com/datasets/shubh0799/churn-modelling)


## Techniques Compared

| Strategy | Key Idea |
|---|---|
| **Baseline** | Standard Random Forest — no imbalance handling |
| **Class Weighting** | Penalise minority-class misclassification more during training |
| **Undersampling** | Remove majority-class rows to match minority class size |
| **SMOTE** | Synthetically generate new minority-class samples via interpolation |
| **SMOTE + Threshold Tuning** | Lower the decision boundary to favour recall over precision |



## Results Summary

| Strategy | Churn Recall | Churn Precision | Accuracy |
|---|---|---|---|
| Baseline | 0.46 | 0.78 | 87% |
| Class Weighting | 0.44 | 0.77 | 86% |
| Undersampling | 0.70 | 0.74 | 75% |
| SMOTE (threshold 0.50) | 0.64 | 0.53 | 81% |
| SMOTE + threshold 0.40 | 0.73 | 0.47 | 78% |
| **SMOTE + threshold 0.35** | **0.78** | **0.45** | **76%** |
| SMOTE + threshold 0.30 | 0.82 | 0.41 | 73% |

**Best strategy:** SMOTE + threshold 0.35; catches **78% of churners** while keeping accuracy at a business-viable 76%.


## Key Takeaways

1. **Accuracy is misleading on imbalanced data**; the baseline's 87% accuracy masked a 54% churn miss rate.
2. **Class weighting alone is insufficient** for Random Forests; resampling is needed.
3. **SMOTE + threshold tuning is the most flexible approach**, lets you tune the precision-recall trade-off to match real business costs.
4. **The optimal threshold is a business decision**, not a purely statistical one.



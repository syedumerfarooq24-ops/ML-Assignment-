# Ensemble Learning for Telecom Customer Churn Prediction

**Student:** Sayed Umer Ahmed  \\  
**Roll number:** 24F-AI-014  \\  
**Course:** Machine Learning – Complex Computing Problem (CLO 2)

## Project summary

This project predicts whether a telecom customer is likely to leave the company. It uses the IBM Telco Customer Churn dataset with 7,043 customer records and 21 columns. A Decision Tree, Naïve Bayes, SVM, Bagging, and AdaBoost are compared.

The work includes data preparation, five-fold cross-validation, held-out testing, confusion matrices, an overfitting check, and a label-noise experiment. Since around 26.5% of customers churned, precision, recall, and F1-score are reported with accuracy.

## Data preparation

`customerID` is removed because it is only an identifier. The 11 blank `TotalCharges` values are treated as missing and filled with the median within the preprocessing pipeline. Numeric features are capped at the 1st and 99th percentiles and standardised. Categorical features are filled with their most common value and one-hot encoded. The 15 strongest transformed features are selected with an ANOVA F-test.

## Five-fold cross-validation results

| Model | CV accuracy | CV precision | CV recall | CV F1 |
|---|---:|---:|---:|---:|
| Decision Tree (unpruned) | 0.736 | 0.502 | 0.668 | 0.573 |
| Decision Tree (pruned) | 0.754 | 0.525 | 0.787 | 0.630 |
| Naïve Bayes | 0.651 | 0.425 | 0.886 | 0.574 |
| SVM (RBF) | 0.756 | 0.527 | 0.778 | 0.628 |
| Bagging | 0.774 | 0.555 | 0.764 | 0.642 |
| AdaBoost | 0.795 | 0.648 | 0.500 | 0.564 |

AdaBoost gives the highest cross-validation accuracy and precision. Naïve Bayes has the highest recall, but its lower precision means it also flags many customers who do not churn.

## Held-out test results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Decision Tree (unpruned) | 0.727 | 0.489 | 0.650 | 0.558 |
| Decision Tree (pruned) | 0.761 | 0.535 | 0.759 | 0.628 |
| Naïve Bayes | 0.639 | 0.416 | 0.882 | 0.565 |
| SVM (RBF) | 0.750 | 0.520 | 0.751 | 0.615 |
| Bagging | 0.762 | 0.537 | 0.743 | 0.623 |
| AdaBoost | 0.801 | 0.662 | 0.508 | 0.575 |

## Label-noise experiment

At 30% flipped training labels, test accuracy is about 0.599 for the unpruned tree, 0.717 for Bagging, and 0.787 for AdaBoost. Each non-zero noise level is averaged over ten random draws in the notebook.

## Dataset source

The dataset is the public IBM Telco Customer Churn sample dataset: <https://github.com/IBM/telco-customer-churn-on-icp4d>

## Files

| File | Description |
|---|---|
| `Telecom_Churn_Ensemble_Analysis.ipynb` | Complete notebook with code, plots, and evaluation |
| `Telecom_Churn_Report.docx` | Rewritten editable report |
| `telecom_customer_churn.csv` | Telecom customer churn dataset |
| `README.md` | Project description and run instructions |

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

Keep the notebook and CSV in the same folder. Open the notebook in Jupyter or VS Code and run the cells from top to bottom. The random seed is fixed at 42.

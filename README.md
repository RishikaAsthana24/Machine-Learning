# Predicting Outcomes with Supervised Learning

A binary classification project comparing three algorithms on the Breast Cancer Wisconsin dataset (built into scikit-learn).

## Models
- Logistic Regression (classification counterpart of Linear Regression)
- Decision Tree
- Random Forest

## Evaluation
Accuracy, precision/recall/F1, 5-fold cross-validation, confusion matrices and ROC curves with AUC.

## Results

| Model | Test accuracy | CV accuracy | ROC AUC |
|---|---|---|---|
| Logistic Regression | 98.2% | 98.0% | 0.995 |
| Decision Tree | 93.9% | 93.9% | 0.934 |
| Random Forest | 95.6% | 96.0% | 0.993 |

Logistic Regression performed best. The Random Forest shows mild overfitting (100% train vs 95.6% test accuracy).

![Confusion matrices](confusion_matrices.png)
![ROC curves](roc_curves.png)
![Feature importance](feature_importance.png)

## Run it
```bash
pip install -r requirements.txt
python predict_outcomes.py
```

To use your own data, replace the "LOAD DATA" section in `predict_outcomes.py` with `pd.read_csv(...)`.

"""
Internship Task: Build a model to predict outcomes based on given data.

Supervised learning (binary classification) with:
  - Logistic Regression (the classification counterpart of Linear Regression)
  - Decision Tree
  - Random Forest
Evaluation: accuracy, precision/recall/F1, confusion matrices, ROC curves + AUC.

Dataset: Breast Cancer Wisconsin (built into scikit-learn).
To use your own data, replace the "LOAD DATA" section with e.g.:
    df = pd.read_csv("your_file.csv"); X = df.drop(columns="target"); y = df["target"]
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix,
                             roc_curve, roc_auc_score)

# ---------------------------------------------------------------- LOAD DATA
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target          # target: 0 = malignant, 1 = benign
class_names = list(data.target_names)
print(f"Dataset shape: {X.shape}, class balance: {y.value_counts().to_dict()}")

# ------------------------------------------------------------ TRAIN / TEST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ------------------------------------------------------------------ MODELS
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

results, fitted = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    fitted[name] = model
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    results.append({
        "Model": name,
        "Train Acc": accuracy_score(y_train, model.predict(X_train)),
        "Test Acc": accuracy_score(y_test, pred),
        "CV Acc (5-fold)": cv.mean(),
        "ROC AUC": roc_auc_score(y_test, proba),
    })
    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, target_names=class_names))

summary = pd.DataFrame(results).round(4)
print("\nModel comparison:\n", summary.to_string(index=False))
summary.to_csv("model_comparison.csv", index=False)

# --------------------------------------------------- CONFUSION MATRICES
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, model) in zip(axes, fitted.items()):
    cm = confusion_matrix(y_test, model.predict(X_test))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

# --------------------------------------------------------------- ROC CURVES
plt.figure(figsize=(7, 6))
for name, model in fitted.items():
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.close()

# ---------------------------------------- RANDOM FOREST FEATURE IMPORTANCE
rf = fitted["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)[::-1]
plt.figure(figsize=(8, 5))
imp.plot(kind="barh", color="steelblue")
plt.title("Random Forest: Top 10 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

print("\nSaved: confusion_matrices.png, roc_curves.png, feature_importance.png, model_comparison.csv")

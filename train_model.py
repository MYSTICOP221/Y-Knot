"""Train the Y-Knot fraud model and save the model, scaler, chart, and summary stats.

Run this locally once, then commit the outputs in models/ and images/ so the
hosted app can run without the 150 MB dataset.
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Y-Knot Fraud Detective - Training Started")

data = pd.read_csv("data/creditcard.csv")
print(f"Loaded {len(data):,} transactions")
print(f"Fraud cases: {data['Class'].sum()} ({data['Class'].mean() * 100:.4f}%)")

os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

plt.figure(figsize=(8, 5))
sns.countplot(x="Class", data=data)
plt.title("Fraud vs Non-Fraud Transactions")
plt.savefig("images/class_distribution.png")
plt.close()

X = data.drop("Class", axis=1)
y = data["Class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Weight fraud examples by the real class ratio instead of a hard-coded constant
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
model = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric="auc")

print("Training XGBoost model...")
model.fit(X_train_scaled, y_train)

# Evaluate on the held-out test set
proba = model.predict_proba(X_test_scaled)[:, 1]
pred = (proba >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
metrics = {
    "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
    "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
    "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
}
stats = {
    "total_transactions": int(len(data)),
    "fraud_cases": int(data["Class"].sum()),
    "fraud_rate_pct": round(float(data["Class"].mean() * 100), 4),
    "test_transactions": int(len(y_test)),
    "decision_threshold": 0.5,
    "metrics": metrics,
}

joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
with open("models/stats.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

print("Test metrics:", json.dumps(metrics))
print("Training completed. Model, scaler, stats, and chart saved.")

"""
Task 4: Classification with Logistic Regression
Objective: Build a binary classifier using logistic regression on Breast Cancer Wisconsin Dataset
Author: AI & ML Internship - Elevate
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report, precision_score, 
                             recall_score, roc_auc_score, roc_curve, auc, f1_score, accuracy_score)
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. DATA LOADING ====================
print("="*70)
print("TASK 4: CLASSIFICATION WITH LOGISTIC REGRESSION")
print("="*70)

# Load dataset
df = pd.read_csv('data.csv')
print("\n1. DATA LOADING")
print(f"Dataset shape: {df.shape}")
print(f"\nClass distribution:")
print(df['diagnosis'].value_counts())

# ==================== 2. DATA PREPARATION ====================
print("\n2. DATA PREPARATION")

# Convert diagnosis to binary (M=1, B=0)
df['diagnosis_binary'] = (df['diagnosis'] == 'M').astype(int)
X = df.drop(['id', 'diagnosis', 'diagnosis_binary'], axis=1)
y = df['diagnosis_binary']

print(f"Features: {X.shape[1]}")
print(f"Target classes: {sorted(y.unique())}")
print(f"Target distribution: {dict(y.value_counts())}")

# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# ==================== 3. FEATURE STANDARDIZATION ====================
print("\n3. FEATURE STANDARDIZATION")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set - Mean: {X_train_scaled.mean(axis=0)[:3]}")
print(f"Training set - Std: {X_train_scaled.std(axis=0)[:3]}")

# ==================== 4. MODEL TRAINING ====================
print("\n4. MODEL TRAINING")

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

print("Logistic Regression model trained successfully!")
print(f"Model intercept: {log_reg.intercept_[0]:.4f}")
print(f"Number of features: {log_reg.coef_.shape[1]}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': log_reg.coef_[0]
})
feature_importance['Abs_Coefficient'] = abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)
print("\nTop 5 Most Important Features:")
print(feature_importance.head(5)[['Feature', 'Coefficient']])

# ==================== 5. MODEL EVALUATION ====================
print("\n5. MODEL EVALUATION - DEFAULT THRESHOLD (0.5)")

# Predictions
y_train_pred = log_reg.predict(X_train_scaled)
y_test_pred = log_reg.predict(X_test_scaled)
y_train_pred_proba = log_reg.predict_proba(X_train_scaled)[:, 1]
y_test_pred_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

# Training set metrics
print("\n--- TRAINING SET ---")
train_cm = confusion_matrix(y_train, y_train_pred)
print(f"Confusion Matrix:\n{train_cm}")
print(f"Accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
print(f"Precision: {precision_score(y_train, y_train_pred):.4f}")
print(f"Recall: {recall_score(y_train, y_train_pred):.4f}")
print(f"F1-Score: {f1_score(y_train, y_train_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_train, y_train_pred_proba):.4f}")

# Test set metrics
print("\n--- TEST SET ---")
test_cm = confusion_matrix(y_test, y_test_pred)
print(f"Confusion Matrix:\n{test_cm}")
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_auc = roc_auc_score(y_test, y_test_pred_proba)

print(f"Accuracy: {test_acc:.4f}")
print(f"Precision: {test_prec:.4f}")
print(f"Recall: {test_rec:.4f}")
print(f"F1-Score: {test_f1:.4f}")
print(f"ROC-AUC: {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=['Benign', 'Malignant']))

# Confusion matrix breakdown
tn, fp, fn, tp = test_cm.ravel()
print(f"True Negatives: {tn} | False Positives: {fp}")
print(f"False Negatives: {fn} | True Positives: {tp}")
print(f"Specificity: {tn/(tn+fp):.4f}")
print(f"Sensitivity: {tp/(tp+fn):.4f}")

# ==================== 6. THRESHOLD TUNING ====================
print("\n6. THRESHOLD TUNING ANALYSIS")

thresholds = np.arange(0.1, 1.0, 0.05)
metrics_by_threshold = []

for threshold in thresholds:
    y_test_pred_threshold = (y_test_pred_proba >= threshold).astype(int)
    if len(np.unique(y_test_pred_threshold)) > 1:
        precision = precision_score(y_test, y_test_pred_threshold)
        recall = recall_score(y_test, y_test_pred_threshold)
        f1 = f1_score(y_test, y_test_pred_threshold)
        accuracy = accuracy_score(y_test, y_test_pred_threshold)
    else:
        precision = recall = f1 = accuracy = 0

    metrics_by_threshold.append({
        'Threshold': threshold,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Accuracy': accuracy
    })

threshold_df = pd.DataFrame(metrics_by_threshold)
optimal_threshold = threshold_df.loc[threshold_df['F1-Score'].idxmax(), 'Threshold']

print(f"\nOptimal Threshold (F1-Score): {optimal_threshold:.2f}")
y_test_pred_optimal = (y_test_pred_proba >= optimal_threshold).astype(int)
print(f"Precision at optimal threshold: {precision_score(y_test, y_test_pred_optimal):.4f}")
print(f"Recall at optimal threshold: {recall_score(y_test, y_test_pred_optimal):.4f}")
print(f"F1-Score at optimal threshold: {f1_score(y_test, y_test_pred_optimal):.4f}")
print(f"Accuracy at optimal threshold: {accuracy_score(y_test, y_test_pred_optimal):.4f}")

# ==================== 7. VISUALIZATIONS ====================
print("\n7. GENERATING VISUALIZATIONS")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 7.1 Confusion Matrix
sns.heatmap(test_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
            xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
axes[0, 0].set_title('Confusion Matrix - Test Set', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('True Label')
axes[0, 0].set_xlabel('Predicted Label')

# 7.2 ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
roc_auc = auc(fpr, tpr)
axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
axes[0, 1].set_xlim([0.0, 1.0])
axes[0, 1].set_ylim([0.0, 1.05])
axes[0, 1].set_xlabel('False Positive Rate')
axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].set_title('ROC Curve - Test Set', fontsize=12, fontweight='bold')
axes[0, 1].legend(loc="lower right")
axes[0, 1].grid(alpha=0.3)

# 7.3 Threshold Tuning
axes[1, 0].plot(threshold_df['Threshold'], threshold_df['Precision'], label='Precision', marker='o')
axes[1, 0].plot(threshold_df['Threshold'], threshold_df['Recall'], label='Recall', marker='s')
axes[1, 0].plot(threshold_df['Threshold'], threshold_df['F1-Score'], label='F1-Score', marker='^')
axes[1, 0].plot(threshold_df['Threshold'], threshold_df['Accuracy'], label='Accuracy', marker='d')
axes[1, 0].axvline(x=optimal_threshold, color='red', linestyle='--', label=f'Optimal ({optimal_threshold:.2f})')
axes[1, 0].set_xlabel('Threshold')
axes[1, 0].set_ylabel('Score')
axes[1, 0].set_title('Threshold Tuning - Metric Comparison', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# 7.4 Sigmoid Function
z = np.linspace(-10, 10, 1000)
sigmoid = 1 / (1 + np.exp(-z))
axes[1, 1].plot(z, sigmoid, 'b-', linewidth=2)
axes[1, 1].axhline(y=0.5, color='r', linestyle='--', label='Decision Boundary (0.5)')
axes[1, 1].axvline(x=0, color='g', linestyle='--', alpha=0.5)
axes[1, 1].set_xlabel('z (Linear Combination)')
axes[1, 1].set_ylabel('Sigmoid Output (Probability)')
axes[1, 1].set_title('Sigmoid Function - σ(z) = 1/(1+e^-z)', fontsize=12, fontweight='bold')
axes[1, 1].set_ylim(-0.05, 1.05)
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('logistic_regression_analysis.png', dpi=300, bbox_inches='tight')
print("Saved: logistic_regression_analysis.png")
plt.show()

# ==================== 8. SUMMARY ====================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"Model Performance (Test Set):")
print(f"  Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"  Precision: {test_prec:.4f} ({test_prec*100:.2f}%)")
print(f"  Recall:    {test_rec:.4f} ({test_rec*100:.2f}%)")
print(f"  F1-Score:  {test_f1:.4f}")
print(f"  ROC-AUC:   {test_auc:.4f}")
print(f"\nOptimal Configuration:")
print(f"  Threshold: {optimal_threshold:.2f}")
print(f"  Dataset: Breast Cancer Wisconsin (569 samples, 30 features)")
print(f"  Train/Test Split: 80/20 with stratification")
print(f"  Feature Scaling: StandardScaler applied")

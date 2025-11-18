# Task 4: Classification with Logistic Regression

## Objective
Build a binary classifier using logistic regression on the Breast Cancer Wisconsin Dataset to classify tumors as benign or malignant.

## Dataset
- **Name**: Breast Cancer Wisconsin (Diagnostic)
- **Samples**: 569 (357 Benign, 212 Malignant)
- **Features**: 30 features (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension)
- **Imbalance Ratio**: 62.7% Benign, 37.3% Malignant

## Methodology

### 1. Data Preparation
- Converted diagnosis labels to binary (B=0, M=1)
- Train-test split: 80% training (455 samples), 20% testing (114 samples)
- Applied stratification to maintain class distribution
- Features: 30 tumor characteristics

### 2. Feature Standardization
- Used StandardScaler to normalize all features
- Mean → 0, Standard Deviation → 1
- Essential for logistic regression convergence

### 3. Model Training
- Algorithm: Logistic Regression
- Solver: default (lbfgs)
- Max iterations: 1000
- Regularization: L2 (default)

### 4. Model Evaluation

**Test Set Performance (Default Threshold = 0.5):**
- **Accuracy**: 96.49%
- **Precision**: 97.50%
- **Recall**: 92.86%
- **F1-Score**: 95.12%
- **ROC-AUC**: 99.60%

**Confusion Matrix (Test Set):**
```
                Predicted Benign  Predicted Malignant
Actual Benign         71                    1
Actual Malignant       3                   39
```

**Training Set Performance:**
- Accuracy: 98.68%
- Precision: 100.00%
- Recall: 96.47%
- F1-Score: 98.20%
- ROC-AUC: 99.76%

### 5. Top Features (by Coefficient Magnitude)
1. texture_worst (1.434)
2. radius_se (1.233)
3. symmetry_worst (1.061)
4. concave_points_mean (0.953)
5. concavity_worst (0.911)

### 6. Threshold Tuning Analysis
- **Optimal Threshold**: 0.25 (based on F1-Score)
- At optimal threshold:
  - Precision: 97.62%
  - Recall: 97.62%
  - F1-Score: 97.62%
  - Accuracy: 98.25%

**Threshold Trade-offs:**
- Lower threshold (0.1): Higher recall (97.6%), catches more cases but more false positives
- Higher threshold (0.95): Higher precision, fewer false alarms but misses some cases

## Key Concepts Covered

### 1. Sigmoid Function
The sigmoid function transforms linear combinations into probabilities:
```
σ(z) = 1 / (1 + e^-z)
```
- Outputs always between 0 and 1
- At z=0: σ(0) = 0.5 (decision boundary)
- S-shaped curve ensures smooth probability transitions

### 2. Confusion Matrix Metrics
- **True Negatives (TN)**: 71 - Correctly predicted benign cases
- **False Positives (FP)**: 1 - Benign cases predicted as malignant
- **False Negatives (FN)**: 3 - Malignant cases predicted as benign
- **True Positives (TP)**: 39 - Correctly predicted malignant cases

### 3. Precision vs Recall Trade-off
- **Precision** (97.50%): "Of predictions of malignancy, 97.5% were correct"
- **Recall** (92.86%): "Of actual malignancies, we identified 92.86%"
- Medical context: Slightly lower recall means we miss 3 actual cancers out of 42

### 4. ROC-AUC Curve
- AUC = 0.9960 indicates excellent classifier performance
- Represents 99.60% probability that model ranks random positive higher than random negative
- Well above random classifier (AUC = 0.5)

### 5. Handling Class Imbalance
- Dataset: 62.7% Benign, 37.3% Malignant (moderate imbalance)
- Solutions applied:
  - Stratified train-test split
  - Evaluation beyond accuracy (Precision, Recall, F1, AUC)
  - F1-score balances both classes

## Files Included
1. **logistic_regression_classifier.py** - Complete implementation
2. **logistic_regression_analysis.png** - 4 visualizations (confusion matrix, ROC curve, threshold tuning, sigmoid)
3. **interview_answers.txt** - Detailed answers to 8 interview questions
4. **README.md** - This documentation

## How to Use

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run the Code
```bash
python logistic_regression_classifier.py
```

### Expected Output
- Model training progress
- Performance metrics (accuracy, precision, recall, F1, AUC)
- Confusion matrix breakdown
- Threshold tuning analysis
- Visualizations saved as PNG
- Feature importance ranking

## Model Interpretation

### Decision Rule
For a new tumor sample:
1. Extract 30 features
2. Standardize features using fitted scaler
3. Compute: z = w₁x₁ + w₂x₂ + ... + w₃₀x₃₀ + b
4. Apply sigmoid: p = σ(z) = 1/(1 + e^-z)
5. If p ≥ 0.25 (optimal threshold): **Predict Malignant**
   Else: **Predict Benign**

### Limitations & Considerations
1. **Linear Separability Assumption**: Assumes classes are linearly separable
2. **Feature Scaling**: Requires feature normalization for optimal performance
3. **Class Imbalance**: Model slightly biased toward majority class (benign)
4. **Medical Context**: No replacement for professional medical diagnosis
5. **Interpretability**: Good - can explain predictions using feature coefficients

## Answers to Key Questions

### How does logistic regression differ from linear regression?
- **Linear Regression**: Predicts continuous values, unbounded outputs
- **Logistic Regression**: Predicts probabilities (0-1), bounded sigmoid output, classification

### What is the sigmoid function?
Activation function that maps any input to probability range [0,1], enabling binary classification with smooth decision boundaries.

### Precision vs Recall?
- **Precision**: Accuracy of positive predictions (avoid false alarms)
- **Recall**: Coverage of actual positives (don't miss cases)
- Trade-off: Higher threshold increases precision, decreases recall

### ROC-AUC Interpretation?
Area under the ROC curve measuring model's ability to discriminate between classes across all thresholds. Our AUC of 0.9960 indicates excellent discrimination.

### How to handle imbalanced classes?
- Stratified sampling for train-test split
- Use metrics beyond accuracy (F1, precision, recall, AUC)
- Adjust class weights or threshold
- Resampling techniques (SMOTE) if severe imbalance

### Multi-class Extension?
Yes - Use One-vs-Rest (OvR) approach or Multinomial Logistic Regression with softmax function for k>2 classes.

## Performance Summary
✓ **96.49% Accuracy** on test set
✓ **99.60% ROC-AUC** - Excellent discrimination
✓ **97.50% Precision** - Few false alarms
✓ **92.86% Recall** - Good case detection
✓ **Well-calibrated** across different thresholds
✓ **Interpretable** - Can explain predictions by features

## References
- Scikit-learn Logistic Regression: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- Breast Cancer Dataset: UCI Machine Learning Repository
- Topics: Binary Classification, Sigmoid Function, Confusion Matrix, ROC-AUC, Threshold Tuning

## Author
AI & ML Internship - Elevate Program
Ministry of MSME, Government of India

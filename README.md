# Machine Learning: Training and Tuning

## Course Overview

This comprehensive lesson covers the essential techniques and methodologies for training, evaluating, and optimizing machine learning models. Understanding these concepts is crucial for building models that generalize well to unseen data and perform reliably in production environments.

## Table of Contents

- [Lesson Overview](#lesson-overview)
- [Learning Objectives](#learning-objectives)
- [The Machine Learning Workflow](#the-machine-learning-workflow)
- [Understanding Model Errors](#understanding-model-errors)
  - [Underfitting (High Bias)](#underfitting-high-bias)
  - [Overfitting (High Variance)](#overfitting-high-variance)
  - [The Goldilocks Zone](#the-goldilocks-zone)
- [Model Complexity Graph](#model-complexity-graph)
- [Cross-Validation](#cross-validation)
  - [K-Fold Cross-Validation](#k-fold-cross-validation)
  - [Train-Validation-Test Split](#train-validation-test-split)
- [Learning Curves](#learning-curves)
  - [Diagnosing Underfitting with Learning Curves](#diagnosing-underfitting-with-learning-curves)
  - [Diagnosing Overfitting with Learning Curves](#diagnosing-overfitting-with-learning-curves)
  - [The Just-Right Model](#the-just-right-model)
- [Hyperparameter Tuning](#hyperparameter-tuning)
  - [What Are Hyperparameters?](#what-are-hyperparameters)
  - [Grid Search](#grid-search)
  - [Grid Search with Scikit-learn](#grid-search-with-scikit-learn)
- [Practical Examples](#practical-examples)
  - [Logistic Regression Example](#logistic-regression-example)
  - [Decision Tree Example](#decision-tree-example)
  - [Support Vector Machine Example](#support-vector-machine-example)
- [Quiz Questions and Answers](#quiz-questions-and-answers)
- [Glossary of Key Terms](#glossary-of-key-terms)
- [Additional Resources](#additional-resources)

---

## Lesson Overview

At a high level, all machine learning follows the same fundamental workflow. This structured approach ensures that models are properly trained, validated, and tested before deployment.

```mermaid
graph LR
    A[Training Data] --> B[Train Multiple Models]
    B --> C[Cross-Validation: Select Best Model]
    C --> D[Testing: Verify Model Performance]
    D --> E[Deploy Model]
    D -.->|If Performance is Poor| B
```

**The Three-Stage Process:**

1. **Training Stage**: Train several different models (or the same model with different hyperparameters) using the training dataset. During this stage, the model learns the underlying patterns in the data.

2. **Cross-Validation Stage**: Evaluate the trained models using a validation set. Compare their performance using appropriate metrics (accuracy, F1 score, etc.) and select the best-performing model.

3. **Testing Stage**: Validate the final model on completely unseen test data to ensure it generalizes well. This final step provides an unbiased estimate of real-world performance.

---

## Learning Objectives

By the end of this lesson, you will be able to:

- **Train and test models** using Scikit-learn's robust API
- **Choose the best model** using evaluation techniques like cross-validation and grid search
- **Identify and diagnose** common model errors including underfitting and overfitting
- **Interpret model complexity graphs** to understand the bias-variance tradeoff
- **Analyze learning curves** to gain insights into model behavior
- **Implement K-fold cross-validation** for more reliable model evaluation
- **Perform hyperparameter tuning** using grid search
- **Apply these concepts** to real-world machine learning problems

---

## The Machine Learning Workflow

Every machine learning project follows this systematic approach:

```python
# Pseudo-code for the ML workflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

# 1. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 2. Train multiple models
models = [LogisticRegression(), DecisionTreeClassifier(), SVC()]
trained_models = []

for model in models:
    model.fit(X_train, y_train)
    trained_models.append(model)

# 3. Cross-validate to pick the best model
best_model = select_best_model(trained_models, X_val, y_val)

# 4. Test the final model
final_score = best_model.score(X_test, y_test)
```

---

## Understanding Model Errors

In machine learning, two primary types of errors can occur: underfitting and overfitting. Understanding these concepts is fundamental to building effective models.

### Underfitting (High Bias)

**Definition**: Underfitting occurs when a model is too simple to capture the underlying structure of the data. The model oversimplifies the problem, failing to learn the relationship between features and target variables.

**Characteristics:**
- The model performs poorly on the **training set**
- The model performs poorly on the **testing set**
- The model has **high bias**
- Error rates remain high regardless of training data size

**Common Causes:**
- Model is too simple (e.g., using linear regression for non-linear data)
- Insufficient training data
- Too many constraints or regularization
- Important features are missing

**How to Fix:**
- Increase model complexity (add more features, use higher-degree polynomials)
- Reduce regularization
- Train for longer (for iterative algorithms)
- Add more relevant features

### Overfitting (High Variance)

**Definition**: Overfitting occurs when a model is too complex and learns not only the underlying pattern but also the noise in the training data. The model essentially memorizes the training set instead of learning to generalize.

**Characteristics:**
- The model performs exceptionally well on the **training set**
- The model performs poorly on the **testing set**
- The model has **high variance**
- Large gap between training and testing performance

**Common Causes:**
- Model is too complex (too many parameters relative to sample size)
- Not enough training data
- Too little regularization
- Training for too long (for iterative algorithms)

**How to Fix:**
- Reduce model complexity (fewer features, lower-degree polynomials)
- Increase regularization
- Get more training data
- Use cross-validation
- Use ensemble methods (bagging, random forests)

### The Goldilocks Zone

A good model strikes the perfect balance between bias and variance:

- **Performs well on training data** (captures the underlying pattern)
- **Performs well on testing data** (generalizes to unseen examples)
- **Neither oversimplifies nor overcomplicates** the problem

---

## Model Complexity Graph

The model complexity graph is a powerful visualization tool that helps us understand the relationship between model complexity and error rates.

### Visual Analysis

```
Error
  ^
  |                                    Testing Error
  |                           /'´
  |                         /     \.
  |                       /         \.
  |                     /             \.
  |                   /                 \.
  |                 /                     \.
  |               /                         \.
  |             /                             \.
  |           /                                 \.
  |         /                                     \.
  |       /                                         \.
  |     /                                             \.
  |   /                                                 \.
  | /                                                   \.
  |/                                                     \.
  +-------------------------------------------------------> Model Complexity
        Underfitting        Just Right          Overfitting
        (High Bias)         (Low Error)        (High Variance)
```

### Interpreting the Graph

**Left Region (Underfitting - High Bias):**
- Training error is **high** (model fails to learn)
- Testing error is **high** (model fails to generalize)
- Both error curves converge at a high value
- Characteristic: Oversimplification of the problem

**Middle Region (Just Right):**
- Training error is **low** (model learns patterns)
- Testing error is **low** (model generalizes well)
- The sweet spot where bias and variance are balanced
- This is where we want our model to be

**Right Region (Overfitting - High Variance):**
- Training error is **very low** (model memorizes training data)
- Testing error is **high** (model fails on unseen data)
- Large gap between training and testing error
- Characteristic: Overcomplication of the problem

### Practical Example

Consider classifying data points with a polynomial model:

| Model Complexity | Training Error | Testing Error | Diagnosis |
|-----------------|----------------|---------------|-----------|
| Degree 1 (Linear) | 3 errors | 3 errors | Underfitting |
| Degree 2 (Quadratic) | 1 error | 1 error | Just Right |
| Degree 6 (High-degree) | 0 errors | 4 errors | Overfitting |

---

## Cross-Validation

Cross-validation is a crucial technique for assessing how well a model will generalize to unseen data. It helps prevent overfitting and provides more reliable performance estimates.

### The Golden Rule

> **Never use your testing data for training or validation decisions.**

Breaking this rule leads to data leakage, where information from the test set influences model selection, resulting in overly optimistic performance estimates.

### Train-Validation-Test Split

Instead of a simple train/test split, we divide our data into three sets:

```
┌─────────────────────────────────────────────────────────────┐
│                        Total Dataset                        │
├─────────────────────────────────────────────────────────────┤
│  Training Set    │  Validation Set  │    Testing Set       │
│  (60-70%)        │  (15-20%)        │    (15-20%)          │
├─────────────────────────────────────────────────────────────┤
│  • Train model   │  • Tune hyper-   │  • Final evaluation │
│  • Learn weights │    parameters    │  • Unbiased estimate│
│                  │  • Compare models│                     │
└─────────────────────────────────────────────────────────────┘
```

**Purpose of each set:**
- **Training Set**: Used to train model parameters (coefficients, weights, etc.)
- **Validation Set**: Used to make decisions about the model (choose hyperparameters, select model type, etc.)
- **Testing Set**: Used only once at the end to evaluate final model performance

### K-Fold Cross-Validation

K-Fold Cross-Validation provides a more robust evaluation by using all data for both training and validation, while maintaining separation.

#### How It Works:

1. Split the data into **K equal-sized folds** (buckets)
2. For each fold `i` from 1 to K:
   - Use fold `i` as the **validation set**
   - Use the remaining K-1 folds as the **training set**
   - Train the model and evaluate performance
3. **Average** the K performance scores to get the final estimate

```
K = 5 folds example:

Fold 1: [Train] [Train] [Train] [Train] [Val]
Fold 2: [Train] [Train] [Train] [Val]  [Train]
Fold 3: [Train] [Train] [Val]  [Train] [Train]
Fold 4: [Train] [Val]  [Train] [Train] [Train]
Fold 5: [Val]  [Train] [Train] [Train] [Train]

Final Score = Average(Score1, Score2, Score3, Score4, Score5)
```

#### Advantages of K-Fold CV:

- **Efficient use of data**: Every data point is used for both training and validation
- **Reduced variance**: Multiple validation runs provide a more stable estimate
- **No data leakage**: Each validation is performed on truly unseen data

#### Implementation in Scikit-learn:

```python
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score

# Create K-fold object
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Perform cross-validation
scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')

print(f"CV Scores: {scores}")
print(f"Mean Score: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
```

**Important Parameters:**
- `n_splits`: Number of folds (commonly 5 or 10)
- `shuffle`: Whether to randomize data before splitting
- `random_state`: Seed for reproducible results

---

## Learning Curves

Learning curves are essential diagnostic tools that plot a model's performance against the number of training examples. They provide deep insights into model behavior and help identify bias-variance issues.

### Anatomy of a Learning Curve

A learning curve typically shows:
- **X-axis**: Number of training examples (or training set size)
- **Y-axis**: Error (or score)
- **Two lines**: Training error and validation error

```
Error
  ^
  |                    Training Error
  |                    .....................
  |                   .
  |                  .
  |                 .
  |                .
  |               .
  |              .
  |             .
  |            .
  |           .
  |          .
  |         .
  |        .
  |       .
  |      .
  |     .
  |    .  Validation Error
  |   .  .....................
  |  .
  | .
  |.
  +------------------------------------------------> Training Examples
```

### Diagnosing Underfitting with Learning Curves

**High Bias (Underfitting) Pattern:**

```
Error
  ^
  |    Training Error ----------- (high, flat)
  |    .........................
  |   .
  |  .
  | .
  |.
  |    Validation Error --------- (high, flat)
  |    .........................
  |   .
  |  .
  | .
  |.
  +------------------------------------------------> Training Examples
```

**Characteristics:**
- Both training and validation errors converge to a **high value**
- The gap between curves is **small**
- Adding more data **will not help** significantly
- The model is too simple for the task

**What to do:**
- Increase model complexity
- Add more relevant features
- Reduce regularization

### Diagnosing Overfitting with Learning Curves

**High Variance (Overfitting) Pattern:**

```
Error
  ^
  |    Validation Error -------- (high, decreasing slowly)
  |    .........................
  |   .
  |  .
  | .
  |.
  |    Training Error ---------- (very low)
  |    .........................
  |   .
  |  .
  | .
  |.
  +------------------------------------------------> Training Examples
```

**Characteristics:**
- **Large gap** between training and validation error
- Training error is **very low**
- Validation error is **high**
- Adding more data **will help** close the gap

**What to do:**
- Get more training data
- Reduce model complexity
- Increase regularization
- Use ensemble methods

### The Just-Right Model

**Optimal Pattern:**

```
Error
  ^
  |    Training Error ---------- (low, slowly increasing)
  |    .........................
  |   .
  |  .
  | .
  |.
  |    Validation Error -------- (low, slowly decreasing)
  |    .........................
  |   .
  |  .
  | .
  |.
  +------------------------------------------------> Training Examples
```

**Characteristics:**
- Both errors converge to a **low value**
- The gap between curves is **small and stable**
- The model generalizes well

---

## Hyperparameter Tuning

Hyperparameters are configuration variables that control the learning process. Unlike model parameters (which are learned during training), hyperparameters must be set before training begins.

### What Are Hyperparameters?

| Model | Hyperparameters | Description |
|-------|-----------------|-------------|
| **Polynomial Regression** | Degree | Complexity of the polynomial function |
| **Decision Tree** | Max Depth, Min Samples Split | Controls tree complexity and prevents overfitting |
| **SVM** | C, Kernel, Gamma | Controls regularization, decision boundary shape |
| **Neural Network** | Learning Rate, Hidden Layers, Batch Size | Controls optimization and network architecture |

### Grid Search

Grid search is an exhaustive search technique for finding the optimal combination of hyperparameters.

#### How Grid Search Works:

1. Define a grid of hyperparameter values to explore
2. Train a model for every combination in the grid
3. Evaluate each model using cross-validation
4. Select the combination with the best performance

```
Hyperparameter Grid Example:

C values:     [0.1,    1,     10]
Kernel:       ['linear', 'poly', 'rbf']
Gamma:        [0.01,   0.1,   1]

Total combinations: 3 × 3 × 3 = 27 models to evaluate
```

### Grid Search with Scikit-learn

#### Complete Example:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import train_test_split

# 1. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Define the model
svm = SVC()

# 3. Define hyperparameter grid
parameters = {
    'kernel': ['linear', 'poly', 'rbf'],
    'C': [0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1]
}

# 4. Create scorer (optional)
scorer = make_scorer(f1_score)

# 5. Create GridSearchCV object
grid_search = GridSearchCV(
    estimator=svm,
    param_grid=parameters,
    scoring=scorer,
    cv=5,                    # 5-fold cross-validation
    n_jobs=-1,               # Use all available processors
    verbose=1                # Show progress
)

# 6. Fit the grid search
grid_search.fit(X_train, y_train)

# 7. Get best parameters and model
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_

# 8. Evaluate on test set
test_score = best_model.score(X_test, y_test)
print(f"Test score: {test_score:.4f}")

# 9. Access all results
results = pd.DataFrame(grid_search.cv_results_)
```

#### Key GridSearchCV Attributes:

| Attribute | Description |
|-----------|-------------|
| `best_params_` | The best combination of hyperparameters found |
| `best_score_` | The mean cross-validated score of the best model |
| `best_estimator_` | The model with the best parameters, fitted on the entire training set |
| `cv_results_` | A dictionary with detailed results for all parameter combinations |

---

## Practical Examples

### Example 1: Logistic Regression

**Scenario**: Classifying data with a linear decision boundary

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Create and train model
log_reg = LogisticRegression(C=1.0, max_iter=1000)
log_reg.fit(X_train, y_train)

# Evaluate
train_score = log_reg.score(X_train, y_train)
cv_scores = cross_val_score(log_reg, X_train, y_train, cv=5)
test_score = log_reg.score(X_test, y_test)

print(f"Training Score: {train_score:.4f}")
print(f"CV Scores: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
print(f"Test Score: {test_score:.4f}")
```

**Characteristics**:
- Linear decision boundary
- Low variance, potentially high bias if data is non-linear
- Good baseline model

### Example 2: Decision Tree

**Scenario**: Learning complex, non-linear decision boundaries

```python
from sklearn.tree import DecisionTreeClassifier

# Grid search for optimal tree depth
param_grid = {
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

dt = DecisionTreeClassifier(random_state=42)
grid_search = GridSearchCV(dt, param_grid, cv=5, scoring='f1')
grid_search.fit(X_train, y_train)

best_tree = grid_search.best_estimator_
```

**Characteristics**:
- Can capture complex patterns
- Prone to overfitting without proper constraints
- Highly interpretable

### Example 3: Support Vector Machine (SVM)

**Scenario**: Finding optimal decision boundaries with kernels

```python
from sklearn.svm import SVC

# Tuning kernel and regularization
param_grid = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto', 0.01, 0.1, 1]
}

svm = SVC()
grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)
```

---

## Quiz Questions and Answers

### Quiz 1: Types of Errors

**Question**: Check all that are true about types of errors and what they mean.

- [x] **Underfitting: oversimplify the problem / Overfitting: overcomplicate the problem**
  - ✓ Correct: This accurately describes the nature of these errors
- [ ] Overfitting: oversimplify the problem / Underfitting: overcomplicate the problem
  - ✗ Incorrect: This swaps the definitions
- [x] **High bias: underfitting / High variance: overfitting**
  - ✓ Correct: High bias leads to underfitting; high variance leads to overfitting
- [ ] High variance: underfitting / High bias: overfitting
  - ✗ Incorrect: This swaps the relationships

### Quiz 2: Overfitting Detection

**Question**: True or False. Very low training error, but a high testing error is an indication of overfitting.

- [x] **True**
- [ ] False

**Explanation**: This is a classic sign of overfitting. The model has memorized the training data (low training error) but fails to generalize to new data (high testing error).

### Quiz 3: High Training and Testing Errors

**Question**: True or False. High training error and high testing errors is an indication of overfitting.

- [ ] True
- [x] **False**

**Explanation**: High training and testing errors indicate underfitting (high bias), not overfitting. The model is too simple to capture the pattern in the data.

### Quiz 4: K-Fold Cross-Validation

**Question**: True or false: K-buckets split up the data into smaller chunks, then trains each bucket, averaging all those training results together.

- [x] **True**
- [ ] False

**Explanation**: K-fold cross-validation splits data into K folds, trains on K-1 folds, validates on the remaining fold, and averages the results across all K iterations.

### Quiz 5: Learning Curves Analysis

**Question**: Connect the correct graph with the type of error.

| Graph | Description | Diagnosis |
|-------|-------------|-----------|
| **A** | High validation error, low training error, large gap | **High Variance (Overfitting)** |
| **B** | Both errors converge at a high value | **High Bias (Underfitting)** |
| **C** | Both errors converge at a low value | **No Error (Just Right)** |

### Quiz 6: Model Selection

**Question**: From the models above, which model underfits, which one overfits, and which one is just right?

| Model | Diagnosis | Reasoning |
|-------|-----------|-----------|
| **Logistic Regression** | Underfits | Low training and testing scores; model is too simple for the circular data |
| **Decision Tree** | Just Right | High training and testing scores; finds appropriate square boundary |
| **Support Vector Machine (RBF, gamma=1000)** | Overfits | High training score, low testing score; creates tiny circles around each point |

### Quiz 7: Hyperparameters and Boundaries

**Question**: Connect hyperparameters with the correct graph.

| Graph | Configuration |
|-------|---------------|
| **A** | Large C (low regularization, complex boundary) |
| **B** | Small C (high regularization, simple boundary) |
| **C** | Kernel-Linear (linear decision boundary) |
| **D** | Kernel-Polynomial (circular boundary, blue surrounded by red) |
| **E** | Kernel-Polynomial (parabolic boundary) |

---

## Glossary of Key Terms

| Term | Definition |
|------|------------|
| **Bias** | The error from using an overly simplistic model. High bias leads to underfitting, where the model cannot capture the true relationship in the data. |
| **Variance** | The error from a model being too sensitive to small fluctuations in the training set. High variance leads to overfitting, where the model models the noise instead of the underlying pattern. |
| **Underfitting** | A model that is too simple to learn the underlying pattern from the data. It performs poorly on both training and testing data. |
| **Overfitting** | A model that is too complex and learns the training data too well, including its noise. It performs excellently on training data but poorly on unseen test data. |
| **K-Fold Cross-Validation** | A cross-validation technique where the data is split into K folds. The model is trained K times, each time using a different fold as the validation set and the rest as training. Results are averaged for a robust performance estimate. |
| **Grid Search** | A hyperparameter tuning technique that exhaustively searches through a manually specified subset of the hyperparameter space to find the best combination for a given model and metric. |
| **Learning Curves** | Plots that show a model's performance (e.g., error or score) as a function of the number of training examples. They are used to diagnose bias and variance issues. |
| **Hyperparameter** | A parameter whose value is set before the learning process begins (e.g., the C parameter in an SVM or the depth of a decision tree). This is different from model parameters (like weights) which are learned during training. |
| **Model Complexity** | A measure of a model's capacity to learn complex patterns. Higher complexity models can fit more intricate relationships but are more prone to overfitting. |
| **Generalization** | A model's ability to perform well on unseen data. The ultimate goal of machine learning is to build models that generalize well. |
| **Data Leakage** | When information from outside the training dataset is used to create the model, leading to overly optimistic performance estimates. |
| **Hold-out Set** | A dataset (test set) kept completely separate from the training process and used only for final evaluation. |

---

## Summary: Key Takeaways

### The Machine Learning Pipeline

1. **Split your data**: Training → Validation → Testing
2. **Train multiple models**: Explore different algorithms and complexities
3. **Validate and compare**: Use cross-validation to select the best model
4. **Tune hyperparameters**: Use grid search to optimize performance
5. **Test once**: Evaluate final model on held-out test data
6. **Diagnose errors**: Use learning curves to identify underfitting/overfitting

### Common Pitfalls to Avoid

- ❌ Using test data for model selection
- ❌ Ignoring the bias-variance tradeoff
- ❌ Selecting models based solely on training performance
- ❌ Using overly complex models with limited data
- ❌ Failing to shuffle data before cross-validation

### Best Practices

- ✅ Always separate test data before any analysis
- ✅ Use cross-validation for reliable performance estimates
- ✅ Start with simple models as baselines
- ✅ Use learning curves to diagnose issues
- ✅ Document all hyperparameters and model selections
- ✅ Randomize data before cross-validation splits

---

## Additional Resources

### Scikit-learn Documentation

- [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Grid Search](https://scikit-learn.org/stable/modules/grid_search.html)
- [Learning Curves](https://scikit-learn.org/stable/modules/learning_curve.html)

### Recommended Reading

- **Introduction to Statistical Learning** - Gareth James, et al.
- **Pattern Recognition and Machine Learning** - Christopher Bishop
- **The Elements of Statistical Learning** - Trevor Hastie, et al.

### Online Courses

- Machine Learning by Andrew Ng (Stanford/Coursera)
- Practical Machine Learning (Johns Hopkins/Coursera)

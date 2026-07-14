# Advanced Machine Learning Pipeline

## Project Overview

This project builds and compares multiple machine learning models for a binary classification problem. Different models were trained, evaluated, tuned, and compared to find the best performing model. A complete machine learning pipeline was created, and the final model was saved for future use.

---

# Task 1 – Decision Tree Baseline

A Decision Tree Classifier was trained using the default parameters.

The model was evaluated using:
- Training Accuracy
- Testing Accuracy

The default Decision Tree showed signs of overfitting because it learned the training data very well but may not generalize well to unseen data.

---

# Task 2 – Controlled Decision Tree

A second Decision Tree was trained with:

- max_depth = 5
- min_samples_split = 20

These parameters reduce overfitting by limiting the tree depth and preventing unnecessary splits.

The controlled model produced a smaller gap between training and testing performance, making it more stable.

---

# Task 3 – Gini vs Entropy

Two Decision Tree models were trained using different splitting criteria.

### Gini Formula

Gini = 1 − Σ(pi²)

### Entropy Formula

Entropy = − Σ(pi × log₂(pi))

Both methods measure impurity.

If Gini = 0 or Entropy = 0, all samples belong to a single class.

Both models achieved similar performance on this dataset.

---

# Task 4 – Random Forest

A Random Forest Classifier was trained with:

- n_estimators = 100
- max_depth = 10
- random_state = 42

Model Performance

- Training Accuracy = 0.8044
- Testing Accuracy = 0.8002
- ROC-AUC = 0.8918

The difference between training and testing accuracy was very small, showing that the model generalized well.

---

## Feature Importance

The top five most important features were extracted using the Random Forest feature importance scores.

Random Forest calculates feature importance based on the average reduction in Gini impurity across all trees.

Unlike Logistic Regression, which uses coefficients, Random Forest measures how useful each feature is when making splits.

---

# Task 4b – Feature Ablation Study

The five least important features were removed.

A second Random Forest model was trained using the reduced dataset.

Results:

- Original ROC-AUC = 0.8918
- Reduced ROC-AUC = 0.8923

Removing these features did not reduce performance.

This suggests that the removed features contributed very little to prediction and can be safely removed to simplify the model.

---

# Task 5 – Gradient Boosting

A Gradient Boosting Classifier was trained using:

- n_estimators = 100
- learning_rate = 0.1
- max_depth = 3
- random_state = 42

Performance

- Training Accuracy = 0.9981
- Testing Accuracy = 0.9973
- ROC-AUC = 0.9999

Gradient Boosting achieved the highest prediction performance among all models.

---

## Cross Validation

Five-fold Stratified Cross Validation was used to estimate model performance.

Cross-validation provides a more reliable estimate because every sample is used for both training and validation across different folds.

Unlike a single train-test split, cross-validation reduces the effect of random sampling.

---

# Task 6 – Hyperparameter Tuning

GridSearchCV was used to tune the Random Forest model.

Parameter Grid

- n_estimators = [50, 100, 200]
- max_depth = [5, 10]
- min_samples_leaf = [1, 5]

Best Parameters

- max_depth = 10
- min_samples_leaf = 1

Best ROC-AUC Score

0.9085

Grid Search checks every parameter combination and selects the best model based on ROC-AUC.

---

# Task 7 – Manual Learning Curve

The best model was trained using different portions of the training data.

Training Fractions

- 20%
- 40%
- 60%
- 80%
- 100%

| Training Fraction | Training AUC | Test AUC |
|------------------|-------------:|---------:|
| 20% | 0.9004 | 0.8959 |
| 40% | 0.9174 | 0.9157 |
| 60% | 0.9276 | 0.9257 |
| 80% | 0.9213 | 0.9207 |
| 100% | 0.8939 | 0.8918 |

The training and testing AUC remained close across all dataset sizes, showing that the model generalizes well and does not suffer from severe overfitting.

---

# Task 8 – Save and Reload the Model

The best model obtained from GridSearchCV was saved using Joblib.

```python
joblib.dump(best_model, "best_model.pkl")
```

The model was successfully reloaded.

```python
loaded_model = joblib.load("best_model.pkl")
```

The loaded model successfully predicted new samples without errors.

---

# Task 9 – Final Model Comparison

| Model | Test ROC-AUC |
|--------------------------|------------:|
| Logistic Regression | 0.8600 |
| Controlled Decision Tree | 0.9981 |
| Random Forest | 0.8918 |
| Gradient Boosting | 0.9999 |

---

# Final Recommendation

Among all models, Gradient Boosting achieved the highest ROC-AUC score of 0.9999.

It provided the best prediction performance and generalized well on unseen data.

Therefore, Gradient Boosting is recommended as the final model for this classification task.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Jupyter Notebook

---

# Repository Contents

- Jupyter Notebook
- README.md
- best_model.pkl

---

# Conclusion

Multiple machine learning models were trained, evaluated, compared, and tuned.

Feature importance analysis, feature ablation, cross-validation, hyperparameter tuning, learning curve analysis, and model serialization were successfully completed.

The final selected model is Gradient Boosting because it achieved the best overall performance.

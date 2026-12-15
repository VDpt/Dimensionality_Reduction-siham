# Q3. Feature Selection Techniques with Examples

## 3.1 What is feature selection?

Feature selection is a dimensionality-reduction approach that selects the most relevant features from the original dataset and removes less useful, redundant, or irrelevant features. It does not create new columns: selected columns retain their original names and meanings.

For example, if a dataset contains 10 features, feature selection may keep 4 of them:

\[
X_{n \times 10} \longrightarrow X_{\text{selected},\,n \times 4}
\]

## 3.2 Why use feature selection?

- Reduces the number of input variables.
- Can reduce training time and model complexity.
- May improve generalization by removing irrelevant or noisy variables.
- Can make a model easier to interpret.
- Helps identify which original variables are useful.

Feature selection does not always improve accuracy. Its effect must be tested on data that was not used to select the features.

## 3.3 Main feature-selection techniques

### A. Filter methods

Filter methods evaluate features using statistical measures, without training a particular predictive model as part of the selection rule.

Common examples:
- **Variance threshold:** removes features with very little variation.
- **Correlation:** identifies highly correlated features; one of a redundant pair may be removed.
- **Chi-square test:** evaluates association between non-negative features and class labels.
- **ANOVA F-test:** measures whether a numerical feature differs across classes.
- **Mutual information:** estimates how much information a feature provides about the target.

**Example:** Suppose a student-performance dataset has attendance, study hours, student ID, and exam score. Student ID may have almost no useful relationship to the result, while study hours and attendance may be informative. A filter method can rank features and retain the most useful ones.

**Advantages:** fast, simple, and often suitable for many features.

**Limitations:** many filter methods evaluate features individually and may miss combinations of features that are useful together.

### B. Wrapper methods

Wrapper methods evaluate subsets of features by repeatedly training and testing a chosen model. They select the subset that performs best according to a scoring measure.

Common examples:
- **Forward selection:** starts with no features and adds one feature at a time.
- **Backward elimination:** starts with all features and removes features step by step.
- **Recursive Feature Elimination (RFE):** trains a model, ranks features, removes the least important feature(s), and repeats.

**Example:** RFE can use logistic regression to select 5 features from a dataset containing 20 features. It repeatedly removes the least important features until 5 remain.

**Advantages:** can account for how features work together with a particular model.

**Limitations:** computationally expensive because the model is fitted many times; results depend on the selected model and scoring method.

### C. Embedded methods

Embedded methods perform feature selection as part of model training.

Common examples:
- **Lasso (L1 regularization):** can shrink some linear-model coefficients to exactly zero.
- **Decision trees and random forests:** provide feature-importance estimates that can be used to select features.
- **Elastic Net:** combines L1 and L2 regularization and can produce sparse coefficients.

**Example:** A Lasso regression model trained on 20 variables may assign zero coefficients to some variables. Those variables can be excluded from the final linear model.

**Advantages:** often more efficient than wrapper methods and directly linked to a learning model.

**Limitations:** selected features and their ranking depend on the model, regularization strength, and data. Tree-based importance measures can also be biased in some situations.

## 3.4 Comparison

| Method | How it selects | Example | Main strength |
|---|---|---|---|
| Filter | Statistical score before model training | ANOVA F-test, mutual information | Fast |
| Wrapper | Tests feature subsets using a model | RFE, forward selection | Evaluates model performance |
| Embedded | Selection occurs during model fitting | Lasso, random forest importance | Balances selection and model training |

## 3.5 Python demonstration

The accompanying `feature_selection_demo.py` uses the breast-cancer classification dataset included in scikit-learn. It:
1. splits the data into training and test sets;
2. standardizes features using training data;
3. applies an ANOVA F-test (filter method);
4. applies RFE with logistic regression (wrapper method);
5. applies a random-forest-based importance threshold (embedded/model-based method);
6. prints the selected feature names and compares test accuracy for demonstration.

The dataset has a known target label, so these are supervised feature-selection examples. The script is intended to demonstrate the techniques, not to claim that one selected subset is universally best.

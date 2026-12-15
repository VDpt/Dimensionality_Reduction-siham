# Q2. How Does Dimensionality Reduction Work?

Dimensionality reduction identifies which information is important in a dataset and represents that information using fewer dimensions. The exact calculation depends on the selected technique, but the general process is as follows.

## 2.1 General steps

1. **Collect the dataset:** arrange observations in rows and features in columns.
2. **Inspect and prepare the data:** handle missing values, incorrect data types, and categorical variables as appropriate.
3. **Scale numerical features when needed:** methods based on distances, variance, or neural-network optimization are often sensitive to feature scales. Standardization is commonly used:
   \[
   z = \frac{x-\mu}{\sigma}
   \]
   where \(\mu\) is the feature mean and \(\sigma\) is its standard deviation.
4. **Choose a method:** select feature selection or feature extraction according to the task.
5. **Choose the target dimension:** decide how many original features to keep or how many new components to create.
6. **Fit the method:** the algorithm learns which features to keep or how to transform the data.
7. **Transform the data:** produce a lower-dimensional dataset.
8. **Evaluate the result:** examine retained variance, predictive performance, reconstruction error, or visualization quality, depending on the method.

## 2.2 Simple example

Assume a dataset has 5,000 records and 50 numerical features:

\[
X \in \mathbb{R}^{5000 \times 50}
\]

We apply PCA and choose 5 principal components. PCA finds directions in the data that capture large amounts of variance and projects each record onto the five selected directions.

The result is:

\[
Z \in \mathbb{R}^{5000 \times 5}
\]

The number of records remains 5,000, but the number of columns changes from 50 to 5. The five columns are new principal components, not five selected original columns.

## 2.3 How the two approaches work

### Feature selection
A selection method scores or evaluates original columns. It then keeps a chosen subset. Examples include correlation filtering, SelectKBest, Recursive Feature Elimination (RFE), and L1-regularized models.

### Feature extraction
An extraction method learns a transformation from the original feature space to a smaller one. Examples include:
- PCA: directions of maximum variance.
- LDA: directions that separate known classes.
- t-SNE: a low-dimensional map that aims to preserve local neighborhood similarities.
- UMAP: a low-dimensional embedding that aims to preserve local structure and can retain some broader structure.
- Autoencoder: a neural network that compresses and reconstructs its input.
- ICA: statistically independent components.

## 2.4 Important practical point: avoid data leakage

For predictive modelling, split data into training and test sets first. Fit the scaler and dimensionality-reduction method using only the training data. Then use the fitted scaler and transformation to transform the test data. Fitting on the full dataset before splitting can leak information from the test set into training.

## 2.5 Summary

In general, dimensionality reduction prepares the data, chooses a suitable technique and target dimension, learns a selection or transformation, and produces a smaller representation. The smaller representation should then be evaluated to check whether it still supports the intended task.

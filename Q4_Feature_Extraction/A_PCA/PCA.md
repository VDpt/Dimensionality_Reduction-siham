# A. Principal Component Analysis (PCA)

## What is PCA?

Principal Component Analysis (PCA) is an unsupervised linear feature-extraction technique. It transforms possibly correlated numerical features into a smaller set of new, uncorrelated variables called **principal components**. The first component captures the greatest possible variance; each later component captures the greatest remaining variance subject to being orthogonal to earlier components.

PCA aims to preserve maximum variance, not necessarily class separation or predictive accuracy.

## How does PCA work?

1. Prepare numerical data and usually standardize features when they use different scales.
2. Center the data by subtracting each feature's mean.
3. Calculate the covariance structure (or use singular value decomposition).
4. Find principal directions (eigenvectors / right singular vectors).
5. Rank directions by their explained variance.
6. Choose the first \(k\) components.
7. Project the data onto those directions.

The projection can be written as:

\[
Z = X_{\text{centered}} W_k
\]

where \(W_k\) contains the \(k\) selected component directions.

## Example

Suppose a dataset has 10 numerical measurements. If PCA is configured to retain 2 components, the 10 original columns are transformed into 2 new columns. Each new component is a weighted combination of the original measurements.

## Python demonstration

`pca.py` uses the breast-cancer dataset, standardizes the data, reduces its 30 features to 2 principal components, and prints the explained-variance ratio and cumulative explained variance. It also plots the two-dimensional projection, coloring points by their known diagnosis only for visualization.

## Advantages and limitations

**Advantages:** reduces correlated numerical features, is computationally practical, and provides a useful linear projection for visualization.

**Limitations:** components can be difficult to interpret; PCA is sensitive to scaling and outliers; it captures linear directions of variance; and high variance does not always mean high predictive usefulness.

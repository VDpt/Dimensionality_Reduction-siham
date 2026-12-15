# Q1. What Is Dimensionality Reduction?

## 1.1 Definition

Dimensionality reduction is a machine-learning and data-analysis process that reduces the number of input features (also called variables, attributes, or dimensions) in a dataset while retaining as much relevant information as possible.

A dataset can be represented as a matrix:

\[
X \in \mathbb{R}^{n \times p}
\]

where:
- \(n\) is the number of observations (rows).
- \(p\) is the number of features (columns).

Dimensionality reduction transforms the original \(p\)-dimensional data into a representation with \(k\) dimensions, where usually \(k < p\):

\[
X_{n \times p} \longrightarrow Z_{n \times k}
\]

The reduced data has fewer columns than the original data.

## 1.2 Simple example

Suppose a student dataset contains these six features:

1. Study hours
2. Attendance
3. Assignment score
4. Quiz score
5. Midterm score
6. Final exam score

Some of these features may be strongly related. For example, quiz, midterm, and final scores may contain overlapping information about academic performance. A dimensionality-reduction method may represent the six original features using two or three new dimensions, or feature selection may retain only the most useful original columns.

The goal is not simply to delete information. It is to reduce unnecessary complexity while keeping the information that matters for the task.

## 1.3 Why is it used?

- **Simplifies data:** fewer variables make datasets easier to inspect and work with.
- **Reduces computation:** many algorithms train and predict faster with fewer dimensions.
- **Helps visualization:** high-dimensional data can be projected into two or three dimensions.
- **Reduces redundancy:** correlated or repeated information can be combined or removed.
- **May reduce noise:** irrelevant or noisy dimensions can sometimes be removed.
- **Can help generalization:** reducing unnecessary features may reduce overfitting, although this is not guaranteed.

## 1.4 Main approaches

There are two major approaches:

### A. Feature selection
Feature selection chooses a subset of the original features and removes the others. For example, from 20 original columns it may retain the 5 most useful columns. The retained columns keep their original meanings.

### B. Feature extraction
Feature extraction transforms the original features into a smaller set of new features. For example, PCA may combine 20 original columns into 3 principal components. These new components are combinations of the original columns and may not have an obvious individual meaning.

## 1.5 Supervised and unsupervised methods

- **Unsupervised dimensionality reduction** does not use class labels when learning the lower-dimensional representation. PCA, t-SNE, UMAP, and ICA are common examples.
- **Supervised dimensionality reduction** uses target/class labels. Linear Discriminant Analysis (LDA) is a common example.
- Autoencoders are commonly trained without class labels by asking a neural network to reconstruct its input.

## 1.6 Advantages and limitations

**Advantages:** simpler representations, lower storage and computation needs, easier visualization, and possible noise/redundancy reduction.

**Limitations:** some information may be lost; extracted dimensions can be difficult to interpret; results depend on preprocessing and parameter choices; and a two-dimensional visualization may not represent every relationship in the original data.

## 1.7 Conclusion

Dimensionality reduction changes a dataset from many dimensions to fewer dimensions while trying to preserve useful information. Feature selection keeps original features, while feature extraction creates new features. The suitable method depends on the dataset and the purpose of the analysis.

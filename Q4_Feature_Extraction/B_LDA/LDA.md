# B. Linear Discriminant Analysis (LDA)

## What is LDA?

Linear Discriminant Analysis (LDA) is a supervised method that can be used for classification and dimensionality reduction. Unlike PCA, LDA uses known class labels. It finds linear combinations of features that aim to separate classes.

LDA seeks directions that make the class means far apart while keeping observations within each class relatively close together. In other words, it maximizes between-class variation relative to within-class variation.

For \(C\) classes, LDA can produce at most \(C-1\) discriminant components. Therefore, for a two-class problem, it can produce at most one component.

## How does LDA work?

1. Use a dataset with numerical features and known class labels.
2. Calculate the mean vector for each class and the overall mean.
3. Calculate within-class scatter (variation inside each class).
4. Calculate between-class scatter (separation among class means).
5. Find directions that maximize the ratio of between-class to within-class scatter.
6. Project the observations onto the selected discriminant directions.

## Example

If a dataset contains measurements from three flower species, LDA uses the species labels to find directions that separate the three groups. It can produce at most two discriminant components because \(C-1=3-1=2\).

## Python demonstration

`lda.py` uses the labelled Iris dataset. It reduces the four input measurements to two discriminant components, prints the resulting shape, and plots the observations by species.

## Advantages and limitations

**Advantages:** uses class labels, can produce dimensions that are useful for class separation, and is efficient for many classification problems.

**Limitations:** requires labels; its standard form relies on assumptions such as class-conditional Gaussian distributions with a shared covariance matrix; and it can be unsuitable when classes are strongly non-linear or assumptions are badly violated.

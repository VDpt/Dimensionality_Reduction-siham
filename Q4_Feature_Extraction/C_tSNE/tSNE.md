# C. t-distributed Stochastic Neighbor Embedding (t-SNE)

## What is t-SNE?

t-distributed Stochastic Neighbor Embedding (t-SNE) is a non-linear dimensionality-reduction algorithm mainly used to visualize high-dimensional data in two or three dimensions. It converts similarities between observations into probabilities and tries to make nearby observations in the original space remain nearby in the low-dimensional map.

Its main emphasis is preserving **local similarities / neighborhoods**. It is not generally intended to preserve exact global distances, cluster sizes, or the overall geometry of the original dataset.

## How does t-SNE work?

1. Calculate pairwise similarities between observations in the high-dimensional space.
2. Represent those similarities as probability distributions, with a local scale controlled partly by the perplexity parameter.
3. Initialize points in a low-dimensional space.
4. Calculate similarities in the low-dimensional space using a Student t-distribution.
5. Move the low-dimensional points to reduce the difference between the high- and low-dimensional similarity distributions (commonly measured using Kullback-Leibler divergence).
6. Repeat the optimization until it stops or reaches the iteration limit.

## Example

For handwritten-digit images, each image may contain 64 pixel features. t-SNE can map the images into two dimensions so that images of similar-looking digits often appear near one another. The resulting plot can help explore the data.

## Python demonstration

`tsne.py` uses the digits dataset, standardizes its 64 features, selects a reproducible sample, and maps it to two dimensions. The plot uses digit labels for coloring; the labels are not used by t-SNE to learn the embedding.

## Advantages and limitations

**Advantages:** useful for exploring local neighborhoods and visualizing complex non-linear data.

**Limitations:** can be computationally expensive; results can change with random initialization and parameter settings; distances between far-apart clusters should not be interpreted as reliable global distances; and it is generally not a standard out-of-sample transformation for new data in scikit-learn's implementation.

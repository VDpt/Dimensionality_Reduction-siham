# D. Uniform Manifold Approximation and Projection (UMAP)

## What is UMAP?

Uniform Manifold Approximation and Projection (UMAP) is a non-linear dimensionality-reduction technique. It constructs a representation of the data's neighborhood relationships and finds a lower-dimensional embedding that aims to preserve local structure and some aspects of global structure.

UMAP is often used for two-dimensional or three-dimensional visualization, and it can also be used to create lower-dimensional features for later analysis.

## How does UMAP work?

1. Find each observation's nearest neighbors in the original feature space.
2. Build a weighted graph that represents local neighborhood relationships.
3. Construct a low-dimensional graph/embedding.
4. Optimize the embedding so that its neighborhood structure resembles the original graph.
5. Return the lower-dimensional coordinates.

Important parameters include:
- `n_neighbors`: controls the neighborhood scale. Smaller values emphasize very local structure; larger values consider broader neighborhoods.
- `min_dist`: controls how tightly points may be packed together in the embedding.
- `n_components`: number of output dimensions.

## Example

A handwritten-digit dataset has 64 pixel features per image. UMAP can map each image to two dimensions, making it easier to explore groups of visually similar digits.

## Python demonstration

`umap.py` uses the digits dataset, standardizes the features, and applies UMAP to create a two-dimensional embedding. Digit labels are used only to color the visualization, not to train UMAP.

## Advantages and limitations

**Advantages:** often preserves local neighborhoods well, can retain some broader structure, is useful for visualization, and supports transforming new observations after fitting.

**Limitations:** results depend on parameters and random seed; visual distances and cluster gaps should be interpreted carefully; and the embedding is an approximation, not a perfect representation of all original relationships.

# F. Independent Component Analysis (ICA)

## What is ICA?

Independent Component Analysis (ICA) is a statistical feature-extraction technique that separates multivariate observations into components that are as statistically independent as possible. It is commonly used in blind source separation.

A typical example is the **cocktail-party problem**: several microphones record mixtures of several people speaking at the same time. ICA attempts to recover the underlying independent source signals from the observed mixtures.

ICA is different from PCA:
- PCA produces uncorrelated components and orders them by variance.
- ICA aims for statistical independence, which is a stronger condition than being uncorrelated (except in special distributions such as jointly Gaussian variables).

## How does ICA work?

A common model assumes the observed data is a linear mixture of unknown independent sources:

\[
X = AS
\]

where:
- \(S\) contains the original independent source signals.
- \(A\) is an unknown mixing matrix.
- \(X\) contains the observed mixtures.

ICA estimates an unmixing matrix \(W\) so that:

\[
\hat{S} = WX
\]

The algorithm typically centers and whitens the data, then estimates directions that maximize non-Gaussianity or use another independence criterion.

## Example

Imagine two microphones recording two independent speakers. Each microphone records a different mixture of both voices. ICA can estimate two separated signals from the two mixed recordings, subject to its assumptions.

## Python demonstration

`ica.py` creates synthetic independent source signals, mixes them with a matrix, and applies FastICA to estimate the original sources. It plots the source signals, mixtures, and recovered components.

The recovered components may appear in a different order and may have reversed signs or different scales. This is normal: ICA cannot determine the original component order, sign, or absolute scale without additional information.

## Advantages and limitations

**Advantages:** useful for blind source separation and extracting statistically independent signals; can reveal hidden sources in mixed measurements.

**Limitations:** standard ICA relies on assumptions such as independent, non-Gaussian sources and an appropriate mixing model; it can be sensitive to noise and preprocessing; and the components are not automatically ordered by importance.

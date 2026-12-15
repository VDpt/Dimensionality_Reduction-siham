# E. Autoencoder

## What is an autoencoder?

An autoencoder is a neural network trained to reproduce its input. It learns a compressed representation of the input in a smaller internal layer called the **latent space** or **bottleneck**.

It has two main parts:
- **Encoder:** maps the original input into a lower-dimensional latent representation.
- **Decoder:** maps the latent representation back to a reconstruction of the original input.

The network is trained by comparing the reconstructed input with the original input and minimizing a reconstruction loss, such as mean squared error (MSE).

\[
x \xrightarrow{\text{Encoder}} z
\xrightarrow{\text{Decoder}} \hat{x}
\]

Here, \(x\) is the input, \(z\) is the compressed representation, and \(\hat{x}\) is the reconstructed input.

## How does it work?

1. Feed an input vector into the encoder.
2. The encoder compresses it into fewer latent values.
3. The decoder uses those values to reconstruct the input.
4. Calculate reconstruction error between the original and reconstructed input.
5. Update network weights using backpropagation to reduce the error.
6. After training, use the encoder alone to obtain compressed features.

## Example

If each observation has 20 input features and the bottleneck has 5 neurons, the encoder produces a 5-dimensional representation. The decoder attempts to reconstruct the original 20 features from those 5 values.

## Python demonstration

`autoencoder.py` demonstrates the encoder-decoder idea using scikit-learn's `MLPRegressor`, a feed-forward neural network. It is trained with the input as its own target (`X` to `X`) and has an 8-neuron bottleneck between 20 input and 20 output features. The hidden-layer activations are used as compressed representations.

This is a compact educational neural-network autoencoder demonstration. A production deep autoencoder is commonly built with a deep-learning framework such as TensorFlow/Keras or PyTorch and can use multiple encoder and decoder layers.

## Advantages and limitations

**Advantages:** can learn non-linear compressed representations; can be adapted to complex data such as images; and can learn task-specific representations through the training objective.

**Limitations:** needs enough data and careful training; may overfit; architecture and hyperparameters matter; and a low reconstruction error does not guarantee that the representation is best for a separate prediction task.

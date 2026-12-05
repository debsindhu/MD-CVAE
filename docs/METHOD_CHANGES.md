# Method and provenance notes

Source: supplied `CVAE.zip`, containing `molecules/` and a vendor CUDA tree. The Python 3.7 implementation and notebook source were retained in `legacy/` with only unsafe command-line `eval` replaced by `ast.literal_eval` and stored notebook outputs stripped. Python 2, duplicate old scripts, logs, cached files, old figures and vendor CUDA files were omitted. The modern package is new code, not a simple rename.

| Aspect | Historical | Modern |
|---|---|---|
| Architecture | Configurable convolution/dense layers | Fixed documented default: 64 filters × 3, 2×2 kernels, strides 1/2/1, 16 dense units, configurable latent dimension |
| Sampling | `mean + exp(log_var) * epsilon` | `mean + exp(0.5 * log_var) * epsilon` |
| Loss | Flattened binary cross-entropy scaled by image area; mean KL across latent dimensions | Per-sample summed BCE and summed KL, averaged over batch |
| Normalization | Maximum over all inputs | Training maximum; clip validation values above 1; report clipping |
| Splitting | Random split, seed 42 | Random split, configurable seed; save exact indices |
| Reconstruction | Stochastic model prediction | Decoder at latent mean, cropped to original shape and rescaled |
| Distance preprocessing | Historical notebook/class workflow | Full distance matrices at consistent stride, frame-index CSV |

The legacy distance routine appears to initialize from only the first row of the initial distance matrix and then sample at frame 1 rather than frame 0. Its HDF5 text conversion uses a four-character string dtype, potentially truncating numeric precision. These are important issues to investigate against manuscript-era data; the modern path avoids both. Historical file-combination methods append to outputs, so always start with clean results directories. Historical training history indexing assumes start epoch zero and a single epoch per interval. No historical results were regenerated.

Random splitting may leak information between temporally correlated MD frames. For scientific generalization claims use trajectory-level or blocked temporal splits and document them; those are not implemented in the modern CLI. A t-SNE embedding density plot is not automatically a physically meaningful free-energy surface. Reconstructed maps are not constrained to obey symmetry, triangle inequalities or Euclidean embeddability. Do not claim atomistic structural generation from them.

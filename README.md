# MD-CVAE | Molecular dynamics latent-space analysis

![Workflow schematic: molecular coordinates to distance maps, convolutional VAE, latent representation and reconstruction](docs/assets/social-preview.png)

A research software workflow for learning low-dimensional representations of molecular dynamics (MD) conformations using a **convolutional variational autoencoder (CVAE)**. Here CVAE means *convolutional*, not conditional: the historical model does not condition its latent representation on external labels.

This repository contains two distinct implementations: the archived manuscript-era Python 3.7 workflow in `legacy/` and a newly organized Python 3.10–3.11 implementation in `src/mdcvae/`. The modern implementation is an explicitly modified research convenience, not a numerically equivalent replacement for the original method. Use the historical implementation when reproducing manuscript results unless the authors have validated the new method.

## Workflow

1. Compute pairwise atomic distance matrices from MD trajectories (default: Cα atoms).
2. Reshape, pad and normalize the matrices.
3. Train a convolutional encoder, Gaussian latent representation and transposed-convolution decoder.
4. Export latent means, reconstructions, split indices and training history.
5. Inspect reconstruction maps and latent projections. Historical notebooks additionally cover RMSD, native contacts, radius of gyration, SASA, dihedrals, t-SNE and frame selection.

## Installation and example

Use a clean Python 3.10 or 3.11 environment. For the modern CPU workflow:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train,test,md]'
bash examples/run_demo.sh
```

The example generates **synthetic coordinate-derived distance maps**, not experimental or simulated biomolecular evidence. The output directory must not already exist. GPU configuration is platform-dependent; install a compatible TensorFlow/CUDA environment separately. No CUDA vendor binaries are redistributed here.

## Use your own trajectories

```bash
md-cvae prepare --topology data/fspeptide.pdb \
  --trajectories data/trajectory1.xtc data/trajectory2.xtc \
  --selection 'name CA' --stride 10 --output data/maps.h5
md-cvae train --input data/maps.h5 --output runs/md --epochs 20
md-cvae plot --run runs/md
```

The input topology and trajectories must have consistent atom ordering and selection. Periodic distances are used when valid box dimensions are present. Frame indices are saved alongside the HDF5 file; coordinates are not reconstructed by the decoder. A historical stacked 2D HDF5 dataset can be read with `--rows 21` (adjust to the actual matrix size) and `--dataset NAME` if necessary.

## Outputs

| File | Description |
|---|---|
| `model.weights.h5` | Modern model weights |
| `predictions.npz` | Original and reconstructed maps, latent mean/log variance and train/validation indices |
| `config.json` | Training configuration, normalization scale, input shape and clipping fraction |
| `history.json` | Training and validation losses |
| `reconstruction.png`, `latent.png`, `loss.png` | Diagnostic figures |

## Repository layout

```text
src/mdcvae/      Modern data, model and CLI modules
legacy/         Historical preprocessing, CVAE and analysis notebooks
examples/       Synthetic demonstration
tests/         Automated data and model checks
docs/          Reproduction, provenance and release checklist
.github/        Continuous integration workflow
```

See [historical reproduction](docs/REPRODUCIBILITY.md), [method changes](docs/METHOD_CHANGES.md) and [publication checklist](docs/RELEASE_CHECKLIST.md).

## Data and citation

The original preprocessing notebooks identify the public [Fs MD trajectories](https://figshare.com/articles/dataset/Fs_MD_Trajectories/1030363). Raw trajectories, trained weights and manuscript text were not included in the supplied archive. Check data reuse terms before redistribution. The historical model references Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).

The manuscript citation, author list, DOI, archival release identifier and software license must be completed by the authors before public release. No license or institutional approval is inferred from the supplied code.

"""Validated distance-matrix I/O and frame-preserving preprocessing."""
from pathlib import Path
import h5py
import numpy as np


def read_maps(path, rows=None, dataset=None):
    with h5py.File(path, 'r') as f:
        if dataset is None:
            keys = [k for k in f if isinstance(f[k], h5py.Dataset)]
            if len(keys) != 1:
                raise ValueError('Specify --dataset for files without exactly one root dataset')
            dataset = keys[0]
        x = np.asarray(f[dataset], dtype=np.float32)
    if x.ndim == 2:
        if not rows or rows < 1 or x.shape[0] % rows:
            raise ValueError('Stacked matrices require a valid --rows divisor')
        x = x.reshape(-1, rows, x.shape[1])
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Expected finite nonnegative (frames, rows, columns) matrices')
    return x


def pad_maps(x):
    return np.pad(x, ((0, 0), (0, x.shape[1] % 2), (0, x.shape[2] % 2)))[..., None]


def write_maps(path, maps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('distance_maps', data=maps, compression='gzip')


def synthetic_maps(frames=120, atoms=21, seed=42):
    """Illustrative coordinate-derived maps; not physical MD trajectories."""
    if frames < 2 or atoms < 2:
        raise ValueError('Need at least two frames and atoms')
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 3*np.pi, atoms)
    maps = []
    for i in range(frames):
        xyz = np.column_stack((np.cos(t), np.sin(t), t/(2 + i/frames)))
        xyz += rng.normal(0, .08, xyz.shape)
        maps.append(np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1))
    return np.asarray(maps, dtype=np.float32)

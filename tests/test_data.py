import numpy as np
import h5py
import pytest
from mdcvae.data import read_maps, pad_maps, write_maps, synthetic_maps


def test_roundtrip(tmp_path):
    x = synthetic_maps(8, 5)
    p = tmp_path / 'maps.h5'; write_maps(p, x)
    np.testing.assert_array_equal(read_maps(p), x)
    np.testing.assert_allclose(x, x.transpose(0, 2, 1))
    np.testing.assert_array_equal(np.diagonal(x, axis1=1, axis2=2), 0)
    assert pad_maps(x).shape == (8, 6, 6, 1)


def test_stacked(tmp_path):
    x = synthetic_maps(8, 5); p = tmp_path / 'legacy.h5'
    with h5py.File(p, 'w') as f: f['legacy'] = x.reshape(-1, 5)
    np.testing.assert_array_equal(read_maps(p, 5), x)
    with pytest.raises(ValueError): read_maps(p, 3)


def test_invalid(tmp_path):
    p = tmp_path / 'bad.h5'; write_maps(p, np.full((2, 3, 3), np.nan))
    with pytest.raises(ValueError): read_maps(p)

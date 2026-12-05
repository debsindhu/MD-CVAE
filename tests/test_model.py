import pytest
import numpy as np

def test_training_step():
    tf = pytest.importorskip('tensorflow')
    from mdcvae.model import build_model
    model = build_model((6, 8, 1), 3)
    model.compile(optimizer='rmsprop', run_eagerly=True)
    x = np.random.default_rng(42).random((4, 6, 8, 1)).astype('float32')
    result = model.train_step(x)
    assert np.isfinite(float(result['loss']))
    assert model(x).shape == x.shape

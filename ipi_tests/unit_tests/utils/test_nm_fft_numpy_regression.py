"""NumPy FFT path: geometry, strided inputs and independent results."""

import sys

import numpy as np
import pytest

from ipi.utils.nmtransform import nm_fft, nm_trans


@pytest.mark.parametrize("nbeads", [1, 2, 3, 4, 7, 8, 16])
@pytest.mark.parametrize("single_precision", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("open_paths", [[], [0]])
def test_numpy_fft_strided_inputs_and_result_lifetime(
    monkeypatch, nbeads, single_precision, dtype, open_paths
):
    monkeypatch.setitem(sys.modules, "pyfftw", None)
    rng = np.random.default_rng(51)
    q = rng.normal(size=(nbeads, 12)).astype(dtype)[:, ::2]
    saved_input = q.copy()
    matrix = nm_trans(nbeads, open_paths=open_paths)
    transform = nm_fft(
        nbeads, 2, open_paths=open_paths, single_precision=single_precision
    )
    modes = transform.b2nm(q)
    result = transform.nm2b(modes)
    saved_modes, saved_result = modes.copy(), result.copy()
    tol = 2e-6 if single_precision or dtype == np.float32 else 2e-14
    np.testing.assert_allclose(modes, matrix.b2nm(q), atol=tol, rtol=tol)
    np.testing.assert_allclose(result, q, atol=tol, rtol=tol)
    transform.b2nm(q + 1)
    transform.nm2b(modes + 1)
    np.testing.assert_array_equal(modes, saved_modes)
    np.testing.assert_array_equal(result, saved_result)
    np.testing.assert_array_equal(q, saved_input)

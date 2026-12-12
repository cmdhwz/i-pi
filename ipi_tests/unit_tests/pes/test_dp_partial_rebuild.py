"""Per-bead neighbor rebuilds preserve clean references and cached rows."""

import sys
import types

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from ipi.pes.dp_tools.neighbors import Neighbors


def test_partial_reference_tracking_and_overflow(monkeypatch):
    class FakeOwner:
        def __init__(
            self,
            coords=None,
            cells=None,
            radius=None,
            rcut=None,
            width=32,
            *,
            source_csr=False,
        ):
            self.width = width
            self.calls = []
            self.shapes = []
            self.initial_shape = None if coords is None else tuple(coords.shape)
            self.maximum = 0

        def rebuild(self, coords, beads=None):
            self.calls.append(None if beads is None else beads.copy())
            self.shapes.append(tuple(coords.shape))
            return self.maximum

        def __call__(self, coords, sample_source=False):
            self.eager_coords = coords.clone()
            return ()

    module = types.ModuleType("ipi.pes.dp_tools.triton_neighbors")
    module.OrthogonalNeighbors = FakeOwner
    module.estimate_width = lambda *args: 32
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cells = np.repeat((np.eye(3) * 10)[None], 3, axis=0)
    coords = np.zeros((3, 2, 3))
    neighbors = Neighbors(1.0, "cpu", source_csr=False)
    neighbors._coords = coords.copy()
    neighbors._cells = cells.copy()
    owner = neighbors._orthogonal = FakeOwner()
    coords[0, 0, 0] = 9.95  # Coordinate wrapping triggers a safe rebuild.
    coords[1, 0, 0] = 0.06
    assert neighbors.prepare(coords, cells)
    np.testing.assert_array_equal(owner.calls[-1], [0])
    assert owner.shapes[-1] == (1, 2, 3)
    assert neighbors._rebuild_x is None
    neighbors.evaluate_prepared(coords)
    np.testing.assert_array_equal(owner.eager_coords.numpy(), coords.reshape(-1, 3))
    assert neighbors._coords[1, 0, 0] == 0
    coords[1, 0, 0] = 0.11
    assert neighbors.prepare(coords, cells)
    np.testing.assert_array_equal(owner.calls[-1], [1])
    assert neighbors._coords[0, 0, 0] == 9.95
    old_reference = neighbors._coords
    coords[:, 0, 0] += 0.2
    assert neighbors.prepare(coords, cells)
    assert owner.calls[-1] is None
    assert owner.shapes[-1] == coords.shape
    assert neighbors._coords is not old_reference
    owner.maximum = 33
    coords[2, 0, 0] += 0.11
    assert neighbors.prepare(coords, cells)
    assert neighbors._orthogonal is not owner
    assert neighbors._orthogonal.width == 64
    assert neighbors._orthogonal.initial_shape == coords.shape
    assert tuple(neighbors._rebuild_x.shape) == coords.shape
    np.testing.assert_array_equal(neighbors._coords, coords)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_partial_gpu_rows_and_overflow():
    pytest.importorskip("triton")
    cells = np.repeat((np.eye(3) * 20000)[None], 2, axis=0)
    coords = np.zeros((2, 1024, 3))
    coords[:, :, 0] = np.arange(1024) * 10
    coords[:, 0, 0] = 0.05
    coords[:, 1, 0] = 0.4
    gpu = Neighbors(1.0, "cuda", source_csr=False)
    cpu = Neighbors(1.0, "cpu", source_csr=False)

    def check():
        actual = gpu(coords, cells)
        expected = cpu(coords, cells)
        arows = actual[2].cpu().numpy()
        erows = expected[2].numpy()
        np.testing.assert_array_equal(arows, erows)
        count = int(arows[-1])
        destinations = np.repeat(np.arange(len(arows) - 1), np.diff(arows))
        a_source = actual[0][:count].cpu().numpy()
        e_source = expected[0][:count].numpy()
        a_order = np.lexsort((a_source, destinations))
        e_order = np.lexsort((e_source, destinations))
        np.testing.assert_array_equal(a_source[a_order], e_source[e_order])
        np.testing.assert_allclose(
            actual[1][:count].cpu().numpy()[a_order],
            expected[1][:count].numpy()[e_order],
            atol=1e-6,
            rtol=0,
        )

    check()
    owner = gpu._orthogonal
    translation = owner.translation.data_ptr()
    candidates = owner.candidates.data_ptr()
    clean_rows = owner.candidates[1024:].clone()
    clean_translation = owner.translation[1].clone()
    coords[0, 0, 0] = 19999.95
    coords[1, 0, 0] += 0.06
    check()
    assert gpu._orthogonal is owner
    assert owner.translation.data_ptr() == translation
    assert owner.candidates.data_ptr() == candidates
    assert torch.equal(owner.candidates[1024:], clean_rows)
    assert torch.equal(owner.translation[1], clean_translation)
    assert gpu._coords[1, 0, 0] == 0.05
    coords[1, 0, 0] += 0.05
    check()
    assert gpu._coords[1, 0, 0] == coords[1, 0, 0]
    coords[0, :, 0] = np.arange(1024) * 0.001
    check()
    assert gpu._orthogonal is not owner
    np.testing.assert_array_equal(gpu._coords, coords)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_partial_wide_build_at_box_face():
    pytest.importorskip("triton")
    rng = np.random.default_rng(98)
    lengths = np.array([40.0, 42.0, 44.0])
    cells = np.repeat(np.diag(lengths)[None], 2, axis=0)
    coords = rng.uniform(0.0, 1.0, (2, 1024, 3)) * lengths
    coords[:, 0] = [40.0, 1.0, 1.0]
    coords[:, 1] = [0.2, 1.0, 1.0]
    gpu = Neighbors(1.0, "cuda", source_csr=False)
    cpu = Neighbors(1.0, "cpu", source_csr=False)

    def check():
        actual, expected = gpu(coords, cells), cpu(coords, cells)
        ar, er = actual[2].cpu().numpy(), expected[2].numpy()
        np.testing.assert_array_equal(ar, er)
        m = int(ar[-1])
        dest = np.repeat(np.arange(len(ar) - 1), np.diff(ar))
        a_src = actual[0][:m].cpu().numpy()
        e_src = expected[0][:m].numpy()
        a_order = np.lexsort((a_src, dest))
        e_order = np.lexsort((e_src, dest))
        np.testing.assert_array_equal(a_src[a_order], e_src[e_order])
        np.testing.assert_allclose(
            actual[1][:m].cpu().numpy()[a_order],
            expected[1][:m].numpy()[e_order],
            atol=2e-6,
            rtol=0,
        )

    check()
    owner = gpu._orthogonal
    assert owner._wide
    untouched = owner.candidates[1024:].clone()
    untouched_translation = owner.translation[1].clone()
    coords[0, 0, 0] = 39.89
    coords[1, 0, 0] += 0.06
    check()
    assert gpu._orthogonal is owner
    assert torch.equal(owner.candidates[1024:], untouched)
    assert torch.equal(owner.translation[1], untouched_translation)
    expected_translation = np.floor(coords[0] / lengths) * lengths
    np.testing.assert_array_equal(
        owner.translation[0].cpu().numpy(), expected_translation
    )
    coords[0, 0, 0] = 40.0
    check()
    assert gpu._orthogonal is owner
    coords[1, 0, 0] += 0.05
    check()
    assert gpu._orthogonal is owner
    np.testing.assert_array_equal(
        owner.translation.cpu().numpy(), np.floor(coords / lengths) * lengths
    )

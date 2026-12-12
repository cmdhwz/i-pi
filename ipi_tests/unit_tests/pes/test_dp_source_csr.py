"""Heat-current neighbor lists provide stable source and destination CSR."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from ipi.pes.dp_tools.neighbors import Neighbors


def check_graph(graph, atoms_per_bead):
    source, vectors, dest_rows, source_rows, order = [x.cpu().numpy() for x in graph]
    total = int(dest_rows[-1])
    assert source.dtype == np.uint32 and vectors.dtype == np.float32
    assert dest_rows.dtype == source_rows.dtype == order.dtype == np.int64
    assert len(order) == len(source) >= 2
    assert int(source_rows[-1]) == total
    np.testing.assert_array_equal(np.sort(order[:total]), np.arange(total))
    destinations = np.repeat(np.arange(len(dest_rows) - 1), np.diff(dest_rows))
    assert np.all(source[:total] // atoms_per_bead == destinations // atoms_per_bead)
    expected_order = np.argsort(source[:total], kind="stable")
    np.testing.assert_array_equal(order[:total], expected_order)
    np.testing.assert_array_equal(
        np.diff(source_rows),
        np.bincount(source[:total].astype(np.int64), minlength=len(source_rows) - 1),
    )
    assert np.all(order[total:] == 0)


def test_heat_current_generic_periodic_and_cache():
    cells = np.repeat(
        np.array([[[2.0, 0, 0], [0.4, 2.1, 0], [0.2, 0.1, 2.0]]]), 2, axis=0
    )
    coords = np.array([[[0.0, 0, 0], [1.01, 0, 0]], [[0.1, 0, 0], [1.09, 0, 0]]])
    neighbors = Neighbors(1.0, "cpu", source_csr=False, heat_current=True)
    check_graph(neighbors(coords, cells), 2)
    neighbors.sample_heat = False
    unsampled = neighbors(coords, cells)
    assert unsampled[3].shape == unsampled[4].shape == (2,)
    assert torch.all(unsampled[3] == 0) and torch.all(unsampled[4] == 0)
    neighbors.sample_heat = True
    cached = neighbors._coords
    coords[0, 1, 0] = 0.99
    check_graph(neighbors(coords, cells), 2)
    assert neighbors._coords is cached
    coords[0, 1, 0] = 0.7
    check_graph(neighbors(coords, cells), 2)
    assert neighbors._coords is not cached


def test_heat_current_empty():
    coords = np.zeros((1, 1, 3))
    cells = np.array([np.eye(3) * 10])
    check_graph(
        Neighbors(1.0, "cpu", source_csr=False, heat_current=True)(coords, cells), 1
    )


def test_model_required_source_csr_is_not_disabled():
    coords = np.array([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]])
    cells = np.array([np.eye(3) * 10])
    neighbors = Neighbors(1.0, "cpu", source_csr=True, heat_current=True)
    neighbors.sample_heat = False
    check_graph(neighbors(coords, cells), 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_heat_current_orthogonal_cache_and_rebuild():
    pytest.importorskip("triton")
    coords = np.zeros((2, 1024, 3))
    coords[:, :, 0] = np.arange(1024) * 10
    coords[:, 1, 0] = 0.99
    cells = np.repeat((np.eye(3) * 20000)[None], 2, axis=0)
    neighbors = Neighbors(1.0, "cuda", source_csr=False, heat_current=True)
    check_graph(neighbors(coords, cells), 1024)
    owner = neighbors._orthogonal
    assert owner is not None
    reverse_ptr = owner.reverse_order.data_ptr()
    neighbors.sample_heat = False
    unsampled = neighbors(coords, cells)
    assert unsampled[3].shape == unsampled[4].shape == (2,)
    neighbors.sample_heat = True
    coords[0, 1, 0] = 1.01
    check_graph(neighbors(coords, cells), 1024)
    assert neighbors._orthogonal is owner
    coords[0, 1, 0] = 0.7
    check_graph(neighbors(coords, cells), 1024)
    assert neighbors._orthogonal is owner
    assert owner.reverse_order.data_ptr() == reverse_ptr
    coords[:, 1, 0] = 10
    check_graph(neighbors(coords, cells), 1024)
    coords[0, :, 0] = np.arange(1024) * 0.001
    check_graph(neighbors(coords, cells), 1024)
    assert neighbors._orthogonal is not owner

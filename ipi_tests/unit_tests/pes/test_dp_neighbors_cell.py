import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from ipi.pes.dp_tools.triton_neighbors import OrthogonalNeighbors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [12.1, 25.0])
@pytest.mark.parametrize("source_csr", [False, True])
def test_cell_build_matches_dense(length, source_csr):
    rng = np.random.default_rng(42)
    cells = np.tile(np.eye(3) * length, (3, 1, 1))
    x = torch.tensor(
        rng.uniform(-length, 2 * length, (3, 128, 3)),
        dtype=torch.float64,
        device="cuda",
    )
    dense = OrthogonalNeighbors(
        x, cells, 6.0, 5.0, width=128, source_csr=source_csr, build="dense"
    )
    cell = OrthogonalNeighbors(
        x, cells, 6.0, 5.0, width=128, source_csr=source_csr, build="cell"
    )
    assert torch.equal(dense.candidates, cell.candidates)
    for a, b in zip(dense(x, source_csr), cell(x, source_csr)):
        assert torch.equal(a, b)
    if not source_csr:
        shifted = x[1:2] + 0.1
        dense.rebuild(shifted, beads=[1])
        cell.rebuild(shifted, beads=[1])
        assert torch.equal(dense.candidates, cell.candidates)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cell_build_width_256_and_partial_rebuild():
    rng = np.random.default_rng(71)
    lengths = np.array([25.0, 15.0, 15.0])
    cells = np.tile(np.diag(lengths), (2, 1, 1))
    x = torch.tensor(
        rng.uniform(0, lengths, (2, 512, 3)), dtype=torch.float64, device="cuda"
    )
    dense = OrthogonalNeighbors(x, cells, 6.0, 5.0, width=256, build="dense")
    cell = OrthogonalNeighbors(x, cells, 6.0, 5.0, width=256, build="cell")
    assert cell.width == 256
    assert cell._cell_shape == (4, 2, 2)
    wrapped = (x - cell.translation).reshape(-1, 3)
    if cell._wide:
        wrapped = wrapped.to(torch.float32)
    assert cell._cell_args(wrapped, None) is not None
    assert torch.equal(dense.candidates, cell.candidates)
    shifted = x[1:2] + 0.02
    dense.rebuild(shifted, beads=[1])
    cell.rebuild(shifted, beads=[1])
    assert torch.equal(dense.candidates, cell.candidates)

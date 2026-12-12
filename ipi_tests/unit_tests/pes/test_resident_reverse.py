import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from ipi.pes.dp_tools.resident_neighbors import ResidentNeighbors
from ipi.pes.dp_tools.triton_neighbors import OrthogonalNeighbors

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_reverse_matches_stable_sort_after_partial_rebuild_and_capture():
    cells = np.tile(np.eye(3) * 12.0, (2, 1, 1))
    x = torch.tensor(
        [
            [[0.1, 0, 0], [11.8, 0, 0], [1.0, 0, 0], [6, 6, 6]],
            [[2, 2, 2], [2.7, 2, 2], [4, 2, 2], [8, 8, 8]],
        ],
        dtype=torch.float64,
        device="cuda",
    )
    resident = ResidentNeighbors(x, cells, 1.2, 0.5, width=4, heat=True)

    def compare():
        actual = resident.graph(x, sample_source=True)
        standard = OrthogonalNeighbors(
            x, cells, 1.7, 1.2, width=4, source_csr=True, build="dense"
        )
        expected = standard(x.reshape(-1, 3), True)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        assert not resident.overflow.any().item()

    compare()
    x[1, 1, 0] += 0.55
    compare()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        resident.graph(x, sample_source=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = resident.graph(x, sample_source=True)
    graph.replay()
    standard = OrthogonalNeighbors(
        x, cells, 1.7, 1.2, width=4, source_csr=True, build="dense"
    )
    for a, b in zip(actual, standard(x.reshape(-1, 3), True)):
        torch.testing.assert_close(a, b)


def test_missing_reverse_is_flagged_and_safe():
    cells = np.eye(3)[None] * 12.0
    x = torch.tensor(
        [[[0.0, 0, 0], [0.5, 0, 0], [5, 5, 5]]], dtype=torch.float64, device="cuda"
    )
    resident = ResidentNeighbors(x, cells, 1.0, 0.4, width=3, heat=True)
    resident.owner.candidates[1, 0] = -1
    resident.dirty.fill_(True)
    resident._update_reverse()
    assert resident.overflow.item() & 2
    resident.owner(x.reshape(-1, 3), True)


def test_sample_mask_matches_cache():
    cells = np.eye(3)[None] * 12.0
    x = torch.tensor(
        [[[0.1, 0, 0], [11.8, 0, 0], [1.0, 0, 0], [6, 6, 6]]],
        dtype=torch.float64,
        device="cuda",
    )
    resident = ResidentNeighbors(x, cells, 1.2, 0.5, width=4, heat=True)
    resident.owner.compact = "cache"
    cached = resident.graph(x, sample_source=True)
    resident.owner.compact = "mask"
    masked = resident.graph(x, sample_source=True)
    for actual, expected in zip(masked, cached):
        torch.testing.assert_close(actual, expected)
    assert not resident.overflow.any().item()


def test_capacity_overflow_is_flagged():
    cells = np.eye(3)[None] * 12.0
    x = torch.tensor(
        [[[0.0, 0, 0], [3, 0, 0], [6, 0, 0], [9, 0, 0]]],
        dtype=torch.float64,
        device="cuda",
    )
    resident = ResidentNeighbors(x, cells, 1.0, 0.4, width=2, heat=True)
    x[0, :, 0] = torch.tensor([0.0, 0.2, 0.4, 0.6], device="cuda")
    resident.graph(x, sample_source=True)
    assert resident.overflow.item() & 1

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from ipi.pes.dp_tools.triton_neighbors import OrthogonalNeighbors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mask_compaction_matches_single_bead_and_clears_tail():
    batch, n, width = 8, 40, 35
    x = torch.zeros((batch, n, 3), dtype=torch.float64, device="cuda")
    x[:, :, 0] = torch.arange(n, device="cuda", dtype=torch.float64) * 0.1
    x[:, 33, 0] = 19.9
    x[:, 34, 0] = 10.0
    candidates = torch.full((batch, n, width), -1, dtype=torch.int32, device="cuda")
    image = (1 << 12) | (1 << 14) | (1 << 16)
    candidates[:, 0, :33] = torch.arange(1, 34, device="cuda") | image
    candidates[:, 0, 32] = 33 | (1 << 14) | (1 << 16)
    candidates[:, 2, 0] = 34 | image  # Outside the physical cutoff.

    def owner(b, coords, entries):
        obj = OrthogonalNeighbors.__new__(OrthogonalNeighbors)
        obj.batch, obj.n, obj.width, obj.rcut = b, n, width, 6.0
        obj.source_csr = False
        obj.translation = torch.zeros_like(coords)
        obj.box = torch.full((b, 3), 20.0, dtype=torch.float64, device="cuda")
        obj.placeholder = torch.zeros(2, dtype=torch.int64, device="cuda")
        obj.candidates = entries.reshape(b * n, width)
        return obj

    src, vec, rows, _, _ = owner(batch, x, candidates)(x)
    src, vec, rows = src.cpu(), vec.cpu(), rows.cpu()
    assert rows[-1] == batch * 33
    assert torch.all(src[batch * 33 :] == 0)
    assert torch.all(vec[batch * 33 :] == 0)
    for bead in range(batch):
        ref_src, ref_vec, ref_rows, _, _ = owner(
            1, x[bead : bead + 1], candidates[bead : bead + 1]
        )(x[bead : bead + 1])
        ref_src, ref_vec, ref_rows = ref_src.cpu(), ref_vec.cpu(), ref_rows.cpu()
        start, stop = bead * 33, (bead + 1) * 33
        assert torch.equal(rows[bead * n : (bead + 1) * n + 1] - start, ref_rows)
        assert torch.equal(
            src[start:stop].to(torch.int64), ref_src[:33].to(torch.int64) + bead * n
        )
        assert torch.equal(vec[start:stop], ref_vec[:33])
        assert src[start + 31] == bead * n + 32  # Bit 31 remains unsigned.
        assert vec[stop - 1, 0] == pytest.approx(-0.1)

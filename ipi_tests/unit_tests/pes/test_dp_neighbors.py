from itertools import product

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from ipi.pes.dp_tools.neighbors import Neighbors


def test_skin_and_rebuild_fraction_accept_strings_and_reject_nonfinite():
    neighbors = Neighbors(6, "cpu", skin="1.2", rebuild_fraction="0.75")
    assert neighbors.skin == 1.2
    assert neighbors.rebuild_fraction == 0.75
    for key in ("skin", "rebuild_fraction"):
        for value in ("nan", "inf", "-inf"):
            with pytest.raises(ValueError):
                Neighbors(6, "cpu", **{key: value})


def compare(neighbors, coords, cells):
    source, vectors, rows, source_rows, source_order = neighbors(coords, cells)
    source, vectors = source.numpy(), vectors.numpy()
    rows, source_rows, source_order = (
        rows.numpy(),
        source_rows.numpy(),
        source_order.numpy(),
    )
    n = coords.shape[1]
    actual = []
    for d in range(coords.shape[0] * n):
        for k in range(rows[d], rows[d + 1]):
            actual.append(
                (d, int(source[k]), tuple(np.round(vectors[k].astype(np.float64), 5)))
            )
    expected = []
    for b in range(len(coords)):
        for d in range(n):
            for s in range(n):
                for shift in product(range(-5, 6), repeat=3):
                    v = coords[b, s] + np.array(shift) @ cells[b] - coords[b, d]
                    if (s != d or any(shift)) and 1e-10 < v @ v < neighbors.rcut**2:
                        expected.append((b * n + d, b * n + s, tuple(np.round(v, 5))))
    assert sorted(actual) == sorted(expected)
    m = int(rows[-1])
    assert len(source) >= max(2, m)
    assert source.dtype == np.uint32 and vectors.dtype == np.float32
    assert source_order.dtype == np.int64 and source_rows.dtype == np.int64
    if neighbors.source_csr:
        assert int(source_rows[-1]) == m
        assert sorted(source_order[:m].tolist()) == list(range(m))
        assert np.array_equal(
            np.bincount(source[:m].astype(int), minlength=len(rows) - 1),
            np.diff(source_rows),
        )
        assert np.all(np.diff(source[source_order[:m]].astype(int)) >= 0)
    else:
        assert np.array_equal(source_rows, np.zeros(2, dtype=np.int64))
        assert np.array_equal(source_order, np.zeros(2, dtype=np.int64))


@pytest.mark.parametrize("source_csr", [False, True])
def test_periodic_images_and_batches(source_csr):
    cells = np.array(
        [
            [[2.0, 0, 0], [0.6, 2.3, 0], [0.4, 0.2, 2.1]],
            [[2.4, 0, 0], [0.3, 2.2, 0], [0.1, 0.4, 2.5]],
        ]
    )
    coords = np.array(
        [[[4.1, -0.1, 0.2], [1.8, 0.3, 0.2]], [[0.1, 0.2, 0.3], [1.2, 1.1, 0.7]]]
    )
    compare(Neighbors(2.3, "cpu", source_csr=source_csr), coords, cells)


@pytest.mark.parametrize("source_csr", [False, True])
def test_cutoff_cache_rebuild_and_empty(source_csr):
    cells = np.array([np.eye(3) * 10])
    coords = np.array([[[0.0, 0, 0], [1.01, 0, 0]]])
    neighbors = Neighbors(1.0, "cpu", source_csr=source_csr)
    compare(neighbors, coords, cells)
    cached = neighbors._coords
    moved = coords.copy()
    moved[0, 1, 0] = 0.99
    compare(neighbors, moved, cells)
    assert neighbors._coords is cached
    moved[0, 1, 0] = 0.8
    compare(neighbors, moved, cells)
    assert neighbors._coords is not cached
    cached = neighbors._coords
    changed = cells.copy()
    changed[0, 0, 0] += 0.1
    compare(neighbors, moved, changed)
    assert neighbors._coords is not cached
    compare(neighbors, moved[:1, :1], changed)


@pytest.mark.parametrize("source_csr", [False, True])
def test_prepare_and_device_graph(source_csr):
    cells = np.array([np.eye(3) * 10])
    coords = np.array([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [1.05, 0.0, 0.0]]])
    neighbors = Neighbors(1.0, "cpu", source_csr=source_csr)
    assert neighbors.prepare(coords, cells)
    assert not neighbors.prepare(coords, cells)
    direct = neighbors.device_graph(torch.from_numpy(coords.reshape(-1, 3)))
    wrapped = neighbors(coords, cells)
    for actual, expected in zip(direct, wrapped):
        assert torch.equal(actual, expected)
    source, vectors, rows, _, source_order = direct
    m = int(rows[-1])
    assert torch.all(source[m:].to(torch.int64) == 0)
    assert torch.all(vectors[m:] == 0)
    if source_csr:
        assert torch.all(source_order[m:] == 0)


@pytest.mark.parametrize("distance, expected", [(0.0, 0), (0.999e-5, 0), (1.001e-5, 2)])
def test_near_zero_distance(distance, expected):
    coords = np.array([[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]])
    cells = np.array([np.eye(3) * 10])
    neighbors = Neighbors(1.0, "cpu")
    compare(neighbors, coords, cells)
    assert int(neighbors(coords, cells)[2][-1]) == expected


@pytest.mark.parametrize("source_csr", [False, True])
def test_torch_rebuild_against_enumeration(source_csr):
    cells = np.array(
        [
            [[2.0, 0, 0], [0.6, 2.3, 0], [0.4, 0.2, 2.1]],
            [[2.4, 0, 0], [0.3, 2.2, 0], [0.1, 0.4, 2.5]],
        ]
    )
    coords = np.array(
        [[[4.1, -0.1, 0.2], [1.8, 0.3, 0.2]], [[0.1, 0.2, 0.3], [1.2, 1.1, 0.7]]]
    )
    neighbors = Neighbors(2.3, "cpu", source_csr=source_csr)
    images = neighbors._image_shifts(coords, cells)
    neighbors._build_torch(coords, cells, *images)
    compare(neighbors, coords, cells)
    moved = coords.copy()
    moved[0, 0, 0] += 0.01
    compare(neighbors, moved, cells)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_orthogonal_matches_tree():
    pytest.importorskip("triton")
    rng = np.random.default_rng(17)
    box = np.array([18.0, 20.0, 22.0])
    coords = rng.uniform(-3, 4, (2, 3, 1024)).transpose(0, 2, 1) * box
    coords[:, 1] = coords[:, 0] + [2.51, 0, 0]
    cells = np.repeat(np.diag(box)[None], 2, axis=0)
    gpu = Neighbors(2.5, "cuda", source_csr=False)
    cpu = Neighbors(2.5, "cpu", source_csr=False)
    cached = None
    for step in range(3):
        if step == 1:
            coords[:, 1, 0] -= 0.04
        elif step == 2:
            coords[:, 1, 0] -= 0.25
        actual = gpu(coords, cells)
        expected = cpu(coords, cells)
        if step == 1:
            assert gpu._coords is cached
        elif step == 2:
            assert gpu._coords is not cached
        cached = gpu._coords
        assert gpu._orthogonal is not None
        ar, er = actual[2].cpu().numpy(), expected[2].numpy()
        np.testing.assert_array_equal(ar, er)
        assert ar[-1] > 0
        av, ev = actual[1].cpu().numpy(), expected[1].numpy()
        ass, ess = actual[0].cpu().numpy(), expected[0].numpy()
        for row in range(2 * 1024):
            a = sorted(
                (int(ass[k]), tuple(np.round(av[k].astype(np.float64), 5)))
                for k in range(ar[row], ar[row + 1])
            )
            e = sorted(
                (int(ess[k]), tuple(np.round(ev[k].astype(np.float64), 5)))
                for k in range(er[row], er[row + 1])
            )
            assert a == e
        assert torch.all(actual[0][int(ar[-1]) :].to(torch.int64) == 0)
        assert torch.all(actual[1][int(ar[-1]) :] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_empty_neighbors():
    pytest.importorskip("triton")
    coords = np.zeros((1, 1024, 3))
    coords[0, :, 0] = np.arange(1024) * 10
    cells = np.array([np.eye(3) * 20000])
    neighbors = Neighbors(1.0, "cuda", source_csr=False)
    source, vectors, rows, _, _ = neighbors(coords, cells)
    assert torch.all(neighbors._orthogonal.candidates == -1)
    assert torch.all(rows == 0)
    assert torch.all(source.to(torch.int64) == 0)
    assert torch.all(vectors == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_padding_after_edges_disappear():
    pytest.importorskip("triton")
    coords = np.zeros((2, 1024, 3))
    coords[:, :, 0] = np.arange(1024) * 10
    coords[:, 1, 0] = 0.99
    cells = np.repeat((np.eye(3) * 20000)[None], 2, axis=0)
    neighbors = Neighbors(1.0, "cuda", source_csr=False)
    first = neighbors(coords, cells)
    owner = neighbors._orthogonal
    assert int(first[2][-1]) == 4
    coords[0, 1, 0] = 1.01
    source, vectors, rows, _, _ = neighbors(coords, cells)
    assert neighbors._orthogonal is owner
    assert int(rows[-1]) == 2
    assert int(rows[1024]) == 0
    np.testing.assert_array_equal(source[:2].cpu().numpy(), [1025, 1024])
    assert torch.all(source[2:].to(torch.int64) == 0)
    assert torch.all(vectors[2:] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_reuse_overflow_and_crossing():
    pytest.importorskip("triton")
    coords = np.zeros((1, 1024, 3))
    coords[0, :, 0] = np.arange(1024) * 10
    cells = np.array([np.eye(3) * 20000])
    neighbors = Neighbors(1.0, "cuda", source_csr=False)
    neighbors(coords, cells)
    owner = neighbors._orthogonal
    candidate_ptr = owner.candidates.data_ptr()
    translation_ptr = owner.translation.data_ptr()
    coords[0, 0, 0] = 19999.9
    neighbors(coords, cells)
    assert neighbors._orthogonal is owner
    assert owner.candidates.data_ptr() == candidate_ptr
    assert owner.translation.data_ptr() == translation_ptr
    assert torch.all(owner.candidates == -1)
    coords[0, 0, 0] = 0.1
    neighbors(coords, cells)
    assert neighbors._orthogonal is owner
    coords[0, :, 0] = np.arange(1024) * 0.001
    neighbors(coords, cells)
    assert neighbors._orthogonal is not owner
    owner = neighbors._orthogonal
    assert owner.width >= 999
    coords[0, :, 0] = np.arange(1024) * 10
    _, _, rows, _, _ = neighbors(coords, cells)
    assert neighbors._orthogonal is owner
    assert torch.all(owner.candidates == -1)
    assert torch.all(rows == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("factor, wide", [(128.0, True), (128.01, False)])
def test_triton_wide_candidate_boundaries(factor, wide):
    pytest.importorskip("triton")
    radius = 1.2
    length = factor * radius
    rng = np.random.default_rng(112)
    coords = rng.uniform(10, length - 10, (1, 1024, 3))
    coords[0, 0] = [0.0, 0.0, 0.0]
    coords[0, 1] = [radius - 1e-9, 0.0, 0.0]
    coords[0, 2] = [1.0 - 1e-9, 0.0, 0.0]
    coords[0, 3] = [1.0 + 1e-9, 0.0, 0.0]
    cells = np.array([np.eye(3) * length])
    gpu = Neighbors(1.0, "cuda", source_csr=False)
    cpu = Neighbors(1.0, "cpu", source_csr=False)
    actual = gpu(coords, cells)
    expected = cpu(coords, cells)
    assert bool(gpu._orthogonal._wide) == wide
    candidates = gpu._orthogonal.candidates[0].cpu().numpy()
    assert 1 in (candidates[candidates >= 0] & 4095)
    ar, er = actual[2].cpu().numpy(), expected[2].numpy()
    np.testing.assert_array_equal(ar, er)
    src = actual[0].cpu().numpy()
    ref = expected[0].numpy()
    assert src[ar[0] : ar[1]].tolist() == ref[er[0] : er[1]].tolist() == [2]

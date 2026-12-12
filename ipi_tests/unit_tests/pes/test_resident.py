"""Numerical checks for the standalone ring-polymer propagator."""

import pytest

torch = pytest.importorskip("torch")

from ipi.pes.dp_tools.resident import Resident


def zero(q):
    return torch.zeros(q.shape[0], dtype=q.dtype, device=q.device), torch.zeros_like(q)


def make(**kwargs):
    generator = torch.Generator().manual_seed(3)
    q = torch.randn((4, 2, 3), dtype=torch.float64, generator=generator)
    p = torch.randn((4, 2, 3), dtype=torch.float64, generator=generator)
    return Resident(q, p, [2.0, 3.0], zero, 0.2, 300.0 * 3.1668152e-6, **kwargs)


def test_free_exact_reversible():
    engine = make()
    q, p = engine.q.clone(), engine.p.clone()
    engine._free(3.0)
    engine._free(-3.0)
    torch.testing.assert_close(engine.q, q, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(engine.p, p, atol=1e-13, rtol=1e-13)


def test_cayley_reversible():
    engine = make(propagator="cayley")
    q, p = engine.q.clone(), engine.p.clone()
    engine._free(3.0)
    engine._free(-3.0)
    torch.testing.assert_close(engine.q, q, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(engine.p, p, atol=1e-13, rtol=1e-13)


def test_cayley_step_uses_two_ipi_half_propagators():
    engine = make(propagator="cayley")
    reference = make(propagator="cayley")
    reference._free(reference.dt / 2)
    reference._free(reference.dt / 2)
    engine.step()
    torch.testing.assert_close(engine.q, reference.q, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(engine.p, reference.p, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("propagator", ["exact", "cayley"])
def test_combined_free_matches_two_separate_half_steps(propagator):
    engine = make(propagator=propagator)
    reference = make(propagator=propagator)
    engine._free(engine.dt / 2, repeat=2)
    reference._free(reference.dt / 2)
    reference._free(reference.dt / 2)
    torch.testing.assert_close(engine.q, reference.q, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(engine.p, reference.p, atol=1e-13, rtol=1e-13)


def test_frequency_uses_ipi_atomic_temperature():
    engine = make()
    expected = 2 * engine.q.shape[0] * engine.temperature
    torch.testing.assert_close(
        engine.omega[-1], torch.tensor(expected, dtype=torch.float64)
    )


def test_initialization_does_not_project_momenta():
    q = torch.zeros((1, 2, 3), dtype=torch.float64)
    p = torch.ones_like(q)
    engine = Resident(q, p, [2.0, 3.0], zero, 0.2, 300.0 * 3.1668152e-6, fixcom=True)
    torch.testing.assert_close(engine.p, p, rtol=0, atol=0)


def test_checkpoint_restores_rng_and_trajectory():
    a = make(ensemble="nvt", splitting="baoab", fixcom=True)
    for _ in range(3):
        a.step()
    saved = a.state_dict()
    b = make(ensemble="nvt", splitting="baoab", fixcom=True, seed=7)
    b.load_state_dict(saved)
    for _ in range(3):
        a.step()
        b.step()
    torch.testing.assert_close(a.q, b.q, rtol=0, atol=0)
    torch.testing.assert_close(a.p, b.p, rtol=0, atol=0)
    torch.testing.assert_close(
        a.p.sum(dim=(0, 1)), torch.zeros(3, dtype=torch.float64), atol=1e-13, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_device_neighbor_overflow_and_expansion():
    pytest.importorskip("triton")
    pytest.importorskip("scipy")
    import numpy as np

    from ipi.pes.dp_tools.resident_neighbors import ResidentNeighbors

    grid = torch.cartesian_prod(*(torch.arange(4, device="cuda") for _ in range(3)))
    initial = (grid.to(torch.float64) * 5 + 5).reshape(1, 64, 3)
    cells = np.diag([30.0, 30.0, 30.0])[None]
    neighbors = ResidentNeighbors(initial, cells, 3.0, 1.0, 32)
    crowded = initial * 0.01 + 10
    neighbors.graph(crowded)
    assert neighbors.overflow.any().item()
    expanded = ResidentNeighbors(initial, cells, 3.0, 1.0, 64)
    expanded.graph(crowded)
    assert not expanded.overflow.any().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replay_matches_eager_and_advances_rng():
    from types import SimpleNamespace

    from ipi.pes.dp_tools.resident import capture_step

    q = torch.zeros((2, 2, 3), device="cuda", dtype=torch.float64)
    p = torch.zeros_like(q)
    kwargs = {"ensemble": "nvt", "splitting": "baoab", "seed": 17}
    graph_engine = Resident(q, p, [2.0, 3.0], zero, 0.2, 0.001, **kwargs)
    eager = Resident(q, p, [2.0, 3.0], zero, 0.2, 0.001, **kwargs)

    def t():
        return torch.zeros(1, device="cuda")

    neighbors = SimpleNamespace(
        owner=SimpleNamespace(translation=t(), candidates=t()),
        reference=t(),
        overflow=t(),
    )
    graph = capture_step(graph_engine, neighbors)
    graph.replay()
    eager.step()
    first = graph_engine.p.clone()
    torch.testing.assert_close(first, eager.p, atol=1e-10, rtol=1e-9)
    graph.replay()
    eager.step()
    torch.testing.assert_close(graph_engine.p, eager.p, atol=1e-10, rtol=1e-9)
    assert not torch.equal(first, graph_engine.p)

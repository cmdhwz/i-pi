"""Heat-current units, sampling lifetime and CUDA graph mode checks."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from ipi.pes.deepmd import _HARTREE
from ipi.pes.dp_tools.canonical import DPA4C
from ipi.utils.units import unit_to_user


def test_heat_current_units_orientation_and_mass_cache():
    model = DPA4C.__new__(DPA4C)
    model.device = torch.device("cpu")
    model.types = [0, 0]
    model._batch = 2
    model._heat_masses = model._heat_masses_device = None
    energies = np.array([[1.0, 2.0], [3.0, 4.0]])
    virials = np.arange(36.0).reshape(2, 2, 3, 3)
    model._heat_data = (torch.tensor(energies), torch.tensor(virials))
    velocities = np.arange(1.0, 13.0).reshape(2, 2, 3) * 1e-3
    masses = np.array([10.0, 20.0])
    speed = velocities * unit_to_user("velocity", "m/s", 1.0) * 1e-5
    kinetic = 0.5 * masses[None] * np.sum(velocities**2, axis=-1) * _HARTREE
    expected = np.stack(
        (
            np.sum((kinetic + energies)[..., None] * speed, axis=1),
            np.einsum("bni,bnij->bj", speed, virials),
        ),
        axis=1,
    )
    with patch("torch.cuda.device", return_value=nullcontext()):
        actual = model.heat_current(velocities, masses)
        saved_masses = model._heat_masses_device
        model.heat_current(velocities, masses)
        assert model._heat_masses_device is saved_masses
        model.heat_current(velocities, masses + 1)
        assert model._heat_masses_device is not saved_masses
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="velocity"):
        model.heat_current(velocities[0], masses)
    with pytest.raises(ValueError, match="masses"):
        model.heat_current(velocities, np.array([1.0, 0.0]))
    model._heat_data = (torch.full((2, 2), float("nan")), torch.tensor(virials))
    with (
        patch("torch.cuda.device", return_value=nullcontext()),
        pytest.raises(ValueError, match="Non-finite heat current"),
    ):
        model.heat_current(velocities, masses)
    model._heat_data = None
    with pytest.raises(RuntimeError, match="last eval"):
        model.heat_current(velocities, masses)


def test_opt_in_and_centroid_need_no_force_output():
    model = DPA4C.__new__(DPA4C)
    model._batch = None
    model._heat_supported = False
    model._heat_enabled = False
    model.source_csr = False
    model.device = torch.device("cpu")
    model.neighbors = SimpleNamespace(rcut=6.0)
    with pytest.raises(ValueError, match="atomic energy"):
        model.enable_heat_current()
    model._heat_supported = True
    neighbor = SimpleNamespace(rcut=6.0)
    with patch(
        "ipi.pes.dp_tools.canonical.Neighbors", return_value=neighbor
    ) as factory:
        model.enable_heat_current()
    assert factory.call_args.kwargs == {"source_csr": False, "heat_current": True}
    model._batch = 1
    with pytest.raises(RuntimeError, match="before the first"):
        model.enable_heat_current()

    model.types = [0, 0]
    model.keys = []
    model.sample_heat = True
    model._heat_data = None
    model._heat_masses = model._heat_masses_device = None
    model.atype = torch.zeros(2, dtype=torch.int64)
    model.count = torch.tensor([2])
    neighbor.prepare = lambda coords, cells: None
    neighbor.evaluate_prepared = lambda coords: (
        torch.zeros(2, dtype=torch.uint32),
        None,
        None,
        None,
        None,
    )
    # The centroid path must not consume or copy a force output.
    model.runner = lambda *args: {
        "atom_energy": torch.ones(2),
        "atom_virial": torch.zeros((2, 3, 3)),
    }
    with patch("torch.cuda.device", return_value=nullcontext()):
        result = model.centroid_heat(
            np.zeros((1, 2, 3)), np.eye(3)[None], np.zeros((1, 2, 3)), np.ones(2)
        )
    np.testing.assert_array_equal(result, np.zeros((1, 2, 3)))


def test_eager_sampling_drops_atomic_values_on_next_eval():
    model = DPA4C.__new__(DPA4C)
    model._batch, model.types = 1, [0]
    model.device = torch.device("cpu")
    model._graph_enabled = False
    model._heat_enabled = True
    model.sample_heat = True
    model.source_csr = False
    model.keys = []
    model.atype, model.count = (
        torch.zeros(1, dtype=torch.int64),
        torch.ones(1, dtype=torch.int64),
    )
    model.neighbors = SimpleNamespace(
        prepare=lambda coords, cells: None,
        evaluate_prepared=lambda coords: (
            torch.zeros(2, dtype=torch.uint32),
            None,
            None,
            None,
            None,
        ),
    )
    model.runner = lambda *args: {
        "atom_energy": torch.ones(1),
        "atom_virial": torch.ones((1, 3, 3)),
        "energy": torch.ones(1),
        "force": torch.ones((1, 3)),
        "virial": torch.ones((1, 3, 3)),
    }
    coords, cells = np.zeros((1, 1, 3)), np.eye(3)[None]
    model.eval(coords, cells)
    assert model._heat_data is not None and model.neighbors.sample_heat
    model.sample_heat = False
    model.eval(coords, cells)
    assert model._heat_data is None and not model.neighbors.sample_heat
    with pytest.raises(RuntimeError, match="last eval"):
        model.heat_current(coords, np.ones(1))
    model.sample_heat = True
    model.runner = lambda *args: {
        "atom_energy": torch.ones(1),
        "atom_virial": torch.ones((1, 3, 3)),
        "energy": torch.ones(1),
        "force": torch.empty(0),
        "virial": torch.ones((1, 3, 3)),
    }
    with pytest.raises(RuntimeError):
        model.eval(coords, cells)
    assert model._heat_data is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_sampling_graphs_are_reused_and_owner_change_invalidates_both():
    model = DPA4C.__new__(DPA4C)
    model.device = torch.device("cuda", torch.cuda.current_device())
    model._clear_graph()
    model._heat_enabled = True
    model.sample_heat = False
    model._heat_data = None
    model.neighbors = SimpleNamespace(
        _orthogonal=object(), _rebuild_x=None, device_graph=lambda x: x
    )

    def pack(x, batch, atoms):
        if model.sample_heat:
            model._heat_data = (x[:, 0], x[:, None, :].expand(-1, 3, -1))
        return torch.cat(
            (
                x[:, :1],
                torch.zeros((batch, atoms * 3 + 9), device=x.device, dtype=x.dtype),
            ),
            dim=1,
        )

    model._pack = pack
    coords = np.zeros((1, 1, 3))
    model._eval_replay(coords, 1)
    plain_graph = model._eval_graph
    model.sample_heat = True
    model._eval_replay(coords + 1, 1)
    sample_graph = model._eval_graph
    assert sample_graph is not plain_graph
    model.sample_heat = False
    model._eval_replay(coords + 2, 1)
    assert model._eval_graph is plain_graph and model._heat_data is None
    model.sample_heat = True
    model._eval_replay(coords + 3, 1)
    assert model._eval_graph is sample_graph
    np.testing.assert_array_equal(model._heat_data[0].cpu().numpy(), [3.0])
    model.neighbors._orthogonal = object()
    model._eval_replay(coords + 4, 1)
    assert model._eval_graph is not sample_graph
    assert len(model._eval_graphs) == 1

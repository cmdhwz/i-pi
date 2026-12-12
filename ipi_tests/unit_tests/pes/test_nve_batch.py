from types import SimpleNamespace

import numpy as np
import pytest

from ipi.pes.dp_tools.nve_batch import _KINETIC, BatchNVE


@pytest.mark.parametrize(
    "graph,initial,expected",
    [(False, True, False), (True, True, True), (True, False, False)],
)
def test_graph_setting_controls_dpa4c_fallback(monkeypatch, graph, initial, expected):
    pytest.importorskip("torch")
    from ipi.pes.dp_tools import canonical

    class FakeDPA4C:
        def __init__(self, model, symbols, op_library):
            self._graph_enabled = initial

    monkeypatch.setattr(canonical, "DPA4C", FakeDPA4C)
    obj = BatchNVE("unused", ["H"], graph=graph)
    assert obj.model._graph_enabled is expected


def test_resident_graph_pool_reused_for_new_batch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    class ZeroModel:
        device = torch.device("cuda", torch.cuda.current_device())
        source_csr = False
        _graph_enabled = True
        neighbors = SimpleNamespace(rcut=2.0)

        def _set_batch(self, batch, atoms):
            pass

        def _pack(self, graph, batch, atoms, *, energy_force_only):
            return (
                torch.zeros(batch, dtype=torch.float64, device=self.device),
                torch.zeros((batch, atoms, 3), dtype=torch.float64, device=self.device),
            )

    obj = BatchNVE.__new__(BatchNVE)
    obj.symbols, obj.backend, obj.heat, obj.graph = ("H", "O"), "dpa4c", False, True
    obj.model, obj._resident_stream, obj._graph_pool_owners = ZeroModel(), None, {}
    cells = np.eye(3)[None] * 20
    v = np.array([[[0.01, 0.02, 0.0], [-0.01, 0.0, 0.01]]])
    owners, pools = [], []
    for offset in (0.0, 0.5):
        q = np.array([[[1.0 + offset, 1.0, 1.0], [4.0, 4.0, 4.0]]])
        result = obj.run(q, v, [1.0, 16.0], cells, 0.5, 3)
        np.testing.assert_allclose(result["positions"], q + 1.5 * v)
        np.testing.assert_allclose(result["velocities"], v)
        owners.append(obj._graph_pool_owners[False])
        pools.append(owners[-1].pool())
    assert owners[0] is not owners[1]
    assert pools[0] == pools[1]


class Harmonic:
    def __init__(self):
        self.calls = []

    def eval(self, q, cells, types, atomic=False):
        self.calls.append(q.shape)
        return (
            0.5 * (q * q).sum(axis=(1, 2))[:, None],
            -q.copy(),
            np.zeros((len(q), 9)),
        )


def engine():
    obj = BatchNVE.__new__(BatchNVE)
    obj.symbols = ("H", "O")
    obj.backend, obj.heat, obj.atom_types = "deepmd", False, [0, 1]
    obj.model = Harmonic()
    return obj


def test_batch_verlet_and_separate_center_of_mass():
    obj = engine()
    q = np.array([[[1.0, 0, 0], [0, 0, 0]], [[2.0, 0, 0], [1.0, 0, 0]]])
    v = np.array([[[0.1, 0, 0], [0.3, 0, 0]], [[-0.2, 0, 0], [0.4, 0, 0]]])
    mass = np.array([1.0, 2.0])
    cells = np.tile(np.eye(3) * 20, (2, 1, 1))
    centered = v - (v * mass[None, :, None]).sum(axis=1)[:, None] / mass.sum()
    half = centered - 0.5 * q / (mass[None, :, None] * _KINETIC)
    expected_q = q + half
    expected_v = half - 0.5 * expected_q / (mass[None, :, None] * _KINETIC)
    result = obj.run(q, v, mass, cells, 1.0, 1, remove_com=True)
    np.testing.assert_allclose(result["positions"], expected_q)
    np.testing.assert_allclose(result["velocities"], expected_v)
    expected_initial = 0.5 * (q * q).sum(axis=(1, 2)) + 0.5 * _KINETIC * (
        mass[None, :, None] * centered**2
    ).sum(axis=(1, 2))
    expected_final = 0.5 * (expected_q * expected_q).sum(
        axis=(1, 2)
    ) + 0.5 * _KINETIC * (mass[None, :, None] * expected_v**2).sum(axis=(1, 2))
    np.testing.assert_allclose(result["energy_initial_eV"], expected_initial)
    np.testing.assert_allclose(result["energy_final_eV"], expected_final)
    assert obj.model.calls == [(2, 2, 3), (2, 2, 3)]
    assert result["temperature_K"].shape == (2,)
    np.testing.assert_array_equal(q[0, 0], [1, 0, 0])


def test_reject_bad_shapes():
    with pytest.raises(ValueError):
        engine().run(
            np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), [1, 2], np.eye(3), 1.0, 1
        )


def test_generic_batch_matches_individual_lanes():
    q = np.array([[[1.0, 0.2, 0], [0, 0.1, 0]], [[2.0, 0, 0.3], [1.0, 0.4, 0]]])
    v = np.array([[[0.01, 0, 0], [0, 0.02, 0]], [[0, 0.03, 0], [0.04, 0, 0]]])
    masses = np.array([1.0, 2.0])
    cells = np.tile(np.eye(3) * 20, (2, 1, 1))
    batch = engine().run(q, v, masses, cells, 0.5, 7, stride=3, remove_com=True)
    for i in range(2):
        single = engine().run(
            q[i : i + 1],
            v[i : i + 1],
            masses,
            cells[i : i + 1],
            0.5,
            7,
            stride=3,
            remove_com=True,
        )
        for key in batch:
            np.testing.assert_allclose(
                batch[key][i : i + 1], single[key], rtol=1e-13, atol=1e-13
            )


class AtomicModel:
    def __init__(self, bad=None):
        self.calls = []
        self.bad = bad

    def eval(self, q, cells, types, atomic=False):
        self.calls.append(atomic)
        b, n, _ = q.shape
        ae = np.broadcast_to(np.arange(1, n + 1, dtype=float), (b, n)).copy()
        av = np.zeros((b, n, 3, 3))
        av[:, :, 0, 1] = np.arange(1, n + 1)
        energy, virial = ae.sum(axis=1)[:, None], av.sum(axis=1)
        result = (energy, np.zeros_like(q), virial)
        if atomic:
            if self.bad == "shape":
                av = av[:, :-1]
            elif self.bad == "sum":
                av = av + 1
            elif self.bad == "nan":
                ae[0, 0] = np.nan
            elif self.bad == "extra":
                return (*result, ae[..., None], av, np.zeros(1))
            return (*result, ae[..., None], av)
        return result


def test_generic_heat_uses_same_force_evaluation_and_virial_orientation():
    obj = engine()
    obj.heat = True
    obj.model = AtomicModel()
    q = np.zeros((1, 2, 3))
    v = np.array([[[0.01, 0.02, 0], [0.03, 0.04, 0]]])
    masses = np.array([1.0, 2.0])
    cells = np.eye(3)[None, :, :] * 20
    result = obj.run(q, v, masses, cells, 1.0, 2, stride=2)
    assert obj.model.calls == [False, False, True]
    kinetic = 0.5 * _KINETIC * masses[None, :] * (v * v).sum(axis=-1)
    expected = ((kinetic + np.array([[1.0, 2.0]]))[..., None] * v).sum(axis=1)
    np.testing.assert_allclose(result["convective"][:, 0], expected)
    np.testing.assert_allclose(result["potential"][:, 0], [[0.0, 0.07, 0.0]])


@pytest.mark.parametrize("bad", ["shape", "sum", "nan", "extra"])
def test_generic_heat_rejects_invalid_atomic_output(bad):
    obj = engine()
    obj.heat = True
    obj.model = AtomicModel(bad)
    with pytest.raises(ValueError):
        obj.run(
            np.zeros((1, 2, 3)),
            np.zeros((1, 2, 3)),
            [1, 2],
            np.eye(3)[None, :, :] * 20,
            1.0,
            1,
        )


def test_generic_heat_rejects_spin_and_explicit_long_range():
    class Model:
        has_spin = False

        def get_ntypes_spin(self):
            return 0

        def get_dim_fparam(self):
            return 0

        def get_dim_aparam(self):
            return 0

        def get_model_def_script(self):
            return {"model": {"long_range": {"type": "ewald"}}}

    obj = engine()
    obj.model = Model()
    with pytest.raises(ValueError, match="short-range"):
        obj._check_generic_heat_model()
    obj.model.has_spin = True
    with pytest.raises(ValueError, match="spin"):
        obj._check_generic_heat_model()

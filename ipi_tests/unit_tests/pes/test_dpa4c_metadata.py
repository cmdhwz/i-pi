"""CPU-only checks for the compact DPA4C metadata contract."""

import json
import zipfile
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from ipi.pes.dp_tools.canonical import DPA4C


@pytest.fixture
def metadata():
    return {
        "lower_input_kind": "dpa_canonical",
        "canonical_evaluator": "dpa4c",
        "graph_edge_dtype": "float32",
        "canonical_index_dtype": "auto",
        "canonical_index_storage": "byte_words",
        "dim_fparam": 0,
        "dim_aparam": 0,
        "dim_chg_spin": 0,
        "type_map": ["O"],
        "rcut": 6,
        "output_keys": ["energy", "force", "virial"],
        "canonical_requires_source_csr": False,
    }


def archive(path, metadata):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("model/extra/metadata.json", json.dumps(metadata))


@pytest.mark.parametrize(
    "changes",
    [
        {"topologies": []},
        {"pair_exclude_types": [[0, 0]]},
        {"dim_fparam": 1},
        {"lower_input_kind": "graph"},
        {"canonical_requires_reciprocal": True},
        {"output_keys": ["energy", "force", "atom_virial"]},
    ],
)
def test_reject_unsupported_metadata(tmp_path, metadata, changes):
    metadata.update(changes)
    model = tmp_path / "model.pt2"
    archive(model, metadata)
    with pytest.raises(ValueError):
        DPA4C(model, ["O"])


def test_source_csr_requires_boolean(tmp_path, metadata):
    metadata["canonical_requires_source_csr"] = "false"
    model = tmp_path / "model.pt2"
    archive(model, metadata)
    with pytest.raises(TypeError, match="must be a boolean"):
        DPA4C(model, ["O"])


@pytest.mark.parametrize("source_csr", [False, True])
def test_source_csr_dispatch(tmp_path, metadata, source_csr):
    metadata["canonical_requires_source_csr"] = source_csr
    model = tmp_path / "model.pt2"
    archive(model, metadata)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.ops.load_library"),
        patch("torch._inductor.aoti_load_package", return_value=None),
        patch("ipi.pes.dp_tools.canonical.Neighbors") as neighbors,
    ):
        DPA4C(model, ["O"], "fake.so")
    assert neighbors.call_args.kwargs["source_csr"] is source_csr


@pytest.mark.parametrize("same_library", [False, True])
def test_registered_operators_are_not_loaded_twice(tmp_path, metadata, same_library):
    model = tmp_path / "model.pt2"
    archive(model, metadata)
    loaded = tmp_path / "loaded.so"
    requested = loaded if same_library else tmp_path / "other.so"
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch.object(torch.ops.deepmd, "enable_mpi", object(), create=True),
        patch.object(torch.ops, "loaded_libraries", {str(loaded)}),
        patch("torch.ops.load_library") as load,
        patch("torch._inductor.aoti_load_package", return_value=None),
        patch("ipi.pes.dp_tools.canonical.Neighbors"),
    ):
        if same_library:
            DPA4C(model, ["O"], requested)
        else:
            with pytest.raises(RuntimeError, match="already registered"):
                DPA4C(model, ["O"], requested)
        load.assert_not_called()


def test_single_frame_graph_selection_and_neighbor_rebuild():
    import numpy as np

    model = DPA4C.__new__(DPA4C)
    model.types = [0]
    model.device = torch.device("cpu")
    model._batch = 1
    model._graph_enabled = True
    model._eval_graph = None
    model._eval_graph_owner = None

    class Neighbors:
        _orthogonal = None
        prepared = 0

        def prepare(self, coords, cells):
            assert not torch.is_inference_mode_enabled()
            self.prepared += 1
            self._orthogonal = object() if cells[0, 0, 0] > 1 else None

        def evaluate_prepared(self, coords):
            assert not torch.is_inference_mode_enabled()

    model.neighbors = Neighbors()
    owners = []

    def replay(coords, atoms):
        owners.append(model.neighbors._orthogonal)
        return np.full((len(coords), atoms * 3 + 10), coords[0, 0, 0])

    model._eval_replay = replay
    model._pack = lambda graph, batch, atoms: torch.zeros((batch, atoms * 3 + 10))
    coords = np.array([[[2.0, 0.0, 0.0]]])
    energy, force, virial = model.eval(coords, np.eye(3)[None] * 2)
    assert energy[0] == 2.0
    assert force.shape == (1, 1, 3)
    assert virial.shape == (1, 3, 3)
    model.eval(coords + 1, np.eye(3)[None] * 3)
    assert len(owners) == 2 and owners[0] is not owners[1]
    energy, _, _ = model.eval(coords, np.eye(3)[None])
    assert energy[0] == 0.0
    assert len(owners) == 2
    assert model.neighbors.prepared == 3
    model._eval_graph = object()
    model._eval_graph_owner = object()
    energy, force, virial = model.eval(
        np.repeat(coords, 2, axis=0), np.repeat((np.eye(3) * 2)[None], 2, axis=0)
    )
    assert energy.shape == (2,)
    assert force.shape == (2, 1, 3)
    assert virial.shape == (2, 3, 3)
    assert model._eval_graph is None and model._eval_graph_owner is None
    assert len(owners) == 3


def test_shared_output_pack_handles_atomic_reductions():
    model = DPA4C.__new__(DPA4C)
    model.keys = []
    model.source_csr = True
    model.atype = torch.zeros(4, dtype=torch.int64)
    model.count = torch.tensor([2, 2])
    model.runner = lambda *args: {
        "atom_energy": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "force": torch.arange(12).reshape(4, 3),
        "atom_virial": torch.ones((4, 3, 3)),
    }
    graph = (torch.zeros(2, dtype=torch.uint32), None, None, None, None)
    packed = model._pack(graph, 2, 2)
    torch.testing.assert_close(
        packed[:, 0], torch.tensor([3.0, 7.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        packed[:, -9:], torch.full((2, 9), 2.0, dtype=torch.float64)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_replay_cache_reuses_graph_and_recaptures_for_new_neighbors():
    from types import SimpleNamespace

    import numpy as np

    model = DPA4C.__new__(DPA4C)
    model.device = torch.device("cuda", torch.cuda.current_device())
    model._clear_graph()
    model.neighbors = SimpleNamespace(
        _orthogonal=object(), _rebuild_x=None, device_graph=lambda x: x
    )
    model._pack = lambda x, batch, atoms: torch.cat(
        (
            x.reshape(batch, atoms, 3)[:, 0, :1],
            torch.zeros((batch, atoms * 3 + 9), dtype=x.dtype, device=x.device),
        ),
        dim=1,
    )
    coords = np.array([[[1.0, 0, 0]], [[2.0, 0, 0]]])
    first = model._eval_replay(coords, 1)
    saved_graph = model._eval_graph
    second = model._eval_replay(coords + 3, 1)
    assert model._eval_graph is saved_graph
    np.testing.assert_array_equal(first[:, 0], [1, 2])
    np.testing.assert_array_equal(second[:, 0], [4, 5])
    model.neighbors._orthogonal = object()
    third = model._eval_replay(coords + 6, 1)
    assert model._eval_graph is not saved_graph
    np.testing.assert_array_equal(third[:, 0], [7, 8])
    np.testing.assert_array_equal(first[:, 0], [1, 2])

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

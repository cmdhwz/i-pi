"""Batched, short-range DPA4C compact canonical inference on CUDA."""

import inspect
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from ipi.pes.deepmd import _HARTREE
from ipi.utils.units import unit_to_user

from .neighbors import Neighbors


def _load_package(loader, model, device):
    try:
        parameters = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        parameters = {}
    options = {}
    if "run_single_threaded" in parameters:
        options["run_single_threaded"] = True
    if "device_index" in parameters:
        options["device_index"] = device.index
    return loader(str(model), **options), "run_single_threaded" in parameters


def reduce_heat_current(velocity, masses, atom_energy, atom_virial, velocity_au):
    """Reduce atomic terms on device; velocity is in Å/fs, mass in atomic units."""
    batch, atoms, _ = velocity.shape
    kinetic = 0.5 * masses[None, :] * (velocity_au * velocity_au).sum(dim=-1) * _HARTREE
    convective = (
        (kinetic + atom_energy.reshape(batch, atoms).to(torch.float64))[..., None]
        * velocity
    ).sum(dim=1)
    # With x = R_src(j) - R_dst(i), DeePMD assigns -dU_i/dx ⊗ x to
    # atom j. Contract its first index with v_j before summing over j.
    potential = torch.einsum(
        "bni,bnij->bj",
        velocity,
        atom_virial.reshape(batch, atoms, 3, 3).to(torch.float64),
    )
    return torch.stack((convective, potential), dim=1)


class DPA4C:
    def __init__(
        self,
        model,
        symbols,
        op_library=None,
        *,
        skin=None,
        rebuild_fraction=1.0,
        compact="auto",
        build="auto",
    ):
        with zipfile.ZipFile(model) as archive:
            names = [
                name
                for name in archive.namelist()
                if name.endswith("/extra/metadata.json")
            ]
            if len(names) != 1:
                raise ValueError("PT2 archive must contain one metadata.json")
            metadata = json.loads(archive.read(names[0]))

        expected = {
            "lower_input_kind": "dpa_canonical",
            "canonical_evaluator": "dpa4c",
            "graph_edge_dtype": "float32",
            "canonical_index_dtype": "auto",
            "canonical_index_storage": "byte_words",
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(
                    f"Unsupported PT2 metadata {key}: {metadata.get(key)!r}"
                )
        for key in ("dim_fparam", "dim_aparam", "dim_chg_spin"):
            if metadata.get(key, 0) != 0:
                raise ValueError(f"Unsupported model parameter {key}")
        if (
            "topologies" in metadata
            or metadata.get("pair_exclude_types")
            or metadata.get("is_spin")
            or metadata.get("has_message_passing")
            or metadata.get("canonical_requires_reciprocal")
        ):
            raise ValueError(
                "Model requires unsupported long-range, exclusion, spin, or graph features"
            )
        source_csr = metadata.get("canonical_requires_source_csr", True)
        if not isinstance(source_csr, bool):
            raise TypeError("canonical_requires_source_csr must be a boolean")
        keys = metadata.get("output_keys", [])
        if (
            "force" not in keys
            or not {"energy", "atom_energy"}.intersection(keys)
            or not {"virial", "atom_virial"}.intersection(keys)
        ):
            raise ValueError("Model must provide force and energy/virial outputs")
        if not source_csr and "virial" not in keys:
            raise ValueError("Model without source CSR must provide total virial")
        types = metadata["type_map"]
        try:
            self.types = [types.index(symbol) for symbol in symbols]
        except ValueError as exc:
            raise ValueError(
                "An atom symbol is absent from the model type map"
            ) from exc
        if not self.types:
            raise ValueError("At least one atom is required")
        if not torch.cuda.is_available():
            raise RuntimeError("DPA4C requires CUDA")
        self.device = torch.device("cuda", torch.cuda.current_device())
        if op_library is not None:
            library = Path(op_library).resolve()
            if hasattr(torch.ops.deepmd, "enable_mpi"):
                loaded = {Path(path).resolve() for path in torch.ops.loaded_libraries}
                if library not in loaded:
                    raise RuntimeError(
                        "DeePMD operators are already registered from another or "
                        "unknown library; refusing duplicate registration"
                    )
            else:
                torch.ops.load_library(str(library))
        elif not hasattr(torch.ops.deepmd, "enable_mpi"):
            try:
                from deepmd.pt import cxx_op
            except ImportError as exc:
                raise RuntimeError(
                    "DeePMD operators unavailable; specify op_library"
                ) from exc
            if not cxx_op.ENABLE_CUSTOMIZED_OP:
                raise RuntimeError("DeePMD operators unavailable; specify op_library")
        self.runner, self._graph_enabled = _load_package(
            torch._inductor.aoti_load_package, model, self.device
        )
        self._clear_graph()
        self.keys = keys
        self.source_csr = source_csr
        self._heat_supported = (
            metadata.get("do_atomic_virial") is True
            and "atom_energy" in keys
            and "atom_virial" in keys
        )
        self._heat_enabled = False
        self.sample_heat = False
        self._overlap_callback = None
        self._heat_data = None
        self._heat_masses = None
        self._heat_masses_device = None
        self._neighbor_options = {}
        for key, value, default in (
            ("skin", skin, None),
            ("rebuild_fraction", rebuild_fraction, 1.0),
            ("compact", compact, "auto"),
            ("build", build, "auto"),
        ):
            if value != default:
                self._neighbor_options[key] = value
        self.neighbors = Neighbors(
            float(metadata["rcut"]),
            self.device,
            source_csr=source_csr,
            **self._neighbor_options,
        )
        self._batch = None

    def enable_heat_current(self):
        """Enable atomic-output sampling before the first evaluation."""
        if self._batch is not None:
            raise RuntimeError("Enable heat current before the first evaluation")
        if not self._heat_supported:
            raise ValueError("Model must export atomic energy and atomic virial")
        if not self._heat_enabled:
            self.neighbors = Neighbors(
                self.neighbors.rcut,
                self.device,
                source_csr=self.source_csr,
                heat_current=True,
                **getattr(self, "_neighbor_options", {}),
            )
            self._heat_enabled = True

    def heat_current(self, velocity, masses):
        """Return convective and potential currents in eV Å/fs for each frame."""
        if self._heat_data is None:
            raise RuntimeError(
                "No atomic heat-current data was sampled on the last eval"
            )
        atom_energy, atom_virial = self._heat_data
        batch, atoms = self._batch, len(self.types)
        velocity = np.asarray(velocity, dtype=np.float64)
        masses = np.asarray(masses, dtype=np.float64)
        if velocity.shape != (batch, atoms, 3) or not np.isfinite(velocity).all():
            raise ValueError("velocity must be finite with shape [frames, atoms, 3]")
        if (
            masses.shape != (atoms,)
            or not np.isfinite(masses).all()
            or np.any(masses <= 0)
        ):
            raise ValueError("masses must be positive finite values with shape [atoms]")
        velocity = np.ascontiguousarray(velocity)
        masses = np.ascontiguousarray(masses)
        with torch.cuda.device(self.device), torch.inference_mode():
            if self._heat_masses is None or not np.array_equal(
                masses, self._heat_masses
            ):
                self._heat_masses = masses.copy()
                self._heat_masses_device = torch.as_tensor(masses, device=self.device)
            v = torch.as_tensor(velocity, device=self.device)
            v_user = v * (unit_to_user("velocity", "m/s", 1.0) * 1e-5)
            result = (
                reduce_heat_current(
                    v_user, self._heat_masses_device, atom_energy, atom_virial, v
                )
                .cpu()
                .numpy()
            )
        if not np.isfinite(result).all():
            raise ValueError("Non-finite heat current")
        return result

    def _clear_graph(self):
        self._eval_graphs = {}
        self._eval_graph = None
        self._eval_graph_owner = None
        self._eval_graph_input = None
        self._eval_graph_device_input = None
        self._eval_graph_output = None
        self._eval_graph_stream = None

    def _pack(self, graph, batch, atoms, *, atomic_only=False, energy_force_only=False):
        source, vectors, dest_rows, source_rows, source_order = graph
        values = self.runner(
            self.atype,
            self.count,
            self.count,
            source.view(torch.uint8).reshape(-1, 4),
            vectors,
            dest_rows,
            source_rows,
            source_order,
        )
        output = values if isinstance(values, dict) else dict(zip(self.keys, values))
        if getattr(self, "_heat_enabled", False) and self.sample_heat:
            atomic_energy = output["atom_energy"]
            atomic_virial = output["atom_virial"]
            if (
                atomic_energy.numel() != batch * atoms
                or atomic_virial.numel() != batch * atoms * 9
            ):
                raise ValueError(
                    "Model returned incompatible atomic energy or virial shape"
                )
            self._heat_data = (atomic_energy, atomic_virial)
        if atomic_only:
            return None
        energy = output.get("energy")
        if energy is None or energy.numel() != batch:
            energy = (
                output["atom_energy"].reshape(batch, atoms).to(torch.float64).sum(dim=1)
            )
        else:
            energy = energy.reshape(batch).to(torch.float64)
        force = output["force"].reshape(batch, atoms, 3).to(torch.float64)
        if energy_force_only:
            return energy, force
        virial = output.get("virial")
        if virial is None or virial.numel() != batch * 9:
            if not self.source_csr:
                raise ValueError("Model did not return a total virial per frame")
            virial = (
                output["atom_virial"]
                .reshape(batch, atoms, 9)
                .to(torch.float64)
                .sum(dim=1)
            )
        else:
            virial = virial.reshape(batch, 9).to(torch.float64)
        return torch.cat((energy[:, None], force.reshape(batch, -1), virial), dim=1)

    def _eval_replay(self, coords, atoms):
        batch = len(coords)
        owner = self.neighbors._orthogonal
        self.neighbors._rebuild_x = None
        current = torch.cuda.current_stream(self.device)
        if self._eval_graph_owner is not owner:
            self._clear_graph()
            self._eval_graph_owner = owner
        sampled = getattr(self, "_heat_enabled", False) and self.sample_heat
        cached = self._eval_graphs.get(sampled)
        if cached is None:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            host_input = torch.empty(
                (batch * atoms, 3), dtype=torch.float64, pin_memory=True
            )
            host_output = torch.empty(
                (batch, atoms * 3 + 10), dtype=torch.float64, pin_memory=True
            )
            host_input.numpy()[:] = coords.reshape(-1, 3)
            with (
                torch.cuda.device(self.device),
                torch.cuda.stream(stream),
                torch.inference_mode(),
            ):
                device_input = torch.empty(
                    (batch * atoms, 3), dtype=torch.float64, device=self.device
                )

                def evaluate():
                    device_input.copy_(host_input, non_blocking=True)
                    packed = self._pack(
                        self.neighbors.device_graph(device_input), batch, atoms
                    )
                    host_output.copy_(packed, non_blocking=True)

                evaluate()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    evaluate()
                finally:
                    graph.capture_end()
            cached = (
                graph,
                host_input,
                device_input,
                host_output,
                stream,
                self._heat_data if sampled else None,
            )
            self._eval_graphs[sampled] = cached
        else:
            graph, host_input, device_input, host_output, stream, _ = cached
            stream.wait_stream(current)
            host_input.numpy()[:] = coords.reshape(-1, 3)
        graph, host_input, device_input, host_output, stream, atomic = cached
        self._eval_graph = graph
        self._eval_graph_input = host_input
        self._eval_graph_device_input = device_input
        self._eval_graph_output = host_output
        self._eval_graph_stream = stream
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            graph.replay()
        callback = getattr(self, "_overlap_callback", None)
        self._overlap_callback = None
        try:
            if callback is not None:
                callback(batch, atoms)
        finally:
            stream.synchronize()
        self._heat_data = atomic if sampled else None
        return host_output.numpy().copy()

    def _set_batch(self, batch, atoms):
        if self._batch != batch:
            self._clear_graph()
            self.atype = torch.tensor(
                self.types * batch, dtype=torch.int64, device=self.device
            )
            self.count = torch.full(
                (batch,), atoms, dtype=torch.int64, device=self.device
            )
            self._batch = batch

    def centroid_heat(self, coords, cells, velocity, masses):
        """Evaluate only the heat current of one centroid configuration."""
        self._heat_data = None
        if not self._heat_enabled or not self.sample_heat:
            raise RuntimeError(
                "Enable heat current and sampling before centroid evaluation"
            )
        coords = np.asarray(coords, dtype=np.float64)
        cells = np.asarray(cells, dtype=np.float64)
        atoms = len(self.types)
        if coords.shape != (1, atoms, 3) or cells.shape != (1, 3, 3):
            raise ValueError(
                "centroid coords and cells must have shapes [1,N,3] and [1,3,3]"
            )
        self._set_batch(1, atoms)
        self.neighbors.sample_heat = True
        self.neighbors.prepare(coords, cells)
        graph = self.neighbors.evaluate_prepared(coords)
        with torch.inference_mode():
            self._pack(graph, 1, atoms, atomic_only=True)
        return self.heat_current(velocity, masses)

    def eval(self, coords, cells):
        self._heat_data = None
        if getattr(self, "sample_heat", False) and not getattr(
            self, "_heat_enabled", False
        ):
            raise RuntimeError("Enable heat current before sampling")
        coords = np.asarray(coords, dtype=np.float64)
        cells = np.asarray(cells, dtype=np.float64)
        if coords.ndim != 3 or coords.shape[1:] != (len(self.types), 3):
            raise ValueError("coords must have shape [frames, atoms, 3]")
        batch, atoms = coords.shape[:2]
        if batch == 0 or cells.shape != (batch, 3, 3):
            raise ValueError("cells must have shape [frames, 3, 3]")
        self._set_batch(batch, atoms)
        if getattr(self, "_heat_enabled", False):
            self.neighbors.sample_heat = bool(self.sample_heat)
        self.neighbors.prepare(coords, cells)
        try:
            if self._graph_enabled and self.neighbors._orthogonal is not None:
                packed = self._eval_replay(coords, atoms)
            else:
                self._clear_graph()
                graph = self.neighbors.evaluate_prepared(coords)
                with torch.inference_mode():
                    packed = self._pack(graph, batch, atoms).cpu().numpy()
        except Exception:
            self._heat_data = None
            raise
        return (
            packed[:, 0],
            packed[:, 1 : 1 + 3 * atoms].reshape(batch, atoms, 3),
            packed[:, 1 + 3 * atoms :].reshape(batch, 3, 3),
        )

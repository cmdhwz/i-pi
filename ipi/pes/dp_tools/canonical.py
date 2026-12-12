"""Batched, short-range DPA4C compact canonical inference on CUDA."""

import inspect
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from .neighbors import Neighbors


class DPA4C:
    def __init__(self, model, symbols, op_library=None):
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
        loader = torch._inductor.aoti_load_package
        try:
            graph_enabled = (
                "run_single_threaded" in inspect.signature(loader).parameters
            )
        except (TypeError, ValueError):
            graph_enabled = False
        self.runner = (
            loader(str(model), run_single_threaded=True)
            if graph_enabled
            else loader(str(model))
        )
        self._graph_enabled = graph_enabled
        self._clear_graph()
        self.keys = keys
        self.source_csr = source_csr
        self.neighbors = Neighbors(
            float(metadata["rcut"]), self.device, source_csr=source_csr
        )
        self._batch = None

    def _clear_graph(self):
        self._eval_graph = None
        self._eval_graph_owner = None
        self._eval_graph_input = None
        self._eval_graph_device_input = None
        self._eval_graph_output = None
        self._eval_graph_stream = None

    def _pack(self, graph, batch, atoms):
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
        energy = output.get("energy")
        if energy is None or energy.numel() != batch:
            energy = (
                output["atom_energy"].reshape(batch, atoms).to(torch.float64).sum(dim=1)
            )
        else:
            energy = energy.reshape(batch).to(torch.float64)
        force = output["force"].reshape(batch, atoms, 3).to(torch.float64)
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
            self._eval_graph = graph
            self._eval_graph_owner = owner
            self._eval_graph_input = host_input
            self._eval_graph_device_input = device_input
            self._eval_graph_output = host_output
            self._eval_graph_stream = stream
        else:
            stream = self._eval_graph_stream
            stream.wait_stream(current)
            self._eval_graph_input.numpy()[:] = coords.reshape(-1, 3)
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            self._eval_graph.replay()
        stream.synchronize()
        return self._eval_graph_output.numpy().copy()

    def eval(self, coords, cells):
        coords = np.asarray(coords, dtype=np.float64)
        cells = np.asarray(cells, dtype=np.float64)
        if coords.ndim != 3 or coords.shape[1:] != (len(self.types), 3):
            raise ValueError("coords must have shape [frames, atoms, 3]")
        batch, atoms = coords.shape[:2]
        if batch == 0 or cells.shape != (batch, 3, 3):
            raise ValueError("cells must have shape [frames, 3, 3]")
        if self._batch != batch:
            self._clear_graph()
            self.atype = torch.tensor(
                self.types * batch, dtype=torch.int64, device=self.device
            )
            self.count = torch.full(
                (batch,), atoms, dtype=torch.int64, device=self.device
            )
            self._batch = batch
        self.neighbors.prepare(coords, cells)
        if self._graph_enabled and self.neighbors._orthogonal is not None:
            packed = self._eval_replay(coords, atoms)
        else:
            self._clear_graph()
            graph = self.neighbors.evaluate_prepared(coords)
            with torch.inference_mode():
                packed = self._pack(graph, batch, atoms).cpu().numpy()
        return (
            packed[:, 0],
            packed[:, 1 : 1 + 3 * atoms].reshape(batch, atoms, 3),
            packed[:, 1 + 3 * atoms :].reshape(batch, 3, 3),
        )

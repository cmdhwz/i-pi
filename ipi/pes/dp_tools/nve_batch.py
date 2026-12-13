"""Independent, batched velocity-Verlet trajectories in DeePMD units."""

import json
import os
import warnings
from pathlib import Path

import numpy as np

from ipi.pes.deepmd import _HARTREE
from ipi.utils.units import Constants, unit_to_internal, unit_to_user

_V_AU = unit_to_user("velocity", "m/s", 1.0) * 1e-5
_KINETIC = Constants.amu * _HARTREE / _V_AU**2
_KB = unit_to_internal("temperature", "kelvin", 1.0) * _HARTREE


class BatchNVE:
    """Run independent lanes; generic heat requires a short-range energy model.

    Generic atomic virials must use DeePMD's per-atom force-displacement
    attribution and tensor orientation. Long-range and spin models are excluded.
    """

    def __init__(
        self,
        model,
        symbols,
        backend="dpa4c",
        op_library=None,
        heat=False,
        graph=True,
        skin=None,
    ):
        self.symbols = tuple(symbols)
        if not self.symbols:
            raise ValueError("at least one atom is required")
        self.backend, self.heat, self.graph = backend, bool(heat), bool(graph)
        if skin is not None and (not np.isfinite(skin) or skin <= 0):
            raise ValueError("skin must be positive and finite")
        if skin is not None and backend != "dpa4c":
            raise ValueError("skin is only supported by the dpa4c backend")
        self.skin = skin
        self._resident_stream = None
        self._graph_pool_owners = {}
        if backend == "dpa4c":
            from .canonical import DPA4C

            options = {} if skin is None else {"skin": skin}
            self.model = DPA4C(model, self.symbols, op_library, **options)
            if not self.graph:
                self.model._graph_enabled = False
            if self.heat:
                self.model.enable_heat_current()
        elif backend == "deepmd":
            if op_library is not None:
                import torch

                library = Path(op_library).resolve()
                loaded = {Path(path).resolve() for path in torch.ops.loaded_libraries}
                if library not in loaded:
                    if hasattr(torch.ops.deepmd, "enable_mpi"):
                        raise RuntimeError(
                            "DeePMD operators are already registered from another or "
                            "unknown library; refusing duplicate registration"
                        )
                    torch.ops.load_library(str(library))
            from deepmd.infer import DeepPot

            self.model = DeepPot(model, auto_batch_size=False)
            if self.heat:
                self._check_generic_heat_model()
            types = self.model.get_type_map()
            self.atom_types = [types.index(symbol) for symbol in self.symbols]
        else:
            raise ValueError("backend must be 'dpa4c' or 'deepmd'")

    def _check_generic_heat_model(self):
        """Require a non-spin, short-range energy model for atomic heat current."""
        model = self.model
        if (
            getattr(model, "has_spin", False)
            or getattr(model, "get_ntypes_spin", lambda: 0)()
        ):
            raise ValueError("generic heat current does not support spin models")
        if model.get_dim_fparam() or model.get_dim_aparam():
            raise ValueError("generic heat current does not support model parameters")
        try:
            definition = model.get_model_def_script()
            if isinstance(definition, str):
                definition = json.loads(definition)
        except (AttributeError, ValueError, NotImplementedError):
            definition = {}

        def unsupported(value):
            if isinstance(value, dict):
                return any(
                    (key == "long_range" and item is not None)
                    or (key == "type" and item in ("dplr", "ewald", "coulomb"))
                    or unsupported(item)
                    for key, item in value.items()
                )
            if isinstance(value, list):
                return any(unsupported(item) for item in value)
            return False

        if unsupported(definition):
            raise ValueError("generic heat current requires a short-range model")

    def run(self, q, v, masses, cells, dt_fs, steps, stride=1, remove_com=False):
        q, v, masses, cells = (
            np.array(x, dtype=np.float64, copy=True, order="C")
            for x in (q, v, masses, cells)
        )
        n = len(self.symbols)
        if q.ndim != 3 or q.shape[1:] != (n, 3) or not len(q):
            raise ValueError("q must have shape [B,N,3]")
        b = len(q)
        if v.shape != q.shape or masses.shape != (n,) or cells.shape != (b, 3, 3):
            raise ValueError("invalid velocity, mass or cell shape")
        if (
            not all(np.isfinite(x).all() for x in (q, v, masses, cells))
            or np.any(masses <= 0)
            or np.any(np.linalg.det(cells) <= 0)
        ):
            raise ValueError(
                "inputs must be finite with positive masses and cell volume"
            )
        if (
            not np.isfinite(dt_fs)
            or dt_fs <= 0
            or isinstance(steps, bool)
            or not isinstance(steps, (int, np.integer))
            or steps < 1
            or isinstance(stride, bool)
            or not isinstance(stride, (int, np.integer))
            or stride < 1
        ):
            raise ValueError("dt_fs, steps and stride must be positive")
        if self.heat and stride > steps:
            raise ValueError("heat current requires at least one sampled step")
        dof = 3 * n - (3 if remove_com else 0)
        if dof <= 0:
            raise ValueError(
                "no degrees of freedom after removing center-of-mass motion"
            )
        if remove_com:
            v -= (v * masses[None, :, None]).sum(axis=1)[:, None, :] / masses.sum()
        try:
            if self.backend == "dpa4c":
                result = self._resident(q, v, masses, cells, dt_fs, steps, stride, dof)
                if result is not None:
                    return result
            return self._regular(q, v, masses, cells, dt_fs, steps, stride, dof)
        finally:
            if self.backend == "dpa4c":
                self.model._heat_data = None
                self.model.sample_heat = False

    def _regular(self, q, v, masses, cells, dt, steps, stride, dof):
        b, n, _ = q.shape

        def evaluate(sample):
            if self.backend == "dpa4c":
                self.model.sample_heat = sample and self.heat
                energy, force, _ = self.model.eval(q, cells)
                atomic = None
            else:
                sampled = sample and self.heat
                output = self.model.eval(q, cells, self.atom_types, atomic=sampled)
                if len(output) != (5 if sampled else 3):
                    raise ValueError("unexpected DeePMD outputs")
                energy, force, virial = output[:3]
                atomic = None
                if sampled:
                    atom_energy, atom_virial = (np.asarray(x) for x in output[3:])
                    virial = np.asarray(virial)
                    if (
                        atom_energy.shape not in ((b, n), (b, n, 1))
                        or atom_virial.shape not in ((b, n, 9), (b, n, 3, 3))
                        or virial.shape not in ((b, 9), (b, 3, 3))
                    ):
                        raise ValueError("unexpected atomic energy or virial shapes")
                    atom_energy = atom_energy.reshape(b, n).astype(np.float64)
                    atom_virial = atom_virial.reshape(b, n, 3, 3).astype(np.float64)
                    virial = virial.reshape(b, 3, 3).astype(np.float64)
                    if not all(
                        np.isfinite(x).all() for x in (atom_energy, atom_virial, virial)
                    ):
                        raise ValueError("non-finite atomic model output")
                    energy_sum = atom_energy.sum(axis=1)
                    virial_sum = atom_virial.sum(axis=1)
                    if np.any(
                        np.abs(energy_sum - np.asarray(energy).reshape(b))
                        > 1e-6 + 1e-5 * np.abs(atom_energy).sum(axis=1)
                    ) or np.any(
                        np.abs(virial_sum - virial)
                        > 1e-6 + 1e-5 * np.abs(atom_virial).sum(axis=1)
                    ):
                        raise ValueError(
                            "atomic energy or virial does not sum to total"
                        )
                    atomic = atom_energy, atom_virial
            energy, force = (
                np.asarray(energy, dtype=np.float64),
                np.asarray(force, dtype=np.float64),
            )
            if energy.shape not in ((b,), (b, 1)) or force.shape not in (
                (b, n, 3),
                (b, n * 3),
            ):
                raise ValueError("unexpected DeePMD output shapes")
            if not np.isfinite(energy).all() or not np.isfinite(force).all():
                raise ValueError("non-finite model output")
            return energy.reshape(b), force.reshape(b, n, 3), atomic

        energy, force, _ = evaluate(False)
        kinetic = lambda: (
            0.5 * _KINETIC * (masses[None, :, None] * v**2).sum(axis=(1, 2))
        )
        initial = energy + kinetic()
        temp = np.zeros(b, dtype=np.float64)
        currents = np.empty((b, steps // stride, 2, 3)) if self.heat else None
        half_kick = (0.5 * dt / (masses * _KINETIC))[None, :, None]
        mass_au = masses * Constants.amu
        for step in range(1, steps + 1):
            v += force * half_kick
            q += dt * v
            sample = step % stride == 0
            energy, force, atomic = evaluate(sample)
            v += force * half_kick
            if not self.heat or sample:
                temp += 2 * kinetic() / (dof * _KB)
            if sample and self.heat:
                # With x_ij = R_src(j) - R_dst(i), DeePMD assigns
                # W_j = -sum_i(dU_i/dx_ij ⊗ x_ij) to atom j. The
                # convective and potential terms are (K_j + U_j)v_j and
                # v_j^T W_j, summed in eV Å/fs.
                if self.backend == "dpa4c":
                    current = self.model.heat_current(v / _V_AU, mass_au)
                else:
                    atom_energy, atom_virial = atomic
                    atom_kinetic = (
                        0.5 * _KINETIC * masses[None, :] * (v * v).sum(axis=-1)
                    )
                    convective = ((atom_kinetic + atom_energy)[..., None] * v).sum(
                        axis=1
                    )
                    potential = np.einsum("bni,bnij->bj", v, atom_virial)
                    current = np.stack((convective, potential), axis=1)
                currents[:, step // stride - 1] = current
        count = steps // stride if self.heat else steps
        result = {
            "positions": q,
            "velocities": v,
            "energy_initial_eV": initial,
            "energy_final_eV": energy + kinetic(),
            "temperature_K": temp / count,
        }
        if self.heat:
            result.update(convective=currents[:, :, 0], potential=currents[:, :, 1])
        if not all(np.isfinite(value).all() for value in result.values()):
            raise ValueError("non-finite trajectory or heat current")
        return result

    def _resident(self, q, v, masses, cells, dt, steps, stride, dof):
        import torch

        try:
            from .resident_neighbors import ResidentNeighbors
            from .triton_current import reduce_heat_current_fused
            from .triton_neighbors import estimate_width
        except ImportError as exc:
            if exc.name == "triton" or (exc.name and exc.name.startswith("triton.")):
                return None
            raise

        model = self.model
        if model.source_csr:
            return None
        rcut = model.neighbors.rcut
        requested_skin = getattr(self, "skin", None)
        skin = 0.2 * rcut if requested_skin is None else requested_skin
        diagonal = np.zeros_like(cells)
        diagonal[:, range(3), range(3)] = cells[:, range(3), range(3)]
        lengths = cells[:, range(3), range(3)]
        if (
            requested_skin is None
            and np.array_equal(cells, diagonal)
            and np.all(lengths > 2.1 * rcut)
            and estimate_width(len(self.symbols), cells, rcut + skin) > 256
            and estimate_width(len(self.symbols), cells, 1.05 * rcut) <= 256
        ):
            skin = 0.05 * rcut
        if (
            not np.array_equal(cells, diagonal)
            or len(self.symbols) > 4096
            or np.any(lengths <= 2 * (rcut + skin) * (1 + 2**-12))
            or np.any(lengths > 128 * (rcut + skin))
        ):
            return None
        b, n, _ = q.shape
        caller = torch.cuda.current_stream(model.device)
        if self._resident_stream is None:
            self._resident_stream = torch.cuda.Stream(device=model.device)
        stream = self._resident_stream
        stream.wait_stream(caller)
        with (
            torch.cuda.device(model.device),
            torch.inference_mode(),
            torch.cuda.stream(stream),
        ):
            x = torch.as_tensor(q, device=model.device).clone()
            vel = torch.as_tensor(v, device=model.device).clone()
            mass = torch.as_tensor(masses, device=model.device)
            half_kick = (0.5 * dt / (mass * _KINETIC))[None, :, None]
            force_gather = (
                os.environ.get("DP_IPI_FORCE_GATHER") == "1" and model._heat_supported
            )
            neighbors = ResidentNeighbors(
                x, cells, rcut, skin, heat=self.heat or force_gather
            )
            model._set_batch(b, n)

            def evaluate(sample):
                model.sample_heat = sample and self.heat
                return model._pack(
                    neighbors.graph(x, sample_source=model.sample_heat or force_gather),
                    b,
                    n,
                    energy_force_only=True,
                )

            def kinetic():
                return (
                    0.5
                    * _KINETIC
                    * (mass[None, :, None] * vel.square()).sum(dim=(1, 2))
                )

            energy, force = evaluate(False)
            energy, force = energy.clone(), force.clone()
            initial = energy + kinetic()
            temp = torch.zeros(b, dtype=torch.float64, device=model.device)
            currents = (
                torch.empty(
                    (b, steps // stride, 2, 3), dtype=torch.float64, device=model.device
                )
                if self.heat
                else None
            )

            def advance(sample, current=None):
                vel.add_(force * half_kick)
                x.add_(dt * vel)
                next_energy, next_force = evaluate(sample)
                energy.copy_(next_energy)
                force.copy_(next_force)
                vel.add_(force * half_kick)
                if not self.heat or sample:
                    temp.add_(2 * kinetic() / (dof * _KB))
                if sample and self.heat:
                    current.copy_(
                        reduce_heat_current_fused(vel, mass, *model._heat_data)
                    )

            graphs = {}
            use_graph = self.graph and getattr(model, "_graph_enabled", False)
            for step in range(1, steps + 1):
                sample = self.heat and step % stride == 0
                if sample in graphs:
                    graph, current = graphs[sample]
                    graph.replay()
                    if sample:
                        currents[:, step // stride - 1].copy_(current)
                else:
                    advance(sample, currents[:, step // stride - 1] if sample else None)
                    if use_graph and steps - step >= (stride if sample else 1):
                        current = (
                            torch.empty(
                                (b, 2, 3), dtype=torch.float64, device=model.device
                            )
                            if sample
                            else None
                        )
                        graph = torch.cuda.CUDAGraph()
                        owner = self._graph_pool_owners.get(sample)
                        # The previous batch has finished, so its pool can be reused.
                        pool = owner.pool() if owner is not None else None
                        try:
                            graph.capture_begin(
                                pool=pool, capture_error_mode="thread_local"
                            )
                            try:
                                advance(sample, current)
                            finally:
                                graph.capture_end()
                        except (RuntimeError, NotImplementedError) as exc:
                            warnings.warn(
                                f"CUDA graph capture unavailable; rerunning with batched evaluation: {exc}",
                                RuntimeWarning,
                            )
                            stream.synchronize()
                            return None
                        self._graph_pool_owners[sample] = graph
                        graphs[sample] = (graph, current)
                if step % 100 == 0 and bool(neighbors.overflow.any().item()):
                    warnings.warn(
                        "Resident neighbor overflow; rerunning the entire batch from its initial state",
                        RuntimeWarning,
                    )
                    return None
            if bool(neighbors.overflow.any().item()):
                warnings.warn(
                    "Resident neighbor overflow; rerunning the entire batch from its initial state",
                    RuntimeWarning,
                )
                return None
            final = energy + kinetic()
            count = steps // stride if self.heat else steps
            caller.wait_stream(stream)
            values = [
                x.cpu().numpy(),
                vel.cpu().numpy(),
                initial.cpu().numpy(),
                final.cpu().numpy(),
                (temp / count).cpu().numpy(),
            ]
            if not all(np.isfinite(value).all() for value in values):
                raise ValueError("non-finite trajectory")
            result = dict(
                zip(
                    (
                        "positions",
                        "velocities",
                        "energy_initial_eV",
                        "energy_final_eV",
                        "temperature_K",
                    ),
                    values,
                )
            )
            if self.heat:
                current = currents.cpu().numpy()
                if not np.isfinite(current).all():
                    raise ValueError("non-finite heat current")
                result.update(convective=current[:, :, 0], potential=current[:, :, 1])
            return result

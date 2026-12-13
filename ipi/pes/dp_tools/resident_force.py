"""Device-resident canonical DPA4C force for a contiguous group of beads."""

import os

import torch

from ipi.pes.deepmd import _BOHR, _HARTREE
from ipi.utils.units import unit_to_user


class ResidentForce:
    def __init__(self, model, cells, skin, *, graph=False):
        self.model, self.cells, self.skin = model, cells, skin
        # Exports without atomic virials discard the reverse indices.
        self.gather = os.getenv("DP_IPI_FORCE_GATHER") == "1" and model._heat_supported
        self.capture = graph
        if graph and not model._graph_enabled:
            raise ValueError("force capture requires a single-threaded PT2 loader")
        self.reset(None)

    def reset(self, q, width=None):
        self.graph = self.owner = self.input = self.output = None
        self.width = width
        if q is not None:
            self._prepare(q)

    def _prepare(self, q):
        from .resident_neighbors import ResidentNeighbors

        beads, atoms, _ = q.shape
        self.model._set_batch(beads, atoms)
        self.owner = ResidentNeighbors(
            (q * _BOHR).contiguous(),
            self.cells,
            self.model.neighbors.rcut,
            self.skin,
            self.width,
            heat=self.gather,
        )

    def _evaluate(self, q):
        x = (q * _BOHR).contiguous()
        graph = self.owner.graph(x, sample_source=self.gather)
        with torch.inference_mode():
            energy, force = self.model._pack(
                graph, q.shape[0], q.shape[1], energy_force_only=True
            )
        return energy / _HARTREE, force * (_BOHR / _HARTREE)

    def __call__(self, q):
        if self.owner is None:
            self._prepare(q)
        if not self.capture:
            return self._evaluate(q)
        if self.graph is None:
            # Only capture local work. NCCL and the integrator stay outside.
            caller = torch.cuda.current_stream(q.device)
            stream = torch.cuda.Stream(device=q.device)
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                self.input = q.contiguous().clone()
                expected = self._evaluate(self.input)
                self.graph = torch.cuda.CUDAGraph()
                self.graph.capture_begin(capture_error_mode="thread_local")
                try:
                    self.output = self._evaluate(self.input)
                finally:
                    self.graph.capture_end()
                self.graph.replay()
                for result, reference in zip(self.output, expected):
                    if not torch.allclose(result, reference, rtol=1e-9, atol=1e-10):
                        raise RuntimeError(
                            "captured bead force disagrees with eager execution"
                        )
            caller.wait_stream(stream)
        else:
            self.input.copy_(q)
            self.graph.replay()
        return self.output


class CentroidCurrent:
    """Independent one-frame observer. Never feeds forces back into RPMD."""

    def __init__(self, model, cell, skin, mass_au):
        self.model = model
        self.mass = torch.as_tensor(mass_au, dtype=torch.float64, device=model.device)
        self.cells = cell[None]
        self.force = ResidentForce(model, self.cells, skin)
        self.force.gather = True
        model.sample_heat = True

    def check(self, q, dynamical_model):
        # Use the same geometry and unit conventions for both model evaluations.
        observer = self.force(q[None])
        reference = ResidentForce(dynamical_model, self.cells, self.force.skin)(q[None])
        for a, b, unit in zip(observer, reference, (_HARTREE, _HARTREE / _BOHR)):
            if not torch.allclose(a * unit, b * unit, rtol=1e-5, atol=1e-6):
                raise ValueError("centroid model differs from dynamics energy or force")

    def __call__(self, phase):
        from .canonical import reduce_heat_current

        q, v = phase[:1], phase[1:]
        self.force(q)
        if self.force.owner.overflow.any().item():
            self.force.reset(q)
            self.force(q)
            if self.force.owner.overflow.any().item():
                raise RuntimeError("inconsistent centroid neighbor list")
        velocity = v * (unit_to_user("velocity", "m/s", 1.0) * 1e-5)
        return reduce_heat_current(velocity, self.mass, *self.model._heat_data, v)[0]

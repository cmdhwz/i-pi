"""Collect classical or centroid heat currents during supported NVE runs."""

import operator

import numpy as np

from ipi.engine.forcefields import FFDirect
from ipi.engine.motion.dynamics import NVEIntegrator
from ipi.engine.smotion import Smotion
from ipi.pes.deepmd import _BOHR
from ipi.utils.depend import dstrip
from ipi.utils.units import unit_to_user


class EMD:
    """Sample independent classical lanes or one RPMD centroid.

    ``steps`` are completed i-PI step numbers, starting at one; ``samples``
    contain convective and potential current in eV Å/fs, with shape [B,2,3].
    Temperatures are [B] in K; ``volume`` is the fixed cell volume in Å³.
    ``dt_fs`` is the underlying step in fs, before multiplication by ``stride``.
    """

    def __init__(self, sim, mode, stride, heat_model=None):
        if mode not in ("nve", "centroid"):
            raise ValueError("mode must be 'nve' or 'centroid'")
        try:
            if isinstance(stride, (bool, np.bool_)):
                raise TypeError
            stride = operator.index(stride)
        except TypeError as exc:
            raise ValueError("stride must be a positive integer") from exc
        if stride <= 0:
            raise ValueError("stride must be a positive integer")
        if sim.threading or not sim.syslist or len(sim.fflist) != 1:
            raise ValueError("EMD requires non-threaded systems and one force field")
        if sim.smotion is not None and type(sim.smotion) is not Smotion:
            raise ValueError("EMD does not support super-motion")
        ff = next(iter(sim.fflist.values()))
        if (
            type(ff) is not FFDirect
            or ff.threaded
            or ff.pes != "deepmd"
            or ff.driver.backend != "dpa4c"
            or len(ff.active) != 1
            or ff.active[0] != -1
        ):
            raise ValueError(
                "EMD requires a non-threaded direct full-system DPA4C force field"
            )
        if ff.request_batch or ff.requests:
            raise ValueError("EMD must be initialized with no pending force requests")
        systems = sim.syslist
        if mode == "nve" and any(s.beads.nbeads != 1 for s in systems):
            raise ValueError("nve mode requires one bead per system")
        if mode == "centroid" and (len(systems) != 1 or systems[0].beads.nbeads <= 1):
            raise ValueError("centroid mode requires one multi-bead system")
        ref = systems[0]
        masses = np.array(dstrip(ref.beads.m), dtype=np.float64, copy=True)
        names = list(dstrip(ref.beads.names))
        cell = np.array(dstrip(ref.cell.h), dtype=np.float64, copy=True)
        dt = float(ref.motion.dt)
        target_temp = float(ref.ensemble.temp)
        if (
            len(masses) == 0
            or not np.isfinite(masses).all()
            or np.any(masses <= 0)
            or not np.isfinite(cell).all()
            or np.linalg.det(cell) <= 0
            or not np.isfinite(dt)
            or dt <= 0
            or not np.isfinite(target_temp)
        ):
            raise ValueError(
                "EMD requires positive masses and time step, a valid cell and finite temperature"
            )
        if mode == "centroid" and target_temp <= 0:
            raise ValueError("centroid mode requires a positive target temperature")
        for s in systems:
            integ = s.motion.integrator
            components = s.forces.mforces
            if (
                type(integ) is not NVEIntegrator
                or s.ensemble.has_bias
                or len(s.motion.fixatoms_dof)
                or len(s.nm.open_paths)
                or len(s.nm.bosons)
                or s.nm.mode != "rpmd"
                or not np.array_equal(integ.nmts, [1])
                or len(components) != 1
                or components[0].ff is not ff
                or components[0].weight != 1
                or not np.array_equal(components[0].mts_weights, [1])
                or components[0].nbeads != s.beads.nbeads
                or not s.forces.mrpc[0].noop
            ):
                raise ValueError(
                    "EMD requires unweighted full-bead NVE without bias, fixed atoms or MTS"
                )
            if (
                list(dstrip(s.beads.names)) != names
                or names != ff.driver.symbols
                or not np.array_equal(dstrip(s.beads.m), masses)
                or not np.array_equal(dstrip(s.cell.h), cell)
                or float(s.motion.dt) != dt
                or float(s.ensemble.temp) != target_temp
                or bool(s.motion.fixcom) != bool(ref.motion.fixcom)
            ):
                raise ValueError(
                    "EMD systems must have matching species, masses, cell, time step and temperature"
                )
        dof = 3 * len(masses) - (3 if ref.motion.fixcom else 0)
        if dof <= 0:
            raise ValueError(
                "EMD temperature requires positive unconstrained degrees of freedom"
            )

        self.sim, self.mode, self.stride = sim, mode, stride
        self.systems, self.masses = systems, masses
        self.volume = float(np.linalg.det(cell)) * _BOHR**3
        self.dt_fs = float(unit_to_user("time", "femtosecond", dt))
        self.steps, self.samples, self.temperatures = [], [], []
        self.dof = dof
        self._separate_heat = heat_model is not None
        if mode == "nve" and not self._separate_heat:
            self.impl = ff.driver.impl
            self.impl.enable_heat_current()
            self.impl.sample_heat = False
            ff.batch_size = len(systems)
            for s in systems:
                s.forces.queue()
            for s in systems:
                _ = s.forces.f
        else:
            from .canonical import DPA4C

            self.impl = DPA4C(
                heat_model if heat_model is not None else ff.pars["model"],
                ff.driver.symbols,
                ff.pars.get("op_library"),
            )
            self.impl.enable_heat_current()
            self.impl.sample_heat = False
            if self._separate_heat:
                if mode == "centroid":
                    coords = dstrip(ref.beads.qc).reshape(1, -1, 3) * _BOHR
                    cells = dstrip(ref.cell.h).T[None, :, :] * _BOHR
                else:
                    coords, cells = self._nve_positions()
                reference = ff.driver.impl.eval(coords, cells)
                candidate = self.impl.eval(coords, cells)
                if any(
                    not np.allclose(a, b, rtol=1e-5, atol=1e-6)
                    for a, b in zip(reference[:2], candidate[:2])
                ):
                    raise ValueError(
                        "Heat model energy or force differs from dynamics model"
                    )
            if mode == "nve":
                ff.batch_size = len(systems)
                for s in systems:
                    s.forces.queue()
                for s in systems:
                    _ = s.forces.f

    def _nve_positions(self):
        coords = (
            np.stack([dstrip(s.beads.q)[0].reshape(-1, 3) for s in self.systems])
            * _BOHR
        )
        cells = np.stack([dstrip(s.cell.h).T for s in self.systems]) * _BOHR
        return coords, cells

    def step(self, step):
        sampled = (step + 1) % self.stride == 0
        if self.mode == "centroid":
            self.sim.run_step(step)
            if not sampled:
                return
            s = self.systems[0]
            coords = dstrip(s.beads.qc).reshape(1, -1, 3) * _BOHR
            cell = dstrip(s.cell.h).T[None, :, :] * _BOHR
            velocity = (dstrip(s.beads.pc) / dstrip(s.beads.m3)[0]).reshape(1, -1, 3)
            self.impl.sample_heat = True
            current = self.impl.centroid_heat(coords, cell, velocity, self.masses)
            temperatures = np.array(
                [unit_to_user("temperature", "kelvin", s.ensemble.temp)]
            )
        else:
            for s in self.systems:
                integ = s.motion.integrator
                integ.mtsprop_ba(0)
                integ.qcstep()
                integ.nm.free_qstep()
            if not self._separate_heat:
                self.impl.sample_heat = sampled
            for s in self.systems:
                s.forces.queue()
            for s in self.systems:
                integ = s.motion.integrator
                integ.pstep(0)
                integ.pconstraints()
                s.ensemble.time += s.motion.dt
            if not sampled:
                return
            velocities = np.stack(
                [
                    (dstrip(s.beads.p)[0] / dstrip(s.beads.m3)[0]).reshape(-1, 3)
                    for s in self.systems
                ]
            )
            if self._separate_heat:
                coords, cells = self._nve_positions()
                self.impl.sample_heat = True
                self.impl.eval(coords, cells)
            current = self.impl.heat_current(velocities, self.masses)
            temperatures = np.array(
                [
                    unit_to_user(
                        "temperature",
                        "kelvin",
                        np.sum(dstrip(s.beads.p)[0] ** 2 / dstrip(s.beads.m3)[0])
                        / self.dof,
                    )
                    for s in self.systems
                ]
            )
        self.steps.append(step + 1)
        self.samples.append(np.asarray(current, dtype=np.float64))
        self.temperatures.append(temperatures)

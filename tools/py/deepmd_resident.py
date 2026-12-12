"""Run a restricted single-GPU DPA4C ring polymer from an i-PI XML input.

Usage: python tools/py/deepmd_resident.py input.xml --steps 100 --stride 10
The XML directory is the working directory for relative input paths. Output is
scalar resident.jsonl and a resident.pt checkpoint in atomic units.
"""

import argparse
import hashlib
import json
import math
import os
import queue
import sys
import threading
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ipi.engine.forcefields import FFDirect
from ipi.engine.motion.dynamics import NVEIntegrator, NVTIntegrator
from ipi.engine.simulation import Simulation
from ipi.engine.smotion.smotion import Smotion
from ipi.engine.thermostats import ThermoLangevin, ThermoPILE_L
from ipi.pes.deepmd import _BOHR, _HARTREE
from ipi.pes.dp_tools.canonical import DPA4C
from ipi.pes.dp_tools.resident import Resident, capture_step
from ipi.pes.dp_tools.resident_neighbors import ResidentNeighbors
from ipi.utils.depend import dstrip
from ipi.utils.units import unit_to_user


def stage_cpu(value):
    """Enqueue a device-to-pinned-host copy, preserving non-tensor metadata."""
    if isinstance(value, torch.Tensor):
        if value.device.type == "cuda":
            target = torch.empty_like(value, device="cpu", pin_memory=True)
            target.copy_(value, non_blocking=True)
            return target
        return value.clone()
    if isinstance(value, dict):
        return {key: stage_cpu(item) for key, item in value.items()}
    return value


class OutputWriter:
    """Write at most one queued batch, in order, after its CUDA event."""

    def __init__(self, out, checkpoint):
        self.out, self.checkpoint = out, checkpoint
        self.pending = queue.Queue(maxsize=1)
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    return
                event, step, scalars, snapshot, state = item
                event.synchronize()
                if self.error is not None:
                    continue
                if scalars is not None:
                    values = scalars.tolist()
                    if not all(math.isfinite(value) for value in values):
                        raise RuntimeError(
                            "non-finite energy or temperature; output rejected"
                        )
                    keys = (
                        "potential_hartree",
                        "kinetic_hartree",
                        "spring_hartree",
                        "thermostat_energy_hartree",
                        "com_energy_hartree",
                        "extended_energy_hartree",
                        "temperature_kelvin",
                    )
                    self.out.write(
                        json.dumps({"step": step, **dict(zip(keys, values))}) + "\n"
                    )
                    self.out.flush()
                if snapshot is not None:
                    path, data = snapshot
                    with path.open("xb") as stream:
                        torch.save(data, stream)
                if state is not None:
                    tmp = self.checkpoint.with_name(self.checkpoint.name + ".tmp")
                    with tmp.open("xb") as stream:
                        torch.save(state, stream)
                    os.replace(tmp, self.checkpoint)
            except BaseException as exc:  # noqa: BLE001 - propagate worker failures to the simulation thread
                if self.error is None:
                    self.error = exc
            finally:
                self.pending.task_done()

    def check(self):
        if self.error is not None:
            raise RuntimeError("asynchronous output failed") from self.error

    def submit(self, item):
        self.check()
        self.pending.put(item)
        self.check()

    def wait_slot(self):
        self.pending.join()
        self.check()

    def close(self):
        self.pending.put(None)
        self.thread.join()
        self.check()


def check_resume_log(path, checkpoint_step):
    if not path.exists():
        return
    last = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                step = json.loads(line)["step"]
                if not isinstance(step, int) or (last is not None and step <= last):
                    raise ValueError("resident log steps must be strictly increasing")
                last = step
    if last is not None and last > checkpoint_step:
        raise ValueError(
            "resident log extends beyond checkpoint; refusing duplicate steps"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("xml", type=Path)
    ap.add_argument("--steps", type=int, required=True, help="additional steps")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument(
        "--chunk", type=int, default=10, help="maximum steps between overflow checks"
    )
    ap.add_argument("--checkpoint-stride", type=int, default=100)
    ap.add_argument(
        "--snapshot-stride",
        type=int,
        default=0,
        help="save coordinates/momenta separately; 0 disables",
    )
    ap.add_argument(
        "--graph", action="store_true", help="capture and validate a CUDA graph step"
    )
    ap.add_argument("--checkpoint", type=Path, default=Path("resident.pt"))
    ap.add_argument("--output", type=Path, default=Path("resident.jsonl"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if (
        min(args.steps, args.stride, args.chunk, args.checkpoint_stride) < 1
        or args.snapshot_stride < 0
    ):
        ap.error("steps, stride, chunk and checkpoint-stride must be positive")
    xml = args.xml.resolve()
    os.chdir(xml.parent)
    args.output, args.checkpoint = args.output.resolve(), args.checkpoint.resolve()
    tmp = args.checkpoint.with_name(args.checkpoint.name + ".tmp")
    if len({xml, args.output, args.checkpoint, tmp}) != 4 or tmp.exists():
        raise ValueError(
            "input, output, checkpoint and temporary paths must not conflict"
        )
    if (not args.resume and (args.output.exists() or args.checkpoint.exists())) or (
        args.resume and not args.checkpoint.exists()
    ):
        raise FileExistsError(
            "output or checkpoint exists, or resume checkpoint is missing"
        )
    sim = Simulation.load_from_xml(xml.read_text(encoding="utf-8"))
    try:
        if (
            len(sim.syslist) != 1
            or len(sim.fflist) != 1
            or sim.threading
            or (sim.smotion is not None and type(sim.smotion) is not Smotion)
        ):
            raise ValueError("requires one non-threaded system and force field")
        system = sim.syslist[0]
        ff = next(iter(sim.fflist.values()))
        motion, nm = system.motion, system.motion.nm
        integ = motion.integrator
        if (
            type(ff) is not FFDirect
            or ff.threaded
            or ff.pes != "deepmd"
            or ff.driver.backend != "dpa4c"
            or ff.batch_size != system.beads.nbeads
            or len(ff.active) != 1
            or ff.active[0] != -1
            or len(system.forces.mforces) != 1
            or system.forces.mforces[0].ff is not ff
            or system.forces.mforces[0].weight != 1
            or not np.array_equal(system.forces.mforces[0].mts_weights, [1])
            or not system.forces.mrpc[0].noop
            or type(integ) not in (NVEIntegrator, NVTIntegrator)
            or not np.array_equal(integ.nmts, [1])
            or system.ensemble.has_bias
            or len(motion.fixatoms_dof)
            or len(nm.open_paths)
            or len(nm.bosons)
            or nm.mode != "rpmd"
            or nm.propagator not in ("exact", "cayley")
        ):
            raise ValueError(
                "unsupported input: requires full-system DPA4C, RPMD masses, no RPC/MTS, bias, open paths or atom constraints"
            )
        if type(integ) is NVTIntegrator and not (
            type(integ.thermostat) is ThermoPILE_L
            or (system.beads.nbeads == 1 and type(integ.thermostat) is ThermoLangevin)
        ):
            raise ValueError("NVT requires PILE-L or single-bead Langevin thermostat")
        model = ff.driver.impl
        if type(model) is not DPA4C:
            raise ValueError("requires the single-device DPA4C backend")
        if model.device.type != "cuda":
            raise ValueError("requires CUDA")
        if model.source_csr:
            raise ValueError(
                "resident neighbor maintenance requires a model without source CSR"
            )
        beads, atoms = system.beads.nbeads, system.beads.natoms
        if (
            not 1 <= atoms <= 4096
            or atoms != len(ff.driver.symbols)
            or list(dstrip(system.beads.names)) != ff.driver.symbols
        ):
            raise ValueError("requires 1..4096 atoms matching the model species")
        cell = np.asarray(dstrip(system.cell.h).T, dtype=np.float64) * _BOHR
        if not np.allclose(cell, np.diag(np.diag(cell)), rtol=0, atol=1e-12) or np.any(
            np.diag(cell) <= 2 * model.neighbors.rcut
        ):
            raise ValueError(
                "requires a fixed orthorhombic cell with lengths > 2 cutoff"
            )
        cells = np.repeat(cell[None], beads, axis=0)
        model._set_batch(beads, atoms)
        owner = None
        skin = model.neighbors.skin

        def force(q):
            nonlocal owner
            x = (q * _BOHR).contiguous()
            if owner is None:
                owner = ResidentNeighbors(x, cells, model.neighbors.rcut, skin)
            with torch.inference_mode():
                energy, force = model._pack(
                    owner.graph(x), beads, atoms, energy_force_only=True
                )
            return energy / _HARTREE, force * (_BOHR / _HARTREE)

        q = torch.as_tensor(
            np.asarray(dstrip(system.beads.q)).reshape(beads, atoms, 3).copy(),
            device=model.device,
        )
        p = torch.as_tensor(
            np.asarray(dstrip(system.beads.p)).reshape(beads, atoms, 3).copy(),
            device=model.device,
        )
        mass = np.asarray(dstrip(system.beads.m3))[0].reshape(atoms, 3)[:, 0].copy()
        therm = integ.thermostat
        engine = Resident(
            q,
            p,
            mass,
            force,
            float(integ.dt),
            float(system.ensemble.temp),
            ensemble="nvt" if type(integ) is NVTIntegrator else "nve",
            splitting=integ.splitting,
            propagator=nm.propagator,
            tau=float(therm.tau) if type(integ) is NVTIntegrator else 1.0,
            pilescale=float(therm.pilescale) if type(therm) is ThermoPILE_L else 1.0,
            pilect=float(therm.pilect) if type(therm) is ThermoPILE_L else 0.0,
            fixcom=bool(motion.fixcom),
            seed=args.seed,
        )
        # Dynamics.bind already applies the initial constraint and records its energy.
        engine.com_energy.fill_(float(system.ensemble.eens))
        engine.heat.fill_(float(therm.ethermo))
        model_path = Path(ff.pars["model"]).resolve()
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        identity = {
            "model_sha256": digest,
            "cell": cell.tolist(),
            "symbols": list(ff.driver.symbols),
            "fitting_precision": os.environ.get("DP_IPI_FITTING_PRECISION") or "fp32",
        }
        if args.resume:
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            saved_identity = dict(saved["identity"])
            saved_identity.setdefault("fitting_precision", "fp32")
            if saved_identity != identity:
                raise ValueError(
                    "checkpoint model, cell, species or fitting precision mismatch"
                )
            engine.load_state_dict(saved["state"])
            check_resume_log(args.output, engine.step_count)
            owner = ResidentNeighbors(
                (engine.q * _BOHR).contiguous(), cells, model.neighbors.rcut, skin
            )

        def valid():
            return bool(
                torch.stack(
                    [
                        torch.isfinite(t).all()
                        for t in (
                            engine.q,
                            engine.p,
                            engine.f,
                            engine.energy,
                            engine.heat,
                            engine.com_energy,
                        )
                    ]
                )
                .all()
                .item()
            )

        if not valid():
            raise RuntimeError("non-finite initial resident state")
        graph = capture_step(engine, owner) if args.graph else None
        end = engine.step_count + args.steps
        if args.snapshot_stride:
            first = (
                engine.step_count // args.snapshot_stride + 1
            ) * args.snapshot_stride
            for step in range(first, end + 1, args.snapshot_stride):
                snapshot_path = args.output.with_name(
                    f"{args.output.stem}.step{step}.pt"
                )
                if (
                    snapshot_path in (xml, args.output, args.checkpoint, tmp)
                    or snapshot_path.exists()
                ):
                    raise FileExistsError(
                        f"snapshot path exists or conflicts: {snapshot_path}"
                    )
        with args.output.open("a" if args.resume else "x", encoding="utf-8") as out:
            writer = OutputWriter(out, args.checkpoint)
            try:
                while engine.step_count < end:
                    writer.check()
                    start = engine.state_dict()
                    count = min(
                        args.chunk,
                        end - engine.step_count,
                        args.stride - engine.step_count % args.stride,
                        args.checkpoint_stride
                        - engine.step_count % args.checkpoint_stride,
                    )
                    if args.snapshot_stride:
                        count = min(
                            count,
                            args.snapshot_stride
                            - engine.step_count % args.snapshot_stride,
                        )
                    while True:
                        for _ in range(count):
                            if graph is None:
                                engine.step()
                            else:
                                graph.replay()
                                engine.step_count += 1
                        overflow = bool(owner.overflow.any().item())
                        finite = valid()
                        if not overflow and finite:
                            break
                        if not overflow:
                            raise RuntimeError(
                                "non-finite resident state; segment rejected"
                            )
                        width = owner.owner.width
                        if width >= atoms:
                            raise RuntimeError(
                                "neighbor overflow despite full candidate capacity"
                            )
                        engine.load_state_dict(start)
                        owner = ResidentNeighbors(
                            (engine.q * _BOHR).contiguous(),
                            cells,
                            model.neighbors.rcut,
                            skin,
                            min(atoms, width * 2),
                        )
                        graph = capture_step(engine, owner) if args.graph else None
                    will_output = (
                        engine.step_count % args.stride == 0
                        or engine.step_count % args.checkpoint_stride == 0
                        or engine.step_count == end
                        or (
                            args.snapshot_stride
                            and engine.step_count % args.snapshot_stride == 0
                        )
                    )
                    if will_output:
                        writer.wait_slot()
                    scalars = snapshot = state = None
                    if engine.step_count % args.stride == 0 or engine.step_count == end:
                        kinetic = (engine.p.square() / (2 * engine.mass)).sum()
                        spring = (
                            0.5
                            * engine.kt**2
                            * (
                                engine.mass * (engine.q - engine.q.roll(1, 0)).square()
                            ).sum()
                        )
                        extended = (
                            engine.energy.sum()
                            + kinetic
                            + spring
                            + engine.heat
                            + engine.com_energy
                        )
                        dof = 3 * atoms * beads - (3 if engine.fixcom else 0)
                        if dof <= 0:
                            raise ValueError(
                                "no unconstrained degrees of freedom for temperature"
                            )
                        temperature = (
                            2
                            * kinetic
                            / (beads * dof)
                            * unit_to_user("temperature", "kelvin")
                        )
                        scalars = stage_cpu(
                            torch.stack(
                                (
                                    engine.energy.sum(),
                                    kinetic,
                                    spring,
                                    engine.heat,
                                    engine.com_energy,
                                    extended,
                                    temperature,
                                )
                            )
                        )
                    if (
                        args.snapshot_stride
                        and engine.step_count % args.snapshot_stride == 0
                    ):
                        snapshot = args.output.with_name(
                            f"{args.output.stem}.step{engine.step_count}.pt"
                        )
                        snapshot = (
                            snapshot,
                            stage_cpu(
                                {
                                    "step": engine.step_count,
                                    "q": engine.q,
                                    "p": engine.p,
                                }
                            ),
                        )
                    if (
                        engine.step_count % args.checkpoint_stride == 0
                        or engine.step_count == end
                    ):
                        state = stage_cpu(
                            {"identity": identity, "state": engine.state_dict()}
                        )
                    if scalars is not None or snapshot is not None or state is not None:
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream(engine.q.device))
                        writer.submit(
                            (event, engine.step_count, scalars, snapshot, state)
                        )
            finally:
                writer.close()
    finally:
        sim.stop()


if __name__ == "__main__":
    main()

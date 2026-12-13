"""Run a GPU-resident DPA4C ring polymer from an i-PI XML input.

Usage: i-pi --deepmd-resident input.xml --steps 100 --stride 10
Multi-GPU: torchrun --standalone --nproc-per-node=N bin/i-pi --deepmd-resident input.xml --steps 100 --distributed
The XML directory is the working directory for relative input paths. Output is
scalar resident.jsonl and a resident.pt checkpoint in atomic units.
"""

import argparse
import hashlib
import json
import math
import os
import queue
import re
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ipi.engine.forcefields import FFDirect
from ipi.engine.motion.dynamics import NVEIntegrator, NVTIntegrator
from ipi.engine.simulation import Simulation
from ipi.engine.smotion.smotion import Smotion
from ipi.engine.thermostats import ThermoLangevin, ThermoPILE_L
from ipi.pes.deepmd import _BOHR
from ipi.pes.dp_tools.canonical import DPA4C
from ipi.pes.dp_tools.resident import Resident, capture_step
from ipi.pes.dp_tools.resident_force import ResidentForce
from ipi.pes.dp_tools.sharded import ShardedResident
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
    if isinstance(value, list):
        return [stage_cpu(item) for item in value]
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
                event, step, scalars, current, snapshot, state = item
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
                    record = {"step": step, **dict(zip(keys, values))}
                    if current is not None:
                        vectors = current.tolist()
                        if not all(
                            math.isfinite(x) for vector in vectors for x in vector
                        ):
                            raise RuntimeError(
                                "non-finite centroid heat current; output rejected"
                            )
                        record.update(
                            zip(
                                (
                                    "centroid_convective_eV_A_per_fs",
                                    "centroid_potential_eV_A_per_fs",
                                    "centroid_total_eV_A_per_fs",
                                ),
                                vectors,
                            )
                        )
                    self.out.write(json.dumps(record) + "\n")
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
        "--graph",
        action="store_true",
        help="capture a step (single GPU) or force (distributed) graph",
    )
    ap.add_argument("--checkpoint", type=Path, default=Path("resident.pt"))
    ap.add_argument("--output", type=Path, default=Path("resident.jsonl"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--distributed",
        action="store_true",
        help="enable NCCL, one GPU per torchrun rank",
    )
    ap.add_argument(
        "--centroid-model",
        type=Path,
        help="full PT2 model for centroid heat-current sampling",
    )
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not args.distributed:
        ap.error("multiple torchrun ranks require --distributed")
    if args.distributed and not all(
        k in os.environ
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    ):
        ap.error("--distributed requires torchrun, including for one rank")
    if args.distributed:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group(
            "nccl", rank=int(os.environ.get("RANK", "0")), world_size=world
        )
    rank = dist.get_rank() if args.distributed else 0
    try:
        run(args, world, rank)
    finally:
        if args.distributed:
            dist.destroy_process_group()


def run(args, world, rank):
    def rank0_call(action, *values):
        result = error = None
        if rank == 0:
            try:
                result = action(*values)
            except Exception as exc:  # noqa: BLE001 - notify peers before re-raising
                error = exc
        if args.distributed:
            failed = torch.tensor(
                int(error is not None),
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            dist.broadcast(failed, 0)
            if failed.item():
                raise RuntimeError("rank 0 action failed") from error
        elif error is not None:
            raise error
        return result

    def gather_tensor(value):
        value = value.contiguous().to(
            device=torch.device("cuda", torch.cuda.current_device())
        )
        received = (
            [torch.empty_like(value) for _ in range(world)] if rank == 0 else None
        )
        dist.gather(value, gather_list=received, dst=0)
        return received

    if (
        min(args.steps, args.stride, args.chunk, args.checkpoint_stride) < 1
        or args.snapshot_stride < 0
    ):
        raise ValueError("steps, stride, chunk and checkpoint-stride must be positive")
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
    xml_text = xml.read_text(encoding="utf-8")
    for node in ET.fromstring(xml_text).iter("ffdirect"):
        parameters = node.findtext("parameters", "")
        if re.search(
            r"(?:^|[,\{])\s*['\"]?(?:devices|microbatch)['\"]?\s*:", parameters
        ):
            raise ValueError(
                "resident mode does not support FFDirect devices or microbatch"
            )
    sim = Simulation.load_from_xml(xml_text)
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
        if args.centroid_model and (beads <= 1 or type(integ) is not NVEIntegrator):
            raise ValueError("centroid heat current requires multi-bead RPMD NVE")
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
        if beads % world or atoms % world:
            raise ValueError("beads and atoms must be divisible by world size")
        local_beads, local_atoms = beads // world, atoms // world
        cells = np.repeat(cell[None], local_beads, axis=0)
        skin = model.neighbors.skin
        force = ResidentForce(
            model, cells, skin, graph=bool(args.graph and args.distributed)
        )

        q = torch.as_tensor(
            np.asarray(dstrip(system.beads.q)).reshape(beads, atoms, 3).copy(),
            device=model.device,
        )
        p = torch.as_tensor(
            np.asarray(dstrip(system.beads.p)).reshape(beads, atoms, 3).copy(),
            device=model.device,
        )
        mass = np.asarray(dstrip(system.beads.m3))[0].reshape(atoms, 3)[:, 0].copy()
        centroid_current = None
        if args.centroid_model:
            from ipi.pes.dp_tools.resident_force import CentroidCurrent

            def make_centroid_current():
                centroid_model = DPA4C(
                    args.centroid_model.resolve(),
                    ff.driver.symbols,
                    ff.pars.get("op_library"),
                )
                centroid_model.enable_heat_current()
                current = CentroidCurrent(centroid_model, cell, skin, mass)
                current.check(q[0], model)
                return current

            centroid_current = rank0_call(make_centroid_current)
        if args.distributed:
            mass = torch.as_tensor(mass, device=q.device)
            dist.broadcast(q, 0)
            dist.broadcast(p, 0)
            dist.broadcast(mass, 0)
            part = slice(rank * local_atoms, (rank + 1) * local_atoms)
            q, p, mass = (
                q[:, part].contiguous(),
                p[:, part].contiguous(),
                mass[part].contiguous(),
            )
        therm = integ.thermostat
        engine = (ShardedResident if args.distributed else Resident)(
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
        engine.com_energy.fill_(float(system.ensemble.eens) if rank == 0 else 0.0)
        engine.heat.fill_(float(therm.ethermo) if rank == 0 else 0.0)
        model_path = Path(ff.pars["model"]).resolve()
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        identity = {
            "model_sha256": digest,
            "cell": cell.tolist(),
            "symbols": list(ff.driver.symbols),
            "fitting_precision": os.environ.get("DP_IPI_FITTING_PRECISION") or "fp32",
        }
        if args.centroid_model:
            identity["centroid_model_sha256"] = hashlib.sha256(
                args.centroid_model.resolve().read_bytes()
            ).hexdigest()
        if args.resume:
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            saved_identity = dict(saved["identity"])
            saved_identity.setdefault("fitting_precision", "fp32")
            if saved_identity != identity:
                raise ValueError(
                    "checkpoint model, cell, species or fitting precision mismatch"
                )
            if args.distributed:
                if (
                    saved.get("world_size") != world
                    or len(saved.get("states", [])) != world
                    or any(
                        part.get("rank") != index
                        or part.get("world_size") != world
                        or part.get("step") != saved["states"][0]["step"]
                        for index, part in enumerate(saved["states"])
                    )
                ):
                    raise ValueError("checkpoint topology mismatch")
                engine.load_state_dict(saved["states"][rank])
            else:
                engine.load_state_dict(saved["state"])
            check_resume_log(args.output, engine.step_count)
            force.reset(None if args.distributed else engine.q)

        def overflow_width():
            width = force.owner.overflow.any().to(torch.int64) * force.owner.owner.width
            if args.distributed:
                dist.all_reduce(width, op=dist.ReduceOp.MAX)
            return int(width.item())

        if not args.resume:
            while width := overflow_width():
                if width >= atoms:
                    raise RuntimeError(
                        "neighbor overflow despite full candidate capacity"
                    )
                force.reset(
                    None if args.distributed else engine.q,
                    min(atoms, max(force.owner.owner.width, width * 2)),
                )
                energy, forces = engine.force_fn(engine.q)
                engine.energy.copy_(energy)
                engine.f.copy_(forces)

        def valid():
            return torch.stack(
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
            ).all()

        invalid = (~valid()).to(torch.uint8)
        if args.distributed:
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
        if invalid.item():
            raise RuntimeError("non-finite initial resident state")
        graph = (
            capture_step(engine, force.owner)
            if args.graph and not args.distributed
            else None
        )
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
        if args.distributed:
            dist.barrier(device_ids=[torch.cuda.current_device()])
        out = rank0_call(
            lambda: args.output.open("a" if args.resume else "x", encoding="utf-8")
        )
        try:
            writer = OutputWriter(out, args.checkpoint) if rank == 0 else None

            def submit_output(scalars, phase, snapshot, state):
                writer.wait_slot()
                current = None
                if phase is not None:
                    centroid = centroid_current(phase)
                    current = stage_cpu(
                        torch.cat((centroid, centroid.sum(dim=0, keepdim=True)))
                    )
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(engine.q.device))
                writer.submit(
                    (event, engine.step_count, scalars, current, snapshot, state)
                )

            try:
                while engine.step_count < end:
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
                        flags = torch.stack((force.owner.overflow.any(), ~valid())).to(
                            torch.uint8
                        )
                        if args.distributed:
                            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
                        overflow, nonfinite = flags.cpu().tolist()
                        finite = not nonfinite
                        if not overflow and finite:
                            break
                        if not overflow:
                            raise RuntimeError(
                                "non-finite resident state; segment rejected"
                            )
                        width = overflow_width()
                        if width >= atoms:
                            raise RuntimeError(
                                "neighbor overflow despite full candidate capacity"
                            )
                        engine.load_state_dict(start)
                        force.reset(
                            None if args.distributed else engine.q,
                            min(atoms, max(force.owner.owner.width, width * 2)),
                        )
                        graph = (
                            capture_step(engine, force.owner)
                            if args.graph and not args.distributed
                            else None
                        )
                    will_output = (
                        engine.step_count % args.stride == 0
                        or engine.step_count % args.checkpoint_stride == 0
                        or engine.step_count == end
                        or (
                            args.snapshot_stride
                            and engine.step_count % args.snapshot_stride == 0
                        )
                    )
                    if not will_output:
                        continue
                    scalars = phase = snapshot = state = None
                    if engine.step_count % args.stride == 0 or engine.step_count == end:
                        kinetic = (engine.p.square() / (2 * engine.mass)).sum()
                        spring = (
                            0.5
                            * engine.kt**2
                            * (
                                engine.mass * (engine.q - engine.q.roll(1, 0)).square()
                            ).sum()
                        )
                        totals = torch.stack(
                            (
                                engine.energy.sum(),
                                kinetic,
                                spring,
                                engine.heat,
                                engine.com_energy,
                            )
                        )
                        if args.distributed:
                            dist.all_reduce(totals)
                        potential, kinetic, spring, heat, com_energy = totals.unbind()
                        extended = potential + kinetic + spring + heat + com_energy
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
                        scalars_device = torch.stack(
                            (
                                potential,
                                kinetic,
                                spring,
                                heat,
                                com_energy,
                                extended,
                                temperature,
                            )
                        )
                        if rank == 0:
                            scalars = stage_cpu(scalars_device)
                    if args.centroid_model and engine.step_count % args.stride == 0:
                        phase = torch.stack(
                            (
                                engine.q.mean(dim=0),
                                engine.p.mean(dim=0) / engine.mass[0],
                            )
                        )
                        if args.distributed:
                            parts = gather_tensor(phase)
                            if rank == 0:
                                phase = torch.cat(parts, dim=1)
                    if (
                        args.snapshot_stride
                        and engine.step_count % args.snapshot_stride == 0
                    ):
                        q_snapshot, p_snapshot = engine.q, engine.p
                        if args.distributed:
                            q_parts = gather_tensor(engine.q)
                            p_parts = gather_tensor(engine.p)
                            if rank == 0:
                                q_snapshot, p_snapshot = (
                                    torch.cat(q_parts, dim=1),
                                    torch.cat(p_parts, dim=1),
                                )
                        if rank == 0:
                            snapshot = (
                                args.output.with_name(
                                    f"{args.output.stem}.step{engine.step_count}.pt"
                                ),
                                stage_cpu(
                                    {
                                        "step": engine.step_count,
                                        "q": q_snapshot,
                                        "p": p_snapshot,
                                    }
                                ),
                            )
                    if (
                        engine.step_count % args.checkpoint_stride == 0
                        or engine.step_count == end
                    ):
                        if args.distributed:
                            local_state = engine.state_dict()
                            states = [{} for _ in range(world)] if rank == 0 else None
                            for key, value in local_state.items():
                                if isinstance(value, torch.Tensor):
                                    pieces = gather_tensor(value)
                                    if rank == 0:
                                        for target, piece in zip(states, pieces):
                                            target[key] = piece
                                elif rank == 0:
                                    for index, target in enumerate(states):
                                        target[key] = index if key == "rank" else value
                            if rank == 0:
                                state = stage_cpu(
                                    {
                                        "identity": identity,
                                        "world_size": world,
                                        "states": states,
                                    }
                                )
                        else:
                            state = stage_cpu(
                                {"identity": identity, "state": engine.state_dict()}
                            )
                    rank0_call(submit_output, scalars, phase, snapshot, state)
                rank0_call(lambda: writer.close())
            finally:
                if rank == 0 and writer.thread.is_alive():
                    writer.close()
        finally:
            if rank == 0:
                out.close()
    finally:
        sim.stop()


if __name__ == "__main__":
    main()

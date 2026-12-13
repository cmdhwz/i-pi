#!/usr/bin/env python3
"""Run independent NVE trajectories from GPUMD-style extended XYZ frames.

Unmarked XYZ positions, velocities and masses are interpreted as Angstrom,
Angstrom/fs and amu; conflicting explicit unit labels are rejected. Frames
must contain species, positions, velocities and a periodic lattice. Output
NPZ contains final positions (Angstrom), velocities (Angstrom/fs), energies
(eV), temperatures (K), and, when requested, heat currents (eV Angstrom/fs),
HAC and conductivity (W/m/K). Restart output uses extended XYZ.

Example: deepmd_nve_batch.py input.xyz --model model.pt2 --steps 1000
  --dt-fs 0.5 --batch-size 4 --output result.npz --max-lag 100

Generic DeePMD HAC requires a short-range, non-spin model supporting
atomic=True atomic energy and virial outputs.
"""

import argparse
import sys
from itertools import islice
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from ipi.pes.dp_tools.nve_frames import read_frames, write_frame
from ipi.utils.tools.heat_current import (
    aggregate,
    heat_current_acf,
    running_conductivity,
)


def main(argv=None, runner_class=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="continuous extended XYZ initial frames")
    parser.add_argument("--model", required=True, help="model file, loaded once")
    parser.add_argument("--backend", choices=("dpa4c", "deepmd"), default="dpa4c")
    parser.add_argument("--op-library", help="optional DeePMD custom operator library")
    parser.add_argument("--skin", type=float, help="DPA4C neighbor skin in Angstrom")
    parser.add_argument(
        "--no-graph", action="store_true", help="disable CUDA graph replay"
    )
    parser.add_argument("--steps", type=int, required=True, help="NVE steps per frame")
    parser.add_argument("--dt-fs", type=float, required=True, help="time step in fs")
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="maximum simultaneous trajectories",
    )
    parser.add_argument("--output", required=True, help="new output NPZ file")
    parser.add_argument(
        "--stride", type=int, default=1, help="heat-current sampling interval in steps"
    )
    parser.add_argument(
        "--max-lag", type=int, help="enable HAC with this maximum sampled lag"
    )
    parser.add_argument(
        "--temperature-K",
        "--temperature-k",
        type=float,
        help="reference temperature in K; default uses trajectory means",
    )
    parser.add_argument(
        "--subtract-mean",
        action="store_true",
        help="subtract each trajectory current mean before HAC",
    )
    parser.add_argument(
        "--potential-only",
        action="store_true",
        help="calculate HAC from potential current only",
    )
    parser.add_argument(
        "--remove-com",
        action="store_true",
        help="remove center-of-mass velocity initially",
    )
    parser.add_argument(
        "--start", type=int, default=0, help="first frame index, zero based"
    )
    parser.add_argument("--every", type=int, default=1, help="frame selection interval")
    parser.add_argument("--stop", type=int, help="exclusive frame stop index")
    parser.add_argument("--restart-out", help="new extended XYZ file of final states")
    args = parser.parse_args(argv)
    if args.skin is not None and (not np.isfinite(args.skin) or args.skin <= 0):
        parser.error("skin must be positive and finite")
    if args.skin is not None and args.backend != "dpa4c":
        parser.error("--skin is only supported by the dpa4c backend")
    if (
        args.steps < 1
        or args.batch_size < 1
        or args.stride < 1
        or not np.isfinite(args.dt_fs)
        or args.dt_fs <= 0
    ):
        parser.error("steps, batch size, stride and dt-fs must be positive")
    if args.max_lag is not None and not 0 <= args.max_lag < args.steps // args.stride:
        parser.error("max-lag must be nonnegative and less than steps // stride")
    if args.temperature_K is not None and (
        not np.isfinite(args.temperature_K) or args.temperature_K <= 0
    ):
        parser.error("temperature must be positive")
    if (
        args.subtract_mean or args.potential_only or args.temperature_K is not None
    ) and args.max_lag is None:
        parser.error("HAC options require --max-lag")
    if Path(args.output).suffix.lower() != ".npz":
        parser.error("output must have .npz extension")
    paths = [Path(args.input).resolve(), Path(args.output).resolve()]
    if args.restart_out:
        paths.append(Path(args.restart_out).resolve())
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths[1:]):
        parser.error("output paths must be distinct and must not already exist")
    if runner_class is None:
        from ipi.pes.dp_tools.nve_batch import BatchNVE

        runner_class = BatchNVE
    frames = iter(read_frames(args.input, args.start, args.every, args.stop))
    results = {}
    runner = None
    while True:
        batch = list(islice(frames, args.batch_size))
        if not batch:
            break
        indices, symbols, q, v, masses, cells = zip(*batch)
        if runner is None:
            options = {} if args.skin is None else {"skin": args.skin}
            runner = runner_class(
                args.model,
                symbols[0],
                backend=args.backend,
                op_library=args.op_library,
                heat=args.max_lag is not None,
                graph=not args.no_graph,
                **options,
            )
        cells = np.stack(cells)
        out = runner.run(
            np.stack(q),
            np.stack(v),
            masses[0],
            cells,
            args.dt_fs,
            args.steps,
            stride=args.stride,
            remove_com=args.remove_com,
        )
        data = {
            "frame_index": np.array(indices),
            "cells_A": cells,
            "positions_A": out["positions"],
            "velocities_A_per_fs": out["velocities"],
            "energy_initial_eV": out["energy_initial_eV"],
            "energy_final_eV": out["energy_final_eV"],
            "temperature_K": out["temperature_K"],
        }
        if args.max_lag is not None:
            total = out["potential"] + out["convective"]
            data["convective_eV_A_per_fs"] = out["convective"]
            data["potential_eV_A_per_fs"] = out["potential"]
            data["total_eV_A_per_fs"] = total
            current = out["potential"] if args.potential_only else total
            acf = heat_current_acf(
                current, args.max_lag, subtract_mean=args.subtract_mean
            )
            temp = (
                args.temperature_K
                if args.temperature_K is not None
                else out["temperature_K"]
            )
            data["hac_eV2_A2_per_fs2"] = acf
            data["conductivity_W_per_mK"] = running_conductivity(
                acf, args.dt_fs * args.stride, temp, np.linalg.det(cells)
            )
        for key, value in data.items():
            results.setdefault(key, []).append(np.asarray(value))
        del out, data, value
        if args.max_lag is not None:
            del total, current, acf, temp
    if runner is None:
        raise ValueError("no selected frames")
    data = {}
    while results:
        key, parts = results.popitem()
        data[key] = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        del parts
    data.update(
        symbols=np.asarray(symbols[0]),
        masses_amu=masses[0],
        dt_fs=args.dt_fs,
        steps=args.steps,
        stride=args.stride,
        current_kind="potential" if args.potential_only else "total",
        subtract_mean=args.subtract_mean,
        reference_temperature_K=np.nan
        if args.temperature_K is None
        else args.temperature_K,
    )
    if args.max_lag is not None:
        data["sample_steps"] = np.arange(1, args.steps // args.stride + 1) * args.stride
        data["lag_fs"] = np.arange(args.max_lag + 1) * args.dt_fs * args.stride
        for key in ("hac_eV2_A2_per_fs2", "conductivity_W_per_mK"):
            data[key + "_mean"], data[key + "_sem"] = aggregate(data[key])
    with open(args.output, "xb") as stream:
        np.savez(stream, **data)
    if args.restart_out:
        with open(args.restart_out, "x", encoding="utf-8") as restart:
            for q_final, v_final, cell in zip(
                data["positions_A"], data["velocities_A_per_fs"], data["cells_A"]
            ):
                write_frame(
                    restart, data["symbols"], q_final, v_final, data["masses_amu"], cell
                )


if __name__ == "__main__":
    main()

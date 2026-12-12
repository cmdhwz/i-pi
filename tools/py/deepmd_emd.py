#!/usr/bin/env python3
"""Run an i-PI NVE simulation and analyze its sampled DPA4C heat current."""

import argparse
import sys
from pathlib import Path

import numpy as np

# Use the i-PI checkout containing this script, as in bin/i-pi.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ipi.engine.simulation import Simulation
from ipi.pes.dp_tools.emd import EMD
from ipi.utils.softexit import softexit
from ipi.utils.tools.heat_current import (
    aggregate,
    heat_current_acf,
    running_conductivity,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="i-PI XML input")
    parser.add_argument("--mode", choices=("nve", "centroid"), default="nve")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--heat-model", help="PT2 model with atomic outputs for heat-current sampling"
    )
    parser.add_argument("--max-lag", type=int, required=True)
    parser.add_argument("--output", default="emd.npz")
    parser.add_argument("--subtract-mean", action="store_true")
    parser.add_argument("--potential-only", action="store_true")
    args = parser.parse_args()
    if args.stride <= 0 or args.max_lag < 0:
        parser.error("--stride must be positive and --max-lag must be nonnegative")
    output = Path(args.output)
    if output.exists():
        parser.error(f"output already exists: {output}")

    with open(args.input, encoding="utf-8") as stream:
        sim = Simulation.load_from_xml(stream, request_banner=True)
    started = False
    try:
        expected = sim.tsteps // args.stride - sim.step // args.stride
        if expected <= args.max_lag:
            raise ValueError(
                f"Only {expected} samples are available from the configured run; "
                f"--max-lag {args.max_lag} requires at least {args.max_lag + 1}"
            )
        observer = EMD(sim, args.mode, args.stride, heat_model=args.heat_model)
        started = True
        sim.run(step_fn=observer.step)
    finally:
        # Preserve i-PI's registered output and restart cleanup without its
        # standalone hard-exit, so collected samples can still be saved.
        if not started:
            # No consistent production step exists yet; do not save RESTART.
            softexit.flist[:] = [
                entry for entry in softexit.flist if entry[0] != sim.softexit
            ]
        softexit.cleanup(status=sim.exit_status, message=sim.exit_message)

    steps = np.asarray(observer.steps, dtype=np.int64)
    count = len(steps)
    lanes = len(observer.systems) if args.mode == "nve" else 1
    volume = np.full(lanes, observer.volume)
    if count:
        samples = np.asarray(observer.samples, dtype=np.float64).transpose(1, 0, 2, 3)
        temperatures = np.asarray(observer.temperatures, dtype=np.float64)
        if samples.shape != (lanes, count, 2, 3) or temperatures.shape != (
            count,
            lanes,
        ):
            raise ValueError("Inconsistent observer sample shapes")
        if count > 1 and not np.all(np.diff(steps) == args.stride):
            raise ValueError("Heat-current samples are not equally spaced")
        temperature = temperatures.mean(axis=0)
        convective, potential = samples[:, :, 0, :], samples[:, :, 1, :]
    else:
        temperature = np.full(lanes, np.nan)
        convective = np.empty((lanes, 0, 3))
        potential = np.empty((lanes, 0, 3))
    total = convective + potential
    enough = count > args.max_lag
    if enough:
        current = potential if args.potential_only else total
        acf = heat_current_acf(current, args.max_lag, subtract_mean=args.subtract_mean)
        kappa = running_conductivity(
            acf, observer.dt_fs * args.stride, temperature, volume
        )
        acf_mean, acf_sem = aggregate(acf)
        kappa_mean, kappa_sem = aggregate(kappa)
    else:
        # An early EXIT still preserves every collected sample for analysis.
        acf = np.empty((lanes, 0, 3, 3))
        kappa = np.empty_like(acf)
        acf_mean = acf_sem = kappa_mean = kappa_sem = np.empty((0, 3, 3))
        print(
            f"Stopped with {count} samples; need at least {args.max_lag + 1} for the requested lag. Raw samples will be saved.",
            file=sys.stderr,
        )
    lag_fs = np.arange(acf.shape[1], dtype=np.float64) * observer.dt_fs * args.stride
    with output.open("xb") as stream:
        np.savez(
            stream,
            steps=steps,
            mode=args.mode,
            dt_fs=observer.dt_fs,
            stride=args.stride,
            lag_fs=lag_fs,
            temperature_K=temperature,
            volume_A3=volume,
            convective=convective,
            potential=potential,
            total=total,
            acf=acf,
            kappa=kappa,
            acf_mean=acf_mean,
            acf_sem=acf_sem,
            kappa_mean=kappa_mean,
            kappa_sem=kappa_sem,
            subtract_mean=args.subtract_mean,
            potential_only=args.potential_only,
        )
    print(f"Saved {count} samples to {output}")
    return 0 if enough else 1


if __name__ == "__main__":
    sys.exit(main())

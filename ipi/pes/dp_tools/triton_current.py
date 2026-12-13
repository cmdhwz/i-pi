"""Fused atomic heat-current reduction for resident DPA4C NVE."""

import torch
import triton
import triton.language as tl

from ipi.pes.deepmd import _HARTREE
from ipi.utils.units import Constants, unit_to_user

_V_AU = unit_to_user("velocity", "m/s", 1.0) * 1e-5


@triton.jit
def _current(
    V,
    M,
    E,
    W,
    OUT,
    N: tl.constexpr,
    TILES: tl.constexpr,
    V_AU: tl.constexpr,
    AMU: tl.constexpr,
    HARTREE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1)
    atom = tile * BLOCK + tl.arange(0, BLOCK)
    mask = atom < N
    index = batch * N + atom
    vx = tl.load(V + index * 3, mask, 0).to(tl.float64)
    vy = tl.load(V + index * 3 + 1, mask, 0).to(tl.float64)
    vz = tl.load(V + index * 3 + 2, mask, 0).to(tl.float64)
    mass = tl.load(M + atom, mask, 0).to(tl.float64) * AMU
    energy = tl.load(E + index, mask, 0).to(tl.float64)
    ax, ay, az = vx / V_AU, vy / V_AU, vz / V_AU
    energy += 0.5 * mass * (ax * ax + ay * ay + az * az) * HARTREE
    base = OUT + (batch * TILES + tile) * 6
    tl.store(base, tl.sum(energy * vx, 0))
    tl.store(base + 1, tl.sum(energy * vy, 0))
    tl.store(base + 2, tl.sum(energy * vz, 0))
    for j in tl.static_range(3):
        wx = tl.load(W + index * 9 + j, mask, 0).to(tl.float64)
        wy = tl.load(W + index * 9 + 3 + j, mask, 0).to(tl.float64)
        wz = tl.load(W + index * 9 + 6 + j, mask, 0).to(tl.float64)
        tl.store(base + 3 + j, tl.sum(vx * wx + vy * wy + vz * wz, 0))


def reduce_heat_current_fused(velocity, masses, atom_energy, atom_virial):
    """Return [batch, 2, 3] currents in eV Angstrom/fs."""
    batch, atoms, _ = velocity.shape
    energy = atom_energy.reshape(batch, atoms).contiguous()
    virial = atom_virial.reshape(batch, atoms, 9).contiguous()
    tiles = triton.cdiv(atoms, 128)
    partial = torch.empty(
        (batch, tiles, 6), device=velocity.device, dtype=torch.float64
    )
    _current[(tiles, batch)](
        velocity.contiguous(),
        masses.contiguous(),
        energy,
        virial,
        partial,
        atoms,
        tiles,
        _V_AU,
        Constants.amu,
        _HARTREE,
        128,
        enable_fp_fusion=False,
    )
    return partial.sum(dim=1).reshape(batch, 2, 3)

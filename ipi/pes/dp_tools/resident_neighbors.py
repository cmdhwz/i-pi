"""Device-side per-bead Verlet-list maintenance for resident dynamics."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .triton_neighbors import OrthogonalNeighbors


@triton.jit
def _prepare(
    X, REF, TRANS, BOX, WRAPPED, DIRTY, THRESHOLD, N: tl.constexpr, BLOCK: tl.constexpr
):
    bead = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    base = (bead * N + i) * 3
    x = tl.load(X + base, i < N, other=0)
    y = tl.load(X + base + 1, i < N, other=0)
    z = tl.load(X + base + 2, i < N, other=0)
    dx = x - tl.load(REF + base, i < N, other=0)
    dy = y - tl.load(REF + base + 1, i < N, other=0)
    dz = z - tl.load(REF + base + 2, i < N, other=0)
    r2 = tl.where(i < N, dx * dx + dy * dy + dz * dz, 0.0)
    first_index = tl.argmax(r2, axis=0, tie_break_left=True)
    first = tl.max(r2, axis=0)
    second = tl.max(tl.where(i != first_index, r2, 0.0), axis=0)
    dirty = libdevice.sqrt_rn(first) + libdevice.sqrt_rn(second) >= tl.load(THRESHOLD)
    tl.store(DIRTY + bead, dirty)
    if dirty:
        lx, ly, lz = (
            tl.load(BOX + bead * 3),
            tl.load(BOX + bead * 3 + 1),
            tl.load(BOX + bead * 3 + 2),
        )
        tx, ty, tz = tl.floor(x / lx) * lx, tl.floor(y / ly) * ly, tl.floor(z / lz) * lz
        tl.store(TRANS + base, tx, i < N)
        tl.store(TRANS + base + 1, ty, i < N)
        tl.store(TRANS + base + 2, tz, i < N)
        tl.store(REF + base, x, i < N)
        tl.store(REF + base + 1, y, i < N)
        tl.store(REF + base + 2, z, i < N)
        tl.store(WRAPPED + base, x - tx, i < N)
        tl.store(WRAPPED + base + 1, y - ty, i < N)
        tl.store(WRAPPED + base + 2, z - tz, i < N)


@triton.jit(do_not_specialize=["WIDTH"])
def _rebuild(
    X,
    BOX,
    DIRTY,
    CAND,
    OVERFLOW,
    N: tl.constexpr,
    R2: tl.constexpr,
    WIDTH,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    bead, atom = row // N, row % N
    if tl.load(DIRTY + bead):
        j = tl.arange(0, BLOCK)
        tl.store(CAND + row * WIDTH + j, -1, j < WIDTH)
        tl.debug_barrier()
        x, y, z = (
            tl.load(X + row * 3),
            tl.load(X + row * 3 + 1),
            tl.load(X + row * 3 + 2),
        )
        dx = tl.load(X + (bead * N + j) * 3, j < N, other=0) - x
        dy = tl.load(X + (bead * N + j) * 3 + 1, j < N, other=0) - y
        dz = tl.load(X + (bead * N + j) * 3 + 2, j < N, other=0) - z
        lx, ly, lz = (
            tl.load(BOX + bead * 3),
            tl.load(BOX + bead * 3 + 1),
            tl.load(BOX + bead * 3 + 2),
        )
        sx = tl.where(dx >= 0.5 * lx, -1, tl.where(dx < -0.5 * lx, 1, 0))
        sy = tl.where(dy >= 0.5 * ly, -1, tl.where(dy < -0.5 * ly, 1, 0))
        sz = tl.where(dz >= 0.5 * lz, -1, tl.where(dz < -0.5 * lz, 1, 0))
        dx, dy, dz = dx + sx * lx, dy + sy * ly, dz + sz * lz
        valid = (j < N) & (j != atom) & (dx * dx + dy * dy + dz * dz <= R2)
        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
        encoded = j | ((sx + 1) << 12) | ((sy + 1) << 14) | ((sz + 1) << 16)
        tl.store(CAND + row * WIDTH + rank, encoded, valid & (rank < WIDTH))
        tl.atomic_or(
            OVERFLOW + bead, (tl.sum(valid.to(tl.int32), 0) > WIDTH).to(tl.int32)
        )


class ResidentNeighbors:
    def __init__(self, coords, cells, rcut, skin, width=None):
        if (
            skin <= 0
            or not (
                cells[:, (0, 1, 2), (0, 1, 2)] > 2 * (rcut + skin) * (1 + 2**-12)
            ).all()
        ):
            raise ValueError("cell too short for the resident neighbor skin")
        self.skin, self.cells, self.rcut = skin, cells, rcut
        self.b, self.n, _ = coords.shape
        self.owner = OrthogonalNeighbors(
            coords, cells, rcut + skin, rcut, width, source_csr=False
        )
        if not self.owner._wide:
            raise ValueError(
                "resident neighbor build requires the conservative FP32 wide path"
            )
        self.reference = coords.clone()
        self.wrapped = torch.empty_like(coords, dtype=torch.float32)
        self.dirty = torch.empty(self.b, dtype=torch.bool, device=coords.device)
        self.overflow = torch.zeros(self.b, dtype=torch.int32, device=coords.device)
        self.threshold = torch.tensor(
            skin * (1 - 1e-12), dtype=torch.float64, device=coords.device
        )

    def graph(self, coords):
        block = triton.next_power_of_2(max(self.n, self.owner.width))
        _prepare[(self.b,)](
            coords,
            self.reference,
            self.owner.translation,
            self.owner.box,
            self.wrapped,
            self.dirty,
            self.threshold,
            self.n,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _rebuild[(self.b * self.n,)](
            self.wrapped,
            self.owner._build_box,
            self.dirty,
            self.owner.candidates,
            self.overflow,
            self.n,
            self.owner._build_r2,
            self.owner.width,
            block,
            num_warps=4,
        )
        return self.owner(coords.reshape(-1, 3), False)

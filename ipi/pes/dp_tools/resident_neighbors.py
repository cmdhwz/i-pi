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
        tl.store(CAND + row.to(tl.int64) * WIDTH + j, -1, j < WIDTH)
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
        tl.store(
            CAND + row.to(tl.int64) * WIDTH + rank, encoded, valid & (rank < WIDTH)
        )
        tl.atomic_or(
            OVERFLOW + bead, (tl.sum(valid.to(tl.int32), 0) > WIDTH).to(tl.int32)
        )


@triton.jit
def _build_reverse(
    CAND,
    DIRTY,
    REVERSE,
    OVERFLOW,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    row = tl.program_id(0)
    bead, atom = row // N, row % N
    if tl.load(DIRTY + bead):
        k = tl.arange(0, BLOCK)
        encoded = tl.load(CAND + row.to(tl.int64) * WIDTH + k, k < WIDTH, other=-1)
        valid = (k < WIDTH) & (encoded >= 0)
        neighbor = encoded & 4095
        other_row = bead * N + tl.where(valid, neighbor, 0)
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = tl.full((BLOCK,), WIDTH, tl.int32)
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            entry = tl.load(
                CAND + other_row.to(tl.int64) * WIDTH + mid,
                valid & (mid < WIDTH),
                other=-1,
            )
            key = tl.where(entry >= 0, entry & 4095, N)
            advance = (lo < hi) & (key < atom)
            hi = tl.where((lo < hi) & ~advance, mid, hi)
            lo = tl.where(advance, mid + 1, lo)
        entry = tl.load(
            CAND + other_row.to(tl.int64) * WIDTH + lo, valid & (lo < WIDTH), other=-1
        )
        found = valid & (entry >= 0) & ((entry & 4095) == atom)
        tl.store(
            REVERSE + row.to(tl.int64) * WIDTH + k,
            tl.where(found, other_row.to(tl.int64) * WIDTH + lo, -1),
            k < WIDTH,
        )
        missing = tl.sum((valid & ~found).to(tl.int32), 0) > 0
        tl.atomic_or(OVERFLOW + bead, missing.to(tl.int32) * 2)


class ResidentNeighbors:
    def __init__(self, coords, cells, rcut, skin, width=None, *, heat=False):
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
        self.owner._resident_mask_source = True
        if self.n >= 2048:
            self.owner.compact = "mask"
        if not self.owner._wide:
            raise ValueError(
                "resident neighbor build requires the conservative FP32 wide path"
            )
        self.reference = coords.clone()
        self.wrapped = torch.empty_like(coords, dtype=torch.float32)
        self.dirty = torch.empty(self.b, dtype=torch.bool, device=coords.device)
        self.overflow = torch.zeros(self.b, dtype=torch.int32, device=coords.device)
        self.heat = heat
        if heat:
            rows = self.b * self.n
            capacity = rows * self.owner.width
            self.owner.reverse_order = torch.empty(
                capacity,
                dtype=torch.int32 if capacity <= 2**31 - 1 else torch.int64,
                device=coords.device,
            )
            self.owner.reverse_rows = (
                torch.arange(rows + 1, dtype=torch.int64, device=coords.device)
                * self.owner.width
            )
            self.dirty.fill_(True)
            self._update_reverse()
        self.threshold = torch.tensor(
            skin * (1 - 1e-12), dtype=torch.float64, device=coords.device
        )

    def _update_reverse(self):
        _build_reverse[(self.b * self.n,)](
            self.owner.candidates,
            self.dirty,
            self.owner.reverse_order,
            self.overflow,
            self.n,
            self.owner.width,
            triton.next_power_of_2(self.owner.width),
            self.owner.width.bit_length(),
            num_warps=4,
        )

    def graph(self, coords, sample_source=False):
        if sample_source and not self.heat:
            raise ValueError("source CSR requires heat=True")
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
        if self.heat:
            self._update_reverse()
        return self.owner(coords.reshape(-1, 3), sample_source)

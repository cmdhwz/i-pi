"""Optional orthorhombic, minimum-image neighbor kernels."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_partial(
    X, BOX, BEADS, TRANSLATION, WRAPPED, N: tl.constexpr, BLOCK: tl.constexpr
):
    local_bead = tl.program_id(0)
    bead = tl.load(BEADS + local_bead)
    atom = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = atom < N
    for component in range(3):
        position = tl.load(X + (local_bead * N + atom) * 3 + component, valid, other=0)
        length = tl.load(BOX + bead * 3 + component)
        shift = tl.floor(position / length) * length
        tl.store(TRANSLATION + (bead * N + atom) * 3 + component, shift, valid)
        tl.store(
            WRAPPED + (local_bead * N + atom) * 3 + component, position - shift, valid
        )


@triton.jit(do_not_specialize=["WIDTH"])
def _build(
    X,
    L,
    COUNTS,
    CAND,
    N: tl.constexpr,
    R2: tl.constexpr,
    WIDTH,
    BLOCK: tl.constexpr,
    BEADS=None,
):
    local_row = tl.program_id(0)
    local_bead = local_row // N
    bead = tl.load(BEADS + local_bead) if BEADS is not None else local_bead
    atom = local_row % N
    row = bead * N + atom
    j = tl.arange(0, BLOCK)
    x = tl.load(X + local_row * 3 + 0)
    y = tl.load(X + local_row * 3 + 1)
    z = tl.load(X + local_row * 3 + 2)
    dx = tl.load(X + (local_bead * N + j) * 3 + 0, j < N, other=0) - x
    dy = tl.load(X + (local_bead * N + j) * 3 + 1, j < N, other=0) - y
    dz = tl.load(X + (local_bead * N + j) * 3 + 2, j < N, other=0) - z
    lx = tl.load(L + bead * 3 + 0)
    ly = tl.load(L + bead * 3 + 1)
    lz = tl.load(L + bead * 3 + 2)
    sx = tl.where(dx >= 0.5 * lx, -1, tl.where(dx < -0.5 * lx, 1, 0))
    sy = tl.where(dy >= 0.5 * ly, -1, tl.where(dy < -0.5 * ly, 1, 0))
    sz = tl.where(dz >= 0.5 * lz, -1, tl.where(dz < -0.5 * lz, 1, 0))
    dx += sx * lx
    dy += sy * ly
    dz += sz * lz
    valid = (j < N) & (j != atom) & (dx * dx + dy * dy + dz * dz <= R2)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    # Low 12 bits hold the atom; three 2-bit fields encode image shifts -1..1.
    encoded = j | ((sx + 1) << 12) | ((sy + 1) << 14) | ((sz + 1) << 16)
    tl.store(CAND + row.to(tl.int64) * WIDTH + rank, encoded, valid & (rank < WIDTH))
    count = tl.sum(valid.to(tl.int32), 0)
    if BEADS is not None:
        tl.store(CAND + row.to(tl.int64) * WIDTH + j, -1, (j >= count) & (j < WIDTH))
    tl.store(COUNTS + local_row, count)


@triton.jit
def _build_cell(
    X,
    L,
    CELL,
    ORDER,
    OFFSETS,
    COUNTS,
    CAND,
    N: tl.constexpr,
    R2: tl.constexpr,
    WIDTH,
    NX: tl.constexpr,
    NY: tl.constexpr,
    NZ: tl.constexpr,
    OCC: tl.constexpr,
    BLOCK: tl.constexpr,
    BEADS=None,
):
    local_row = tl.program_id(0)
    local_bead = local_row // N
    bead = tl.load(BEADS + local_bead) if BEADS is not None else local_bead
    atom = local_row % N
    row = bead * N + atom
    cell = tl.load(CELL + local_row) % (NX * NY * NZ)
    cx = cell // (NY * NZ)
    cy = (cell // NZ) % NY
    cz = cell % NZ
    k = tl.arange(0, BLOCK)
    group = k // OCC
    gy: tl.constexpr = 2 if NY == 2 else 3
    gz: tl.constexpr = 2 if NZ == 2 else 3
    gx: tl.constexpr = 2 if NX == 2 else 3
    ox = group // (gy * gz) - 1
    oy = (group // gz) % gy - 1
    oz = group % gz - 1
    valid_cell = group < gx * gy * gz
    nx = (cx + ox + NX) % NX
    ny = (cy + oy + NY) % NY
    nz = (cz + oz + NZ) % NZ
    key = local_bead * (NX * NY * NZ) + (nx * NY + ny) * NZ + nz
    start = tl.load(OFFSETS + key, valid_cell, other=0)
    end = tl.load(OFFSETS + key + 1, valid_cell, other=0)
    index = start + k % OCC
    j = tl.load(ORDER + index, valid_cell & (index < end), other=N) % (N + 1)
    x = tl.load(X + local_row * 3 + 0)
    y = tl.load(X + local_row * 3 + 1)
    z = tl.load(X + local_row * 3 + 2)
    dx = tl.load(X + (local_bead * N + j) * 3 + 0, j < N, other=0) - x
    dy = tl.load(X + (local_bead * N + j) * 3 + 1, j < N, other=0) - y
    dz = tl.load(X + (local_bead * N + j) * 3 + 2, j < N, other=0) - z
    lx = tl.load(L + bead * 3 + 0)
    ly = tl.load(L + bead * 3 + 1)
    lz = tl.load(L + bead * 3 + 2)
    sx = tl.where(dx >= 0.5 * lx, -1, tl.where(dx < -0.5 * lx, 1, 0))
    sy = tl.where(dy >= 0.5 * ly, -1, tl.where(dy < -0.5 * ly, 1, 0))
    sz = tl.where(dz >= 0.5 * lz, -1, tl.where(dz < -0.5 * lz, 1, 0))
    dx += sx * lx
    dy += sy * ly
    dz += sz * lz
    valid = (j < N) & (j != atom) & (dx * dx + dy * dy + dz * dz <= R2)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    encoded = j | ((sx + 1) << 12) | ((sy + 1) << 14) | ((sz + 1) << 16)
    tl.store(CAND + row.to(tl.int64) * WIDTH + rank, encoded, valid & (rank < WIDTH))
    count = tl.sum(valid.to(tl.int32), 0)
    if BEADS is not None:
        tl.store(CAND + row.to(tl.int64) * WIDTH + k, -1, (k >= count) & (k < WIDTH))
    tl.store(COUNTS + local_row, count)


@triton.jit
def _sort_cell_candidates(
    CAND, N: tl.constexpr, WIDTH, BLOCK: tl.constexpr, BEADS=None
):
    local_row = tl.program_id(0)
    bead = tl.load(BEADS + local_row // N) if BEADS is not None else local_row // N
    row = bead * N + local_row % N
    k = tl.arange(0, BLOCK)
    encoded = tl.load(CAND + row.to(tl.int64) * WIDTH + k, k < WIDTH, other=-1)
    # Sort by atom number while carrying the six image bits with it.
    key = tl.where(encoded >= 0, ((encoded & 4095) << 6) | (encoded >> 12), 0x7FFFFFFF)
    key = tl.sort(key, descending=False)
    encoded = tl.where(key == 0x7FFFFFFF, -1, (key >> 6) | ((key & 63) << 12))
    tl.store(CAND + row.to(tl.int64) * WIDTH + k, encoded, k < WIDTH)


@triton.jit
def _geometry(X, L, CAND, N: tl.constexpr, WIDTH, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    bead = row // N
    k = tl.arange(0, BLOCK)
    encoded = tl.load(CAND + row.to(tl.int64) * WIDTH + k, k < WIDTH, other=-1)
    good = (k < WIDTH) & (encoded >= 0)
    j = encoded & 4095
    x = tl.load(X + row * 3 + 0)
    y = tl.load(X + row * 3 + 1)
    z = tl.load(X + row * 3 + 2)
    dx = tl.load(X + (bead * N + j) * 3 + 0, good, other=0) - x
    dy = tl.load(X + (bead * N + j) * 3 + 1, good, other=0) - y
    dz = tl.load(X + (bead * N + j) * 3 + 2, good, other=0) - z
    lx = tl.load(L + bead * 3 + 0)
    ly = tl.load(L + bead * 3 + 1)
    lz = tl.load(L + bead * 3 + 2)
    sx = (encoded >> 12) & 3
    sy = (encoded >> 14) & 3
    sz = (encoded >> 16) & 3
    dx += tl.where(sx == 0, -lx, tl.where(sx == 2, lx, 0.0))
    dy += tl.where(sy == 0, -ly, tl.where(sy == 2, ly, 0.0))
    dz += tl.where(sz == 0, -lz, tl.where(sz == 2, lz, 0.0))
    return good, bead * N + j, dx, dy, dz


@triton.jit(do_not_specialize=["WIDTH"])
def _active(
    X,
    L,
    CAND,
    COUNTS,
    TEMP_SRC,
    TEMP_VEC,
    N: tl.constexpr,
    WIDTH,
    R2: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK=None,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    good, source, dx, dy, dz = _geometry(X, L, CAND, N, WIDTH, BLOCK)
    rr = dx * dx + dy * dy + dz * dz
    valid = good & (rr > 1e-10) & (rr < R2)
    if MASK is not None:
        bits = tl.reshape(valid.to(tl.uint32), (BLOCK // 32, 32))
        shifts = tl.arange(0, 32).to(tl.uint32)
        packed = tl.sum(bits << shifts[None, :], axis=1).to(tl.uint32)
        tl.store(MASK + row * (BLOCK // 32) + tl.arange(0, BLOCK // 32), packed)
    else:
        local = row.to(tl.int64) * WIDTH + k
        tl.store(TEMP_SRC + local, tl.where(valid, source, -1), k < WIDTH)
        tl.store(TEMP_VEC + local * 3 + 0, dx, valid)
        tl.store(TEMP_VEC + local * 3 + 1, dy, valid)
        tl.store(TEMP_VEC + local * 3 + 2, dz, valid)
    tl.store(COUNTS + row, tl.sum(valid.to(tl.int64), 0))


@triton.jit
def _write_edges(
    ROWS, SRC, VEC, WIDTH, source, dx, dy, dz, valid, BLOCK: tl.constexpr, EDGE_MAP=None
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    local = row.to(tl.int64) * WIDTH + k
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    dst = tl.load(ROWS + row) + rank
    if EDGE_MAP is not None:
        tl.store(EDGE_MAP + local, tl.where(valid, dst, -1), k < WIDTH)
    tl.store(SRC + dst, source, valid)
    tl.store(VEC + dst * 3 + 0, dx, valid)
    tl.store(VEC + dst * 3 + 1, dy, valid)
    tl.store(VEC + dst * 3 + 2, dz, valid)
    total = tl.load(ROWS + tl.num_programs(0))
    tail = (k < WIDTH) & (local >= total)
    tl.store(SRC + local, 0, tail)
    tl.store(VEC + local * 3 + 0, 0, tail)
    tl.store(VEC + local * 3 + 1, 0, tail)
    tl.store(VEC + local * 3 + 2, 0, tail)


@triton.jit(do_not_specialize=["WIDTH"])
def _compact(
    TEMP_SRC,
    TEMP_VEC,
    ROWS,
    SRC,
    VEC,
    WIDTH,
    BLOCK: tl.constexpr,
    EDGE_MAP=None,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    local = row.to(tl.int64) * WIDTH + k
    source = tl.load(TEMP_SRC + local, k < WIDTH, other=-1)
    valid = (k < WIDTH) & (source >= 0)
    dx = tl.load(TEMP_VEC + local * 3 + 0, valid, other=0)
    dy = tl.load(TEMP_VEC + local * 3 + 1, valid, other=0)
    dz = tl.load(TEMP_VEC + local * 3 + 2, valid, other=0)
    _write_edges(ROWS, SRC, VEC, WIDTH, source, dx, dy, dz, valid, BLOCK, EDGE_MAP)


@triton.jit(do_not_specialize=["WIDTH"])
def _compact_mask(
    X,
    L,
    CAND,
    MASK,
    ROWS,
    SRC,
    VEC,
    N: tl.constexpr,
    WIDTH,
    BLOCK: tl.constexpr,
    EDGE_MAP=None,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    good, source, dx, dy, dz = _geometry(X, L, CAND, N, WIDTH, BLOCK)
    bits = tl.load(MASK + row * (BLOCK // 32) + k // 32).to(tl.uint32)
    valid = good & (((bits >> (k % 32).to(tl.uint32)) & 1) != 0)
    _write_edges(ROWS, SRC, VEC, WIDTH, source, dx, dy, dz, valid, BLOCK, EDGE_MAP)


@triton.jit
def _reverse(
    ORDER, ENDS, EDGE_MAP, COUNTS, ROWS, RESULT, BLOCK: tl.constexpr, FILL: tl.constexpr
):
    source = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    start = tl.load(ENDS + source)
    end = tl.load(ENDS + source + 1)
    candidate = tl.load(ORDER + start + k, start + k < end, other=0)
    edge = tl.load(EDGE_MAP + candidate, (start + k < end) & (candidate >= 0), other=-1)
    valid = (start + k < end) & (candidate >= 0) & (edge >= 0)
    if FILL:
        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
        position = tl.load(ROWS + source) + rank
        tl.store(RESULT + position, edge, valid)
    else:
        tl.store(COUNTS + source, tl.sum(valid.to(tl.int64), 0))


def estimate_width(n, cells, radius):
    volume = (cells[:, 0, 0] * cells[:, 1, 1] * cells[:, 2, 2]).min()
    estimate = 1.03 * n * (4.0 / 3.0) * math.pi * radius**3 / volume
    return max(32, min(n, math.ceil(estimate / 32) * 32))


class OrthogonalNeighbors:
    def __init__(
        self,
        coords,
        cells,
        radius,
        rcut,
        width=None,
        *,
        source_csr=False,
        compact="auto",
        build="auto",
    ):
        self.batch, self.n, _ = coords.shape
        self.rcut = rcut
        self.source_csr = source_csr
        self.compact = compact
        self.build = build
        self.box = torch.as_tensor(
            cells[:, (0, 1, 2), (0, 1, 2)].copy(), device=coords.device
        )
        lengths = cells[:, (0, 1, 2), (0, 1, 2)]
        self._cell_shape = tuple(
            max(2, int(length / (radius * (1 + 2**-10))))
            for length in lengths.min(axis=0)
        )
        expanded = radius * (1 + 2**-12)
        # At L <= 128r, 16 FP32 epsilons of L bound the accumulated
        # conversion, subtraction, image-shift and norm rounding by 2^-12 r.
        # The expanded radius therefore conservatively includes boundary edges.
        limits = torch.finfo(torch.float32)
        self._wide = (
            math.isfinite(expanded * expanded)
            and limits.tiny <= radius * radius
            and expanded * expanded <= limits.max
            and (lengths <= 128 * radius).all()
            and (lengths > 2 * expanded).all()
        )
        self._build_box = self.box.to(torch.float32) if self._wide else self.box
        self._build_r2 = expanded * expanded if self._wide else radius * radius
        rows = self.batch * self.n
        self.translation = torch.empty_like(coords)
        self.width = (
            width if width is not None else estimate_width(self.n, cells, radius)
        )
        self.candidates = torch.empty(
            (rows, self.width), dtype=torch.int32, device=coords.device
        )
        self.placeholder = torch.zeros(2, dtype=torch.int64, device=coords.device)
        if self.source_csr:
            self.reverse_order = torch.empty(
                rows * self.width,
                dtype=torch.int32 if rows * self.width <= 2**31 - 1 else torch.int64,
                device=coords.device,
            )
            self.reverse_rows = torch.empty(
                rows + 1, dtype=torch.int64, device=coords.device
            )
        maximum = self.rebuild(coords)
        if maximum > self.width:
            self.width = math.ceil(maximum / 32) * 32
            self.candidates = torch.empty(
                (rows, self.width), dtype=torch.int32, device=coords.device
            )
            if self.source_csr:
                self.reverse_order = torch.empty(
                    rows * self.width,
                    dtype=torch.int32
                    if rows * self.width <= 2**31 - 1
                    else torch.int64,
                    device=coords.device,
                )
            self.rebuild(coords)

    def rebuild(self, coords, beads=None):
        """Rebuild all beads, or selected beads from a compact coordinate batch."""
        if beads is None:
            if coords.shape != (self.batch, self.n, 3):
                raise ValueError("full rebuild requires all bead coordinates")
            box = self.box[:, None, :]
            self.translation.copy_(torch.floor(coords / box) * box)
            x = (coords - self.translation).reshape(-1, 3)
            rows = self.batch * self.n
            self.candidates.fill_(-1)
            bead_indices = None
        else:
            if self.source_csr:
                raise ValueError("partial rebuilding does not support source CSR")
            if coords.shape != (len(beads), self.n, 3):
                raise ValueError("partial rebuild requires compact bead coordinates")
            bead_indices = torch.as_tensor(
                beads, dtype=torch.int64, device=coords.device
            )
            rows = len(beads) * self.n
            x = torch.empty(
                (rows, 3),
                dtype=torch.float32 if self._wide else torch.float64,
                device=coords.device,
            )
            _prepare_partial[(len(beads), triton.cdiv(self.n, 128))](
                coords,
                self.box,
                bead_indices,
                self.translation,
                x,
                self.n,
                128,
                num_warps=4,
                enable_fp_fusion=False,
            )
        if self._wide and beads is None:
            x = x.to(torch.float32)
        counts = torch.empty(rows, dtype=torch.int32, device=coords.device)
        block = triton.next_power_of_2(self.n)
        cell_args = self._cell_args(x, bead_indices) if self.build == "cell" else None
        if cell_args is not None:
            cell, order, offsets, occ, cell_block = cell_args
            _build_cell[(rows,)](
                x,
                self._build_box,
                cell,
                order,
                offsets,
                counts,
                self.candidates,
                self.n,
                self._build_r2,
                self.width,
                *self._cell_shape,
                occ,
                cell_block,
                bead_indices,
                num_warps=4,
            )
            _sort_cell_candidates[(rows,)](
                self.candidates,
                self.n,
                self.width,
                triton.next_power_of_2(self.width),
                bead_indices,
                num_warps=4,
            )
        else:
            _build[(rows,)](
                x,
                self._build_box,
                counts,
                self.candidates,
                self.n,
                self._build_r2,
                self.width,
                block,
                bead_indices,
                num_warps=4,
            )
        maximum = counts.max()
        if self.source_csr:
            encoded = self.candidates
            bead = (
                torch.arange(rows, dtype=torch.int32, device=coords.device)[:, None]
                // self.n
            )
            keys = torch.where(
                encoded >= 0, bead * self.n + (encoded & 4095), rows
            ).reshape(-1)
            sorted_keys, order = torch.sort(keys, stable=True)
            self.reverse_order.copy_(order)
            self.reverse_rows.copy_(
                torch.searchsorted(
                    sorted_keys,
                    torch.arange(rows + 1, dtype=torch.int32, device=coords.device),
                )
            )
            maximum = torch.maximum(
                maximum, (self.reverse_rows[1:] - self.reverse_rows[:-1]).max()
            )
        return int(maximum.item())

    def _cell_args(self, x, beads):
        nx, ny, nz = self._cell_shape
        cells = nx * ny * nz
        batch = x.shape[0] // self.n
        if cells * batch > 8_000_000:
            return None
        box = self._build_box if beads is None else self._build_box[beads]
        dimensions = torch.tensor((nx, ny, nz), device=x.device, dtype=x.dtype)
        xyz = torch.floor(x.reshape(batch, self.n, 3) / box[:, None, :] * dimensions)
        xyz = torch.minimum(torch.maximum(xyz, torch.zeros_like(xyz)), dimensions - 1)
        xyz = xyz.to(torch.int64)
        cell = (xyz[..., 0] * ny + xyz[..., 1]) * nz + xyz[..., 2]
        cell += torch.arange(batch, device=x.device)[:, None] * cells
        cell = cell.reshape(-1)
        order = torch.argsort(cell, stable=True)
        offsets = torch.searchsorted(
            cell[order], torch.arange(batch * cells + 1, device=x.device)
        )
        occ = int((offsets[1:] - offsets[:-1]).max().item())
        occ = triton.next_power_of_2(max(1, occ))
        neighbors = (
            (2 if nx == 2 else 3) * (2 if ny == 2 else 3) * (2 if nz == 2 else 3)
        )
        block = triton.next_power_of_2(max(self.width, neighbors * occ))
        if block > 8192 or block > 2 * triton.next_power_of_2(self.n):
            return None
        # ORDER contains flattened indices; convert to indices within each bead.
        return cell, order.remainder(self.n), offsets, occ, block

    def __call__(self, x, sample_source=False):
        rows_count = self.batch * self.n
        # Each atom moved less than half the skin since rebuilding. Any edge
        # inside the cutoff therefore retains its cached periodic image.
        x = (x.reshape(self.batch, self.n, 3) - self.translation).reshape(-1, 3)
        counts = torch.empty(rows_count, dtype=torch.int64, device=x.device)
        block = triton.next_power_of_2(self.width)
        use_mask = (
            not self.source_csr
            and not sample_source
            and self.batch >= 8
            and block >= 32
        )
        if getattr(self, "compact", "auto") == "cache":
            use_mask = False
        elif getattr(self, "compact", "auto") == "mask":
            if sample_source and not getattr(self, "_resident_mask_source", False):
                raise ValueError("mask compaction does not support source CSR")
            use_mask = True
        if use_mask and getattr(self, "_resident_mask_source", False):
            block = max(32, block)
        mask = temp_source = temp_vectors = None
        if use_mask:
            mask = torch.empty(
                (rows_count, block // 32), dtype=torch.uint32, device=x.device
            )
        else:
            temp_source = torch.empty(
                (rows_count, self.width), dtype=torch.int32, device=x.device
            )
            temp_vectors = torch.empty(
                (rows_count, self.width, 3), dtype=torch.float32, device=x.device
            )
        _active[(rows_count,)](
            x,
            self.box,
            self.candidates,
            counts,
            temp_source,
            temp_vectors,
            self.n,
            self.width,
            self.rcut**2,
            block,
            mask,
            num_warps=4,
        )
        rows = torch.cat((self.placeholder[:1], counts.cumsum(0)))
        capacity = rows_count * self.width
        source = torch.empty(capacity, dtype=torch.uint32, device=x.device)
        vectors = torch.empty((capacity, 3), dtype=torch.float32, device=x.device)
        edge_map = (
            torch.empty(
                capacity,
                dtype=torch.int32 if capacity <= 2**31 - 1 else torch.int64,
                device=x.device,
            )
            if sample_source
            else None
        )
        if use_mask:
            _compact_mask[(rows_count,)](
                x,
                self.box,
                self.candidates,
                mask,
                rows,
                source,
                vectors,
                self.n,
                self.width,
                block,
                edge_map,
                num_warps=2,
            )
        else:
            _compact[(rows_count,)](
                temp_source,
                temp_vectors,
                rows,
                source,
                vectors,
                self.width,
                block,
                edge_map,
                num_warps=2,
            )
        if sample_source:
            source_counts = torch.empty(rows_count, dtype=torch.int64, device=x.device)
            _reverse[(rows_count,)](
                self.reverse_order,
                self.reverse_rows,
                edge_map,
                source_counts,
                rows,
                edge_map,
                block,
                False,
                num_warps=4,
            )
            source_rows = torch.cat((self.placeholder[:1], source_counts.cumsum(0)))
            source_order = torch.zeros(capacity, dtype=torch.int64, device=x.device)
            _reverse[(rows_count,)](
                self.reverse_order,
                self.reverse_rows,
                edge_map,
                source_counts,
                source_rows,
                source_order,
                block,
                True,
                num_warps=4,
            )
            return source, vectors, rows, source_rows, source_order
        return source, vectors, rows, self.placeholder, self.placeholder

"""Optional orthorhombic, minimum-image neighbor kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _minimum_image(delta, length):
    delta = tl.where(delta >= 0.5 * length, delta - length, delta)
    return tl.where(delta < -0.5 * length, delta + length, delta)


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
    FILL: tl.constexpr,
):
    row = tl.program_id(0)
    bead = row // N
    atom = row % N
    j = tl.arange(0, BLOCK)
    x = tl.load(X + row * 3 + 0)
    y = tl.load(X + row * 3 + 1)
    z = tl.load(X + row * 3 + 2)
    dx = tl.load(X + (bead * N + j) * 3 + 0, j < N, other=0) - x
    dy = tl.load(X + (bead * N + j) * 3 + 1, j < N, other=0) - y
    dz = tl.load(X + (bead * N + j) * 3 + 2, j < N, other=0) - z
    lx = tl.load(L + bead * 3 + 0)
    ly = tl.load(L + bead * 3 + 1)
    lz = tl.load(L + bead * 3 + 2)
    dx = _minimum_image(dx, lx)
    dy = _minimum_image(dy, ly)
    dz = _minimum_image(dz, lz)
    valid = (j < N) & (j != atom) & (dx * dx + dy * dy + dz * dz <= R2)
    if FILL:
        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
        tl.store(CAND + row * WIDTH + rank, j, valid)
    else:
        tl.store(COUNTS + row, tl.sum(valid.to(tl.int32), 0))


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
):
    row = tl.program_id(0)
    bead = row // N
    k = tl.arange(0, BLOCK)
    j = tl.load(CAND + row * WIDTH + k, k < WIDTH, other=-1)
    good = (k < WIDTH) & (j >= 0)
    x = tl.load(X + row * 3 + 0)
    y = tl.load(X + row * 3 + 1)
    z = tl.load(X + row * 3 + 2)
    dx = tl.load(X + (bead * N + j) * 3 + 0, good, other=0) - x
    dy = tl.load(X + (bead * N + j) * 3 + 1, good, other=0) - y
    dz = tl.load(X + (bead * N + j) * 3 + 2, good, other=0) - z
    lx = tl.load(L + bead * 3 + 0)
    ly = tl.load(L + bead * 3 + 1)
    lz = tl.load(L + bead * 3 + 2)
    dx = _minimum_image(dx, lx)
    dy = _minimum_image(dy, ly)
    dz = _minimum_image(dz, lz)
    rr = dx * dx + dy * dy + dz * dz
    valid = good & (rr > 1e-10) & (rr < R2)
    local = row * WIDTH + k
    tl.store(TEMP_SRC + local, tl.where(valid, bead * N + j, -1), k < WIDTH)
    tl.store(TEMP_VEC + local * 3 + 0, dx, valid)
    tl.store(TEMP_VEC + local * 3 + 1, dy, valid)
    tl.store(TEMP_VEC + local * 3 + 2, dz, valid)
    tl.store(COUNTS + row, tl.sum(valid.to(tl.int64), 0))


@triton.jit(do_not_specialize=["WIDTH"])
def _compact(TEMP_SRC, TEMP_VEC, ROWS, SRC, VEC, WIDTH, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    local = row * WIDTH + k
    source = tl.load(TEMP_SRC + local, k < WIDTH, other=-1)
    valid = (k < WIDTH) & (source >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    dst = tl.load(ROWS + row) + rank
    dx = tl.load(TEMP_VEC + local * 3 + 0, valid, other=0)
    dy = tl.load(TEMP_VEC + local * 3 + 1, valid, other=0)
    dz = tl.load(TEMP_VEC + local * 3 + 2, valid, other=0)
    tl.store(SRC + dst, source, valid)
    tl.store(VEC + dst * 3 + 0, dx, valid)
    tl.store(VEC + dst * 3 + 1, dy, valid)
    tl.store(VEC + dst * 3 + 2, dz, valid)


class OrthogonalNeighbors:
    def __init__(self, coords, cells, radius, rcut):
        self.batch, self.n, _ = coords.shape
        self.rcut = rcut
        self.box = torch.as_tensor(
            cells[:, (0, 1, 2), (0, 1, 2)].copy(), device=coords.device
        )
        x = self._wrap(coords)
        rows = self.batch * self.n
        counts = torch.empty(rows, dtype=torch.int32, device=coords.device)
        block = triton.next_power_of_2(self.n)
        _build[(rows,)](
            x,
            self.box,
            counts,
            counts,
            self.n,
            radius * radius,
            0,
            block,
            False,
            num_warps=8,
        )
        self.width = int(counts.max().item())
        self.candidates = torch.full(
            (rows, self.width), -1, dtype=torch.int32, device=coords.device
        )
        if self.width:
            _build[(rows,)](
                x,
                self.box,
                counts,
                self.candidates,
                self.n,
                radius * radius,
                self.width,
                block,
                True,
                num_warps=8,
            )
        self.placeholder = torch.zeros(2, dtype=torch.int64, device=coords.device)

    def _wrap(self, coords):
        coords = coords.reshape(self.batch, self.n, 3)
        box = self.box[:, None, :]
        return (coords - torch.floor(coords / box) * box).reshape(-1, 3)

    def __call__(self, x):
        rows_count = self.batch * self.n
        if self.width == 0:
            rows = torch.zeros(rows_count + 1, dtype=torch.int64, device=x.device)
            source = torch.zeros(2, dtype=torch.uint32, device=x.device)
            vectors = torch.zeros((2, 3), dtype=torch.float32, device=x.device)
            return source, vectors, rows, self.placeholder, self.placeholder
        x = self._wrap(x)
        counts = torch.empty(rows_count, dtype=torch.int64, device=x.device)
        block = triton.next_power_of_2(max(1, self.width))
        temp_source = torch.empty(
            (rows_count, self.width), dtype=torch.int32, device=x.device
        )
        temp_vectors = torch.empty(
            (rows_count, self.width, 3), dtype=torch.float32, device=x.device
        )
        # Filter in FP64 and stage FP32 vectors so compaction avoids recomputing distances.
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
            num_warps=2,
        )
        rows = torch.cat((self.placeholder[:1], counts.cumsum(0)))
        capacity = max(2, rows_count * self.width)
        source = torch.zeros(capacity, dtype=torch.uint32, device=x.device)
        vectors = torch.zeros((capacity, 3), dtype=torch.float32, device=x.device)
        _compact[(rows_count,)](
            temp_source,
            temp_vectors,
            rows,
            source,
            vectors,
            self.width,
            block,
            num_warps=2,
        )
        return source, vectors, rows, self.placeholder, self.placeholder

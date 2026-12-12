"""Cached periodic neighbor lists for batched DeePMD inference."""

from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree


class Neighbors:
    def __init__(
        self,
        rcut,
        device,
        *,
        source_csr=True,
        heat_current=False,
        skin=None,
        rebuild_fraction=1.0,
        compact="auto",
        build="auto",
    ):
        self.rcut = float(rcut)
        if self.rcut <= 0:
            raise ValueError("rcut must be positive")
        skin = None if skin is None else float(skin)
        rebuild_fraction = float(rebuild_fraction)
        if skin is not None and (not np.isfinite(skin) or skin <= 0):
            raise ValueError("skin must be positive and finite")
        if not np.isfinite(rebuild_fraction) or not 0 < rebuild_fraction <= 1:
            raise ValueError("rebuild_fraction must be in (0, 1]")
        if compact not in ("auto", "mask", "cache"):
            raise ValueError("compact must be auto, mask, or cache")
        if build not in ("auto", "dense", "cell"):
            raise ValueError("build must be auto, dense, or cell")
        self._requested_skin = None if skin is None else float(skin)
        self.skin = 0.2 * self.rcut if skin is None else float(skin)
        self.rebuild_fraction = float(rebuild_fraction)
        self.compact = compact
        self.build = build
        self.device = torch.device(device)
        self.model_source_csr = source_csr
        self.heat_current = heat_current
        self.sample_heat = heat_current
        self.source_csr = source_csr or heat_current
        self._coords = None
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._graph_stream = None
        self._orthogonal = None
        self._rebuild_x = None

    def _build(self, coords, cells):
        batch, n, _ = coords.shape
        radius = self.rcut + self.skin
        destinations, sources, offsets = [], [], []
        for b in range(batch):
            cell = cells[b]
            inv = np.linalg.inv(cell)
            fractional = coords[b] @ inv
            wraps = np.floor(fractional).astype(np.int64)
            wrapped = coords[b] - wraps @ cell
            tree = cKDTree(wrapped)
            extent = wrapped.max(axis=0) - wrapped.min(axis=0)
            bounds = np.ceil(radius * np.linalg.norm(inv, axis=0)).astype(int)
            for image in product(*(range(-v, v + 1) for v in bounds)):
                shift = np.asarray(image, dtype=np.int64)
                displacement = shift @ cell
                gap = np.maximum(0, np.abs(displacement) - extent)
                if gap @ gap > radius**2:
                    continue
                shifted_tree = (
                    tree if not np.any(shift) else cKDTree(wrapped + displacement)
                )
                pairs = tree.sparse_distance_matrix(
                    shifted_tree, radius, output_type="ndarray"
                )
                d, s = pairs["i"], pairs["j"]
                lattice = shift - wraps[s] + wraps[d]
                keep = (d != s) | np.any(lattice != 0, axis=1)
                d, s, lattice = d[keep], s[keep], lattice[keep]
                destinations.append(b * n + d)
                sources.append(b * n + s)
                offsets.append(lattice @ cell)
        dst = (
            np.concatenate(destinations)
            if destinations
            else np.empty(0, dtype=np.int64)
        )
        src = np.concatenate(sources) if sources else np.empty(0, dtype=np.int64)
        off = np.concatenate(offsets) if offsets else np.empty((0, 3), dtype=np.float64)
        order = np.argsort(dst, kind="stable")
        dst, src, off = dst[order], src[order], off[order]
        self._dst = torch.as_tensor(dst, device=self.device)
        self._src = torch.as_tensor(src, device=self.device)
        self._offset = torch.as_tensor(off, device=self.device)
        self._dest_ends = torch.as_tensor(
            np.searchsorted(dst, np.arange(batch * n + 1)), device=self.device
        )
        if self.source_csr:
            source_order = np.argsort(src, kind="stable")
            self._source_order = torch.as_tensor(source_order, device=self.device)
            self._source_ends = torch.as_tensor(
                np.searchsorted(src[source_order], np.arange(batch * n + 1)),
                device=self.device,
            )
        self._finish_build(coords, cells)

    def _finish_build(self, coords, cells):
        count = self._src.numel()
        self._candidate_index = torch.arange(count, device=self.device)
        self._capacity_index = torch.arange(max(2, count), device=self.device)
        self._zero = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._placeholder = torch.zeros(2, dtype=torch.int64, device=self.device)
        self._coords = coords.copy()
        self._cells = cells.copy()

    def _image_shifts(self, coords, cells):
        radius = self.rcut + self.skin
        inv = np.linalg.inv(cells)
        bounds = np.ceil(radius * np.linalg.norm(inv, axis=1).max(axis=0)).astype(int)
        if np.prod(2 * bounds + 1) > 512:
            return None
        shifts = np.array(
            list(product(*(range(-v, v + 1) for v in bounds))), dtype=np.int64
        )
        wraps = np.floor(np.einsum("bni,bij->bnj", coords, inv))
        wrapped = coords - np.einsum("bni,bij->bnj", wraps, cells)
        extent = np.ptp(wrapped, axis=1)
        displacement = np.einsum("ki,bij->bkj", shifts, cells)
        gap = np.maximum(0, np.abs(displacement) - extent[:, None, :])
        shifts = shifts[np.any(np.sum(gap * gap, axis=-1) <= radius**2, axis=0)]
        batch, n, _ = coords.shape
        if len(shifts) > 256 or batch * n * n * len(shifts) > 32_000_000:
            return None
        return shifts, wraps

    def _build_torch(self, coords, cells, shifts, wraps):
        batch, n, _ = coords.shape
        x = torch.as_tensor(coords, dtype=torch.float64, device=self.device)
        box = torch.as_tensor(cells, dtype=torch.float64, device=self.device)
        wraps = torch.as_tensor(wraps, dtype=torch.float64, device=self.device)
        image = torch.as_tensor(shifts, dtype=torch.int64, device=self.device)
        atom_translation = wraps @ box
        wrapped = x - atom_translation
        displacement = image.to(torch.float64)[None, :, :] @ box
        images = (wrapped[:, None, :, :] + displacement[:, :, None, :]).reshape(
            batch, -1, 3
        )
        distance = torch.cdist(
            wrapped, images, compute_mode="donot_use_mm_for_euclid_dist"
        )
        mask = distance <= self.rcut + self.skin
        flat_image = torch.arange(len(shifts) * n, device=self.device)
        zero_image = torch.all(image == 0, dim=1).repeat_interleave(n)
        self_pair = (
            flat_image.remainder(n)[None, :]
            == torch.arange(n, device=self.device)[:, None]
        )
        mask &= ~(zero_image[None, None, :] & self_pair[None, :, :])
        b, d, flat = mask.nonzero(as_tuple=True)
        s = flat.remainder(n)
        self._offset = (
            displacement[b, torch.div(flat, n, rounding_mode="floor")]
            - atom_translation[b, s]
            + atom_translation[b, d]
        )
        self._dst = b * n + d
        self._src = b * n + s
        atoms = torch.arange(batch * n + 1, device=self.device)
        self._dest_ends = torch.searchsorted(self._dst, atoms)
        if self.source_csr:
            self._source_order = torch.argsort(self._src, stable=True)
            self._source_ends = torch.searchsorted(self._src[self._source_order], atoms)
        self._finish_build(coords, cells)

    def prepare(self, coords, cells):
        self._rebuild_x = None
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        cells = np.asarray(cells, dtype=np.float64)
        if (
            coords.ndim != 3
            or coords.shape[-1] != 3
            or cells.shape != (coords.shape[0], 3, 3)
        ):
            raise ValueError("expected coords [B,N,3] and cells [B,3,3]")
        same = (
            self._coords is not None
            and self._coords.shape == coords.shape
            and np.array_equal(cells, self._cells)
        )
        displacement = coords - self._coords if same else None
        if same:
            distance2 = np.einsum("...i,...i->...", displacement, displacement)
            moved = distance2 >= (self.skin / 2) ** 2
            if len(coords) == 1:
                if not np.any(moved):
                    return False
            else:
                dirty = np.any(moved, axis=1)
                if not np.any(dirty):
                    return False
                if self.rebuild_fraction < 1:
                    dirty = np.any(
                        distance2 >= (self.rebuild_fraction * self.skin / 2) ** 2,
                        axis=1,
                    )
        previous = self._orthogonal if same else None
        fast = previous is not None
        width = None
        if not fast:
            self.skin = (
                0.2 * self.rcut
                if self._requested_skin is None
                else self._requested_skin
            )
            diagonal = np.zeros_like(cells)
            diagonal[:, (0, 1, 2), (0, 1, 2)] = cells[:, (0, 1, 2), (0, 1, 2)]
            lengths = cells[:, (0, 1, 2), (0, 1, 2)]
            fast = (
                self.device.type == "cuda"
                and (not self.source_csr or self.heat_current)
                and 1024 <= coords.shape[1] <= 4096
                and np.array_equal(cells, diagonal)
                and np.all(lengths > 2 * self.rcut)
            )
        if fast:
            try:
                from .triton_neighbors import OrthogonalNeighbors, estimate_width
            except ImportError:
                fast = False
            else:
                if previous is None:
                    width = estimate_width(
                        coords.shape[1], cells, self.rcut + self.skin
                    )
                    if (
                        self._requested_skin is None
                        and width > 256
                        and np.all(lengths > 2.1 * self.rcut)
                    ):
                        short = estimate_width(coords.shape[1], cells, 1.05 * self.rcut)
                        if short <= 256:
                            self.skin = 0.05 * self.rcut
                            width = short
                    fast = np.all(lengths > 2 * (self.rcut + self.skin))
        if fast:
            radius = self.rcut + self.skin
            partial = (
                previous is not None
                and len(coords) > 1
                and not self.source_csr
                and not np.all(dirty)
            )
            if previous is not None:
                if partial:
                    beads = np.flatnonzero(dirty)
                    selected = torch.as_tensor(coords[beads], device=self.device)
                    maximum = previous.rebuild(selected, beads=beads)
                else:
                    self._rebuild_x = torch.as_tensor(coords, device=self.device)
                    maximum = previous.rebuild(self._rebuild_x)
                if maximum > previous.width:
                    width = ((maximum + 31) // 32) * 32
                    previous = None
            if previous is None:
                if self._rebuild_x is None:
                    self._rebuild_x = torch.as_tensor(coords, device=self.device)
                self._orthogonal = OrthogonalNeighbors(
                    self._rebuild_x,
                    cells,
                    radius,
                    self.rcut,
                    width,
                    source_csr=self.heat_current,
                    **({"compact": self.compact} if self.compact != "auto" else {}),
                    **({"build": self.build} if self.build != "auto" else {}),
                )
                self._coords = coords.copy()
            elif partial:
                self._coords[beads] = coords[beads]
            else:
                self._coords = coords.copy()
            self._cells = cells.copy()
        else:
            self._orthogonal = None
            self.skin = (
                0.2 * self.rcut
                if self._requested_skin is None
                else self._requested_skin
            )
            images = (
                self._image_shifts(coords, cells)
                if self.device.type == "cuda"
                else None
            )
            if images is None:
                self._build(coords, cells)
            else:
                self._build_torch(coords, cells, *images)
        if previous is None or not fast:
            self._graph = None
            self._graph_input = None
            self._graph_output = None
            self._graph_stream = None
        return True

    def device_graph(self, x):
        if self._orthogonal is not None:
            return self._orthogonal(x, self.model_source_csr or self.sample_heat)
        vec = x[self._src] + self._offset - x[self._dst]
        rr = (vec * vec).sum(dim=1)
        valid = (rr > 1e-10) & (rr < self.rcut**2)
        prefix = torch.cat((self._zero, valid.to(torch.int64).cumsum(0)))
        rank = prefix[1:] - 1
        capacity = self._capacity_index.numel()
        # Valid edges fill from the front, invalid candidates from the back.
        indices = torch.where(
            valid, rank, capacity - 1 - (self._candidate_index - prefix[1:])
        )
        source = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        vectors = torch.zeros((capacity, 3), dtype=torch.float32, device=self.device)
        source[indices] = self._src
        vectors[indices] = vec.to(torch.float32)
        live = self._capacity_index < prefix[-1]
        source = torch.where(live, source, 0).to(torch.uint32)
        vectors = torch.where(live[:, None], vectors, 0)
        dest_rows = prefix[self._dest_ends]
        if self.source_csr and (self.model_source_csr or self.sample_heat):
            source_valid = valid[self._source_order]
            source_prefix = torch.cat(
                (self._zero, source_valid.to(torch.int64).cumsum(0))
            )
            source_indices = torch.where(
                source_valid,
                source_prefix[1:] - 1,
                capacity - 1 - (self._candidate_index - source_prefix[1:]),
            )
            sorted_edges = torch.zeros(capacity, dtype=torch.int64, device=self.device)
            sorted_edges[source_indices] = rank[self._source_order]
            source_rows = source_prefix[self._source_ends]
            source_order = torch.where(live, sorted_edges, 0)
        else:
            source_rows = self._placeholder
            source_order = self._placeholder
        return source, vectors, dest_rows, source_rows, source_order

    def __call__(self, coords, cells):
        self.prepare(coords, cells)
        return self.evaluate_prepared(coords)

    def evaluate_prepared(self, coords):
        if self._rebuild_x is not None:
            x = self._rebuild_x.reshape(-1, 3)
            self._rebuild_x = None
        else:
            x = torch.as_tensor(
                np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3),
                device=self.device,
            )
        if self._orthogonal is not None:
            return self._orthogonal(x, self.model_source_csr or self.sample_heat)
        if self.device.type == "cuda" and len(coords) == 1 and not self.heat_current:
            return self._replay(x)
        return self.device_graph(x)

    def _replay(self, x):
        current = torch.cuda.current_stream(self.device)
        if self._graph is None:
            self._graph_input = torch.empty_like(x)
            self._graph_input.copy_(x)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.device_graph(self._graph_input)
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    output = self.device_graph(self._graph_input)
                finally:
                    graph.capture_end()
            current.wait_stream(stream)
            self._graph = graph
            self._graph_output = output
        else:
            # Graph buffers are reused; serialize successive calls across streams.
            current.wait_stream(self._graph_stream)
            self._graph_input.copy_(x)
        self._graph.replay()
        self._graph_stream = current
        return self._graph_output

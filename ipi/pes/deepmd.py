"""Batched DeePMD interface for FFDirect; the XYZ template fixes atom order."""

import re

import numpy as np

from .dummy import Dummy_driver

__DRIVER_NAME__ = "deepmd"
__DRIVER_CLASS__ = "DeepMD_driver"

_BOHR = 0.52917721
_HARTREE = 27.21138602


def _symbols_from_xyz(path):
    with open(path, encoding="utf-8") as f:
        n = int(f.readline().strip())
        comment = f.readline()
        match = re.search(r'(?:^|\s)Properties=(?:"([^"]+)"|(\S+))', comment)
        column = 0
        if match:
            fields = (match.group(1) or match.group(2)).split(":")
            if len(fields) % 3:
                raise ValueError("Invalid XYZ Properties declaration")
            for name, kind, count in zip(fields[::3], fields[1::3], fields[2::3]):
                if name.lower() in ("species", "element"):
                    if kind != "S" or int(count) != 1:
                        raise ValueError("XYZ species must be a single string")
                    break
                column += int(count)
            else:
                raise ValueError("XYZ Properties must contain species")
        symbols = []
        for _ in range(n):
            fields = f.readline().split()
            if len(fields) <= column:
                raise ValueError("Incomplete XYZ template")
            symbols.append(fields[column])
        if n <= 0:
            raise ValueError("XYZ template must contain atoms")
        return symbols


class DeepMD_driver(Dummy_driver):
    """Evaluate fixed-order XYZ structures with DeePMD or the DPA4C adapter.

    ``model`` and ``template`` are paths. ``backend`` is ``deepmd`` by
    default or ``dpa4c``; ``op_library`` is passed to the latter adapter.
    Inputs and outputs use i-PI atomic units and column-vector cells.
    """

    def __init__(
        self,
        model,
        template,
        backend="deepmd",
        op_library=None,
        *args,
        devices=None,
        microbatch=None,
        skin=None,
        rebuild_fraction=1.0,
        compact="auto",
        build="auto",
        **kwargs,
    ):
        self.symbols = _symbols_from_xyz(template)
        self.backend = backend
        if backend == "deepmd":
            from deepmd.infer import DeepPot

            self.impl = DeepPot(model)
            type_map = self.impl.get_type_map()
            try:
                self.atom_types = [type_map.index(symbol) for symbol in self.symbols]
            except ValueError as exc:
                raise ValueError("XYZ species missing from DeePMD type map") from exc
        elif backend == "dpa4c":
            from .dp_tools.canonical import DPA4C
            from .dp_tools.parallel import ParallelDPA4C, parse_microbatch

            options = {}
            for key, value, default in (
                ("skin", skin, None),
                ("rebuild_fraction", rebuild_fraction, 1.0),
                ("compact", compact, "auto"),
                ("build", build, "auto"),
            ):
                if value != default:
                    options[key] = value
            if isinstance(devices, str):
                devices = re.split(r"[+|]", devices)
            elif isinstance(devices, (int, np.integer)) and not isinstance(
                devices, (bool, np.bool_)
            ):
                devices = [devices]
            if devices is not None:
                if (
                    not isinstance(devices, (list, tuple))
                    or not devices
                    or any(
                        isinstance(x, (bool, np.bool_))
                        or not re.fullmatch(r"[0-9]+", str(x).strip())
                        for x in devices
                    )
                ):
                    raise ValueError(
                        "devices must contain unique nonnegative GPU indices"
                    )
                devices = [int(x) for x in devices]
            if devices and len(set(devices)) != len(devices):
                raise ValueError("devices must contain unique nonnegative GPU indices")
            microbatch = parse_microbatch(microbatch)
            if devices or microbatch:
                self.impl = ParallelDPA4C(
                    model,
                    self.symbols,
                    op_library,
                    devices=devices,
                    microbatch=microbatch or None,
                    **options,
                )
            else:
                self.impl = DPA4C(model, self.symbols, op_library, **options)
        else:
            raise ValueError("backend must be 'deepmd' or 'dpa4c'")
        super().__init__(*args, **kwargs)

    def compute(self, cell, pos):
        batched = isinstance(cell, list)
        if batched:
            if not isinstance(pos, list) or not cell or len(cell) != len(pos):
                raise ValueError("cell and pos must be nonempty lists of equal length")
            cells = np.asarray(cell, dtype=np.float64)
            coords = np.array(pos, dtype=np.float64, order="C", copy=True)
        else:
            if isinstance(pos, list):
                raise ValueError("cell and pos must both be lists for a batch")
            cells = np.asarray(cell, dtype=np.float64)[None, ...]
            coords = np.asarray(pos, dtype=np.float64)[None, ...]
        b = len(cells)
        n = len(self.symbols)
        if cells.shape != (b, 3, 3) or coords.shape != (b, n, 3):
            raise ValueError(
                "Expected cells [B,3,3] and positions [B,N,3] matching template"
            )
        if not np.isfinite(cells).all() or not np.isfinite(coords).all():
            raise ValueError("Non-finite cell or positions")
        cells = np.ascontiguousarray(cells.transpose(0, 2, 1) * _BOHR)
        if batched:
            coords *= _BOHR
        else:
            coords = np.ascontiguousarray(coords * _BOHR)
        if self.backend == "deepmd":
            energy, force, virial = self.impl.eval(
                coords, cells, self.atom_types, atomic=False
            )
        else:
            energy, force, virial = self.impl.eval(coords, cells)
        energy, force, virial = (
            np.asarray(x, dtype=np.float64) for x in (energy, force, virial)
        )
        if (
            energy.shape not in ((b,), (b, 1))
            or force.shape not in ((b, n, 3), (b, 3 * n))
            or virial.shape not in ((b, 3, 3), (b, 9))
        ):
            raise ValueError("Unexpected DeePMD output shapes")
        if not all(np.isfinite(x).all() for x in (energy, force, virial)):
            raise ValueError("Non-finite DeePMD result")
        energy = energy.reshape(b) / _HARTREE
        force = force.reshape(b, n, 3) * (_BOHR / _HARTREE)
        virial = virial.reshape(b, 3, 3).transpose(0, 2, 1) / _HARTREE
        results = [(energy[i], force[i], virial[i], "") for i in range(b)]
        return results if batched else results[0]

"""Streaming extended XYZ input for independent NVE initial states."""

import shlex

import numpy as np

from ipi.utils.units import Elements


def _values(rows, column):
    first, size, _ = column
    return np.array([row[first : first + size] for row in rows], dtype=float)


def read_frames(path, start=0, every=1, stop=None):
    """Yield (zero-based frame number, symbols, q, v, masses, cell)."""
    if start < 0 or every < 1 or (stop is not None and stop < start):
        raise ValueError("invalid frame selection")
    reference = None
    with open(path, encoding="utf-8") as stream:
        index = 0
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                n = int(line.strip())
                if n <= 0:
                    raise ValueError
                meta = dict(
                    token.split("=", 1)
                    for token in shlex.split(stream.readline())
                    if "=" in token
                )
                cell = np.asarray(meta["Lattice"].split(), float).reshape(3, 3)
                fields = meta["Properties"].split(":")
                if len(fields) % 3:
                    raise ValueError("invalid Properties")
                columns = {}
                offset = 0
                for j in range(0, len(fields), 3):
                    name, kind, size = fields[j : j + 3]
                    size = int(size)
                    if name in columns or size < 1:
                        raise ValueError("invalid Properties")
                    columns[name] = (offset, size, kind)
                    offset += size
                velocity = next(
                    (x for x in ("vel", "velocity", "velocities") if x in columns), None
                )
                if (
                    velocity is None
                    or columns.get("species", (0, 0, ""))[1:] != (1, "S")
                    or columns.get("pos", (0, 0, ""))[1:] != (3, "R")
                    or columns[velocity][1:] != (3, "R")
                ):
                    raise ValueError(
                        "species, pos and velocity properties are required"
                    )
                if "mass" in columns and columns["mass"][1:] != (1, "R"):
                    raise ValueError("mass must be a real scalar")
                for keys, accepted, label in (
                    (
                        ("velocity_unit", "vel_unit"),
                        ("angstrom/fs", "a/fs"),
                        "velocity",
                    ),
                    (("length_unit",), ("angstrom", "a"), "length"),
                    (("mass_unit",), ("amu",), "mass"),
                ):
                    for key in keys:
                        if (
                            key in meta
                            and meta[key].lower().replace("å", "angstrom")
                            not in accepted
                        ):
                            raise ValueError(
                                f"{label} unit is incompatible with the XYZ convention"
                            )
                if "pbc" in meta and meta["pbc"].lower().split() not in (
                    ["t"] * 3,
                    ["true"] * 3,
                    ["1"] * 3,
                ):
                    raise ValueError("three periodic directions are required")
                rows = [stream.readline().split() for _ in range(n)]
                if any(len(row) != offset for row in rows):
                    raise ValueError("invalid atom row")

                symbols = tuple(row[columns["species"][0]] for row in rows)
                q, v = _values(rows, columns["pos"]), _values(rows, columns[velocity])
                masses = (
                    _values(rows, columns["mass"])[:, 0]
                    if "mass" in columns
                    else np.array([Elements.mass_list[s] for s in symbols], dtype=float)
                )
                if (
                    not all(np.isfinite(x).all() for x in (q, v, masses, cell))
                    or np.any(masses <= 0)
                    or np.linalg.det(cell) <= 1e-12
                ):
                    raise ValueError("nonfinite data, invalid masses or cell")
                if reference is None:
                    reference = (symbols, masses.copy())
                elif symbols != reference[0] or not np.array_equal(
                    masses, reference[1]
                ):
                    raise ValueError("species order or masses differ between frames")
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"frame {index}: {exc}") from exc
            if (
                index >= start
                and (stop is None or index < stop)
                and (index - start) % every == 0
            ):
                yield index, symbols, q, v, masses, cell
            index += 1
            if stop is not None and index >= stop:
                break


def write_frame(stream, symbols, q, v, masses, cell):
    """Write a restart in the same explicit-unit extended XYZ format."""
    stream.write(f"{len(symbols)}\n")
    lattice = " ".join(f"{x:.17g}" for x in cell.ravel())
    stream.write(
        f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:vel:R:3:mass:R:1 pbc="T T T" velocity_unit=Angstrom/fs\n'
    )
    for symbol, position, velocity, mass in zip(symbols, q, v, masses):
        numbers = " ".join(f"{x:.17g}" for x in (*position, *velocity, mass))
        stream.write(f"{symbol} {numbers}\n")

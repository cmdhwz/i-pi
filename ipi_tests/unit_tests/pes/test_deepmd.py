import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ipi.pes import load_pes
from ipi.pes.deepmd import _BOHR, _HARTREE, DeepMD_driver


class FakePot:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def get_type_map(self):
        return ["O", "H"]

    def eval(self, coords, cells, atom_types, atomic=False):
        self.calls.append((coords.copy(), cells.copy(), atom_types, atomic))
        b, n, _ = coords.shape
        return (
            np.arange(b).reshape(b, 1) + 1.0,
            np.ones((b, n * 3)),
            np.tile(np.arange(9), (b, 1)),
        )


class DeepMDTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "template.xyz"
        self.path.write_text("2\nProperties=pos:R:3:species:S:1\n0 0 0 H\n0 0 0 O\n")
        self.modules = patch.dict(
            sys.modules,
            {
                "deepmd": types.ModuleType("deepmd"),
                "deepmd.infer": types.SimpleNamespace(DeepPot=FakePot),
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(self.tmp.cleanup)
        self.cell = np.arange(9.0).reshape(3, 3) + 1
        self.pos = np.arange(6.0).reshape(2, 3)

    def test_registered_batch_conversion_and_reuse(self):
        self.assertIs(load_pes("deepmd", ""), DeepMD_driver)
        driver = DeepMD_driver("model.pb", str(self.path))
        results = driver.compute([self.cell, self.cell * 2], [self.pos, self.pos + 1])
        self.assertEqual(len(driver.impl.calls), 1)
        coords, cells, types_, atomic = driver.impl.calls[0]
        np.testing.assert_allclose(cells[0], self.cell.T * _BOHR)
        np.testing.assert_allclose(coords[0], self.pos * _BOHR)
        self.assertEqual(types_, [1, 0])
        self.assertFalse(atomic)
        self.assertAlmostEqual(results[1][0], 2 / _HARTREE)
        np.testing.assert_allclose(results[0][1], np.ones((2, 3)) * _BOHR / _HARTREE)
        np.testing.assert_allclose(
            results[0][2], np.arange(9).reshape(3, 3).T / _HARTREE
        )
        self.assertEqual(results[0][3], "")
        driver(self.cell, self.pos)
        self.assertEqual(len(driver.impl.calls), 2)

    def test_dpa_adapter(self):
        class Adapter:
            def __init__(self, model, symbols, op_library):
                self.args = (model, symbols, op_library)

            def eval(self, coords, cells):
                self.received = coords, cells
                return np.ones(1), np.ones((1, 2, 3)), np.arange(9).reshape(1, 3, 3)

        with patch.dict(
            sys.modules,
            {"ipi.pes.dp_tools.canonical": types.SimpleNamespace(DPA4C=Adapter)},
        ):
            driver = DeepMD_driver(
                "m", str(self.path), backend="dpa4c", op_library="op"
            )
            result = driver(self.cell, self.pos)
        self.assertEqual(driver.impl.args, ("m", ["H", "O"], "op"))
        np.testing.assert_allclose(driver.impl.received[1][0], self.cell.T * _BOHR)
        np.testing.assert_allclose(result[2], np.arange(9).reshape(3, 3).T / _HARTREE)

    def test_dpa_parallel_parameter_validation(self):
        from ipi.pes.dp_tools import parallel

        class Adapter:
            def __init__(self, model, symbols, library, **kwargs):
                self.options = kwargs

        with (
            patch.dict(
                sys.modules,
                {"ipi.pes.dp_tools.canonical": types.SimpleNamespace(DPA4C=Adapter)},
            ),
            patch.object(parallel, "ParallelDPA4C", Adapter),
        ):
            for value, expected in (
                (0, [0]),
                ("0", [0]),
                ("1+0", [1, 0]),
                ("1|0", [1, 0]),
            ):
                driver = DeepMD_driver(
                    "m", str(self.path), backend="dpa4c", devices=value
                )
                self.assertEqual(driver.impl.options["devices"], expected)
            for value in (0, -1, 1.5, "1.5", True):
                with self.assertRaises(ValueError):
                    DeepMD_driver(
                        "m", str(self.path), backend="dpa4c", microbatch=value
                    )
            for value in ([], "", " "):
                with self.assertRaises(ValueError):
                    DeepMD_driver("m", str(self.path), backend="dpa4c", devices=value)
            driver = DeepMD_driver("m", str(self.path), backend="dpa4c", microbatch="3")
            self.assertEqual(driver.impl.options["microbatch"], 3)

    def test_readonly_inputs_and_repeated_results(self):
        driver = DeepMD_driver("model.pb", str(self.path))
        pos = self.pos.copy()
        cell = self.cell.copy()
        pos.setflags(write=False)
        cell.setflags(write=False)
        initial_pos, initial_cell = pos.copy(), cell.copy()
        original_eval = driver.impl.eval

        def checked_eval(coords, cells, atom_types, atomic=False):
            self.assertTrue(coords.flags.c_contiguous)
            self.assertTrue(coords.flags.writeable)
            self.assertFalse(np.shares_memory(coords, pos))
            return original_eval(coords, cells, atom_types, atomic=atomic)

        driver.impl.eval = checked_eval
        first = driver([cell, cell], [pos, pos])
        saved = [(result[0], result[1].copy(), result[2].copy()) for result in first]
        single = driver(cell, pos)
        second = driver([cell, cell], [pos, pos])
        np.testing.assert_array_equal(pos, initial_pos)
        np.testing.assert_array_equal(cell, initial_cell)
        for old, expected, new in zip(first, saved, second, strict=True):
            self.assertEqual(old[0], expected[0])
            np.testing.assert_array_equal(old[1], expected[1])
            np.testing.assert_array_equal(old[2], expected[2])
            self.assertFalse(np.shares_memory(old[1], new[1]))
            self.assertFalse(np.shares_memory(old[2], new[2]))
        self.assertFalse(np.shares_memory(single[1], first[0][1]))

    def test_errors(self):
        driver = DeepMD_driver("m", str(self.path))
        for cell, pos in [
            ([self.cell], []),
            (self.cell, np.zeros((3, 3))),
            (self.cell * np.nan, self.pos),
        ]:
            with self.assertRaises(ValueError):
                driver(cell, pos)
        driver.impl.eval = lambda *a, **kw: (
            np.ones(1),
            np.ones((1, 6)),
            np.full((1, 9), np.nan),
        )
        with self.assertRaises(ValueError):
            driver(self.cell, self.pos)
        driver.impl.eval = lambda *a, **kw: (
            np.ones(1),
            np.ones((2, 3)),
            np.ones((1, 9)),
        )
        with self.assertRaises(ValueError):
            driver(self.cell, self.pos)
        self.path.write_text("1\ncomment\nC 0 0 0\n")
        with self.assertRaises(ValueError):
            DeepMD_driver("m", str(self.path))

    def make_bead(self, ff, x=0):
        from ipi.engine.atoms import Atoms
        from ipi.engine.cell import Cell
        from ipi.engine.forces import ForceBead

        atoms = Atoms(2)
        atoms.names[:] = ["H", "O"]
        atoms.q[:] = np.arange(6) + x
        bead = ForceBead()
        bead.bind(atoms, Cell(np.eye(3) * 10), ff, None)
        return bead

    def make_ff(self, **kwargs):
        from ipi.engine.forcefields import FFDirect

        return FFDirect(
            pes="deepmd", pars={"model": "m", "template": str(self.path)}, **kwargs
        )

    def test_partial_batch_and_taint(self):
        ff = self.make_ff(batch_size=4, offset=0.5)
        beads = [self.make_bead(ff, i) for i in range(3)]
        for bead in beads:
            bead.queue()
        self.assertEqual(len(ff.driver.impl.calls), 0)
        self.assertAlmostEqual(beads[0].pot, 1 / _HARTREE - 0.5)
        self.assertEqual(len(ff.driver.impl.calls), 1)
        self.assertEqual(ff.driver.impl.calls[0][0].shape[0], 3)
        for bead in beads:
            _ = bead.pot
            _ = bead.f
        self.assertEqual(len(ff.driver.impl.calls), 1)
        beads[1].atoms.q[0] += 1
        _ = beads[1].pot
        self.assertEqual(len(ff.driver.impl.calls), 2)
        self.assertEqual(ff.driver.impl.calls[1][0].shape[0], 1)
        self.assertEqual(len(ff.requests), 0)

    def test_full_batch_and_names(self):
        ff = self.make_ff(batch_size=2)
        beads = [self.make_bead(ff, i) for i in range(2)]
        for bead in beads:
            bead.queue()
        self.assertEqual(len(ff.driver.impl.calls), 1)
        _ = beads[1].pot
        _ = beads[0].pot
        self.assertEqual(len(ff.driver.impl.calls), 1)
        from ipi.engine.beads import Beads
        from ipi.engine.cell import Cell
        from ipi.engine.forces import ForceComponent, Forces

        beads = Beads(2, 1)
        beads.names[:] = ["O", "H"]
        with self.assertRaisesRegex(ValueError, "order"):
            Forces().bind(
                beads,
                Cell(np.eye(3)),
                [ForceComponent(ffield="dp", mts_weights=[1])],
                {"dp": ff},
                [],
                None,
            )
        beads.names[:] = ["H", "O"]
        forces = Forces()
        forces.bind(
            beads,
            Cell(np.eye(3)),
            [ForceComponent(ffield="dp", mts_weights=[1])],
            {"dp": ff},
            [],
            None,
        )
        self.assertEqual(forces.pot, 1 / _HARTREE)

    def test_other_pes_uses_base_queue(self):
        from ipi.engine.forcefields import FFDirect

        ff = FFDirect(pes="dummy", batch_size=1)
        bead = self.make_bead(ff)
        self.assertEqual(bead.pot, 0)
        self.assertIsNotNone(ff.iactive)

    def test_sixteen_beads_force_gather(self):
        from ipi.engine.beads import Beads
        from ipi.engine.cell import Cell
        from ipi.engine.forces import ForceComponent, Forces

        ff = self.make_ff(batch_size=16)
        calls = []
        virial = np.arange(9).reshape(3, 3) + 1.0

        def evaluate(coords, cells, atom_types, atomic=False):
            calls.append(coords.copy())
            values = coords[:, 0, 0]
            return (
                values,
                np.broadcast_to(values[:, None, None], coords.shape).copy(),
                values[:, None, None] * virial,
            )

        ff.driver.impl.eval = evaluate
        beads = Beads(2, 16)
        beads.names[:] = ["H", "O"]
        beads.q[:, 0] = np.arange(1, 17)
        forces = Forces()
        forces.bind(
            beads,
            Cell(np.eye(3) * 10),
            [ForceComponent(ffield="dp", mts_weights=[1])],
            {"dp": ff},
            [],
            None,
        )
        expected = np.arange(1, 17) * _BOHR
        np.testing.assert_allclose(forces.pots, expected / _HARTREE)
        np.testing.assert_allclose(
            forces.virs, expected[:, None, None] * np.triu(virial.T) / _HARTREE
        )
        np.testing.assert_allclose(
            forces.f, np.broadcast_to(expected[:, None] * _BOHR / _HARTREE, (16, 6))
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].shape, (16, 2, 3))
        beads.q[:, 0] += 1
        np.testing.assert_allclose(forces.pots, (expected + _BOHR) / _HARTREE)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()

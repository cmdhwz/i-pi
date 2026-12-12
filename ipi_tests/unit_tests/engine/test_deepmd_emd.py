"""Exercise EMD scheduling with real i-PI systems and a CPU DPA4C stub."""

import copy
import importlib.util
import os
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ipi.engine.simulation import Simulation
from ipi.pes.deepmd import _BOHR
from ipi.pes.dp_tools.emd import EMD
from ipi.utils.depend import dstrip
from ipi.utils.softexit import softexit
from ipi.utils.units import unit_to_user
from ipi_tests.unit_tests.engine.inputs import harmonic_input


class FakeDPA4C:
    def __init__(self, model, symbols, op_library=None):
        self.symbols = symbols
        self.calls = []
        self.heat_calls = []
        self.centroid_calls = []
        self.sample_heat = False
        self.enabled = False

    def enable_heat_current(self):
        if self.calls:
            raise RuntimeError("must enable before inference")
        self.enabled = True

    def eval(self, coords, cells):
        coords = np.asarray(coords).copy()
        self.calls.append((coords, self.sample_heat))
        self.last_sample = coords if self.sample_heat else None
        return (
            np.sum(coords**2, axis=(1, 2)),
            -2 * coords,
            np.zeros((len(coords), 3, 3)),
        )

    def heat_current(self, velocity, masses):
        if self.last_sample is None:
            raise AssertionError("heat requested without sampled force")
        self.heat_calls.append(
            (velocity.copy(), masses.copy(), self.last_sample.copy())
        )
        return np.stack((velocity.sum(axis=1), self.last_sample.sum(axis=1)), axis=1)

    def centroid_heat(self, coords, cells, velocity, masses):
        self.centroid_calls.append(
            (coords.copy(), cells.copy(), velocity.copy(), masses.copy())
        )
        return np.stack((velocity.sum(axis=1), coords.sum(axis=1)), axis=1)


class TestEMD(unittest.TestCase):
    def setUp(self):
        softexit.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        Path("template.xyz").write_text("2\ntest\nH 0 0 0\nO 0 0 0\n")
        module = types.ModuleType("ipi.pes.dp_tools.canonical")
        module.DPA4C = FakeDPA4C
        self.modules = patch.dict(sys.modules, {module.__name__: module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.sims = []
        self.addCleanup(self.stop_sims)

    def stop_sims(self):
        for sim in self.sims:
            sim.stop()
            for output in sim.outputs:
                if hasattr(output, "close_stream"):
                    output.close_stream()
        for _, control in softexit.tlist:
            if control is not None:
                control[0] = False
        softexit._wake.set()
        for thread, _ in softexit.tlist:
            thread.join()
        softexit.reset()

    def make(self, nbeads=1, lanes=1, thermostat=None, weight=1):
        root = ET.fromstring(harmonic_input(nbeads=nbeads, thermostat=thermostat))
        ET.SubElement(root, "output", prefix=f"test{len(self.sims)}")
        root.find("total_steps").text = "3"
        ff = root.find("ffdirect")
        ff.find("pes").text = "deepmd"
        ff.find(
            "parameters"
        ).text = "{model:fake.pt2,template:template.xyz,backend:dpa4c}"
        system = root.find("system")
        system.find("forces/force").set("weight", str(weight))
        if lanes > 1:
            system.set("prefix", "lane0")
            second = copy.deepcopy(system)
            second.set("prefix", "lane1")
            q = second.find("beads/q")
            p = second.find("beads/p")
            q.text = "[0.8, 0.1, -0.5, -0.2, 0.6, 0.7]"
            p.text = "[-0.4, 0.1, 0.2, 0.2, 0.1, -0.3]"
            root.append(second)
        sim = Simulation.load_from_xml(ET.tostring(root, encoding="unicode"))
        self.sims.append(sim)
        return sim

    def test_two_lanes_batched_full_steps_equal_nve(self):
        batched = self.make(lanes=2)
        reference = self.make(lanes=2)
        observer = EMD(batched, "nve", 1)
        impl = observer.impl
        self.assertEqual(len(impl.calls), 1)
        self.assertEqual(impl.calls[0][0].shape, (2, 2, 3))
        expected_velocities = []

        def step(i):
            observer.step(i)
            reference.run_step(i)
            self.assertEqual(len(impl.calls), i + 2)
            velocities = []
            for lane, (actual, expected) in enumerate(
                zip(batched.syslist, reference.syslist, strict=True)
            ):
                np.testing.assert_allclose(
                    actual.beads.q, expected.beads.q, rtol=0, atol=1e-14
                )
                np.testing.assert_allclose(
                    impl.calls[-1][0][lane],
                    dstrip(actual.beads.q).reshape(2, 3) * _BOHR,
                )
                np.testing.assert_allclose(
                    actual.beads.p, expected.beads.p, rtol=0, atol=1e-14
                )
                self.assertEqual(actual.ensemble.time, expected.ensemble.time)
                velocities.append(
                    (dstrip(actual.beads.p)[0] / dstrip(actual.beads.m3)[0]).reshape(
                        -1, 3
                    )
                )
            expected_velocities.append(np.array(velocities))
            np.testing.assert_allclose(impl.heat_calls[-1][0], expected_velocities[-1])
            np.testing.assert_allclose(
                observer.samples[-1][:, 0], expected_velocities[-1].sum(axis=1)
            )
            self.assertFalse(
                np.array_equal(impl.heat_calls[-1][0][0], impl.heat_calls[-1][0][1])
            )
            np.testing.assert_allclose(impl.heat_calls[-1][2], impl.calls[-1][0])

        batched.run(write_outputs=False, step_fn=step)
        self.assertEqual(observer.steps, [1, 2, 3])
        self.assertEqual(len(impl.calls), 4)
        self.assertEqual(len(impl.heat_calls), 3)
        self.assertEqual([sample.shape for sample in observer.samples], [(2, 2, 3)] * 3)
        self.assertAlmostEqual(observer.volume, 20**3 * _BOHR**3)
        self.assertEqual(observer.dt_fs, unit_to_user("time", "femtosecond", 0.02))
        for lane, s in enumerate(batched.syslist):
            p, m3 = dstrip(s.beads.p)[0], dstrip(s.beads.m3)[0]
            expected_temp = unit_to_user(
                "temperature", "kelvin", np.sum(p * p / m3) / 6
            )
            self.assertAlmostEqual(observer.temperatures[-1][lane], expected_temp)

    def test_centroid_samples_without_affecting_bead_dynamics(self):
        sim = self.make(nbeads=4)
        reference = self.make(nbeads=4)
        obs = EMD(sim, "centroid", 2)
        force_impl = sim.fflist["harmonic"].driver.impl
        self.assertIsNot(obs.impl, force_impl)
        for i in range(3):
            obs.step(i)
            reference.run_step(i)
            s, r = sim.syslist[0], reference.syslist[0]
            np.testing.assert_allclose(s.beads.q, r.beads.q, rtol=0, atol=1e-14)
            np.testing.assert_allclose(s.beads.p, r.beads.p, rtol=0, atol=1e-14)
            self.assertTrue(all(not sampled for _, sampled in force_impl.calls))
            self.assertEqual(len(obs.impl.centroid_calls), (i + 1) // 2)
            if i == 1:
                coords, cell, velocity, masses = obs.impl.centroid_calls[0]
                np.testing.assert_allclose(
                    coords, dstrip(s.beads.qc).reshape(1, 2, 3) * _BOHR
                )
                np.testing.assert_allclose(cell, dstrip(s.cell.h).T[None] * _BOHR)
                np.testing.assert_allclose(
                    velocity,
                    (dstrip(s.beads.pc) / dstrip(s.beads.m3)[0]).reshape(1, 2, 3),
                )
                np.testing.assert_allclose(masses, s.beads.m)
                np.testing.assert_allclose(obs.temperatures[0], [300.0])
        self.assertEqual(obs.steps, [2])
        self.assertEqual(obs.samples[0].shape, (1, 2, 3))

    def test_rejects_invalid_configuration(self):
        sim = self.make()
        for mode, stride in [
            ("bad", 1),
            ("nve", 0),
            ("nve", True),
            ("nve", 1.5),
            ("centroid", 1),
        ]:
            with self.subTest(mode=mode, stride=stride), self.assertRaises(ValueError):
                EMD(sim, mode, stride)
        weighted = self.make(weight=0.5)
        with self.assertRaises(ValueError):
            EMD(weighted, "nve", 1)
        nvt = self.make(thermostat="langevin")
        with self.assertRaises(ValueError):
            EMD(nvt, "nve", 1)

    def test_separate_heat_model_samples_same_positions_without_changing_dynamics(self):
        sim = self.make(lanes=2)
        reference = self.make(lanes=2)
        obs = EMD(sim, "nve", 2, heat_model="heat.pt2")
        force_impl = sim.fflist["harmonic"].driver.impl
        self.assertIsNot(obs.impl, force_impl)
        self.assertEqual(len(obs.impl.calls), 1)  # initial consistency check
        for i in range(3):
            obs.step(i)
            reference.run_step(i)
            for actual, expected in zip(sim.syslist, reference.syslist):
                np.testing.assert_allclose(actual.beads.q, expected.beads.q)
                np.testing.assert_allclose(actual.beads.p, expected.beads.p)
        self.assertEqual(obs.steps, [2])
        self.assertEqual(len(obs.impl.calls), 2)
        self.assertTrue(obs.impl.calls[-1][1])
        self.assertEqual(obs.impl.heat_calls[-1][0].shape, (2, 2, 3))
        self.assertTrue(all(not sampled for _, sampled in force_impl.calls))

    def test_separate_heat_model_mismatch_rejected(self):
        sim = self.make()

        class DifferentDPA4C(FakeDPA4C):
            def eval(self, coords, cells):
                energy, force, virial = super().eval(coords, cells)
                return energy, force + 1, virial

        with (
            patch.object(
                sys.modules["ipi.pes.dp_tools.canonical"], "DPA4C", DifferentDPA4C
            ),
            self.assertRaisesRegex(ValueError, "Heat model energy or force"),
        ):
            EMD(sim, "nve", 1, heat_model="other.pt2")

    def test_cli_preflight_does_not_overwrite_restart(self):
        script = Path(__file__).resolve().parents[3] / "tools/py/deepmd_emd.py"
        spec = importlib.util.spec_from_file_location("deepmd_emd_test", script)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        Path("input.xml").write_text("unused")
        Path("RESTART").write_text("existing restart")
        for options in (["--max-lag", "3"], ["--max-lag", "0", "--mode", "centroid"]):
            with self.subTest(options=options):
                sim = self.make()
                with (
                    patch.object(cli.Simulation, "load_from_xml", return_value=sim),
                    patch.object(sys, "argv", ["deepmd_emd.py", "input.xml", *options]),
                    self.assertRaises(ValueError),
                ):
                    cli.main()
                self.assertEqual(Path("RESTART").read_text(), "existing restart")
                self.assertEqual(sim.step, 0)
                self.assertFalse(Path("emd.npz").exists())
                softexit.reset()


if __name__ == "__main__":
    unittest.main()

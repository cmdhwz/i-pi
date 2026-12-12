"""CPU checks for optional DPA4C/Langevin RNG prefetch scheduling."""

import copy
import os
import pickle
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ipi.engine.motion.dynamics import _ThermostatPrefetch
from ipi.engine.simulation import Simulation
from ipi.utils.prng import Random
from ipi.utils.softexit import softexit
from ipi_tests.unit_tests.engine.inputs import harmonic_input


class FakeDPA4C:
    def __init__(self, model, symbols, op_library=None):
        self.device = types.SimpleNamespace(type="cuda")
        self._graph_enabled = True
        self.neighbors = types.SimpleNamespace(_orthogonal=object())
        self._eval_graph = object()
        self._eval_graph_owner = self.neighbors._orthogonal
        self._overlap_callback = None
        self.callbacks = 0
        self.fail_after_callback = False

    def eval(self, coords, cells):
        coords = np.asarray(coords)
        callback = self._overlap_callback
        self._overlap_callback = None
        if callback is not None:
            self.callbacks += 1
            callback(len(coords), coords.shape[1])
            if self.fail_after_callback:
                raise RuntimeError("force failure after prefetch")
        return (
            np.sum(coords**2, axis=(1, 2)),
            -2 * coords,
            np.zeros((len(coords), 3, 3)),
        )


class TestOverlap(unittest.TestCase):
    def setUp(self):
        softexit.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old = os.getcwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old)
        Path("template.xyz").write_text("2\ntest\nH 0 0 0\nO 0 0 0\n")
        module = types.ModuleType("ipi.pes.dp_tools.canonical")
        module.DPA4C = FakeDPA4C
        self.patcher = patch.dict(sys.modules, {module.__name__: module})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.sims = []
        self.addCleanup(self.finish)

    def finish(self):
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

    def make(self, nbeads, thermostat):
        root = ET.fromstring(harmonic_input(nbeads=nbeads, thermostat=thermostat))
        ET.SubElement(root, "output", prefix=f"test{len(self.sims)}")
        ff = root.find("ffdirect")
        ff.find("pes").text = "deepmd"
        ff.find(
            "parameters"
        ).text = "{model:fake.pt2,template:template.xyz,backend:dpa4c}"
        ET.SubElement(ff, "batch_size").text = str(nbeads)
        sim = Simulation.load_from_xml(ET.tostring(root, encoding="unicode"))
        self.sims.append(sim)
        return sim

    def test_langevin_and_pile_match_original(self):
        for nbeads, thermostat in [(1, "langevin"), (4, "pile_l")]:
            with self.subTest(nbeads=nbeads):
                a, b = self.make(nbeads, thermostat), self.make(nbeads, thermostat)
                ia, ib = a.syslist[0].motion.integrator, b.syslist[0].motion.integrator
                self.assertIsNotNone(ia._overlap_plan)
                ib._overlap_plan = None
                for i in range(5):
                    a.run_step(i)
                    b.run_step(i)
                    sa, sb = a.syslist[0], b.syslist[0]
                    np.testing.assert_array_equal(sa.beads.q, sb.beads.q)
                    np.testing.assert_array_equal(sa.beads.p, sb.beads.p)
                    np.testing.assert_array_equal(sa.forces.f, sb.forces.f)
                    self.assertEqual(sa.ensemble.econs, sb.ensemble.econs)
                    self.assertEqual(
                        pickle.dumps(sa.motion.prng.state),
                        pickle.dumps(sb.motion.prng.state),
                    )
                    self.assertIsNone(
                        a.fflist["harmonic"].driver.impl._overlap_callback
                    )
                self.assertEqual(a.fflist["harmonic"].driver.impl.callbacks, 5)

    def test_prefetch_rollback_and_partial_draws(self):
        thermos = [types.SimpleNamespace(p=np.zeros(2)) for _ in range(3)]
        for consumed in range(4):
            with self.subTest(consumed=consumed):
                rng, reference = Random(seed=913), Random(seed=913)
                thermo = _ThermostatPrefetch(rng, thermos, [2, 2, 2], 3, 2)
                # Mismatched batch leaves state untouched.
                thermo.prepare(2, 2)
                self.assertIsNone(thermo.state)
                thermo.prepare(3, 2)
                for i in range(consumed):
                    np.testing.assert_array_equal(
                        thermo.take(thermos[i], 2), reference.gvec(2)
                    )
                thermo.close()
                self.assertEqual(pickle.dumps(rng.state), pickle.dumps(reference.state))
                np.testing.assert_array_equal(rng.gvec(9), reference.gvec(9))

    def test_interrupted_prefetch_restores_rng_and_can_retry(self):
        rng, reference = Random(seed=913), Random(seed=913)
        thermos = [types.SimpleNamespace(p=np.zeros(2)) for _ in range(3)]
        prefetch = _ThermostatPrefetch(rng, thermos, [2, 2, 2], 3, 2)
        draw = rng.gvec
        calls = 0

        def interrupted(size):
            nonlocal calls
            calls += 1
            result = draw(size)
            if calls == 2:
                raise KeyboardInterrupt
            return result

        with (
            patch.object(rng, "gvec", side_effect=interrupted),
            self.assertRaises(KeyboardInterrupt),
        ):
            prefetch.prepare(3, 2)
        self.assertEqual(pickle.dumps(rng.state), pickle.dumps(reference.state))
        self.assertIsNone(prefetch.state)
        self.assertEqual(prefetch.values, [])
        prefetch.prepare(3, 2)
        for thermostat in thermos:
            np.testing.assert_array_equal(
                prefetch.take(thermostat, 2), reference.gvec(2)
            )
        prefetch.close()
        self.assertEqual(pickle.dumps(rng.state), pickle.dumps(reference.state))
        np.testing.assert_array_equal(rng.gvec(9), reference.gvec(9))

    def test_multiple_systems_not_qualified(self):
        # A second system sharing the PRNG must not use early draws.
        root = ET.fromstring(harmonic_input(nbeads=1, thermostat="langevin"))
        root.find("system").set("prefix", "first")
        other = copy.deepcopy(root.find("system"))
        other.set("prefix", "second")
        root.append(other)
        ET.SubElement(root, "output", prefix="multi")
        ff = root.find("ffdirect")
        ff.find("pes").text = "deepmd"
        ff.find(
            "parameters"
        ).text = "{model:fake.pt2,template:template.xyz,backend:dpa4c}"
        sim = Simulation.load_from_xml(ET.tostring(root, encoding="unicode"))
        self.sims.append(sim)
        for s in sim.syslist:
            self.assertIsNone(s.motion.integrator._overlap_plan)

    def test_without_captured_graph_uses_original_draws(self):
        sim, reference = self.make(1, "langevin"), self.make(1, "langevin")
        impl = sim.fflist["harmonic"].driver.impl
        impl._eval_graph = None
        reference.syslist[0].motion.integrator._overlap_plan = None
        sim.run_step(0)
        reference.run_step(0)
        self.assertEqual(impl.callbacks, 0)
        np.testing.assert_array_equal(
            sim.syslist[0].beads.p, reference.syslist[0].beads.p
        )
        self.assertEqual(
            pickle.dumps(sim.prng.state), pickle.dumps(reference.prng.state)
        )

    def test_force_error_rolls_back_unconsumed_randomness(self):
        sim, reference = self.make(1, "langevin"), self.make(1, "langevin")
        integrator = sim.syslist[0].motion.integrator
        other = reference.syslist[0].motion.integrator
        impl = sim.fflist["harmonic"].driver.impl
        impl.fail_after_callback = True
        with self.assertRaisesRegex(RuntimeError, "force failure"):
            integrator.step(0)
        other.tstep()
        other.pconstraints()
        self.assertEqual(
            pickle.dumps(integrator.prng.state), pickle.dumps(other.prng.state)
        )
        self.assertIsNone(impl._overlap_callback)
        self.assertIsNone(integrator._overlap_plan[1].state)


if __name__ == "__main__":
    unittest.main()

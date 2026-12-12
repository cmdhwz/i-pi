"""Center-of-mass projection preserves the reference momentum and ledger."""

from types import SimpleNamespace

import numpy as np
import pytest

from ipi.engine.beads import Beads
from ipi.engine.motion.dynamics import DummyIntegrator


@pytest.mark.parametrize("nbeads", [1, 4, 16])
def test_center_of_mass_momentum_projection(nbeads):
    beads = Beads(4, nbeads)
    beads.m[:] = [1.0, 2.5, 12.0, 32.0]
    beads.p[:] = (
        np.random.default_rng(73).normal(size=beads.p.shape) + [1.0, -2.0, 3.0] * 4
    )
    initial = np.array(beads.p, copy=True)
    masses = np.array(beads.m3, copy=True).reshape(-1, 3)
    total_mass = float(beads[0].M) * nbeads
    vcom = np.sum(initial.reshape(-1, 3), axis=0) / total_mass
    expected = initial - (masses * vcom).reshape(nbeads, -1)
    removed_energy = np.sum(vcom**2) * 0.5 * total_mass
    before_kinetic = sum(beads[i].kin for i in range(nbeads))

    integrator = DummyIntegrator()
    integrator.beads = beads
    integrator.fixcom = True
    integrator.fixatoms_dof = []
    integrator.ensemble = SimpleNamespace(eens=2.0)
    integrator.pconstraints()

    np.testing.assert_allclose(beads.p, expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.sum(beads.p.reshape(-1, 3), axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(integrator.ensemble.eens, 2.0 + removed_energy)
    np.testing.assert_allclose(
        sum(beads[i].kin for i in range(nbeads)), before_kinetic - removed_energy
    )

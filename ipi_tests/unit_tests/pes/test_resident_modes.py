import pytest

torch = pytest.importorskip("torch")

from ipi.pes.dp_tools.resident import Resident


class OriginalResident(Resident):
    def _thermostat(self, dt):
        old = (self.p.square() / (2 * self.mass)).sum()
        noise = torch.randn(
            self.p.shape,
            dtype=torch.float64,
            device=self.p.device,
            generator=self.generator,
        )
        c, scale = self._thermo_coeff
        if self.q.shape[0] == 1:
            self.p.copy_(c * self.p + scale * noise)
        else:
            p = torch.fft.rfft(self.p, dim=0, norm="ortho")
            noise = torch.fft.rfft(noise, dim=0, norm="ortho")
            self.p.copy_(
                torch.fft.irfft(
                    c * p + scale * noise, n=self.q.shape[0], dim=0, norm="ortho"
                )
            )
        self.heat.add_(old - (self.p.square() / (2 * self.mass)).sum())
        self._project()

    def _free(self, dt, repeat=1):
        if self.q.shape[0] == 1:
            for _ in range(repeat):
                self.q.add_(dt * self.p / self.mass)
            return
        q = torch.fft.rfft(self.q, dim=0, norm="ortho")
        p = torch.fft.rfft(self.p, dim=0, norm="ortho")
        c, s, ws = self._coeff if dt == self.dt / 2 else self._free_coeff(dt)
        for _ in range(repeat):
            q, p = c * q + s * p / self.mass, c * p - ws * self.mass * q
        self.q.copy_(torch.fft.irfft(q, n=self.q.shape[0], dim=0, norm="ortho"))
        self.p.copy_(torch.fft.irfft(p, n=self.q.shape[0], dim=0, norm="ortho"))

    def _baoab_modes(self):
        self._free(self.dt / 2)
        self._thermostat(self.dt)
        self._free(self.dt / 2)


def make_engine(cls, beads, **kwargs):
    generator = torch.Generator().manual_seed(824)
    q = torch.randn((beads, 4, 3), generator=generator, dtype=torch.float64)
    p = torch.randn((beads, 4, 3), generator=generator, dtype=torch.float64)

    def force(x):
        return x.square().sum() / 2, -x

    return cls(q, p, [1, 2, 3, 4], force, 0.03, 0.4, seed=123, **kwargs)


@pytest.mark.parametrize(
    "beads,propagator,fixcom,pilect",
    [
        (1, "exact", False, 0.0),
        (1, "cayley", True, 0.2),
        (3, "exact", True, 0.2),
        (3, "cayley", False, 0.0),
        (4, "exact", False, 0.2),
        (4, "cayley", True, 0.0),
    ],
)
@pytest.mark.parametrize(
    "ensemble,splitting", [("nvt", "baoab"), ("nvt", "obabo"), ("nve", "baoab")]
)
def test_against_original(beads, propagator, fixcom, pilect, ensemble, splitting):
    options = {
        "propagator": propagator,
        "fixcom": fixcom,
        "pilect": pilect,
        "ensemble": ensemble,
        "splitting": splitting,
    }
    actual = make_engine(Resident, beads, **options)
    expected = make_engine(OriginalResident, beads, **options)
    for step in range(5):
        actual.step()
        expected.step()
        for name in ("q", "p", "f", "energy", "heat", "com_energy"):
            torch.testing.assert_close(
                getattr(actual, name), getattr(expected, name), rtol=1e-11, atol=1e-11
            )
        assert torch.equal(actual.generator.get_state(), expected.generator.get_state())
        if step == 1:
            restarted = make_engine(Resident, beads, **options)
            restarted.load_state_dict(actual.state_dict())
            actual = restarted


@pytest.mark.parametrize(
    "ensemble,splitting,forward,inverse",
    [
        ("nvt", "baoab", 3, 2),
        ("nve", "baoab", 2, 2),
        ("nvt", "obabo", 6, 4),
    ],
)
def test_fft_count(monkeypatch, ensemble, splitting, forward, inverse):
    calls = {"rfft": 0, "irfft": 0}
    for name in calls:
        original = getattr(torch.fft, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch.fft, name, counted)
    engine = make_engine(Resident, 4, ensemble=ensemble, splitting=splitting)
    engine.step()
    assert calls == {"rfft": forward, "irfft": inverse}

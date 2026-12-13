"""Single-device ring-polymer dynamics in i-PI atomic units.

Closed paths, physical normal-mode masses, fixed cell and an unbiased potential.
The force callable accepts q [beads, atoms, 3] and returns (energy, force).
"""

import math

import torch


class Resident:
    def __init__(
        self,
        q,
        p,
        mass,
        force,
        dt,
        temperature,
        *,
        ensemble="nve",
        splitting="obabo",
        propagator="exact",
        tau=1.0,
        pilescale=1.0,
        fixcom=False,
        seed=1,
        pilect=0.0,
    ):
        self.q = torch.as_tensor(q, dtype=torch.float64).clone()
        self.p = torch.as_tensor(p, dtype=torch.float64, device=self.q.device).clone()
        self.mass = torch.as_tensor(
            mass, dtype=torch.float64, device=self.q.device
        ).reshape(1, -1, 1)
        if (
            self.q.ndim != 3
            or self.q.shape[-1] != 3
            or self.p.shape != self.q.shape
            or self.mass.shape[1] != self.q.shape[1]
        ):
            raise ValueError("q and p must be [P,N,3], mass [N]")
        if (
            not torch.isfinite(self.q).all()
            or not torch.isfinite(self.p).all()
            or not torch.isfinite(self.mass).all()
            or (self.mass <= 0).any()
        ):
            raise ValueError("coordinates, momenta, and positive masses must be finite")
        if not all(
            math.isfinite(x) and x > 0 for x in (dt, temperature, tau, pilescale)
        ):
            raise ValueError(
                "dt, temperature, tau and pilescale must be positive and finite"
            )
        if (
            ensemble not in ("nve", "nvt")
            or splitting not in ("obabo", "baoab")
            or propagator not in ("exact", "cayley")
        ):
            raise ValueError("unsupported ensemble, splitting or propagator")
        self.force_fn, self.dt, self.temperature = force, dt, temperature
        self.ensemble, self.splitting, self.propagator = ensemble, splitting, propagator
        self.tau, self.pilescale, self.fixcom, self.pilect = (
            tau,
            pilescale,
            fixcom,
            pilect,
        )
        self.generator = torch.Generator(device=self.q.device).manual_seed(seed)
        self.step_count = 0
        self.heat = torch.zeros((), device=self.q.device, dtype=torch.float64)
        self.com_energy = torch.zeros_like(self.heat)
        # i-PI temperature is already in atomic units; hbar and kB are 1.
        self.kt = temperature * self.q.shape[0]
        k = torch.arange(
            self.q.shape[0] // 2 + 1, device=self.q.device, dtype=torch.float64
        )
        self.omega = 2 * self.kt * torch.sin(math.pi * k / self.q.shape[0])
        self._mode_weights = torch.full_like(self.omega, 2)
        self._mode_weights[0] = 1
        if self.q.shape[0] % 2 == 0:
            self._mode_weights[-1] = 1
        self._mode_weights = self._mode_weights[:, None, None]
        self.energy, self.f = self.force_fn(self.q)
        self.energy, self.f = self.energy.clone(), self.f.clone()
        self._coeff = self._free_coeff(dt / 2)
        self._thermo_coeff = self._thermo_coefficients(
            dt / 2 if splitting == "obabo" else dt
        )

    def _project(self):
        if self.fixcom:
            # Constrain total centroid momentum, not internal bead modes.
            total = self.p.sum(dim=(0, 1), keepdim=True)
            correction = self.mass * total / (self.mass.sum() * self.q.shape[0])
            before = (self.p.square() / (2 * self.mass)).sum()
            self.p.sub_(correction)
            self.com_energy.add_(before - (self.p.square() / (2 * self.mass)).sum())

    def _project_modes(self, p0):
        total = p0.sum(dim=1, keepdim=True)
        correction = self.mass * total / self.mass.sum()
        before = (p0.square() / (2 * self.mass)).sum()
        p0.sub_(correction)
        self.com_energy.add_(before - (p0.square() / (2 * self.mass)).sum())

    def _free_coeff(self, dt):
        w = self.omega[:, None, None]
        if self.propagator == "exact":
            c = torch.cos(w * dt)
            s_over_w = dt * torch.sinc(w * dt / math.pi)
        else:
            x = (w * dt / 2).square()
            c = (1 - x) / (1 + x)
            s_over_w = dt / (1 + x)
        return c, s_over_w, w * w * s_over_w

    def _free(self, dt, repeat=1):
        if self.q.shape[0] == 1:
            for _ in range(repeat):
                self.q.add_(dt * self.p / self.mass)
            return
        q = torch.fft.rfft(self.q, dim=0, norm="ortho")
        p = torch.fft.rfft(self.p, dim=0, norm="ortho")
        c, s_over_w, ws = self._coeff if dt == self.dt / 2 else self._free_coeff(dt)
        for _ in range(repeat):
            q, p = c * q + s_over_w * p / self.mass, c * p - ws * self.mass * q
        self.q.copy_(torch.fft.irfft(q, n=self.q.shape[0], dim=0, norm="ortho"))
        self.p.copy_(torch.fft.irfft(p, n=self.q.shape[0], dim=0, norm="ortho"))

    def _thermo_coefficients(self, dt):
        gamma = 2 * self.pilescale * self.omega
        gamma[0] = 1 / self.tau
        c = torch.exp(-gamma[:, None, None] * dt)
        kt = torch.full_like(gamma, self.kt)
        if self.pilect > 0:
            kt[0] = self.pilect * self.q.shape[0]
        return c, torch.sqrt((1 - c.square()) * self.mass * kt[:, None, None])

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

    def _baoab_modes(self):
        beads = self.q.shape[0]
        if beads == 1:
            self._free(self.dt / 2)
            self._thermostat(self.dt)
            self._free(self.dt / 2)
            return
        noise = torch.randn(
            self.p.shape,
            dtype=torch.float64,
            device=self.p.device,
            generator=self.generator,
        )
        q = torch.fft.rfft(self.q, dim=0, norm="ortho")
        p = torch.fft.rfft(self.p, dim=0, norm="ortho")
        noise = torch.fft.rfft(noise, dim=0, norm="ortho")
        c, s_over_w, ws = self._coeff
        q, p = c * q + s_over_w * p / self.mass, c * p - ws * self.mass * q
        old = (
            self._mode_weights
            * torch.view_as_real(p).square().sum(-1)
            / (2 * self.mass)
        ).sum()
        c_thermo, scale = self._thermo_coeff
        p = c_thermo * p + scale * noise
        new = (
            self._mode_weights
            * torch.view_as_real(p).square().sum(-1)
            / (2 * self.mass)
        ).sum()
        self.heat.add_(old - new)
        if self.fixcom:
            self._project_modes(p[:1].real)
        q, p = c * q + s_over_w * p / self.mass, c * p - ws * self.mass * q
        self.q.copy_(torch.fft.irfft(q, n=beads, dim=0, norm="ortho"))
        self.p.copy_(torch.fft.irfft(p, n=beads, dim=0, norm="ortho"))

    def step(self):
        dt = self.dt
        if self.ensemble == "nvt" and self.splitting == "obabo":
            self._thermostat(dt / 2)
        self.p.add_(self.f * (dt / 2))
        self._project()
        if self.ensemble == "nvt" and self.splitting == "baoab":
            self._baoab_modes()
        else:
            self._free(dt / 2, repeat=2)
        energy, force = self.force_fn(self.q)
        self.energy.copy_(energy)
        self.f.copy_(force)
        self.p.add_(self.f * (dt / 2))
        self._project()
        if self.ensemble == "nvt" and self.splitting == "obabo":
            self._thermostat(dt / 2)
        self.step_count += 1

    def state_dict(self):
        return {
            "q": self.q.clone(),
            "p": self.p.clone(),
            "mass": self.mass.flatten().clone(),
            "energy": self.energy.clone(),
            "force": self.f.clone(),
            "heat": self.heat.clone(),
            "com_energy": self.com_energy.clone(),
            "step": self.step_count,
            "rng": self.generator.get_state(),
            "dt": self.dt,
            "temperature": self.temperature,
            "ensemble": self.ensemble,
            "splitting": self.splitting,
            "propagator": self.propagator,
            "tau": self.tau,
            "pilescale": self.pilescale,
            "pilect": self.pilect,
            "fixcom": self.fixcom,
        }

    def load_state_dict(self, state):
        for key in (
            "dt",
            "temperature",
            "ensemble",
            "splitting",
            "propagator",
            "tau",
            "pilescale",
            "pilect",
            "fixcom",
        ):
            if state[key] != getattr(self, key):
                raise ValueError("checkpoint parameter mismatch: " + key)
        if self.q.shape != state["q"].shape or not torch.equal(
            self.mass.flatten(), state["mass"].to(self.q.device)
        ):
            raise ValueError("checkpoint shape or mass mismatch")
        self.q.copy_(state["q"])
        self.p.copy_(state["p"])
        self.energy.copy_(state["energy"])
        self.f.copy_(state["force"])
        self.heat.copy_(state["heat"])
        self.com_energy.copy_(state["com_energy"])
        self.step_count = state["step"]
        self.generator.set_state(state["rng"].cpu())


def capture_step(engine, neighbors):
    """Capture one step while restoring all physical, neighbor and RNG state."""
    if engine.q.device.type != "cuda":
        raise ValueError("CUDA graph requires a CUDA device")
    state = engine.state_dict()
    tensors = (
        neighbors.owner.translation,
        neighbors.owner.candidates,
        neighbors.reference,
        neighbors.overflow,
    )
    reverse_order = getattr(neighbors.owner, "reverse_order", None)
    if reverse_order is not None:
        tensors += (reverse_order,)
    saved = [tensor.clone() for tensor in tensors]

    def restore():
        engine.load_state_dict(state)
        for dst, src in zip(tensors, saved):
            dst.copy_(src)

    engine.step()
    restore()
    torch.cuda.synchronize(engine.q.device)
    graph = torch.cuda.CUDAGraph()
    if not hasattr(graph, "register_generator_state"):
        raise RuntimeError("this PyTorch lacks CUDA graph generator registration")
    graph.register_generator_state(engine.generator)
    try:
        with torch.cuda.graph(graph):
            engine.step()
    finally:
        restore()
        torch.cuda.synchronize(engine.q.device)
    # One forced comparison is part of graph enablement, not a timing sample.
    engine.step()
    eager = [
        t.clone()
        for t in (
            engine.q,
            engine.p,
            engine.f,
            engine.energy,
            engine.heat,
            engine.com_energy,
        )
    ]
    restore()
    graph.replay()
    actual = (
        engine.q,
        engine.p,
        engine.f,
        engine.energy,
        engine.heat,
        engine.com_energy,
    )
    matched = all(
        torch.allclose(a, b, rtol=1e-9, atol=1e-10) for a, b in zip(actual, eager)
    )
    restore()
    torch.cuda.synchronize(engine.q.device)
    if not matched:
        raise RuntimeError("CUDA graph one-step result disagrees with eager execution")
    return graph

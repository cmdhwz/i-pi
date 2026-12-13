"""Exercise real exchanges without requiring multiple CUDA devices."""

from datetime import timedelta

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")

from ipi.pes.dp_tools.resident import Resident
from ipi.pes.dp_tools.sharded import ShardedResident


def _coupled(q):
    delta = q - q.roll(1, 1)
    return 0.5 * delta.square().sum((1, 2)), delta.roll(-1, 1) - delta


def _run(rank, uri):
    dist.init_process_group(
        "gloo", init_method=uri, world_size=2, rank=rank, timeout=timedelta(seconds=60)
    )
    try:
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(385)
        q, p = torch.randn((2, 6, 8, 3), dtype=torch.float64, generator=rng)
        mass = torch.arange(1, 9, dtype=torch.float64)
        atoms = slice(4 * rank, 4 * (rank + 1))
        beads = slice(3 * rank, 3 * (rank + 1))
        for ensemble in ("nve", "nvt"):
            kwargs = {
                "ensemble": ensemble,
                "splitting": "baoab",
                "fixcom": True,
                "seed": 123,
            }
            engine = ShardedResident(
                q[:, atoms], p[:, atoms], mass[atoms], _coupled, 0.02, 0.3, **kwargs
            )
            reference = Resident(q, p, mass, _coupled, 0.02, 0.3, **kwargs)
            torch.testing.assert_close(engine.energy, reference.energy[beads])
            torch.testing.assert_close(engine.f, reference.f[:, atoms])
            saved = engine.state_dict()
            engine.step()
            if ensemble == "nve":
                reference.step()
                torch.testing.assert_close(engine.q, reference.q[:, atoms])
                torch.testing.assert_close(engine.p, reference.p[:, atoms])
            total = engine.p.sum((0, 1))
            dist.all_reduce(total)
            torch.testing.assert_close(
                total, torch.zeros_like(total), atol=1e-12, rtol=0
            )
            after = engine.state_dict()
            engine.load_state_dict(saved)
            engine.step()
            for key in ("q", "p", "energy", "force", "rng", "heat", "com_energy"):
                torch.testing.assert_close(
                    engine.state_dict()[key], after[key], atol=0, rtol=0
                )
            with pytest.raises(ValueError, match="rank|topology"):
                engine.load_state_dict({**saved, "rank": 1 - rank})
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_sharded_force_projection_and_restart(tmp_path):
    torch.multiprocessing.spawn(_run, args=((tmp_path / "store").as_uri(),), nprocs=2)

"""Atom-sharded ring-polymer dynamics using the default process group.

Each rank owns all beads for a contiguous, equally sized atom shard. The force
callable owns a contiguous bead shard and evaluates it for all atoms.
"""

import torch
import torch.distributed as dist

from ipi.pes.dp_tools.resident import Resident


def sharded_force(q, local_force):
    world_size = dist.get_world_size()
    beads, atoms, xyz = q.shape
    if xyz != 3 or beads % world_size:
        raise ValueError("q must be [P,n,3] with P divisible by world size")
    local_beads = beads // world_size
    q = q.contiguous()
    received = torch.empty_like(q)
    dist.all_to_all_single(received, q)
    full_q = (
        received.reshape(world_size, local_beads, atoms, 3)
        .transpose(0, 1)
        .contiguous()
        .reshape(local_beads, world_size * atoms, 3)
    )
    energy, force = local_force(full_q)
    send_force = (
        force.reshape(local_beads, world_size, atoms, 3)
        .transpose(0, 1)
        .contiguous()
        .view_as(q)
    )
    local_atoms_force = torch.empty_like(q)
    dist.all_to_all_single(local_atoms_force, send_force)
    return energy, local_atoms_force


class ShardedResident(Resident):
    def __init__(self, q, p, mass, force, dt, temperature, **kwargs):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        seed = kwargs.pop("seed", 1)
        super().__init__(
            q,
            p,
            mass,
            lambda positions: sharded_force(positions, force),
            dt,
            temperature,
            seed=seed + self.rank,
            **kwargs,
        )
        if self.fixcom:
            self.total_mass = self.mass.sum()
            dist.all_reduce(self.total_mass)

    def _project(self):
        if self.fixcom:
            total = self.p.sum(dim=(0, 1), keepdim=True)
            dist.all_reduce(total)
            correction = self.mass * total / (self.total_mass * self.q.shape[0])
            before = (self.p.square() / (2 * self.mass)).sum()
            self.p.sub_(correction)
            self.com_energy.add_(before - (self.p.square() / (2 * self.mass)).sum())

    def _project_modes(self, p0):
        """Project the real, orthonormal rFFT centroid momentum in place."""
        if self.fixcom:
            total = p0.sum(dim=(0, 1), keepdim=True)
            dist.all_reduce(total)
            before = (p0.square() / (2 * self.mass)).sum()
            p0.sub_(self.mass * total / self.total_mass)
            self.com_energy.add_(before - (p0.square() / (2 * self.mass)).sum())
        return p0

    def state_dict(self):
        state = super().state_dict()
        state.update(rank=self.rank, world_size=self.world_size)
        return state

    def load_state_dict(self, state):
        if state.get("rank") != self.rank or state.get("world_size") != self.world_size:
            raise ValueError("checkpoint rank or world size mismatch")
        super().load_state_dict(state)

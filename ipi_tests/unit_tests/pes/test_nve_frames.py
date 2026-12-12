from typing import ClassVar

import numpy as np
import pytest

from ipi.pes.dp_tools.nve_frames import read_frames, write_frame
from tools.py.deepmd_nve_batch import main


class Stub:
    sizes: ClassVar[list] = []
    instances = 0

    def __init__(self, model, symbols, backend, op_library, heat, graph):
        Stub.instances += 1
        self.heat = heat
        assert graph

    def run(self, q, v, masses, cells, dt_fs, steps, stride=1, remove_com=False):
        Stub.sizes.append(len(q))
        out = {
            "positions": q + 1,
            "velocities": v,
            "energy_initial_eV": np.ones(len(q)),
            "energy_final_eV": np.ones(len(q)),
            "temperature_K": np.full(len(q), 300.0),
        }
        if self.heat:
            out.update(
                convective=np.ones((len(q), 3, 3)), potential=np.ones((len(q), 3, 3))
            )
        return out


def test_batches_hac_and_restart(tmp_path):
    source = tmp_path / "in.xyz"
    cell = np.eye(3) * 5
    with source.open("w") as stream:
        for i in range(3):
            write_frame(
                stream,
                ["H"],
                np.array([[i, 0, 0]]),
                np.array([[0.1, 0, 0]]),
                np.array([1.0]),
                cell,
            )
    output, restart = tmp_path / "out.npz", tmp_path / "restart.xyz"
    Stub.sizes, Stub.instances = [], 0
    main(
        [
            str(source),
            "--model",
            "unused",
            "--backend",
            "deepmd",
            "--steps",
            "3",
            "--dt-fs",
            "1",
            "--batch-size",
            "2",
            "--output",
            str(output),
            "--max-lag",
            "1",
            "--restart-out",
            str(restart),
        ],
        Stub,
    )
    assert Stub.sizes == [2, 1] and Stub.instances == 1
    with np.load(output) as data:
        np.testing.assert_array_equal(data["frame_index"], [0, 1, 2])
        np.testing.assert_allclose(data["hac_eV2_A2_per_fs2"], 4)
        assert data["conductivity_W_per_mK"].shape == (3, 2, 3, 3)
        np.testing.assert_array_equal(data["sample_steps"], [1, 2, 3])
        np.testing.assert_allclose(data["total_eV_A_per_fs"], 2)
    assert len(list(read_frames(restart))) == 3
    with pytest.raises(SystemExit):
        main(
            [
                str(source),
                "--model",
                "unused",
                "--backend",
                "deepmd",
                "--steps",
                "3",
                "--dt-fs",
                "1",
                "--batch-size",
                "2",
                "--output",
                str(output),
            ],
            Stub,
        )


def test_invalid_frames(tmp_path):
    source = tmp_path / "in.xyz"
    source.write_text(
        '1\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3:vel:R:3 velocity_unit=m/s\nH 0 0 0 0 0 0\n'
    )
    with pytest.raises(ValueError, match="velocity unit"):
        list(read_frames(source))
    source.write_text(
        '1\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3\nH 0 0 0\n'
    )
    with pytest.raises(ValueError, match="velocity"):
        list(read_frames(source))


@pytest.mark.parametrize("unit", ["length_unit=nm", "mass_unit=kg", "vel_unit=m/s"])
def test_conflicting_units(tmp_path, unit):
    source = tmp_path / "in.xyz"
    source.write_text(
        f'\n1\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3:vel:R:3 {unit}\nH 0 0 0 0 0 0\n'
    )
    with pytest.raises(ValueError, match="unit"):
        list(read_frames(source))


def test_bad_lag_and_bad_frame_do_not_create_restart(tmp_path):
    source = tmp_path / "in.xyz"
    with source.open("w") as stream:
        write_frame(
            stream, ["H"], np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1), np.eye(3)
        )
        stream.write("\ninvalid\n")
    output, restart = tmp_path / "out.npz", tmp_path / "restart.xyz"
    args = [
        str(source),
        "--model",
        "unused",
        "--steps",
        "2",
        "--dt-fs",
        "1",
        "--batch-size",
        "1",
        "--output",
        str(output),
        "--restart-out",
        str(restart),
    ]
    with pytest.raises(SystemExit):
        main(args + ["--max-lag", "2"], Stub)
    with pytest.raises(ValueError, match="frame 1"):
        main(args, Stub)
    assert not output.exists() and not restart.exists()

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from ipi.pes.dp_tools import resident_cli


class Event:
    def synchronize(self):
        pass


def test_writer_order_and_checkpoint(tmp_path):
    log = tmp_path / "out.jsonl"
    checkpoint = tmp_path / "state.pt"
    with log.open("w") as out:
        writer = resident_cli.OutputWriter(out, checkpoint)
        for step in (1, 2):
            writer.submit(
                (
                    Event(),
                    step,
                    torch.arange(7, dtype=torch.float64),
                    torch.arange(9).reshape(3, 3) if step == 2 else None,
                    None,
                    {"state": {"step": step}},
                )
            )
        writer.close()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["step"] for row in records] == [1, 2]
    assert "centroid_total_eV_A_per_fs" not in records[0]
    assert records[1]["centroid_total_eV_A_per_fs"] == [6, 7, 8]
    assert torch.load(checkpoint, weights_only=True)["state"]["step"] == 2
    resident_cli.check_resume_log(log, 2)
    with pytest.raises(ValueError, match="beyond checkpoint"):
        resident_cli.check_resume_log(log, 1)


def test_writer_error_is_reported(tmp_path):
    with (tmp_path / "out").open("w") as out:
        writer = resident_cli.OutputWriter(out, tmp_path / "checkpoint")
        with pytest.raises(RuntimeError, match="asynchronous output failed"):
            try:
                writer.submit(
                    (Event(), 1, torch.full((7,), float("nan")), None, None, None)
                )
            finally:
                writer.close()

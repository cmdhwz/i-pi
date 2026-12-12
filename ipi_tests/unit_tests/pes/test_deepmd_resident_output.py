import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

MODULE = Path(__file__).resolve().parents[3] / "tools/py/deepmd_resident.py"
spec = importlib.util.spec_from_file_location("deepmd_resident_cli", MODULE)
resident_cli = importlib.util.module_from_spec(spec)
# These CPU output tests do not need the optional Triton neighbor kernels.
with patch.dict(
    sys.modules,
    {"ipi.pes.dp_tools.resident_neighbors": SimpleNamespace(ResidentNeighbors=None)},
):
    spec.loader.exec_module(resident_cli)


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
                    None,
                    {"state": {"step": step}},
                )
            )
        writer.close()
    assert [json.loads(line)["step"] for line in log.read_text().splitlines()] == [1, 2]
    assert torch.load(checkpoint, weights_only=True)["state"]["step"] == 2
    resident_cli.check_resume_log(log, 2)
    with pytest.raises(ValueError, match="beyond checkpoint"):
        resident_cli.check_resume_log(log, 1)


def test_writer_error_is_reported(tmp_path):
    with (tmp_path / "out").open("w") as out:
        writer = resident_cli.OutputWriter(out, tmp_path / "checkpoint")
        with pytest.raises(RuntimeError, match="asynchronous output failed"):
            try:
                writer.submit((Event(), 1, torch.full((7,), float("nan")), None, None))
            finally:
                writer.close()

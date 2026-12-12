import importlib.util
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[3] / "tools/py/deepmd_sampling.py"
spec = importlib.util.spec_from_file_location("deepmd_sampling", MODULE)
sampling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampling)


@pytest.fixture
def source(tmp_path):
    (tmp_path / "start.xyz").write_text("1\n\nH 0 0 0\n")
    with zipfile.ZipFile(tmp_path / "model.pt2", "w") as z:
        z.writestr(
            "archive/extra/metadata.json",
            json.dumps({"canonical_evaluator": "dpa4c", "type_map": ["H"]}),
        )
    xml = """<simulation><output prefix="old"/><ffdirect name="dp"><pes>deepmd</pes>
    <parameters>{template:start.xyz,model:model.pt2,backend:dpa4c}</parameters><batch_size>8</batch_size></ffdirect>
    <system><initialize nbeads="8"><file mode="xyz">start.xyz</file></initialize>
    <forces><force forcefield="dp"/></forces><ensemble><temperature units="kelvin">298</temperature></ensemble>
    <motion mode="dynamics"><dynamics mode="nvt"><thermostat mode="pile_l"><tau>100</tau></thermostat>
    <timestep>1</timestep></dynamics></motion></system></simulation>"""
    path = tmp_path / "input.xml"
    path.write_text(xml)
    return path


def test_rpc_mts_three_independent_fields(source):
    output = source.parent / "rpc.xml"
    sampling.generate(
        source,
        output,
        "rpc-mts",
        reference=source.parent / "model.pt2",
        contracted=4,
        inner=3,
    )
    root = ET.parse(output).getroot()
    fields = root.findall("ffdirect")
    assert [x.get("name") for x in fields] == [
        "rpc_reference_full",
        "rpc_reference_short",
        "rpc_target_short",
    ]
    assert [x.findtext("batch_size") for x in fields] == ["8", "4", "4"]
    forces = root.findall("system/forces/force")
    assert [x.get("weight") for x in forces] == ["1", "-1", "1"]
    assert [x.get("nbeads") for x in forces] == ["8", "4", "4"]
    assert [x.findtext("mts_weights") for x in forces] == ["[0,1]", "[1,0]", "[1,0]"]
    assert root.findtext("system/motion/dynamics/nmts") == "[1,3]"
    with pytest.raises(FileExistsError):
        sampling.generate(source, output, "sc")


def test_rpc_mts_allows_nve_rpmd_but_sc_and_piglet_reject_it(source):
    root = ET.parse(source)
    dynamics = root.find("system/motion/dynamics")
    dynamics.set("mode", "nve")
    dynamics.remove(dynamics.find("thermostat"))
    root.write(source)
    output = source.parent / "rpc_nve.xml"
    sampling.generate(
        source,
        output,
        "rpc-mts",
        reference=source.parent / "model.pt2",
        contracted=4,
        inner=3,
    )
    dynamics = ET.parse(output).find("system/motion/dynamics")
    assert dynamics.get("mode") == "nve"
    assert dynamics.findtext("timestep") == "1"
    assert dynamics.findtext("nmts") == "[1,3]"
    assert dynamics.find("thermostat") is None
    for method in ("sc", "piglet"):
        with pytest.raises(ValueError, match="compatible dynamics"):
            sampling.generate(source, source.parent / f"{method}_nve.xml", method)


def test_sc_even_beads_and_piglet_matching(source):
    sc = source.parent / "sc.xml"
    sampling.generate(source, sc, "sc", beads=6)
    root = ET.parse(sc).getroot()
    assert root.find("system/motion/dynamics").get("mode") == "sc"
    assert root.find("system/initialize").get("nbeads") == "6"
    with pytest.raises(ValueError, match="even"):
        sampling.generate(source, source.parent / "odd.xml", "sc", beads=7)
    repo = Path(__file__).resolve().parents[3]
    piglet = repo / "examples/temp/lammps/h2o-piglet.8/input.xml"
    out = source.parent / "piglet.xml"
    sampling.generate(source, out, "piglet", beads=8, piglet_xml=piglet)
    assert (
        ET.parse(out).find("system/motion/dynamics/thermostat").get("mode") == "nm_gle"
    )
    with pytest.raises(ValueError, match="does not match"):
        sampling.generate(
            source, source.parent / "wrong.xml", "piglet", beads=6, piglet_xml=piglet
        )

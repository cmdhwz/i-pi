"""Generate restricted i-PI sampling inputs from a single-DPA4C XML.

The output is a new XML; no simulation is started. RPC/MTS is an approximation
unless the supplied reference model reproduces the target potential. SC and
PIGLET inputs are for equilibrium sampling, not RPMD real-time dynamics.
"""

import argparse
import ast
import copy
import json
import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


def metadata(path):
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("/extra/metadata.json")]
        if len(names) != 1:
            raise ValueError("PT2 must contain exactly one metadata.json")
        data = json.loads(archive.read(names[0]))
    if data.get("canonical_evaluator") != "dpa4c" or not data.get("type_map"):
        raise ValueError("requires a DPA4C PT2 with a type map")
    return data


def parameters(node):
    text = (node.text or "").strip()
    if not text.startswith("{") or not text.endswith("}"):
        raise ValueError("expected a simple parameters dictionary")
    pairs = [item.split(":", 1) for item in text[1:-1].split(",")]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("complex parameters dictionaries are unsupported")
    result = {k.strip(): v.strip().strip("'\"") for k, v in pairs}
    if (
        len(result) != len(pairs)
        or not {"model", "template", "backend"} <= result.keys()
        or result["backend"] != "dpa4c"
    ):
        raise ValueError("requires unique model, template and backend:dpa4c parameters")
    if any(ch in value for value in result.values() for ch in "{}[]"):
        raise ValueError("complex parameter values are unsupported")
    return result


def write_parameters(node, pars):
    if any(any(ch in str(value) for ch in ",{}") for value in pars.values()):
        raise ValueError("parameter paths cannot contain commas or braces")
    node.text = "{" + ",".join(f"{key}:{value}" for key, value in pars.items()) + "}"


def required(parent, path):
    found = parent.findall(path)
    if len(found) != 1:
        raise ValueError(f"requires exactly one {path}")
    return found[0]


def path_from(base, path):
    p = Path(path)
    return (p if p.is_absolute() else base / p).resolve(strict=True)


def generate(
    source,
    output,
    method,
    *,
    reference=None,
    contracted=None,
    inner=2,
    beads=None,
    piglet_xml=None,
):
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if any(output.parent.glob(output.stem + ".*")):
        raise FileExistsError("output prefix already exists")
    root = ET.parse(source).getroot()
    if root.tag != "simulation" or len(root.findall("system")) != 1:
        raise ValueError("requires one system")
    fields = [n for n in root if n.tag.startswith("ff")]
    if len(fields) != 1 or fields[0].tag != "ffdirect":
        raise ValueError("requires one FFDirect force field")
    ff = fields[0]
    if (required(ff, "pes").text or "").strip() != "deepmd":
        raise ValueError("requires the deepmd PES")
    pars_node = required(ff, "parameters")
    pars = parameters(pars_node)
    for key in ("model", "template", "op_library"):
        if key in pars:
            pars[key] = str(path_from(source.parent, pars[key]))
    primary = metadata(pars["model"])
    system = root.find("system")
    init = required(system, "initialize")
    file = required(init, "file")
    if file.get("mode", "").lower() != "xyz":
        raise ValueError("requires initialization from an XYZ, not a checkpoint")
    file.text = str(path_from(source.parent, (file.text or "").strip()))
    original_beads = int(init.get("nbeads", "1"))
    selected = original_beads if beads is None else beads
    if selected < 2:
        raise ValueError("requires at least two beads")
    init.set("nbeads", str(selected))
    forces = required(system, "forces")
    force = required(forces, "force")
    if (
        len(forces) != 1
        or force.get("forcefield") != ff.get("name")
        or float(force.get("weight", "1")) != 1
        or force.get("nbeads", "0") not in ("0", str(original_beads))
        or force.find("mts_weights") is not None
    ):
        raise ValueError(
            "requires one unweighted full-bead force component without MTS"
        )
    if system.find("ensemble/bias") is not None:
        raise ValueError("biased inputs are unsupported")
    dynamics = required(system, "motion/dynamics")
    modes = ("nvt", "nve") if method == "rpc-mts" else ("nvt",)
    if dynamics.get("mode") not in modes or dynamics.find("nmts") is not None:
        raise ValueError("requires compatible dynamics without existing MTS")
    temperature = required(system, "ensemble/temperature")
    if (
        temperature.get("units", "").lower() != "kelvin"
        or not math.isfinite(float(temperature.text))
        or float(temperature.text) <= 0
    ):
        raise ValueError("requires fixed positive temperature in kelvin")
    if system.find("normal_modes") is not None:
        raise ValueError("custom normal modes are unsupported")
    force.set("nbeads", str(selected))
    output_spec = required(root, "output")
    output_spec.set("prefix", str(output.with_suffix("")))
    write_parameters(pars_node, pars)
    batch = ff.find("batch_size")
    if batch is None:
        batch = ET.SubElement(ff, "batch_size")
    batch.text = str(selected)

    if method == "rpc-mts":
        if (
            beads is not None
            or reference is None
            or contracted is None
            or not 1 <= contracted < selected
            or inner < 1
        ):
            raise ValueError(
                "RPC/MTS requires reference, 1 <= contracted < full beads and inner >= 1"
            )
        ref = path_from(Path.cwd(), reference)
        refmeta = metadata(ref)
        if refmeta["type_map"] != primary["type_map"]:
            raise ValueError(
                "reference and full model type maps must have the same element order"
            )
        # Separate force fields prevent batching requests from distinct bead counts together.
        ff_full_ref, ff_contract_ref, ff_contract_full = (
            copy.deepcopy(ff),
            copy.deepcopy(ff),
            copy.deepcopy(ff),
        )
        for item, name, count, model in (
            (ff_full_ref, "rpc_reference_full", selected, ref),
            (ff_contract_ref, "rpc_reference_short", contracted, ref),
            (ff_contract_full, "rpc_target_short", contracted, Path(pars["model"])),
        ):
            item.set("name", name)
            item.find("batch_size").text = str(count)
            p = dict(pars)
            p["model"] = str(model)
            write_parameters(item.find("parameters"), p)
        index = list(root).index(ff)
        root.remove(ff)
        for i, item in enumerate((ff_full_ref, ff_contract_ref, ff_contract_full)):
            root.insert(index + i, item)
        forces.remove(force)
        for name, count, weight, mts in (
            ("rpc_reference_full", selected, "1", "[0,1]"),
            ("rpc_reference_short", contracted, "-1", "[1,0]"),
            ("rpc_target_short", contracted, "1", "[1,0]"),
        ):
            f = ET.SubElement(
                forces,
                "force",
                {"forcefield": name, "nbeads": str(count), "weight": weight},
            )
            ET.SubElement(f, "mts_weights").text = mts
        ET.SubElement(dynamics, "nmts").text = f"[1,{inner}]"
    elif method == "sc":
        if selected % 2:
            raise ValueError("Suzuki-Chin requires an even bead count")
        if required(dynamics, "thermostat").get("mode") != "pile_l":
            raise ValueError("SC requires PILE-L in the source XML")
        dynamics.set("mode", "sc")
    elif method == "piglet":
        if piglet_xml is None:
            raise ValueError(
                "PIGLET requires an A/C parameter XML for the exact temperature and bead count"
            )
        pref = ET.parse(piglet_xml).getroot()
        psys = required(pref, "system")
        ptemp = required(psys, "ensemble/temperature")
        pinit = required(psys, "initialize")
        if (
            ptemp.get("units", "").lower() != "kelvin"
            or float(ptemp.text) != float(temperature.text)
            or int(pinit.get("nbeads", "1")) != selected
        ):
            raise ValueError("PIGLET XML temperature or bead count does not match")
        thermo = required(psys, "motion/dynamics/thermostat")
        if thermo.get("mode") != "nm_gle":
            raise ValueError("PIGLET XML must contain an nm_gle thermostat")
        a, c = required(thermo, "A"), required(thermo, "C")
        ashape, cshape = (
            ast.literal_eval(a.get("shape", "()")),
            ast.literal_eval(c.get("shape", "()")),
        )
        if (
            len(ashape) != 3
            or ashape[0] != selected
            or ashape[1] != ashape[2]
            or ashape != cshape
        ):
            raise ValueError("PIGLET A/C shapes must match [beads, n, n]")
        for matrix in (a, c):
            values = ast.literal_eval(matrix.text.strip())
            if len(values) != math.prod(ashape) or not all(
                math.isfinite(float(x)) for x in values
            ):
                raise ValueError("invalid PIGLET matrix values")
        old = required(dynamics, "thermostat")
        index = list(dynamics).index(old)
        dynamics.remove(old)
        dynamics.insert(index, copy.deepcopy(thermo))
    else:
        raise ValueError("unknown method")
    ET.indent(root)
    with output.open("x", encoding="utf-8") as stream:
        ET.ElementTree(root).write(stream, encoding="unicode", xml_declaration=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--method", choices=("rpc-mts", "sc", "piglet"), required=True)
    p.add_argument("--reference", type=Path, help="reference PT2, RPC/MTS only")
    p.add_argument("--contracted", type=int)
    p.add_argument("--inner", type=int, default=2)
    p.add_argument("--beads", type=int, help="bead count for SC or PIGLET")
    p.add_argument(
        "--piglet-xml", type=Path, help="matching temperature and bead count"
    )
    args = p.parse_args()
    generate(
        args.source,
        args.output,
        args.method,
        reference=args.reference,
        contracted=args.contracted,
        inner=args.inner,
        beads=args.beads,
        piglet_xml=args.piglet_xml,
    )


if __name__ == "__main__":
    main()

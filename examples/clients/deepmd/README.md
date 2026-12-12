# DeePMD with i-PI

Choose one of the following forcefields in the simulation XML and reference its
name in `<forces><force forcefield="dp"/></forces>`. Examples below show the
forcefield section only; configure initialization, ensemble and integrator as
usual. The XYZ template's first frame fixes the atom species and their order;
they must match the simulation on every bead. Use a full atomic system with the
same atom count on each frame.

## In-process Python driver

Install DeePMD-kit in the same Python environment as i-PI. The default `deepmd`
backend uses `deepmd.infer.DeepPot` and its model type map:

```xml
<ffdirect name="dp" threaded="false" pbc="false">
  <pes>deepmd</pes>
  <parameters>{model:model.pb, template:conf.xyz}</parameters>
  <batch_size>1</batch_size>
</ffdirect>
```

For a compatible DPA4C compressed canonical PT2 model, replace the parameters:

```xml
<parameters>{backend:dpa4c, model:model.pt2, template:conf.xyz, op_library:/path/to/libdeepmd_op_pt.so}</parameters>
```

`op_library` is optional if the DeePMD PyTorch custom operators are already
available. This DPA4C path requires CUDA and supports short-range compressed
DPA4C canonical PT2 models with the metadata and outputs required by the
adapter; it does not support reciprocal long-range terms, spin, exclusions,
message passing, or frame/atom/charge-spin parameters. It is not a general PT2
loader. Model and operator libraries must be compatible with the installed
PyTorch/CUDA environment. `pbc="false"` avoids i-PI position folding; the
periodic cell is still supplied to the model.

The optional Triton neighbor path was tested with PyTorch 2.11, Triton 3.6
and CUDA 12.6. It applies on CUDA when `canonical_requires_source_csr=false`,
each frame has 1024–4096 atoms, and every cell is positive diagonal with each
side strictly greater than `2 * (rcut + 0.2 * rcut)`. Each bead retains its
own coordinates and neighbors. Neighbor selection uses FP64 and edge vectors
are FP32. The neighbor table is rebuilt on the first call, when the batch shape
or any cell changes, or when any atom moves by at least half the skin
(`0.1 * rcut`) from the last build.

When Triton is unavailable or these conditions do not hold, the general
neighbor path supports multiple periodic images and may construct the table on
the CPU. Model and geometry support still depend on the adapter's stated
constraints; fallback does not imply support for every model.

For example, for **2592 atoms and 16 PIMD/RPMD beads**, request a single
16-frame in-process CUDA DPA4C evaluation with:

```xml
<ffdirect name="dp" threaded="false" pbc="false">
  <pes>deepmd</pes>
  <parameters>{backend:dpa4c, model:model.pt2, template:conf.xyz, op_library:/path/to/libdeepmd_op_pt.so}</parameters>
  <batch_size>16</batch_size>
</ffdirect>
<system>
  <initialize nbeads="16"><file mode="xyz" units="angstrom">conf.xyz</file></initialize>
  <forces><force forcefield="dp"/></forces>
  <!-- Set the ensemble and motion separately for the intended calculation. -->
</system>
```

The template must contain all 2592 atoms in simulation order. `batch_size`
defaults to 1, which evaluates beads separately; explicitly set 16 as above to
pass all 16 frames together to the CUDA DPA4C adapter. This requests a full
batch, not a guarantee that every GPU operation runs simultaneously. If GPU
memory is insufficient, explicitly lower it to a divisor such as 8 or 4. An
explicit 1 retains single-frame evaluation.

For classical NVE or NVT use one bead and `batch_size` 1. For PIMD or RPMD,
set `initialize nbeads` to the desired bead count and choose a positive
`batch_size` up to that count. The non-threaded DeePMD direct path flushes an
incomplete batch when results are needed; it does not pad the batch. The
ensemble, thermostat, time step and observables must still be appropriate to
the intended NVE, NVT, PIMD or RPMD calculation.

## Native `dp_ipi` socket driver

Use the matching batch-enabled i-PI and DeePMD-kit builds, with a `dp_ipi`
executable linked to the corresponding new `libdeepmd` and `libdeepmd_ipi`:

```xml
<ffsocket name="dp" mode="unix">
  <address>deepmd</address>
  <batch_size>4</batch_size>
</ffsocket>
```

Example `dp.json` (set paths and the model's actual type indices):

```json
{
  "verbose": false, "use_unix": true, "port": 31415,
  "host": "deepmd", "graph_file": "model.pt2", "coord_file": "conf.xyz",
  "atom_type": {"O": 0, "H": 1}, "batch_size": 4
}
```

Start i-PI and then `dp_ipi dp.json`. The JSON and XML batch sizes must agree:
the client checks this during INIT when batching is enabled. Use size 1 on
both sides for a single-bead NVE/NVT run; for PIMD/RPMD choose a positive size
for the queued beads on both sides. An incomplete socket batch is padded with
the last frame; i-PI discards the padded results. Batch mode requires message
consolidation (the default) and is incompatible with locked replica matching
or stateful clients. Socket mode communicates through Unix or TCP sockets,
not the shared-memory transport.

The native client sends `.pt2` batches to the multi-frame inference API; other
model suffixes, including `.pth`, are evaluated one frame at a time inside each
socket batch. The suffix alone cannot establish that an older linked library
supports correct multi-frame PT2 inference. Use the matching updated library
and compare distinct frames against separate single-frame calculations before
production; an incompatible older library may silently return invalid results
for later frames. For socket runs, the XYZ species-to-type mapping comes from
`atom_type` and must match the model and simulation order.

For the supported short-range CUDA DPA4C native PT2 path, the multi-frame API
may split a socket batch into groups capped at 8192 atoms across frames. For
2592 atoms and 16 frames, this produces groups of 3, 3, 3, 3, 2 and 2 frames
when the fast-path requirements and graph limits are met; otherwise it falls
back to per-frame inference. This grouping is separate from the socket batch
size and from the in-process Python adapter.

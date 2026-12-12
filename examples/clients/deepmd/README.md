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
and CUDA 12.6. It applies on CUDA when `canonical_requires_source_csr=false`
or the heat-current evaluator builds the reverse index described below,
each frame has 1024–4096 atoms, and every cell is positive diagonal with each
side strictly greater than `2 * (rcut + skin)`. Each bead retains its own
coordinates and neighbors. Physical distance and cutoff tests use FP64, and
edge vectors are FP32. The skin is normally `0.2 * rcut`. A density-based
capacity estimate selects `0.05 * rcut` when the normal estimate exceeds 256
neighbors per atom, the smaller estimate fits within 256, and the cell satisfies
the smaller skin's size condition. The first call or a batch shape or cell
change rebuilds all tables. At fixed shape and cell, a displacement of at
least half the skin triggers a refresh. Without source CSR, only the affected
beads send extra coordinates for this refresh. Each bead keeps its own last
build positions. Overflow rebuilds the whole batch with a larger table before
evaluating any forces. Source CSR and heat-current tables refresh together.
For batches of eight or more without source CSR, active edges use a packed
bit mask instead of staging all candidate vectors. With
`radius = rcut + skin`, the coarse search uses FP32 when all box sides
satisfy `2 * radius * (1 + 2**-12) < side <= 128 * radius` and the squared
search radii fit the normal FP32 range. It folds coordinates in FP64 before
conversion and expands the search radius to cover roundoff. Other cells use
FP64 for the coarse search as well.

For a fixed batch, a PyTorch AOTInductor package loader that supports
`run_single_threaded` also enables CUDA Graph replay of the neighbor and model
evaluation on the Triton path. Rebuilds reuse the captured graph while the
table fits in the same buffers. Replacing the table or changing the batch
shape or cell triggers a new capture. Returned results are independent of the
replay buffers.

For single-system OBABO NVT, the CPU can draw the second half-step's
Langevin noise during the GPU force evaluation. This also works with PILE-L.
It requires one full-system, full-bead DPA4C batch, one integration level,
one random stream, non-threaded execution and no bias or fixed atoms.
Thermostat updates keep their original order. If execution stops during a
step, unused draws are rolled back. Other configurations use ordinary draws.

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

## NVE heat current and RPMD centroid sampling

Use [deepmd_emd.py](../../../tools/py/deepmd_emd.py) from the same environment
as the in-process CUDA DPA4C driver. The short-range PT2 package must export
`atom_energy` and `atom_virial` with `do_atomic_virial=true`. Use one unweighted
full-system force, ordinary NVE, fixed cell, one integration level, and
`<simulation threading="false" floatformat="%25.16e">`. The extra digits
preserve the precision of coordinates and momenta across XML restarts.
Start from equilibrated states. Disable unneeded XML outputs, e.g.
`<output prefix="sample"></output>`. Normal i-PI outputs and RESTART remain
active independently of heat-current sampling.

```sh
python /path/to/i-pi/tools/py/deepmd_emd.py classical.xml --mode nve --stride 1 --max-lag 1000 --output classical.npz
python /path/to/i-pi/tools/py/deepmd_emd.py rpmd.xml --mode centroid --stride 5 --max-lag 1000 --output centroid.npz
```

* For `nve`, supply one or more independent single-bead `<system>` elements
  with distinct prefixes and initial states. Match atom order, masses, cell,
  time step, temperature setting and center-of-mass constraint across systems.
  The driver batches the systems into one force call per step. It retains
  atomic energies and all nine atomic virial components on the GPU until
  the final momentum update. The GPU then reduces the currents in FP64.
* For `centroid`, supply one multi-bead NVE system with RPMD normal modes.
  Set `batch_size` for the bead forces as above. All beads still propagate.
  A separate evaluator uses one centroid configuration and its centroid
  velocity per sample. Its forces never enter the integrator. This is the
  [centroid approximation](https://arxiv.org/pdf/2305.15713#page=19).
  Explicit virtual sites and their force redistribution are unsupported.

For the directed edge from source j to center i, let x be the periodic
image of R_j minus R_i, and g the derivative of U_i with respect to x.
The raw DeePMD atomic virial W_j is the sum of −g ⊗ x over centers.
The extensive current in eV Å/fs is the sum of (K_i + U_i) v_i
and the sum of v_jᵀ W_j. The calculation uses i-PI masses, full-step
velocities and the original atomic virials before any cell convention
conversion. The neighbor builder sorts candidate edges by source at rebuild
time. Sampled steps compact the active edges in that same order. Only six
extra doubles per system return to the host for the two current vectors.
The ordinary dynamics still exchanges positions and forces.

Samples follow completed step numbers divisible by `stride`, excluding
the initial state. `--max-lag` is inclusive, in samples, and must be less
than the number collected in this run. Use a fresh output filename on
restart. The file contains the current segment only. For B trajectories,
S samples and L lags including zero, the NumPy archive contains

| Keys | Shape or meaning |
| --- | --- |
| `steps`, `dt_fs`, `stride`, `lag_fs` | Completed steps, MD time step, sample stride and lag times |
| `convective`, `potential`, `total` | [B,S,3] in eV Å/fs |
| `temperature_K`, `volume_A3` | [B] sampled mean kinetic temperature for NVE or target temperature for centroids, and fixed volume |
| `acf`, `kappa` | [B,L,3,3] in (eV Å/fs)² and W/(m K) |
| `acf_mean`, `acf_sem`, `kappa_mean`, `kappa_sem` | [L,3,3] equal-trajectory means and standard errors, NaN errors for one trajectory |

The default correlates total current. `--potential-only` selects the virial
term for analysis. `--subtract-mean` centers each component per trajectory.
Both leave the raw vectors unchanged. The zero-padded FFT computes
C_ab(k) = mean_t J_a(t) J_b(t+k) with S−k origins for each trajectory.
Trapezoidal integration uses the sample interval and each trajectory's
1/(k_B T² V) before averaging. The resulting running integrals require
separate convergence and uncertainty checks.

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

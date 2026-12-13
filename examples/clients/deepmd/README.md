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

## Independent classical NVE batches from NVT frames

Use [deepmd_nve_batch.py](../../../tools/py/deepmd_nve_batch.py) for
fixed-cell, unconstrained NVE with one DeePMD potential. Each selected frame
initializes one independent trajectory. There are no ring-polymer springs,
thermostats or shared velocity constraints. Supply a continuous extended XYZ
with an atom count, a header like the following and one row per atom in
each frame.

```text
Lattice="30 0 0 0 30 0 0 0 30" Properties=species:S:1:pos:R:3:vel:R:3:mass:R:1 pbc="T T T" velocity_unit=Angstrom/fs
```

Use Å for positions and lattice **rows**, Å/fs for full-step velocities
and amu for masses. A positions-only file is insufficient. Without a mass
column, i-PI element masses are used. Keep atom order, species and masses
identical across frames. Each trajectory retains its own cell and initial
velocity. Use `--remove-com` to subtract the mass-weighted velocity once
per trajectory. Use `--start 0 --every 10 --stop 100` to select frames
0, 10, …, 90. The last batch can be smaller.

```sh
python tools/py/deepmd_nve_batch.py nvt.xyz --model full.pt2 \
  --op-library /path/to/libdeepmd_op_pt.so --batch-size 4 \
  --dt-fs 0.1 --steps 10000 --stride 5 --max-lag 1000 \
  --temperature-K 300 --output nve_hac.npz --restart-out final.xyz
```

Omit `--max-lag` and `--temperature-K` for dynamics only. For HAC use a
full model with atomic energy and virial, as above. The temperature option
only sets the Green–Kubo normalization. By default the code uses each
trajectory's sampled kinetic temperature. `--stride` counts integration
steps. The inclusive maximum lag must be less than `steps // stride`.
The restart XYZ contains the final states. A continuation starts new
current records and correlation windows. Use fresh output paths.

One process loads a single model and advances a batch with one batched
force call per step after initialization. The default DPA4C backend runs
FP64 velocity Verlet and sampled current reductions on the GPU for eligible
orthorhombic cells with Triton and up to 4096 atoms. It reuses per-trajectory
neighbor lists, with separate CUDA graphs for ordinary and sampled steps
where available. Other supported cells use host integration with batched
forces. For other DeePMD models use `--backend deepmd` and a compatible
DeepPot installation. That path uses host integration and a multi-frame
DeepPot call. Generic HAC requires a short-range non-spin energy model
with the atomic virial attribution described above. Check the convention
for your model. Choose a batch size that fits the available device memory.

The NPZ contains `frame_index`, final `positions_A`, `velocities_A_per_fs`,
`cells_A`, masses, temperatures and initial/final energies. With HAC, the
three `*_eV_A_per_fs` arrays contain convective, potential and total
currents. A batched, zero-padded CPU FFT correlates each trajectory
separately. `hac_eV2_A2_per_fs2` and `conductivity_W_per_mK` have shape
[trajectories, lags including zero, 3, 3]. The `_mean` and `_sem` arrays
summarize those per-trajectory results. Nearby NVT frames can be correlated,
so space the frames appropriately before interpreting the standard errors.
Host memory must accommodate the selected trajectories' output arrays.

## Optional DPA4C optimizations

Set `batch_size` to the full bead count. Choose at most one of the following
parameters inside the existing `<parameters>` dictionary.

* `devices:0+1` partitions each batch across two visible CUDA devices. Each
  spawned worker has its own model and neighbor list. The parent exchanges
  positions, cells, energies, forces and total virials through shared host memory.
  `devices:0` exercises the same IPC on one device. Protect Python entry points
  with `if __name__ == "__main__":` when using this mode.
* `microbatch:8` schedules consecutive groups of eight frames on two streams
  on the current GPU. Each shard retains its own model and neighbor buffers.
  Measure memory and time on the target GPU before enabling it.

Optional neighbor settings are `skin:0.8` (Å), `rebuild_fraction:0.75`,
`compact:cache` and `build:cell`. With the fractional threshold a bead crossing
half the skin triggers a refresh of all beads already above 75% of that
threshold. The default fraction is 1. The default `compact:auto` chooses
between cached vectors and a bit mask. Explicit `mask` requires no source CSR.
The default builder uses the dense scan. The cell builder sorts by cell and
restores atom order for each row, falling back to dense for unsupported grids.
These options do not change the physical model cutoff.

From a matching DeePMD-kit checkout, export a dynamics package with
`dp --pt-expt freeze -c model.ckpt.pt -o dynamics.pt2 --compress --single-rank --no-atomic-virial`.
This retains the total virial. To sample heat with this package, supply
`--heat-model full.pt2` to `tools/py/deepmd_emd.py`. Use the same weights and
type map. The initial energy and force comparison only checks one configuration.
On sampling steps the separate model evaluates the NVE configurations or the
RPMD centroid. In a single-device NVE calculation a single full model can be
faster at high sampling frequency because it reuses the force evaluation.

The DPA4C batch runner accepts `--skin` in angstroms. Omitting it keeps the
automatic choice. A smaller skin reduces candidate work but increases rebuild
frequency. The resident heat-current reduction runs after the final velocity
kick on each sampling step and accumulates both current terms in FP64.

### GPU-resident dynamics

Run from the repository root. Put `--deepmd-resident` first to select this
runner. The original `tools/py/deepmd_resident.py` command remains available.
Paths inside the XML and relative output paths are resolved in the XML directory.

```bash
python bin/i-pi --deepmd-resident input.xml --steps 100 --graph --stride 10 --checkpoint-stride 50
python bin/i-pi --deepmd-resident input.xml --steps 100 --graph --resume
```

The standalone runner supports one unthreaded system, one short-range full-bead
DPA4C batch without source CSR, physical masses, and a fixed positive diagonal
cell. Use 1–4096 atoms and a box compatible with the conservative FP32
candidate search. Use NVE/RPMD or NVT with PILE-L or single-bead Langevin.
It supports exact and Cayley propagation, OBABO and BAOAB, and optional
centroid momentum removal. It excludes RPC, MTS, bias, atom constraints,
open paths and bosons. Use the regular i-PI engine for EMD and other XML
output, exchange or motion features. The runner uses its own device-side
neighbor checks and dense builder. Set `skin` explicitly for tuning.

`--seed` controls PyTorch's GPU thermostat draws. The initial state still
comes from the XML. The GPU sequence differs from NumPy's. The runner writes
`resident.jsonl` scalars, an atomic-unit `resident.pt` checkpoint including RNG
state, and optional q/p snapshots at `--snapshot-stride`. Resume accepts this
checkpoint format. Keep the model, simulation parameters and fitting precision
fixed. A chunk is rolled back and retried with larger neighbor capacity on
overflow. `--chunk` bounds the interval between host safety checks.

Multi-bead BAOAB applies both free half steps and PILE-L in one normal-mode
pass. It uses three real forward FFTs (q, p, real-space noise) and two
inverse FFTs. This preserves the noise sequence for a fixed rank layout.

#### Distributed PIMD and RPMD

Run one process per GPU with a CUDA PyTorch build supporting NCCL. Use one
shared XML and output directory. Keep the XML `ffdirect` batch size equal to
the **total** bead count. Omit `devices` and `microbatch` in the XML.
Both the atom count and bead count must be divisible by the rank count.

```bash
torchrun --standalone --nproc-per-node=4 bin/i-pi --deepmd-resident input.xml --distributed --graph --steps 100 --stride 10 --checkpoint-stride 50
```

Each rank integrates all beads of its own atom slice. Two NCCL all-to-all
exchanges per evaluation send positions to the bead owners and return forces.
Momenta stay on the integrating rank. Removing centroid momentum also requires
small global reductions. In distributed mode `--graph` captures local force
evaluation only. The host still schedules work and checks safety flags per
chunk. Rank zero writes the log, snapshots and a checkpoint containing every
rank's state. Resume with `--resume` and the same process count. The thermostat
uses `seed + rank`, so different rank counts give different noise sequences.

For multi-bead NVE, add `--centroid-model full.pt2` to sample centroid heat
current every `--stride` steps. Use the same potential with atomic energy and
atomic virial outputs. Rank zero evaluates one additional configuration per
sample and logs convective, potential and total vectors in eV Å/fs. This
observer never changes the bead forces. The startup comparison checks one
geometry only. Keep both model files unchanged for restart.

#### Experimental DPA4C reverse reduction

With the matching rebuilt DeePMD operator, `DP_IPI_FORCE_GATHER=1` requests
a combined source-force and atomic-virial reduction for short-range,
non-spin C32, lmax 2 models without further blocks or halo atoms. Use a
canonical PT2 export with atomic virials and optional source CSR. Exports
without atomic virials discard the source indices and retain the usual
force calculation. Leave the switch unset unless timings including neighbor
maintenance show a benefit on the target GPU.

### Equilibrium sampling inputs

These examples generate new XML files from a single-system NVT PILE-L XML
initialized from XYZ. RPC/MTS also accepts a multi-bead NVE input for RPMD.
The commands do not start trajectories.

```bash
python tools/py/deepmd_sampling.py input.xml rpc.xml --method rpc-mts --reference ref.pt2 --contracted 4 --inner 2
python tools/py/deepmd_sampling.py input.xml sc.xml --method sc --beads 8
python tools/py/deepmd_sampling.py input.xml piglet.xml --method piglet --beads 8 --piglet-xml matching.xml
```

The RPC/MTS inner force is the reference potential on every bead. The outer
force is target minus reference at the contracted bead count. The source XML
timestep is the outer step. Validate the approximation against full-bead runs
at the same physical conditions. SC and PIGLET serve equilibrium sampling.
PIGLET requires matching bead count and temperature in the parameter XML.
Keep real-time RPMD correlation runs separate from these equilibrium methods.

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

# fem2D_Elastoplastic

## Build and run

Requires a C++17 compiler, OpenCL headers/loader, and an OpenCL device supporting
the precision selected in `types.hpp` (double precision by default).

```sh
make -j4 fem2Dquad
make runfem
```

`fem2Dquad` builds `femmain.cpp`. The separate verification entry point is
available through `make verification2Dquad` and `make runverification`.
Select the platform and device indices in `config.txt`; `RUSTICL_ENABLE=radeonsi
clinfo -l` lists devices using the same environment as the run targets. For a brief version,
you can simply call make runpilot

### Verification parameters

`verification2Dquad` accepts optional `--name=value` arguments in any order:

```sh
make verification2Dquad
RUSTICL_ENABLE=radeonsi ./verification2Dquad --solver=custom --nel=20000 \
  --TractioinOverYieldStress=1.2 --LoadIncrements=50 --maxNewtonIter=55 \
  --maxPCGIter=15000 --checkEvery=90 --min_work_group_size=256 --svmType=none
```


| Option | Default | Meaning |
| --- | --- | --- |
| `--solver` | `custom` | `custom` or `viennacl` (when compiled in) |
| `--nel` | `20000` | Target element count; sets `h = sqrt(L * H / nel)` |
| `--TractionOverYieldStress` | `1.2` | Applied traction divided by the material yield stress |
| `--LoadIncrements` | `50` | Number of load steps |
| `--maxNewtonIter` | `55` | Maximum Newton iterations per load step |
| `--maxPCGIter` | `15000` | Maximum iterations per linear solve |
| `--checkEvery` | `72` | Custom PCG host convergence-check interval |
| `--min_work_group_size` | `256` | Requested work-group-size cap used by `chooseLocalSize` |

`--TractioinOverYieldStress` is accepted as an alias for
`--TractionOverYieldStress`. Omitted options retain the defaults above. Invalid,
unknown, or out-of-range arguments are rejected before creating the mesh.
The actual element count can differ from `nel` because the rectangular mesh
rounds the number of elements along each axis.

The work-group option sets the shared `min_work_group_size` variable before
workspace initialization. `chooseLocalSize` selects the largest power of two
not exceeding both this value and the device maximum; values below 2 are
rejected because multistage reductions in certain kernels must shrink. The 
selected size is used when initializing FEM, custom PCG, and diagnostic-reduction
workspaces. The verification log prints the requested options and the selected 
FEM local sizes for reproducible runs.

### Timing sweeps

`timetests.py` varies one verification argument at a time and plots the program's
reported `Elapsed time: ... ms` against that argument. It requires Python 3.10+
and Matplotlib:

```sh
python3 -m pip install matplotlib
make verification2Dquad

# Linearly spaced target element counts, rounded to distinct integers.
python3 timetests.py nel --min 1000 --max 20000 --samples 10 \
  --TractionOverYieldStress=1.2 --min_work_group_size=128

# Linearly spaced traction/yield ratios.
python3 timetests.py traction --min 0.2 --max 1.2 --samples 6 \
  --nel=2000 --min_work_group_size=128

# Every power-of-two size in the inclusive interval: 32, 64, 128, 256, 512.
python3 timetests.py work-group --min 32 --max 512 \
  --nel=2000 --TractionOverYieldStress=1.2 --repeats 3 --warmups 1

# Linearly spaced integer convergence-check intervals (custom PCG only).
python3 timetests.py check-every --min 1 --max 128 --samples 10 \
  --solver=custom --nel=2000
```

All eight verification flags above can be supplied as fixed arguments. Only the
swept argument is overridden by each sampled value. `--samples` controls the
`nel`, `traction`, and `check-every` sweeps; the work-group sweep always visits
every power of two within its bounds. The `check-every` sweep requires
`--solver=custom` (the default); selecting ViennaCL is rejected before any runs.
The x-axis uses the requested `nel` or work-group cap;
the actual rounded mesh dimensions and selected local sizes appear in the run
logs. Measurements run sequentially in fresh processes. `--warmups` discards
that many runs before measuring each point, and `--repeats` plots the median of
the measured runs (defaults: zero warm-ups, one measurement).

Each sweep creates a timestamped directory under `timing_results/` containing:

- `timing.png`: labeled axes, the fixed arguments, and straight-line segments
  connecting measured points (piecewise-linear interpolation).
- `measurements.csv`: every measured elapsed time and the complete main arguments.
- Per-run logs, including warm-ups, and a copy of the selected `config.txt`.

Solver-generated files are written in a temporary working directory. The script
inherits the environment and defaults `RUSTICL_ENABLE` to `radeonsi`, as in the
Makefile. Use `--config PATH`, `--executable PATH`, and `--output-dir PATH` to
select other inputs/output locations. `--no-show` saves the plot with a headless
backend, and `--timeout SECONDS` limits each invocation. A failed solve, timeout,
or missing elapsed-time line stops the sweep with a log location; completed
measurements remain in the CSV.

The y-values are the application's reported duration around
`SolveNonlinearProblem`, including initialization performed inside that function.
The functions can also be called directly:

```python
import matplotlib.pyplot as plt
from timetests import sweep_nel, sweep_traction, sweep_work_group_size, sweep_check_every

fixed = {"solver": "custom", "nel": 2000, "TractionOverYieldStress": 1.2,
         "LoadIncrements": 5, "min_work_group_size": 128}
nel = sweep_nel(200, 2000, samples=6, fixed_arguments=fixed, show=False)
traction = sweep_traction(0.2, 1.2, samples=6, fixed_arguments=fixed, show=False)
groups = sweep_work_group_size(32, 512, fixed_arguments=fixed, show=False)
checks = sweep_check_every(1, 128, samples=10, fixed_arguments=fixed, show=False)
plt.show()
```

Each result exposes `values`, median `elapsed_ms`, individual `samples_ms`,
`fixed_arguments`, `figure`, and `output_dir`. The Python tests use simulated
solver output and require no OpenCL device:

```sh
python3 -m unittest -v test_timetests
```

## Device-side solver

- `InitializeSparseSystemOpenCL` uploads the shared CSR topology and allocates
  the matrix values, residual, and displacement-increment buffers before FEM
  binds them. The host CSR arrays can be destroyed immediately after this call.
- `InitializeFEMOpenCL` takes a mutable `Mesh&`: it uploads element DOFs
  using a temporary vector, then releases **all** `mesh.elements`
  storage. Dimensions and node coordinates remain available for analytical
  solutions and output. Reinitializing FEM requires regenerating the elements.
- Both application entry points scope their host CSR arrays around the upload.
  `InitializeFEMOpenCL` and `SolveNonlinearProblem` no longer take a host CSR
  argument; sizes come from `SparseMatrixOpenCL::n` and `nnz`.
- At two million elements, this releases about **290 MiB of host CSR** and
  **99 MiB of element records** before solving. The **61 MiB of flattened
  connectivity** is released immediately after its upload,
  rather than surviving until the end of FEM initialization. Empty-vector swaps
  and scopes release capacity, unlike `clear()` alone.
- Integration/assembly launches only the elements of each checkerboard color.
  Element IDs are calculated directly from row/column parity on the row-major
  rectangular grid, including odd dimensions and empty colors. The four colors
  execute sequentially on the in-order queue; only work-group padding is idle.
  No device color array is needed. For a 100-by-200 element grid and local size
  128, each color launches 5,120 work-items in 40 work-groups.
- `SolveNonlinearProblem` defaults to `LinearSolverBackend::CustomPCG` and lazily
  allocates that solver's workspace. `InitializePCGOpenCL` remains available as
  the original upload-plus-workspace convenience API; use
  `InitializePCGWorkspaceOpenCL` for a system already uploaded.
- `solvePCGOpenCL(pcg, mat, runtime, incr, maxIterations, checkEvery, tolerance)`
  leaves the solution in `incr.ddeltaU`. A device-side terminal state preserves
  convergence or breakdown while the host checks every `checkEvery` iterations.
  The final batch is capped at `maxIterations`, and a zero RHS is checked before
  any iteration.
- PCG convergence uses `||r||² <= tolerance² * ||b||²`, with absolute-residual
  normalization when `||b|| <= 1e-20`. Nonfinite/nonpositive `pAp`, or
  nonfinite/nonpositive/near-zero `rho` (`|rho| < 1e-30`), signal breakdown unless
  the residual already satisfies convergence.
- Flags use an explicit 32-bit mask for ordinary buffers and all five `SVMType`
  modes. Coarse-grained SVM uses map/unmap; fine-grained modes wait for kernel
  completion, with release/acquire atomics for the atomic variants. Unsupported
  SVM requests fall back to ordinary OpenCL buffers.
- Relative displacement correction and maximum absolute displacement are reduced
  on the device. Their scalar results remain in device buffers and are read for
  logging; the complete displacement vector is downloaded once at completion.
- Destroy PCG with its runtime before destroying the runtime itself. FEM, shared
  residual/increment buffers, and the sparse matrix have separate cleanup calls.

## Optional ViennaCL solver

The alternative is **ViennaCL conjugate gradient with Jacobi preconditioning**.
CG matches the symmetric positive-definite tangent system assumed by the custom
PCG solver. Jacobi preserves that formulation and has low storage/setup costs
when the tangent changes each Newton iteration. It does not provide the
mesh-independent convergence of a multigrid preconditioner; no speedup over the
custom implementation is assumed.

ViennaCL is header-only, so the only linked library is still OpenCL. Fetch the
pinned, MIT-licensed upstream snapshot and build:

```sh
make fetch-viennacl
make -j2 WITH_VIENNACL=1 verification2Dquad fem2Dquad opencl_tests
make WITH_VIENNACL=1 runverification ARGS=--solver=viennacl
```

The fetch target checks out `dc552a8d4bba2bb028a346dc611deea0c67e3eed` under
`.deps/` (git-ignored), exposing just the `viennacl/` headers through `.deps/include`.
The released/Debian 1.7.1 headers lack the fixed context-aware, zero-copy CSR
constructor required here, despite using the same version number. To supply
compatible headers yourself, set `VIENNACL_INCLUDE=/path/to/include` (the parent
of `viennacl/`). Rebuild `sparse_solver.o` if changing that path.

Builds automatically enable the wrapper when the default headers have been
fetched. `WITH_VIENNACL=0` explicitly builds without it. Changing the enabled
mode rebuilds the wrapper automatically. The **runtime default remains custom
PCG**, whether ViennaCL is compiled in or not:

```sh
make runverification ARGS=--solver=custom
# Direct invocation, using the platform/device selected in config.txt:
RUSTICL_ENABLE=radeonsi ./verification2Dquad --solver=viennacl
```

The same `--solver` flags work for `fem2Dquad`. In C++, pass the optional final parameter:

```cpp
SolveNonlinearProblem(runtime, mat, fem, pcg, mesh, material, U, incr,
                      40, 55, 1e-5, 1e-7, 5000, 72,
                      LinearSolverBackend::ViennaCLCG);
```

Omit the last argument for the custom backend. The iteration limit and tolerance
apply to both backends; `checkEveryPCGIteration` applies only to custom PCG.
ViennaCL performs its own per-iteration scalar synchronization. Requesting an
uncompiled ViennaCL backend produces an explicit error, rather than silently
falling back.

`ViennaCLSolver` can also be used directly on the existing device system:

```cpp
ViennaCLSolver solver(runtime, mat, incr);
SparseSolveResult result = solver.Solve(5000, 1e-7);
// result.converged, result.iterations, result.relativeResidual
// The correction is in incr.ddeltaU; mat and incr retain ownership.
```

The wrapper uses the **exact existing context, selected device, and in-order
queue**, with no default-device selection. It retains the matrix buffers rather
than copying their values or column indices, rebuilds Jacobi for each changed
tangent, and writes the result to the existing increment buffer. ViennaCL
temporarily reads row pointers to build CSR-adaptive metadata once per wrapper;
no complete host matrix is retained. Solver vectors and a device-to-device RHS
copy are additional library work storage. Applications using the library backend
do not allocate the custom PCG workspace.

Convergence is checked against the **true Euclidean residual** `||Ax-b||`, using
the same small-RHS absolute normalization as custom PCG. The wrapper converts
that tolerance to ViennaCL's weighted-residual criterion using the diagonal
range, handles zero RHS/zero iteration limits, and rejects invalid diagonal or
nonfinite data/results. Matrix sparsity and buffer handles must stay fixed for
the wrapper's lifetime. Destroy wrappers before their shared system/runtime.

## Regression tests

```sh
make test
```

Tests check verification argument defaults, overrides, spelling aliases, and
invalid inputs. They exercise ordinary buffers, SVM fallback, and every SVM mode advertised by
the selected device, with both blocking and nonblocking transfers. They check
known solutions, exact/zero-RHS convergence, iteration caps, breakdown and
nonfinite flags, plus single-element, padded, and multilevel device reductions
against CPU references. Unsupported SVM modes are reported as skipped.
Colored FEM assembly is compared with independent serial CPU elastic quadrature
on single-element, single-row/column, odd, mixed-parity, and multi-workgroup
meshes. Poisoned trial-state buffers detect skipped Gauss points.
An eight-element elastic FEM test verifies the default backend and analytical
solution after releasing host CSR, element, force, and boundary arrays. With
ViennaCL enabled, tests also exercise a 257-row SPD system, changed matrix values
and preconditioners, true residuals, iteration caps, zero/small RHS, invalid
inputs, repeated wrapper lifetimes, an independent context/queue, and agreement
between both FEM backends. These tests do not construct the two-million-element
mesh.

## Mesh comparison

```sh
python3 postprocessing.py
```

The script opens the undeformed mesh, deformed mesh, and numerical-versus-analytical
error plot together in separate windows. Both mesh plots use the same axis limits
and aspect ratio for comparison. Adjust `scale` in the `plot_deformation` call to
magnify displacements.

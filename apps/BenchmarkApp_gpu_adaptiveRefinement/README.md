# Adaptive mesh refinement benchmark (GPU)

GPU version of [`BenchmarkApp_cpu_adaptiveRefinement`](../BenchmarkApp_cpu_adaptiveRefinement/README.md). It runs the
same cases (`adaptive.prm`, `static.prm`, `uniform.prm`) with the same refinement criterion, the same parameters and
the same output. See the CPU README for how the adaptive refinement works, for the cases and for the output.

The kernels are those of `BenchmarkApp_gpu_staticRefinement`: cumulant D3Q27 with QR subgrid model and Guo forcing,
fast divisions and square roots, and a compile-time GPU block size of (128, 1, 1). One difference: the streaming
pattern is pull, not AA (see below).

## Running

Use one MPI process per GPU:

```
mpirun -np 1 ./BenchmarkApp_gpu_adaptive_refinement adaptive.prm   # or static.prm, uniform.prm, *_large.prm
```

**Several GPUs per node:** give every process only its own GPU:

```
mpirun -np 2 sh -c 'CUDA_VISIBLE_DEVICES=$OMPI_COMM_WORLD_LOCAL_RANK exec ./BenchmarkApp_gpu_adaptive_refinement adaptive.prm'
```

* With the GTX 980 Ti (Maxwell) on this machine, a process whose current device is not device 0 computes a NaN
  turbine AABB in `GPUTurbineTopology::getAABB()`. That process then builds an unrefined forest, and the app stops
  with "The initial block forest must contain blocks on the finest level".
* The cause is probably the `__managed__` globals of the GPU turbine topology on pre-Pascal GPUs. It is not specific
  to this app and is not investigated further.
* With the command above, waLBerla prints a harmless warning ("Too many processes started per node").

## Large cases for modern GPUs

`adaptive_large.prm`, `static_large.prm` and `uniform_large.prm` are the three cases on 8 x 3 x 3 root blocks (as in
the small cases) with blocks of 64^3 cells (root blocks of 128^3 cells). The static and uniform cases run 100 time
steps for performance measurements. The adaptive case runs 15000 time steps with a refresh every 500 time steps, so
that the wake develops through almost the whole domain.

| Case | Blocks (L0 + L1) | Cells | Cell updates per time step | GPU memory | GPU memory, unpitched (estimate) | Pinned host memory | Max. MPI processes |
|---|---|---|---|---|---|---|---|
| `uniform_large.prm` | 0 + 576 | 151.0 M | 302.0 M | about 95 GB | about 52 GB | about 25 GB | 576 |
| `static_large.prm` | 64 + 64 | 33.6 M | 50.3 M | about 21 GB | about 11.5 GB | about 5.5 GB | 64 |
| `adaptive_large.prm` | 71 + 8 at the start, at most 64 + 64 | 20.7 M at the start, at most 33.6 M | 22.8 M at the start, at most 50.3 M | about 13 GB at the start, at most 21 GB | about 7 GB at the start, at most 11.5 GB | about 3.4 GB at the start, at most 5.5 GB | 71 |

* **Geometry.**
  * `domainSize <1024,384,384>`, D = 48 cells (`diameter_LU` and `length_LU`), `basePoint <153.6,192,192>`.
  * In y and z this is the small case at 3.2 times the resolution: the turbine sits in the middle root block, which
    is 8/3 D wide.
  * In x the turbine is 3.2 D behind the inflow, as in the small case. The domain is 21.3 D long instead of 17.1 D.
* **Adaptive refinement.**
  * The refinement limits are those of the small case / 3.2, because the velocity difference per cell scales with
    the cell size.
  * `Region` restricts the refinement to the middle row of root blocks, so the forest grows at most to that of the
    static case.
* **Wake.**
  * The wake reaches the end of the domain (870 cells or 81.6 m behind the rotor) after at least 15,100 time steps
    (8.1 s) at the free-stream velocity, probably closer to 21,000 steps, since the wake front is slower.
  * The domain is periodic: the wake re-enters at x = 0 and reaches the turbine again after one flow-through
    (17,700 steps at the free-stream velocity).
* **Memory.**
  * About 165 MB per block on the GPU (single precision). Measured: 1.5 GB for 9 blocks on a GTX 980 Ti, including
    the CUDA context. In addition, 43 MB per block of pinned host memory for the CPU mirrors.
  * A field row of 64 + 4 ghost cells (68 floats) is padded to 128 floats: the pitch of waLBerla's GPU fields is a
    multiple of 256 bytes. That is 88 % more GPU memory than unpadded. 60 cells in x would avoid the padding.
  * Without padding (`usePitchedMem = false` in `addGPUFieldToStorage` and `addGPUPdfFieldToStorage`), a block would
    need about 90 MB, as in the CPU app (estimate, not measured): 61 floats per cell (two PDF fields for pull
    streaming, velocity, density, force) on 68^3 cells are 77 MB, plus communication buffers and the turbine.
  * The uniform case does not fit on an 80 GB GPU. Use two GPUs with one MPI process each.
* **Processes.** Every process needs a block at the start. The blocks of each level are distributed separately, so at
  most as many processes as the largest number of blocks on one level can be used (last column).
* **Output.** VTK output is off (`writeFrequency 0`); one output of the uniform case would be about 12 GB. Every
  stability check (every 1280 steps) copies all PDFs to the host: 20 GB in the uniform case, 4.3 GB in the static
  case.
* **Build.** Set `CMAKE_CUDA_ARCHITECTURES` for the target GPU, for example 80 for A100 or 90 for H100, and use single
  precision (`WALBERLA_DOUBLE_ACCURACY=OFF`).
* **Status.**
  * The static and adaptive cases ran for 3 time steps with the CPU app. The forests and cell counts are as in the
    table.
  * On a GPU, only a cut-down adaptive case ran (2 x 1 x 1 root blocks, 9 blocks, 20 time steps, 93 MLUPS on a
    GTX 980 Ti). The full cases don't fit on the 6 GB GPUs of this machine.

## Differences to the CPU version

* **CPU mirrors.** The simulation runs on the GPU fields. Every field has a CPU mirror in pinned memory. The mirrors
  are used:
  * to migrate data during `blockforest->refresh()`, because the GPU fields of new blocks are re-allocated, not
    migrated;
  * as input of the refinement criterion and of the VTK output;
  * by the stability checker.
* **Refresh.** Before every refresh, PDFs, density, velocity and force are copied to the CPU. After a refresh that
  changed the forest, they are copied back, and the app rebuilds the following:
  * the GPU communication data (`recalculateNonuniformGPUCommData`)
  * the flag field and the boundary index vectors
  * the process-local turbine domain (`farm.setBlockForest`) and the turbines' cached GPU communication setup
    (`farm.resetTurbineCommunication`)
  * the per-level resources of the recursive time step (`update()`)
  * the temporary PDF fields of the pull sweep (`clearTemporaryFieldCache()`)
* **Load balancing** works as in the CPU app (see the CPU README). The temporary PDF field of a new block starts as a
  copy of its PDF field (device-to-device copy).
* **Pull instead of AA streaming.** For in-place patterns on GPUs, `lbm_generated` generates "block-wise" kernels.
  * They cache device pointers of all blocks at set-up: `NonuniformGeneratedGPUPdfPackInfo` for the local
    equal-level communication and, after `initialiseBlockPointer()`, the sweep collection.
  * These caches are never rebuilt after a refresh, so they would point to freed memory. A `static_assert` in
    `main.cu` rejects block-wise kernels.
* **Stability checker and VTK.** The PDFs are copied to the CPU only at the steps where the stability checker
  checks. The velocity is copied only at the steps where VTK output is written.
* **Timing.** The time loop uses the `DeviceSynchronizePolicy`, so the timer of every routine includes its kernels.
  The adaptive refinement timing additionally lists the GPU-CPU transfers.
* **Parameter `gpuEnabledMPI`** (in `Parameters`, default `false`): enables CUDA-aware MPI for the PDF communication.

## Validation and performance

The default case (256 x 120 x 120, 2001 time steps) takes 4.9 minutes on one GTX 980 Ti, compared with about
8 minutes on 4 CPU cores.

* Throughput is 5.7 MLUPS. The VTK output every 100 steps takes 12 % of the time.
* The forest is identical to the CPU app at every refresh.

The following was measured with the previous default case (256 x 64 x 64, turbine at <48, 32, 32>), with
`refinementFrequency 50`, 1000 time steps, GTX 980 Ti GPUs and single precision:

* **Forest.** The forest evolves exactly as in the CPU app (refreshes at steps 200, 550, 700 and 900; 60 to 130
  blocks). This holds on 1 and on 2 GPUs.
* **Velocity.** Compared with the CPU app on the same cells, the maximum difference is 1e-4 of the maximum wake
  deficit after 300 steps without refinement. With refinement, it grows smoothly to 1.3e-3 after 1000 steps, with no
  jumps at the refreshes.
* **Performance.** The default case is far too small for a GPU: 3.8 MLUPS on 1 GPU and 4.9 MLUPS on 2 GPUs. The time
  goes to communication and turbine kernels on the 16³ blocks.
  * With `cellsPerBlock <32,32,32>` and `domainSize <512,128,128>`, 1 GPU reaches 35 MLUPS, and the equal-level
    communication still takes 40 % of the time.
  * Use larger blocks for GPU performance measurements.
* **Refreshes.** A refresh step (copy to the CPU plus `refresh()`) costs about 50 ms in the default case. That is
  1 s in total, or 0.6 % of the run.
* **Load balancing** (small case, 4 processes sharing the GTX 980 Ti, 1001 steps): the busiest process has the
  average load instead of twice the average, and the run is 25 % faster (3.67 instead of 2.93 MLUPS). The velocity
  after 1000 steps differs from a run without load balancing by 1.4e-4 of the maximum wake deficit, the same as
  between two identical runs (1.1e-4).

## Requirements

* waLBerla with AMR support for `lbm_generated` on GPUs: commit `0fd9b5ae0` ("Enable adaptive (dynamic) mesh
  refinement on GPU", branch `suffa/amr_gpu`, not yet on master) on top of the CPU requirements.
  `apps/CMakeLists.txt` skips the app otherwise.
* A build with `WALBERLA_BUILD_WITH_CUDA=ON`.
* pystencils/lbmpy 1.4.x for the legacy code generation.

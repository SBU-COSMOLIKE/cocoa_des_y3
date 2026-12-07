# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests compare against a saved snapshot of the project, the folder
`frozen/`. In this guide, "frozen" means "stored in that snapshot". The
snapshot and its checksum list `manifest_sha256.json` are in the parent
`tests/` directory. "Native" means the CosmoLike C library, as opposed
to CAMB and the Python wrappers.

The tests check three things:

- the DES Y3 likelihood reads its inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the data vector.

Separate comparisons test the hybrid emulator pipeline against CAMB.
In this pipeline, called EMUL2, neural-network emulators replace CAMB
and CosmoLike still computes the projections.

The project contains two DES data releases, and the tests cover both,
through the same `des_y3.*` likelihood classes:

- tests 1-8, 11-14 and 27-30 run on the DES-Y3 data set
  (`des_y3_real.dataset`);
- tests 15-26 run on the DES-Y1 data set (`des_y1_real.dataset`).

Each test uses the covariance, mask and n(z) of its data set with a
synthetic data vector ([Appendix](#frozen_copy)). Numbers 9 and 10 are
not used.

Most checks build each model in its own worker process. The Y1 and Y3
data sets have different masked dimensions and n(z) table lengths. The
CosmoLike C library stops the whole process when the code initializes a
second configuration with different dimensions after the first. The
photo-z, non-Limber, cache and N-random-models checks build their
models in the pytest process itself. The commands below are the same in
both cases.

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

The frozen-reference checks also catch race conditions. A race
condition is a bug in which several evaluations in a row corrupt a
later result. The cause is leftover internal state or OpenMP threads
that write to the same memory.

Some checks are advisory: they report their distances and have no pass
limit. The advisory checks are the accuracy checks of
`test_accuracy.py` and the E5 hybrid-emulator comparison. Every other
check asserts its stated condition.

The CosmoLike core describes how each shared check works, in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks).
This guide records what DES Y3 runs and what it measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [Running the tests on a cluster](#hpc_mpi_accuracy)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Emulator provider checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [Complete-model cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    12. [The non-Limber checks](#nonlimber_checks)
        1. [Galaxy clustering with free quadratic bias](#nonlimber_bias)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: Why does the non-Limber clustering subtract a separable-growth term?](#gg_growth_fix)
    3. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step 1:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 3:** Run the data-vector tests.

```bash
python -m pytest -s projects/des_y3/tests/data_vector
```

For unittest discovery, use this alternative.

```bash
python -m unittest discover -s projects/des_y3/tests/data_vector -v
```

Unittest does not accept the `--high` and `--mask` options below. Under
unittest, the FAST-PT and Halofit versus EE2 checks run at their
defaults unless `COCOA_FASTPT_HIGH` and `COCOA_FASTPT_MASK` are
exported.

### Running the tests on a cluster <a name="hpc_mpi_accuracy"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Submit one job:

```bash
sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example for the UofA cluster.
It requests one exclusive 96-core node and runs these stages:

- the ordinary data-vector tests with four OpenMP threads, without the
  duplicate native integration class;
- the native integration scan with 12 MPI ranks × 8 threads;
- the timed cost grid with 12 ranks × 4 threads;
- the refinement with 2 ranks × 4 threads.

Every rank uses one BLAS thread. The 12-rank cost grid uses 48 of the
allocated cores. This placement is conservative until the core binding
on UofA is checked. The refinement uses the native selection saved by
the same job. Before the four-thread refinement, DES Y3 also evaluates
the local ×4 and ×5 reference vectors with two OpenMP threads. These
vectors test accuracy only and are not timed.

Results go to new folders under
`projects/des_y3/chains/mpi_accuracy/$SLURM_JOB_ID/`. The files
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
mark completed stages. The SLURM log name contains the job ID.

> [!NOTE]
> A project lock file (an advisory lock) stops a second submission of
> this script while one runs. Ordinary pytest can write to the default
> project files, so do not run pytest by hand while this job runs.

The script redraws the native integration figure from
`$run_dir/native` and passes
`$run_dir/native/native_integration_selection.txt` to the refinement
stage. To redraw the figures after the job, replace `JOB_ID` in the
commands below with the ID that `sbatch` prints.

**Step 1:** Redraw the native integration figure.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py --redraw-native projects/des_y3/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --replot projects/des_y3/chains/mpi_accuracy/JOB_ID/cost_refined
```

The script names no account or partition. If your cluster requires
them, pass them as `sbatch` options. The job requests four hours of
scheduler time. The goal is under one hour on a 96-core node. No run
has measured this runtime.

The job also runs the standard FoM screens and the bounded Fisher
contour calibrations for cosmic shear and 3×2pt. The FoM (figure of
merit) measures how tightly a forecast constrains a pair of parameters.
A bounded Fisher sample is a set of Gaussian draws from the Fisher
forecast, kept inside the prior bounds.

The FoM screens and the contour calibrations write to separate new
folders, because the standard FoM and the contour benchmark can use
different fiducials. Cosmic shear uses seven MPI ranks and 3×2pt uses
five, with four OpenMP threads per rank. These placements are examples
for UofA, not measured scaling results. At the end, the job redraws the
refined cost figure from its saved record.

> [!NOTE]
> The script does not run every standalone diagnostic in this guide.
> Run the E5 emulator comparison and the N-random-models regeneration
> separately, with the commands under [E5](#emulator_running) and
> [N-random-models plots](#nmodels_figure).

## The tests <a name="the_tests"></a>

Each standard configuration has four tests: the frozen-reference drift
check and the race check, each with NLA and with TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
NLA (nonlinear alignment) and TATT (tidal alignment and tidal torquing)
are the two intrinsic-alignment models. The TATT variants set these
parameters:

    IA_model: 1
    DES_A2_1: 0.05
    DES_BTA_1: 0.05
    DES_A2_2: -1.51541

The frozen data and reference values are the inputs of the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

Each test file groups related calculations. The configurations and test numbers are:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | DES-Y3 | cosmic shear | 1-4 |
| `test_examples.py` | DES-Y3 | 3×2pt | 5-8 |
| `test_examples.py` | DES-Y3 | 2×2pt (`des_y3.combo_2x2pt`) | 11-14 |
| `test_examples.py` | DES-Y1 | cosmic shear | 15-18 |
| `test_examples.py` | DES-Y1 | 3×2pt | 19-22 |
| `test_examples.py` | DES-Y1 | 2×2pt (`des_y3.combo_2x2pt`) | 23-26 |
| `test_matter_power.py` | DES-Y3 | the sweep: shear; 3×2pt (`des_y3.combo_3x2pt`); 2×2pt (`des_y3.combo_2x2pt`) | 27, 28, 29 |
| `test_matter_power.py` | DES-Y3 | race | 30 |

Tests 9 and 10 are not used. The numbering follows the other projects,
where they are the frozen FAST-PT reference checks; this project does
not have them.

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings and score each difference with $`\Delta\chi^2`$; check the accepted range of `integration_accuracy`. |
| [test_accuracy_controls.py](test_accuracy_controls.py) | Run the native initializer with valid and invalid `integration_accuracy` levels and check its exit status and error text. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and repeat the EE2 fiducial after other points (race check). |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_scale_cut_diagnostics.py](test_scale_cut_diagnostics.py) | Compute the response of the shear spectra to each matter-power scale and check its cumulative fraction. |
| [test_nonlimber.py](test_nonlimber.py) | Split each clustering spectrum at a wavenumber cut and check the retained angular bins. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E5 emulator comparison. |

The checks fall into three groups:

- input and state-update checks catch implementation errors;
- numerical convergence checks test whether a calculation meets the
  $`\Delta\chi^2 < 0.2`$ target;
- comparisons between different physical models, such as HMCode2020
  against EuclidEmulator2, report the differences and do not require
  agreement within the numerical tolerance.

Run the twenty-four frozen regression tests for cosmic shear, 2×2pt
and 3×2pt on both data sets:

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit χ² and the fit χ² of this run at the same parameters,
  with an allowed drift $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit χ² of the fiducial evaluated on its own and after nine other
  points, with an allowed drift $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations.

### CAMB settings of the checks <a name="camb_baseline"></a>

The CAMB settings are the same in all four DES Y3 and DES Y1 examples.
These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3×2pt), listed in the table as the MCMC settings:

- the frozen configurations;
- the fiducial accuracy checks;
- the N-random-models check, which repeats the accuracy comparison at
  many saved random points of cosmology and nuisance parameters;
- the hybrid-emulator benchmark;
- the default row of the FoM convergence check.

The refined side of the accuracy and N-random-models checks raises
them to `AccuracyBoost: 2`, `k_per_logint: 50` and `kmax: 50` (Mpc⁻¹).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt)
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options. In this project, the internal FFTLog grid holds
1,100 points, plus 200 per unit of `internal_accuracyboost` above 1.

Test 27 runs the sweep on cosmic shear, test 28 on the 3×2pt likelihood
(`des_y3.combo_3x2pt`) and test 29 on the 2×2pt likelihood
(`des_y3.combo_2x2pt`). In test 28, the frozen configuration fixes the
one-loop bias amplitudes (`DES_B2_*`) at zero. The sweep therefore
scores only the intrinsic-alignment tables, on the larger data vector.
In test 29, clustering has no intrinsic alignment, so the sweep scores
the TATT tables through galaxy–galaxy lensing alone.

`--mask` accepts these masks, and it also reruns the Halofit versus
EE2 checks NL1-NL2:

- `frozen` (default): the baseline mask of the frozen snapshot, which
  keeps 533 of the 900 data points;
- `ones`: keeps every point (no scale cuts), the strictest comparison.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
table entry is the largest prediction distance from CFASTPT over those
points, with the frozen mask. The refined calculation doubles both
FAST-PT grid boosts (the factors that multiply the sizes of the FAST-PT
FFT grids), from 1 to 2.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 2.6×10⁻⁵ | 2.0×10⁻⁵ |
| 3×2pt | 2.8×10⁻⁵ | 2.2×10⁻⁵ |
| 2×2pt | 3.0×10⁻⁶ | 3.0×10⁻⁶ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

At both CAMB and CosmoLike settings, every recorded distance is below
the 0.2 accuracy threshold. Raising those settings and refining the
FAST-PT grid both reduce the largest cosmic-shear and 3×2pt distances.
Values printed as zero are shown at $`5\times10^{-7}`$ in the figure.

**Step 1:** Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep
```

**Step 2:** Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep --high=1
```

**Step 3:** Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.png
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** Test NL1 predicts DES Y3 cosmic shear and test NL2
predicts its full 3×2pt data vector, at the same ten cosmologies. At
each point, three calculations of the nonlinear matter power use the
same linear CAMB power, intrinsic alignments, redshift distributions
and scale cuts.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the survey
precision (the inverse covariance) for the selected mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

These are differences between physical models. The checks require
finite, nonnegative distances. They also check that turning feedback on
changes the predicted data vector. The median and range in the table
run over the ten cosmologies, with the frozen survey mask.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 0.351 (0.00714–0.975) | 0.535 (0.0744–1.26) |
| 3×2pt | 3.99 (0.201–11.7) | 3.78 (0.520–11.0) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

**Step 1:** From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `projects/des_y3/chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --redraw projects/des_y3/chains/nonlinear_comparison/frozen
```

### The EE2 modification tests <a name="ee2_tests"></a>

<a name="ee2_race"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa
loads the emulator and its trained coefficients once and reuses them
for every cosmology. The Cocoa C++ implementation interpolates the
redshift, wavenumber and principal-component entries in parallel, and
the threads share no interpolation state that they modify. Cocoa uses
bilinear interpolation where the original code uses bicubic
interpolation, so the test measures the agreement in the final shear
prediction.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

The matched comparison uses ten cosmic-shear NLA cosmologies with the
frozen DES Y3 mask. Its largest prediction distance is
$`\Delta\chi^2 = 3.51\times10^{-8}`$ (limit 0.2). The race check
evaluates the fiducial on its own and again after nine other
evaluations. The two fit χ² values agree to eight printed decimals.

The timing covers only the boost that the likelihood receives, on the
same grid of 111 redshifts by 1,500 wavenumbers. CAMB and the survey
projection are outside the timer. Each implementation runs one warm-up
evaluation and then ten different cosmologies, with one BLAS thread.
The table gives the change in mean boost time relative to the original
serial implementation; negative values mean faster execution.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −84% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays at all these thread counts. On
this grid, the largest difference from the original boost was 0.58%. In
the figure, the color gives the shear prediction distance Δχ², computed
after the projection with the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Step 1:** Run the race check with EE2 on.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestEE2Race
```

**Step 2:** Repeat the matched comparison and timing in a new directory.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/des_y3_ee2
```

**Step 3:** Redraw from the saved vectors and timing record of that
run, without evaluating cosmologies.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/des_y3_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Emulator provider checks (`test_emul2.py`) <a name="advisory_checks"></a>

DES Y3 checks the EMUL2 providers (the Cobaya theory blocks that
supply each quantity) of its four EMUL2 Evaluate and four EMUL2 MCMC
examples. Each model must give finite predictions, get every quantity
it needs from the intended emulator, and keep the requested number of
OpenMP threads. DES Y3 has no E1–E4 frozen emulator-score tests.
E5 measures the full EMUL2–CAMB prediction distance on the two
[joint point samples](#emulator_benchmarks).

**Step 1:** Run the provider checks from the [activated environment](#run_tests).

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_emul2.py -k test_emul2_runtime_providers
```

The output lists the providers: `emulmps` (matter power), `emulbaosn`
(distances) and `emulrdrag` (sound horizon). The last two thread counts
must equal the configured count. A missing provider, a nonfinite
prediction or a wrong thread count fails the check.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, a notebook can compute the response of a shear
spectrum $`C_\ell`$ or correlation function $`\xi_\pm(\theta)`$ to the
matter power at each wavenumber. The response is per logarithmic
wavenumber and normalized. The cumulative response is the fraction of
the *absolute* response below a chosen wavenumber. These diagnostics
describe the sensitivity of a measurement. Running them removes no
survey bins.

**Run the four shear checks.**

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space, and compare single calculations with the
  matching entries of a batch calculation.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

The EE and $`\xi_+`$ arrays must stay between $`-10^{-6}`$ and 1.01.
The margins allow for integration error near the endpoints. For the
nonempty EE entries, the result at the largest cutoff must be at least
the result at the smallest cutoff, within $`10^{-6}`$. The Fourier grid
includes $`\ell=3`$ and 10 to test the integration branch at low
multipoles.

**Plot the shear responses.** Evaluate the frozen shear model and save
the PNG, with an array file next to it:

```bash
python projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/scale_cut_responses.png
```

To redraw from those arrays without evaluating a model:

```bash
python projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/scale_cut_responses.png
```

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

The default grid has 497 logarithmically spaced wavenumbers plus the
three test nodes.

The top panels show where each signed response peaks. Each curve is
divided by its largest absolute value over the plotted range. The lower
panels show the cumulative fraction of the absolute response, from low
to high wavenumber. For source bins 1 and 2 at 56.6 arcmin, modes up to
$`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give 81% of the absolute $`\xi_+`$
response and 2.2% of the $`\xi_-`$ response.
[Saved curves](figures/scale_cut_responses.npz)

**Clustering scale cuts.** The UV-fraction cut splits the power
spectrum of each lens bin at $`k_{\rm max}/D(z)`$ into a low-wavenumber
part (IR) and a high-wavenumber part (UV). Here $`D(z)`$ is the linear
growth factor normalized at zero redshift. The cut projects both parts
into angular bins and keeps angular bins, from large angles down, until
the UV fraction reaches 5%.

`TestWggScaleCut` runs five checks at the frozen 3×2pt fiducial, for
each projection:

1. with the cut off, the scale-cut calculation reproduces $`w(\theta)`$;
2. the IR and UV parts add up to $`w(\theta)`$;
3. with Limber, the IR part agrees with a sum over the exact Limber
   $`C_\ell`$ at every integer multipole;
4. at $`k_{\rm max}=20\,h\,\mathrm{Mpc}^{-1}`$ the UV fraction is
   below the threshold in every lens bin;
5. a tighter cut keeps a subset of the angular bins of a looser one.

The next ordinary evaluation after the cut must reproduce the
prediction from before the cut bit for bit.

**Step 1:** Run the Limber, FKEM and low-rank SVD projections together.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

**Which clustering modes survive a wavenumber cut?** The figure below
splits the clustering power and angular correlation into modes below
(IR) and above (UV) each $`k_{\rm cut}/D(z)`$. It uses the third lens bin
at the center of the [free-bias study](#nonlimber_bias). There, the
five quadratic biases sit at their nonzero
[centers](figures/nonlimber_bias225/quadratic_stencils.json) and the
three TATT coordinates at the interior values of the
[saved DES Fisher benchmark](../fisher_reference/3x2pt/benchmark.yaml).

FKEM and rank-16 SVD use the matched non-Limber cap 225 and have their
early exits off. The ordinate is $`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$. The
513 logarithmically spaced cuts run from 0.015 to
$`4\,h\,\mathrm{Mpc}^{-1}`$. The stored arrays retain all five lens bins.
The upper row shows the FKEM fraction; the lower row shows SVD minus
FKEM in percentage points.

![DES Y3 clustering modes above a wavenumber cut for FKEM and rank-16 SVD](figures/nonlimber_bias225/clustering_windows.png)

At the saved cutoff $`0.199\,h\,\mathrm{Mpc}^{-1}`$, the UV fraction
of $`w(\theta)`$ is 16.0% at 4.49 arcmin, 11.8% at 28.4 arcmin and
3.15% at 89.7 arcmin, the three plotted angles, for either engine. A
fixed wavenumber cut affects the smallest angular bins most strongly.
The IR and UV arrays reconstruct the full signal to numerical precision
at every saved cutoff.

Over the three curves shown for each observable, the largest FKEM–SVD
difference of the fraction is 0.10 percentage point for $`w(\theta)`$
and 0.28 percentage point for $`C_\ell`$. Over all five lens bins and
20 angles, the largest difference for $`w(\theta)`$ is 1.5 percentage
points.

The angular fractions can cross 5% several times, because the projected
UV term changes sign, so one crossing does not define a global cutoff.
This split at one fixed point does not establish accuracy over the full
prior.

[Saved clustering-window arrays](figures/nonlimber_bias225/clustering_windows.npz)

**Step 2:** Recompute the windows and figure in a fresh directory.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output /tmp/des_y3_bias225
```

**Step 3:** Redraw from those arrays without evaluating the model.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output /tmp/des_y3_bias225
```

### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused draws of cosmology and nuisance parameters.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks),
   which change the CAMB and native grids one control at a time and then
   all together.
3. [Test the accepted settings at 75 saved points](#nmodels_check), which
   measures the combined error away from the fiducial.

Focused draws are random points inside the region allowed by the Fisher
forecast; broad draws cover the whole prior.

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The focused points set the accuracy needed for MCMC.
The points in the tails of the prior guide the settings for
postprocessing, which reweights a finished chain with another
likelihood setting.

`integration_accuracy` sets the global integration level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral. Level 0 uses these node counts:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of a
single observable:

| Observable | Key | MCMC setting | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0 / 1** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 2 |

The MCMC global levels are 0 for the 3×2pt examples and 1 for the
cosmic-shear examples, including DES Y1 `EXAMPLE_EVALUATE3.yaml`.
All local multipliers are 1. The native scan uses the DES Y3 data set;
it does not claim a separate DES Y1 accuracy measurement.

The native scan changes the line-of-sight integration nodes and keeps
CAMB, the other likelihood settings, the physical parameters and the
DES Y3 masked covariance fixed. It tests cosmic shear, 2×2pt and 3×2pt,
each with NLA and with TATT. The 17 settings vary the global
`integration_accuracy` level and the local multipliers of shear,
galaxy–shear and galaxy clustering (`_ss`, `_gs`, `_gg`). All use the
CAMB settings of the example, HMCode2020 and $`N_{\rm eff}=3.046`$.

The main reference is level 7 with local multipliers (2, 2, 2), and a
separate level-7 (4, 4, 4) grid checks that it is stable. They use
16,384 and 32,768 nodes per native integral.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses 25 focused and 25 broad-prior
draws per configuration. Each draw varies the cosmology and the
nuisance parameters together. The MCMC settings must give
$`\Delta\chi^2<0.2`$ at every focused point.

The focused native check uses the 25 published bounded TATT Fisher
draws for each probe. The shear rows vary 20 sampled coordinates; the
3×2pt rows vary 30. The NLA checks use the same rows projected onto
their sampled coordinates, with the three TATT-only inputs fixed at
zero. Each row keeps its original Fisher archive index. The reference
uses level 7 with local multipliers (2, 2, 2). The
[broad-prior check](#native_integration_results) independently compares
that reference with local multipliers (4, 4, 4).

| Probe and alignment model | Largest focused $`\Delta\chi^2`$ | Fisher archive row |
| --- | ---: | ---: |
| Cosmic shear, NLA | 0.00562 | 76071 |
| Cosmic shear, TATT | 0.00577 | 76071 |
| 3×2pt, NLA | 0.01259 | 48080 |
| 3×2pt, TATT | 0.01119 | 189374 |

All 100 scored predictions pass the 0.2 limit. NLA and TATT share the
same 25 source rows per probe, so these are 50 distinct Fisher draws.
[Shear scores](figures/focused_shear_nla.txt) ·
[Shear TATT scores](figures/focused_shear_tatt.txt) ·
[3×2pt scores](figures/focused_3x2pt_nla.txt) ·
[3×2pt TATT scores](figures/focused_3x2pt_tatt.txt) ·
[Shear Fisher inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt Fisher inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

#### Broad-prior stress points <a name="native_integration_selection"></a>

The ten stress points come from the [50 broad TATT
draws](#nmodels_check), chosen in this order:

- five points with the largest normalized $`A_s b_i^2`$ over the lens
  bins;
- among the rest, three points with the largest redshift exponent of
  the alignment amplitude;
- among those left, two points with the largest measured
  $`\Delta\chi^2`$ of the complete model.

They include seeds 147 and 137. Every candidate must give
$`\Delta\chi^2<0.2`$ against **both** references at all ten points in
all six likelihoods. The two reference grids differ by at most 0.0185.

#### Refinement for postprocessing <a name="native_integration_results"></a>

Two of the 17 candidates pass. Level 7 with unit local multipliers has
the lowest summed native time: **50.0% below the main reference**. The
timing used eight OpenMP threads and one BLAS thread, after a warm-up.
Its largest distance is Δχ² = 0.0746 against the main reference and
0.1672 against the finer grid (both for 3×2pt TATT).

The gray band marks these **native integration settings selected for
postprocessing**. They were tested at the ten broad points with the
other settings fixed. They are not tested at every point of the prior
or with the settings of the complete model. The
[cost diagnostic](#accuracy_cost) tests the complete model at another
broad point.
[Six family tables and selection](figures/native_integration_selection.txt) ·
[Per-seed distances to both references and grid drift](figures/native_reference_stability.json)

<img src="figures/native_integration_candidates.png" width="900" alt="DES Y3: 17 native integration settings, largest errors across ten broad points in six families, and time changes relative to level 7 with local multipliers of 2">

The upper panel shows the largest distance of each likelihood over the
ten points. A marker above the dashed line means that at least one
point fails. The lower panel gives the change of time of each
likelihood relative to its own main reference.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The focused check uses four OpenMP threads;
the broad-prior timing comparison uses eight. Both use one BLAS thread.

**Step 1:** Check all 25 focused rows in each of the four probe and
alignment-model combinations.

```bash
COCOA_TEST_OMP_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py \
  -k focused_native_accuracy
```

**Step 2:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 3:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py \
  -k native_integration
```

**Step 4:** Redraw the published plot from its measured text tables without model runs.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py \
  --redraw-native projects/des_y3/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

[Mechanism, setting meanings and cost order](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy):
the checks have these roles:

- A0 runs first and changes one accuracy setting at a time on the
  DES-Y3 3×2pt NLA configuration, so a large $`\Delta\chi^2`$ points to
  the setting that causes it;
- A1-A12 evaluate cosmic shear, 3×2pt and 2×2pt again, with NLA and
  with TATT, on the DES-Y3 data (A1-A6) and on the DES-Y1 data
  (A7-A12), with every setting refined at once.

The quick `test_accuracy_controls.py` checks the accepted and rejected
native `integration_accuracy` levels in separate processes, including
the error message.

<a name="accuracy_raised_settings"></a>

The refined values of this project:

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 (A0 also tries 5) |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `lmax` (cosmolike) | 200000 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

The comments in `likelihood/_cosmolike_prototype_base.py` explain the
nested grid that `accuracyboost` refines. The project default
`internal_accuracyboost: 1.0` keeps the convolution grid equal to the
output table, which is the exact single-grid calculation.

Use the activated `Cocoa/` directory and the thread settings of
[Running the tests](#run_tests).

**Step 1:** Choose which tests to run.

**A0–A12 accuracy checks only**

```bash
python -m pytest -s projects/des_y3/tests/data_vector/test_accuracy.py \
  -k 'TestAccuracyAdvisory and not nmodels'
```

**Other data-vector tests**

```bash
python -m pytest -s projects/des_y3/tests/data_vector \
  --ignore projects/des_y3/tests/data_vector/test_accuracy.py
```

#### Complete-model cost diagnostic <a name="accuracy_cost"></a>

**Diagnose a missed target.** The single-setting scan compares each
prediction with the MCMC baseline. To see whether a change moves the
prediction *toward* the reference, this diagnostic scores every
candidate against the same fully refined prediction. It uses the same
point, mask and covariance for every candidate. The diagnostic
evaluates the saved 3×2pt TATT point in the prior tail, seed 147, with
the complete model. The [native scan](#native_integration_accuracy)
keeps CAMB and the other likelihood settings fixed.

In [activated Cocoa](#run_tests), choose new output directories and run
each step in order. Each command sets its OpenMP threads and one BLAS
thread.

**Step 1:** Inspect the base configuration before evaluating models.

```bash
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --dry-run
```

**Step 2:** Measure the base configurations.

```bash
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --output /tmp/des_y3_seed147_base
```

**Step 3:** Inspect the local ×4 accuracy-only reference.

```bash
OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --reference-only-local 4 --dry-run --output /tmp/des_y3_seed147_local4
```

**Step 4:** Calculate the local ×4 accuracy-only reference.

```bash
OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --reference-only-local 4 --output /tmp/des_y3_seed147_local4
```

**Step 5:** Inspect the local ×5 accuracy-only reference.

```bash
OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --reference-only-local 5 --dry-run --output /tmp/des_y3_seed147_local5
```

**Step 6:** Calculate the local ×5 accuracy-only reference.

```bash
OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --reference-only-local 5 --output /tmp/des_y3_seed147_local5
```

**Step 7:** Inspect the four-thread rescore.

```bash
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --refine-from /tmp/des_y3_seed147_base --native-selection projects/des_y3/tests/data_vector/figures/native_integration_selection.txt --accuracy-only-anchor /tmp/des_y3_seed147_local4 --accuracy-only-finer /tmp/des_y3_seed147_local5 --dry-run --output /tmp/des_y3_seed147_refined
```

**Step 8:** Run the four-thread rescore.

```bash
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4 OPENBLAS_NUM_THREADS=1 python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --seed 147 --refine-from /tmp/des_y3_seed147_base --native-selection projects/des_y3/tests/data_vector/figures/native_integration_selection.txt --accuracy-only-anchor /tmp/des_y3_seed147_local4 --accuracy-only-finer /tmp/des_y3_seed147_local5 --output /tmp/des_y3_seed147_refined
```

**Step 9:** Redraw the published panels without evaluating any models.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/des_y3/tests/data_vector/figures/accuracy_diagnostic
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="DES Y3 seed 147: validated complete-model distances to high-controls level 10 local ×4, checked against local ×5, and relative four-thread full and CosmoLike timings for 33 measured configurations">

The level-10 local ×4 reference raises every control of the
[raised settings table](#accuracy_raised_settings) and has 32,768 nodes
per native integral. It differs from the local ×5 result (40,960 nodes
per integral) by only $`\Delta\chi^2=0.006315`$. The local ×5 vector is
computed with two OpenMP threads to test accuracy only, and it has no
timing. The local ×4 vector computed with two threads is bit for bit the
same as the timed four-thread vector. This reference for the broad tail
is separate from the [75-point accuracy baseline](#nmodels_check).

At this point, the **MCMC baseline** gives $`\Delta\chi^2=14307.1`$. The
setting chosen by the native scan, level 7 with unit local multipliers
(L7(1,1,1)), gives Δχ² = 2.48491 on its own and fails. With the other
controls raised, it passes both references with Δχ² = 0.165760 against
local ×4 and 0.152606 against local ×5. Its measured full and CosmoLike
times are 34.0% and 75.2% lower than those of the local ×4 reference.

At this **single** point, the high-controls setting with unit local
multipliers (every value of the raised settings table) is the fastest
passing choice (Δχ² = 0.168562 against local ×4 and 0.155477 against
local ×5). Its full and CosmoLike times are 34.5% and 75.3% lower than
those of the local ×4 reference. The native recommendation above covers
six likelihoods at ten points.

In the figure, orange crosses fail the 0.2 limit against at least one of
the two references, and blue circles pass. The gray reference has zero
distance by definition. Each timing is a mean over ten different
cosmology and nuisance points after a warm-up, with four OpenMP threads
and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Masked target vectors](figures/accuracy_diagnostic/vectors.npz)

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
The N-random-models check compares the MCMC prediction with a refined
prediction at many saved random points in parameter space, not only at
the fiducial.

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides, and set
   its CAMB settings to the accepted values. In this project, the native
   global and internal boosts are 1, integration is level 0 with unit
   multipliers, and CAMB uses `AccuracyBoost=1.05`, `k_per_logint=10`,
   `kmax=10`. A deliberate change of these settings also requires
   [refreshing the affected fiducial snapshot](#refreeze).
2. The 75-point check reads that **live** Evaluate YAML (TATT) together
   with the class defaults. Its refined prediction uses the
   [raised settings table](#accuracy_raised_settings), set by
   `HIGH_ACCURACY_LIKELIHOOD` in [the project test settings](../cocoa_test_utils.py)
   and by the shared high-accuracy CAMB settings. Keep these settings
   equal to the table.
3. Run the command below. Check the printed MCMC settings for CosmoLike,
   the CAMB boost and the requested and effective transfer limits
   (10/10 Mpc⁻¹). The reference generator prints the refined settings
   (50/120 Mpc⁻¹). The focused test checks the resolved baseline and
   refined configurations, the input coordinates, the archive hashes
   and the masked precision. If one of them does not match, inspect the
   changed input before regenerating references.

The refined model sets each numerical CAMB setting to the larger of the
example value and the refined value, so it never lowers a setting. It
reaches 120 Mpc⁻¹ because CosmoLike requests power up to
`kmax_boltzmann × accuracyboost`. Both sides use the same 533 rows that
the mask keeps and the same survey covariance. The advisory target is
$`\Delta\chi^2<0.2`$.

The combined comparison measures the total numerical error at many
points. It cannot tell which setting caused a discrepancy.

The 75 points are 50 broad draws and 25 focused draws. The focused
draws vary all 30 sampled cosmology and nuisance parameters together
inside the joint Fisher region.
[50 broad inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare all 75 MCMC-settings predictions with the saved vectors.

```bash
python -m pytest -s projects/des_y3/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints a summary for each group of points and writes the
figure and the plotted values. The environment variable
`COCOA_ACCURACY_NMODELS_FIGURES` selects another figure directory.

**Refresh the saved vectors.** To reproduce the saved refined vectors
with the same points and numerical settings, regenerate the broad and
then the focused archive.

**Step 1:** Regenerate the broad archive.

```bash
python projects/des_y3/tests/generate_frozen_reference.py --nmodels example2
```

**Step 2:** Regenerate the focused archive.

```bash
python projects/des_y3/tests/generate_frozen_reference.py --nmodels-focused example2
```

A change of the model or of an accuracy setting needs a new broad
score table and a new focused input file. The focused table records the
hash of the broad archive and refuses a different one. Rebuild those
inputs before you regenerate the reference. Do not update the manifest
checksums to get around the check.

#### How the points are drawn <a name="nmodels_draw"></a>

All 30 sampled cosmology and nuisance parameters vary. The broad file
keeps the 30 rows from seeds 137–186 that satisfy the joint prior, and
redraws the other 20 rows with seeds 187–206. The priors require
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$, with each lens bin
normalized by its fiducial amplitude in the evaluation YAML.

#### The N-random-models figure <a name="nmodels_figure"></a>

In the figure, circles mark broad-prior draws and triangles mark
focused (joint Fisher) draws. The amplitude axis shows the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens bins. The
dashed line marks $`\Delta\chi^2=0.2`$, and the color scale stops at 1.

The upper-middle panel shows the 68% and 95% marginalized Fisher
contours in $`\Omega_m`$ and $`10^9 A_s`$, and the upper-right panel
zooms in on them. A point outside a two-dimensional contour can still
lie inside the full 30-dimensional focused region.
[Plotted values](figures/accuracy_nmodels75_example2_seed137.txt) ·
[Saved 3×2pt TATT contours](../fisher_reference/3x2pt/contours.json)

<img src="figures/accuracy_nmodels75_example2_seed137.png" width="900" alt="DES Y3: 50 broad and 25 Fisher-focused TATT 3×2pt MCMC predictions against raised numerical settings">

**Redraw the saved 75-point figure without model evaluations.**

```bash
python projects/des_y3/tests/generate_frozen_reference.py \
  --plot-nmodels example2 \
  --output projects/des_y3/tests/data_vector/figures/accuracy_nmodels75_example2_seed137.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

The [broad](../frozen/nmodels_example2.npz) and
[focused](../frozen/nmodels_focused_example2.npz) archives store the TATT
refined vectors and the masked precision. Each test run compares the
vectors at the MCMC settings with them. **All 25 focused points pass**
(maximum $`\Delta\chi^2=0.0129`$). **17 of 50 broad points pass**
(median 0.914, maximum $`1.44\times10^4`$ at seed 147). So the MCMC
setting is not accurate everywhere in the sampled prior.

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the $`\Delta\chi^2`$ between the MCMC
and refined settings with each feedback model turned on, one advisory
check per model. Check BF0 also runs the single-setting scan with the
Akino SP(k) feedback on, so a large difference points to the setting
that causes it. The drift tests (BD) compare the prediction of each
feedback model with its frozen value
(`generate_frozen_reference.py --baryons`), one test per model.

Every checked configuration lies inside the range of its model:

- the BACCOemu check uses `omegab: 0.049`, inside the baryon-density
  training range of that emulator, whose lower limit lies just above
  the fiducial `omegab: 0.04`;
- the double-power-law point keeps the baryon fraction inside the
  calibrated range of SP(k) over the whole redshift grid.

**Step 1:** Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step 2:** Check the frozen feedback predictions.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestBaryonDrift
```

An accuracy report measures the change under refinement. A drift
failure means that a feedback model gives a prediction different from
its frozen value.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
the test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process.

| Setting | DES Y3 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of the n(z) files as left bin
edges. It therefore places each tabulated value at the center of its
bin. The sample-point alternative places each value at the listed
redshift, half a bin width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

`scripts/README.md` lists the DES FITS files that the n(z) tables come
from and explains how to write the tables with either z column.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 1.03\times10^{-4}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 4.1\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 2.12\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 0.291`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Both interpolation changes are far below the statistical precision of
the survey. The half-bin shift of the z-column reading is the only
convention change that matters at this precision.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Step 2 (optional):** Regenerate both figures in a new output
directory, which keeps the published images intact.

```bash
python projects/des_y3/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/des_y3_photoz
```

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

Run the synthetic histogram checks without CAMB:

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nz_cache_roundtrip.py
```

The test changes how synthetic n(z) histograms are read and
reconstructed, then restores the settings. The original curves and bin
means must return bit for bit.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
the test keeps the cosmology, nuisance parameters and CAMB spectra
fixed. It changes one projection and measures $`\Delta\chi^2`$ on the
data rows that the mask keeps, with the full covariance. Only the
selected probe may change, and restoring the default must recover the
original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance. It is accurate at high multipoles $`\ell`$ and for broad
redshift kernels.

For either switch, `1` uses Limber at every multipole. `0` uses the
non-Limber calculation below the multipole cap `lmax_nonlimber`. There,
CosmoLike projects the linear power with spherical Bessel functions. It
adds the remaining nonlinear correction in Limber. This is the FKEM
method.

| Observable | Setting | DES Y3 default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `1` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| SVD rank | `nonlimber_lowrank_rank` | `5` |
| SVD cap | `nonlimber_lowrank_lmax` | `150` |
| Radial grid boost | `nonlimber_accuracyboost` | `1` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.0` |

Galaxy–galaxy lensing uses Limber by default (`adopt_limber_gs: 1`),
because its lensing kernel is broad and the difference measured below
is far below the statistical precision of the survey. Galaxy clustering
uses the exact projection by default (`adopt_limber_gg: 0`), because
the narrow lens distributions make the Limber approximation fail at low
$`\ell`$ for the clustering auto spectra.

Galaxy–galaxy lensing, measured at the frozen 3×2pt NLA fiducial
(`example2`, [saved projection record](figures/nonlimber_projection_contributions_example2.json)):

- $`\Delta\chi^2 = 0.012274`$ for the Y3 3×2pt data vector (example2),
  far below the statistical precision of the survey. The largest pairs,
  (3,2) and (4,2), contribute 0.0067 and 0.0063. The test requires
  $`\Delta\chi^2 = 0.01204`$ within 5%.

The [scan](figures/galaxy_shear_limber_scan.json) repeats the Limber
comparison at the 50 broad and 25 focused joint draws of the
[N-random-models check](#nmodels_check). It uses the TATT 3×2pt
`EXAMPLE_EVALUATE2.yaml` with `lmax_nonlimber: 225` and all other MCMC
settings fixed.

All 25 focused points pass: the largest $`\Delta\chi^2`$ is
**0.01375**. Twelve of the 50 broad draws exceed 0.2, with a maximum of
**1.0615**. The focused result is the MCMC acceptance check; the scan
asserts the $`0.2`$ bound on all 25 points. The broad failures favor
`adopt_limber_gs: 0` for postprocessing across the wider prior. The
[saved vectors and precision products](figures/galaxy_shear_limber_scan.npz)
reproduce all 75 distances.

Galaxy clustering, measured:

- $`\Delta\chi^2 = 9.264010`$ for the Y3 3×2pt data vector (example2),
  against 0.012274 for the same comparison in galaxy–galaxy lensing. The
  test requires $`\Delta\chi^2 = 9.262`$ within 5%.
- Lens bins 4, 3, 2, 1, 0 contribute 4.4631, 2.3855, 1.6953, 0.5861, 0.1812
  (the block of each bin alone).

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

**Step 2:** Measure the galaxy–shear Limber choice across the broad and
focused draws.

```bash
python projects/des_y3/tests/data_vector/galaxy_shear_limber_scan.py \
  --output projects/des_y3/tests/data_vector/figures/galaxy_shear_limber_scan.json
```

**Low-rank clustering.** The low-rank SVD engine computes the
non-Limber clustering projection from a singular-value decomposition
truncated at a chosen rank. `TestNonLimberLowrankGG` switches from FKEM
to SVD and back at the frozen DES-Y3 3×2pt NLA point. Only clustering
may change, and the final FKEM vector must reproduce the first one bit
for bit.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG
```

**Radial endpoint.** `test_nonlimber_endpoint.py` checks the end of the
non-Limber radial grid, `nonlimber_zmax`. The project value is 4.0, and
the code rejects values below 4.0. Returning to 4.0 restores the
prediction bit for bit.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber_endpoint.py
```

#### Galaxy clustering with free quadratic bias <a name="nonlimber_bias"></a>

**Does the clustering-engine difference persist with quadratic galaxy bias?**
The study frees the five quadratic biases `DES_B2_*` independently in
$`(-3,3)`$, alongside the other 30 sampled CPL, TATT and nuisance
coordinates. It compares FKEM with SVD ranks 5 and 16 at the matched
clustering cap 225, radial boost 1 and both early exits off. The SVD
runs set `nonlimber_lowrank_lmax: 225` to match FKEM and isolate the
engine difference. The shipped SVD cap is 150.

The five-point Fisher derivatives use native accuracy boost 2,
integration level 7 and the MCMC CAMB settings (`AccuracyBoost: 1.05`,
`k_per_logint: 10`). This Fisher matrix only selects the points. The
example2 fiducial has zero TATT tidal amplitude and therefore no
response to its slope. For this study, the three TATT coordinates start
at the interior values of the
[saved DES Fisher benchmark](../fisher_reference/3x2pt/benchmark.yaml).
The local Fisher here selects test points; it is not a forecast FoM.
Its complete numerical controls and configuration hash are in the
[saved study settings](figures/nonlimber_bias225/numerical_settings.txt).

The five quadratic biases receive nonzero centers from the relation
between quadratic and linear bias of Lazeyras et al.
([arXiv:1511.01096](https://arxiv.org/abs/1511.01096)), evaluated at
the linear bias of each lens bin. The other example2 fiducial
coordinates and the survey covariance are unchanged.

The free-bias prediction is continuous as `DES_B2_1` crosses zero
while the other four quadratic biases stay at their nonzero centers.
The mean of the predictions at $`+10^{-5}`$ and $`-10^{-5}`$ differs
from the prediction at zero by only
$`\Delta\chi^2=9.18\times10^{-21}`$
([saved centers and stencil](figures/nonlimber_bias225/quadratic_stencils.json)).
Previously, the coevolution tidal bias in one bin switched off at
exactly $`b_2=0`$, causing a $`0.122`$ jump. The native setter now keeps
that term continuous when another bin has nonzero quadratic bias; a
regression test checks the zero crossing. The shipped examples fix
every `DES_B2_*` at zero, so their one-loop terms stay disabled.

The [saved point bank](figures/nonlimber_bias225/bias_points.npz) has
25 broad and 25 joint Fisher-focused draws. The color in the plot is
the FKEM–rank-16 prediction distance. Solid and dashed curves are the
68% and 95% marginalized Fisher contours with the priors applied.

![DES Y3 TATT: FKEM versus SVD with five independently varying quadratic galaxy biases](figures/nonlimber_bias225/bias_comparison.png)

All 25 focused points pass $`\Delta\chi^2<0.2`$ for both FKEM–SVD
comparisons. Their largest FKEM–rank-16 distance is **0.000497**.
All 25 broad points pass as well, with a maximum of **0.0173**.
The largest rank-5–rank-16 distance is $`1.09\times10^{-5}`$.
These are relative engine distances, so they do not measure either
engine's absolute error.
[Saved distances](figures/nonlimber_bias225/bias_comparison.json) ·
[Vectors and precision](figures/nonlimber_bias225/bias_comparison.npz)

<details><summary>Reproduce the free-bias comparison</summary>

Use the [activated Cocoa directory](#run_tests), four OpenMP threads
and one BLAS thread. Use the same fresh output directory in every step.

**Step 1:** Check the source model, fiducial and priors.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output /tmp/des_y3_bias225
```

**Step 2:** Check the five quadratic-bias derivative steps.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output /tmp/des_y3_bias225
```

**Step 3:** Assert that the freely varied quadratic bias is continuous
when one bin crosses zero.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestQuadraticBiasContinuity
```

**Step 4:** Build the local Fisher matrix.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output /tmp/des_y3_bias225
```

**Step 5:** Select the broad and focused points.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study points --output /tmp/des_y3_bias225
```

**Step 6:** Draw the marginalized Fisher contours.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output /tmp/des_y3_bias225
```

**Step 7:** Score FKEM and the two SVD ranks on those same points.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output /tmp/des_y3_bias225
```

</details>

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration). Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. After a step that changes every sector
at once, a return to the final point must reproduce the stored vector
and $`\chi^2`$.

Each shear-calibration step must rescale the prediction by the factor
$`(1+m_i)(1+m_j)`$, with a relative error of at most $`10^{-12}`$.
Here $`m_i`$ and $`m_j`$ are the multiplicative shear calibrations of
source bins $`i`$ and $`j`$. Setting the parameters to the values they
already have must keep the vector the same bit for bit.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the cache checks.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

To run only the NLA case, use this alternative:

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### Setting sequences <a name="setting_sequences"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences):
the test changes settings in an initialized likelihood, as a notebook
does between evaluations. It compares the prediction bit for bit with
a new process that saw only the final settings. Some changes would
break the loaded data layout. For those, the test checks that the
native code refuses the change with a message that names the required
reinitialization.

The sequences start from the DES Y3 cosmic-shear example (four source
bins) and the 3×2pt example (five lens bins), with NLA and with TATT.
They change the number of redshift bins, the intrinsic alignment, the
galaxy bias, the choice of linear or nonlinear power and the
`antilles-2` baryonic-feedback scenario. They also rebuild the DES Y1
cosmic-shear model and check that a second model in the same process
starts from its own settings.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Each `change` line gives the operation and its arguments. For a
supported change, the line with the number of entries and
`in-process == fresh` compares the vector with that of a separate
process at the same setting. A rejected change passes only when the
child process exits with an error and prints the required message. The
summary prints that message.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The non-Limber engines compare each block of 16 multipoles with
Limber. Once a bin agrees within its tolerance, the later blocks use
Limber. This is the early exit. A parameter change can move this switch
and put a step into a Fisher derivative.

DES Y3 uses cap 225 with `nonlimber_tolerance_gg: 0.002` and
`nonlimber_tolerance_gs: 0.01`. Galaxy–shear uses Limber here, so only
the clustering tolerance changes the prediction. At
`accuracyboost: 3`, the two effective tolerances are 0.0004 and 0.002.
Fisher derivatives set both to zero. Fourier data vectors never use
this exit.

**Measured at one point.** At the CPL NLA point of
`EXAMPLE_EVALUATE6.yaml`, turning both exits off changes only
$`w(\theta)`$, by $`\Delta\chi^2=8.1181\times10^{-4}`$, below the 0.1
bound of the test. With both exits off, caps 200 and 150 differ by
$`\Delta\chi^2=5.0820\times10^{-4}`$. The refined reference of the
[N-random-models check](#nmodels_check) keeps `lmax_nonlimber: 225`
and `nonlimber_accuracyboost: 1`, and lowers the tolerances only through
`accuracyboost: 3`, so that check does not test the cap.

**Across the saved point banks.** Against cap 400, radial boost 4 and
both exits off, the shipped cap 225, radial boost 1 and tolerances pass
all 25 focused points: the largest distance is
$`\Delta\chi^2=0.00388`$ ([focused record](figures/nonlimber_settings_scan_focused.txt)).
The MCMC setting therefore meets the $`0.2`$ focused-point rule.

At the 50 broad points, the shipped setting reaches
$`\Delta\chi^2=0.25`$ at two points. The [broad scan](figures/nonlimber_settings_scan_broad_refined.txt)
ranks cap 150 with tolerance 0.0005 first by CosmoLike time alone. Its
largest distance is $`0.18`$, close to the $`0.2`$ limit. Keeping cap
225 and turning off the exit lowers that maximum to $`0.0583`$.
Raising the cap to 400, with radial boost 1 and the exit off, lowers it
to $`0.00133`$. All 50 points pass either exit-off setting.

| Clustering setting | Largest broad $`\Delta\chi^2`$ | CosmoLike time [ms] | Complete evaluation [s] |
|---|---:|---:|---:|
| MCMC: cap 225, tolerance 0.002 | 0.25 | 67.0 | 1.824 |
| Cap 150, tolerance 0.0005 | 0.18 | 63.1 | — |
| Cap 225, exit off | 0.0583 | 72.8 | 1.824 |
| Cap 400, exit off | 0.00133 | 94.9 | 1.850 |
| Reference: cap 400, radial boost 4, exit off | 0 by definition | 174.8 | — |

The complete times are means over the same 50 points at four OpenMP
threads, with a fresh model for each setting
([MCMC](figures/nonlimber_full_cost_broad.json),
[cap 225](figures/nonlimber_full_cost_cap225_off.json),
[cap 400](figures/nonlimber_full_cost_cap400_off.json)). Cap 225 with
the exit off has no resolved complete-run cost compared with MCMC.
Cap 400 with the exit off costs 1.4% more than MCMC while cutting the
largest measured broad distance by a factor of about 190. We therefore
recommend **cap 400, radial boost 1, and both early exits off for
postprocessing**. The MCMC setting stays at cap 225 because it passes
all focused points. Galaxy–shear uses Limber in this comparison, so
its tolerance does not affect these vectors. The separate
[galaxy–shear comparison](figures/galaxy_shear_limber_scan.json) tests that switch.
The finite cap-400, radial-4 reference does not prove convergence at
still higher caps.

<img src="figures/nonlimber_settings_scan.png" alt="DES Y3 focused and broad-prior non-Limber distances across caps, radial boosts and early-exit tolerances" width="900">

Each tile prints the largest $`\Delta\chi^2`$ in that bank. Orange
outlines mark settings that reach or exceed the $`0.2`$ limit.

The ten tests of the tolerance class check:

- the frozen score;
- the tolerance round trip;
- the change with both exits off;
- invalid inputs;
- the scaling with accuracy (two tests);
- the derivative noise;
- the FKEM hand-off;
- SVD against FKEM at caps 150 and 200;
- the restoration of the production settings.

The noise of the five-point stencil (the five parameter values of a
finite-difference derivative) is the fourth difference of the five
predictions, in units of $`\sqrt{\chi^2}`$. The test whitens this
difference: it multiplies the difference by the inverse square root of
the covariance, so every data point has unit variance.

Measured with 4 OpenMP threads, $`\sigma`$ in $`\sqrt{\chi^2}`$ units
([saved measurement record](figures/nonlimber_tolerance_stencils.json)):

| stencil noise σ | w₀ | wₐ | `DES_B1_5` |
|---|---|---|---|
| default tolerances, cap 225 (production) | 7.355e-4 | 9.000e-4 | 1.523e-3 |
| tolerance 0, cap 225 | 2.165e-4 | 9.001e-4 | 1.466e-12 |
| tolerance 0, cap 150 | 2.083e-4 | 9.001e-4 | 1.475e-12 |
| tolerance 0, cap 200 | 2.144e-4 | 9.001e-4 | 1.473e-12 |

The $`w_0`$ noise falls from $`7.355\times10^{-4}`$ to
$`2.165\times10^{-4}`$ when the exit is off. At cap 200, the SVD
$`w_0`$ noise is 1.02 times the FKEM value, within the 1.4 bound of the
test.

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step 1:** Set five OpenMP threads per MPI process and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Run the cap, radial boost and tolerance comparison at the
25 focused points. It writes a text record and an NPZ file with the
same stem.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
          --mpi --bank focused --output projects/des_y3/tests/data_vector/figures/nonlimber_settings_scan_focused.txt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
          --mpi --bank focused --output projects/des_y3/tests/data_vector/figures/nonlimber_settings_scan_focused.txt

**Step 3:** Run the same comparison at the 50 broad points.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
          --mpi --bank broad --output projects/des_y3/tests/data_vector/figures/nonlimber_settings_scan_broad_refined.txt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
          --mpi --bank broad --output projects/des_y3/tests/data_vector/figures/nonlimber_settings_scan_broad_refined.txt

**Step 4:** Time complete evaluations at the MCMC setting on the same
50 broad points.

```bash
python projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
  --bank broad --benchmark-full-cost \
  --output projects/des_y3/tests/data_vector/figures/nonlimber_full_cost_broad.json
```

**Step 5:** Time the cap-225, exit-off candidate.

```bash
python projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
  --bank broad --benchmark-full-cost --benchmark-setting cap225_off \
  --output projects/des_y3/tests/data_vector/figures/nonlimber_full_cost_cap225_off.json
```

**Step 6:** Time the cap-400, exit-off candidate.

```bash
python projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \
  --bank broad --benchmark-full-cost --benchmark-setting cap400_off \
  --output projects/des_y3/tests/data_vector/figures/nonlimber_full_cost_cap400_off.json
```

**Step 7:** Draw the focused and broad scan figure from the saved arrays.

```bash
python projects/des_y3/tests/data_vector/plot_nonlimber_settings_scan.py
```

**Step 8:** Run the tolerance checks.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

<a name="matter_emulator_prior"></a>

**Mechanism.** The test compares the predictions of the candidate
emulator with CAMB at the same saved cosmologies and nuisance values.
It scores the differences with the benchmark mask and covariance.

CAMB computes the reference distances and matter power. EMUL2 computes
its own distances, matter power, sound horizon and σ₈. Both predictions
use the H₀ values of the saved point tables.

[compare_emulator_camb.py](../compare_emulator_camb.py) reads the saved
[benchmark](../fisher_reference/) and its 25 broad and 25 focused joint points.
It applies $`0.2 < \Omega_m < 0.475`$ and $`0.89 \le n_s \le 1.04`$,
with $`\sum m_\nu=0.06`$ eV.
Both saved samples vary cosmology and nuisance parameters together.
CAMB and EMUL2 receive the same nuisance values at each row, and both
use plain `mead2020`.

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits below and the emulator support cuts (the parameter
range in which the emulators were trained). Saved points and plots
keep the ranges recorded when they were made.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also include the support caps of the EMUL2 examples.
The test adds them to the same box of allowed values:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The Fisher calibration and the bounded contours cover the wider prior
of the benchmark. The E5 focused table is drawn from its saved bounded
Fisher samples **after** applying the support priors of the matching
EMUL2 example. The other sampled parameters keep the project priors.
The test refuses a supplied point table with a row outside the box,
caps included. The test lists rows outside the other EMUL2 support
cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, as not scored.

Broad random draws outside the support or the window are drawn again.
Saved focused draws are filtered by the support cuts, and then CAMB
$`\sigma_8`$ is computed. Candidates outside the window are replaced
in a fixed order before the 25-row table is saved. A failed
calculation is kept for E5 to report.

### Saved comparison figures <a name="emulator_figures"></a>

The saved tables keep the points inside both this range and the
benchmark priors. CAMB uses one massive species with
$`\sum m_\nu=0.06`$ eV. E5 evaluates 25 broad points (open symbols) and
25 focused points (filled symbols) per probe. The solid and dashed
curves show the saved 68% and 95% Fisher regions, with the nuisance
parameters marginalized.

The benchmarks request CAMB `AccuracyBoost: 1.05`,
`k_per_logint: 10` and `kmax: 10`. The advisory E5 run scored all 25
broad and 25 focused rows in both probes, with no rows excluded by the
support or $`\sigma_8`$ limits:

| Probe and region | $`\Delta\chi^2<1`$ | Median $`\Delta\chi^2`$ | Largest $`\Delta\chi^2`$ |
| --- | ---: | ---: | ---: |
| Shear, broad prior | 21/25 | 0.065268 | 271.529 |
| Shear, focused Fisher | 25/25 | 0.00064649 | 0.074796 |
| 3×2pt, broad prior | 22/25 | 0.159364 | 277.874 |
| 3×2pt, focused Fisher | 25/25 | 0.014197 | 0.062168 |

The [shear broad](figures/hybrid_emulator/shear_prior_distances.txt),
[shear focused](figures/hybrid_emulator/shear_focused_distances.txt),
[3×2pt broad](figures/hybrid_emulator/3x2pt_prior_distances.txt) and
[3×2pt focused](figures/hybrid_emulator/3x2pt_focused_distances.txt) files
retain every score and eligibility flag. Their matching `summary.txt`
files are in the same folder. The broad failures show that the
emulator does not meet $`\Delta\chi^2<1`$ at every sampled prior point.
The focused results describe only these 25 points of the Fisher region.
They do not test the overlap with a posterior.

The six panels plot $`10^9 A_s`$ against $`\Omega_m`$, $`H_0`$,
$`\Omega_b`$, $`n_s`$, $`w_0`$ and $`w_0+w_a`$. Shape and color give
the range of the distance. Open and filled markers mark broad and
focused rows. In the legends, "Broad-prior draws (open)" marks the broad
draws and "Fisher-focused draws (25)" the focused draws. The Fisher contours show the saved
Fisher approximation. Its last FoM change is below 1% for each target.

<img src="figures/emulator_precision.png" alt="DES Y3 shear E5 comparison: 25 broad and 25 focused rows against CAMB, with bounded Fisher contours" width="900">

<a name="emulator_3x2pt"></a>

**Full 3×2pt**

The [3×2pt benchmark](../fisher_reference/3x2pt/) uses the full
optical data selection of Evaluate 2 and its paired nuisance values.
Its Fisher forecast uses the same data vector after the mask and
marginalizes over the sampled nuisance parameters. Its broad and
focused points come from the 3×2pt reference. The focused points follow
its bounded Fisher distribution.

The 3×2pt rows of the table above give the result. All 25/25 focused
points are below one, and three broad prior rows exceed one.

<img src="figures/emulator_precision_3x2pt.png" alt="DES Y3 3×2pt E5 comparison: 25 broad and 25 focused rows against CAMB, with bounded Fisher contours" width="900">

Add `--probe 3x2pt` to the standalone comparison command in
[Running the comparison](#emulator_running).

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5 is the pytest version of this comparison, in `test_emul2.py`. It
reads the saved `benchmark.yaml` in [fisher_reference/](../fisher_reference/).
The benchmark fixes the likelihood, the data selection, the sampled
parameters, the fiducial and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, E5, the
[FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block is different. E5 also refuses a saved reference, or a
focused table taken from one, if its recorded physics is different or
missing. The error message names the file, each difference and the
regeneration command.

Both references contain the required physics records, the 25+25 joint
point tables and the
[provenance of the focused draws](../fisher_reference/focused_provenance.json).
The two advisory E5 runs scored all 50 requested rows in each probe. The [measured table](#emulator_figures) lists the
failures in the broad region.

The accuracy test evaluates CAMB and the candidate at the saved
[25 broad and 25 focused points](../fisher_reference/). It saves both
vectors, the covariance-weighted error and the status of each point.
Both predictions use the same sampled nuisance values at each row.
Missing CAMB predictions or a comparison with no valid vectors fail E5.
In advisory mode, the test reports large prediction errors. The strict
standalone command also checks the threshold.

```bash
python -m pytest projects/des_y3/tests/data_vector/test_emul2.py -k e5
```

### Running the comparison <a name="emulator_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated. By
default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain the nonlinear files under `emulmps/w0wa_mead2020/`.

**Step 1:** Select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/emulators_code
```

**Step 2:** Select the candidate model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step 3:** Choose the OpenMP thread count. The driver keeps BLAS at
one thread and configures TensorFlow before it imports the numerical
libraries.

```bash
export OMP_NUM_THREADS=4
```

**Step 4:** Run the comparison.

```bash
python projects/des_y3/tests/compare_emulator_camb.py --advisory
```

- `--probe 3x2pt`: run the full 3×2pt comparison.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 1`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points; row $`i`$ uses
  seed $`137+i`$.

The selected examples turn off the HOD galaxy spectra and the
halo-model intrinsic alignments, so the observables use the total
matter power. The statistic is the squared prediction difference
weighted by the masked precision matrix, $`\delta m^T C^{-1}\delta m`$.
Failed evaluations keep their point indices.

The driver writes these files to a new run directory under
`chains/matter_emulator_points/`: `points.txt`, the two prediction
arrays, `precision.npy`, `status.txt`, `distances.txt`,
`likelihood_relevance.txt` and `summary.txt`. The source YAML, the
effective reference YAML and the provenance record identify the
inputs. A given output directory resumes the saved checkpoints of the
same comparison.

Agreement at these points is useful for an importance-sampling
proposal, but it does not show enough overlap or effective sample size
for a real posterior chain.

The default example uses observed DES Y3 cosmic-shear data. The
likelihood-relevance table gives the CAMB fit χ² of each row relative to
the best of the same prior draws, with the sampled nuisance values of
each row. It can show that large emulator differences happen away from
the better fits on this slice. It is not a profile-likelihood or
posterior test, and the prior draws are not posterior samples.

<!-- hybrid-emulator figure -->

<a name="emulator_mpi"></a>**Run with MPI instead of Step 4.** Use the
same activated `Cocoa/` directory.

**Step 1:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Run the comparison with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/des_y3/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/compare_emulator_camb.py --mpi --advisory

The plot shows the saved 68% and 95% bounded Fisher contours, with the
nuisance parameters marginalized. The saved reference records the
Fisher matrix, priors, fiducial and data selection.

- `--fisher-reference`: select another saved reference directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step 1:** Redraw a completed run from its saved points, distances and
contours.

```bash
python projects/des_y3/tests/compare_emulator_camb.py --plot-only /path/to/run
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables again:

| Table | How the run draws it |
| --- | --- |
| `prior_25_joint.txt` | 25 joint prior draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25_joint.txt` | 25 joint draws from the bounded Fisher distribution after matched EMUL2 support cuts and CAMB $`\sigma_8\in[0.6,1.0]`$ screening, seed 10137 |

`reference.json` records the physics of the run and how the run drew
both tables. The run does not accept `--ladder` and does not use a
`--points` or `--local-points` table. E5 comparisons read the saved
tables.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher. On Linux, use the `mpirun` options of that section.

**Step 1:** Compute a candidate reference for one benchmark.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/des_y3/chains/fisher_reference_candidate/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --save-fisher-contours \
        --output projects/des_y3/chains/fisher_reference_candidate/3x2pt

The run writes the candidate to `reference/` inside the output folder.
It does not change `tests/fisher_reference/`.

**Step 2:** To redraw only the focused table from an existing bounded
Fisher sample, use the same generator with the support filter. The
paths below are the saved calibrations of the published references:

- shear

      python projects/des_y3/tests/regenerate_e5_focused.py \
        --probe shear \
        --fisher-dir projects/des_y3/chains/fisher_fkem225_tatt_shear_resume/fisher \
        --output projects/des_y3/chains/e5_focused_candidate/shear

- 3×2pt

      python projects/des_y3/tests/regenerate_e5_focused.py \
        --probe 3x2pt \
        --fisher-dir projects/des_y3/chains/fisher_fkem225_tatt_joint/fisher \
        --output projects/des_y3/chains/e5_focused_candidate/3x2pt

The command writes the candidate `focused_25_joint.txt`,
`reference.json`, `focused_provenance.json` and
`focused_selection.json`, without changing the broad table or the
Fisher matrix. The published
[shear](../fisher_reference/focused_provenance.json) and
[3×2pt](../fisher_reference/3x2pt/focused_provenance.json) provenance
records give the SHA-256 hashes of the bounded sample, the benchmark,
the matching EMUL2 example and the point table. Their selection records
count the candidates rejected by the Fisher bounds, the EMUL2 support
and the CAMB window. They also identify the selected source rows.

The shear draw replaced one candidate outside the window. The 3×2pt
draw replaced none. A second shear run from the saved sample produced a
focused table identical byte for byte.

**Step 3:** Review the candidate table and provenance, and the contours
if the full Fisher run was used. Then replace the matching files under
`tests/fisher_reference/`.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** The saved full Fisher
matrices of this project use the MCMC settings with both non-Limber
early exits off. The [ladder below](#fom_ladder_results) is a sequence
of increasingly accurate settings, one per table row, starting from
the MCMC settings. Its first raised row is a candidate for a later full
Fisher calculation; the saved full matrices do not use it. That row
gives:

| Control | Examples (MCMC) | First raised setting |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` (cosmic shear) | 1 | 2 |
| CosmoLike `integration_accuracy` (3×2pt) | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` (galaxy clustering) | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The first raised row raises the
CosmoLike and CAMB settings together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50). Every derivative also turns the non-Limber
early exit off: a switch multipole that moves with the parameters puts
steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off and keeps the non-Limber cap at 225. All local
multipliers stay at 1.
[FoM driver](../check_fom_convergence.py) ·
[Non-Limber checks](#nonlimber_tolerance)

### FoM changes along the ladder <a name="fom_ladder_results"></a>

The [shear](../fisher_reference/fom_accuracy.tsv) and
[3×2pt](../fisher_reference/3x2pt/fom_accuracy.tsv) runs measure three
FoM targets: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$ with dark energy
marginalized; and the same amplitude–density pair with dark energy
fixed. Their fiducial is $`w_0=-1, w_a=0`$, so the target with fixed
dark energy is the ΛCDM target of the same run. The entries are
estimated **percentage** changes from the noise of the selected
derivatives. A negative value means that the previous setting gave a
larger FoM. CAMB and CosmoLike change together.

| Probe | FoM pair | Default → Higher | Higher → Highest | Highest → Highest+1 |
| --- | --- | ---: | ---: | ---: |
| Shear | $`(w_0,w_a)`$ | +0.292685% | −0.010532% | +0.006138% |
| Shear | $`(10^9 A_s,\Omega_m)`$, dark energy free | +0.193525% | +0.055374% | +0.008824% |
| Shear | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.072894% | +0.082487% | +0.004469% |
| 3×2pt | $`(w_0,w_a)`$ | −0.096801% | −0.008999% | −0.001797% |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, dark energy free | −0.092977% | −0.007033% | −0.001355% |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.033294% | −0.000296% | +0.000011% |

All six last steps pass the 1% rule; the largest is 0.008824%. The
largest change from Higher to Highest is 0.082487%. These are estimates
from selected derivatives, not a full Fisher calculation at each
setting.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$. Here $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports three targets from the same Fisher matrix:

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.
The full local Fisher matrix uses each benchmark's MCMC accuracy and
physical prescription.

**Mechanism.** The test turns the non-Limber early exit off in the
baseline and in every refinement. It computes the full derivative
matrix at the default accuracy, with a five-point stencil. The fourth
difference of the five predictions of each derivative estimates the
numerical noise.

By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. The 3×2pt
benchmark uses an absolute step of $`10^{-4}`$ for
the photo-z shift of lens bin 2, `DES_DZ_L2`. All steps fit inside the
priors.

### Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathsf T}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the selected pair. Its 2×2 block, taken from the **full inverse**
$`S`$, marginalizes the other parameters. For the ΛCDM row, remove the
dark-energy coordinates before the inverse.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the selected pair.

Noise therefore matters most in the derivatives with large weights
$`R_j^2\sigma_j^2`$. The test refines only those selected
derivatives at each higher setting.

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix. Each entry of
$`a_q`$ is a fourth-difference estimate of the noise of one selected
derivative at setting $`q`$, weighted by the inverse data covariance.
The FoM uses the block of $`S_q`$ for the selected pair. Every
refinement evaluates the same selected derivatives again, and their
noise estimates use the same selection at the default and higher
settings. The reported estimate computes these small matrices directly,
not the first-order formula above. The FoM ratio of setting $`q`$ to
the default is
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$.

Only the default setting needs every derivative. The higher settings
reuse $`F_0`$ and measure the selected $`a_j`$. Both sides of the ratio
use the same selected derivatives, so $`F_0`$ itself does not need to
be free of noise. This estimates convergence under the diagonal-noise
model. It does not establish the absolute accuracy of the FoM. The
noise in the other derivatives and smooth shifts of any derivative are
not measured.

### Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder below for each
probe. The radial boost (`nonlimber_accuracyboost`) stays fixed at its
example value of 1, so the screen does not test a larger radial boost.
The three targets use the same full baseline Fisher matrix.
Standard forecasts vary dark energy at the Evaluate fiducial
$`(w_0,w_a)=(-1,0)`$. The screen passes when the estimated FoM change
between the last two settings (Highest → Highest+1) is below 1% for
every target.

All Fisher derivatives run with both non-Limber early-exit tolerances
at zero. The ordinary emulator and CAMB comparison vectors use the
benchmark tolerances.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` (Cosmic shear) | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` (3×2pt) | 0 | 1 | 2 | 3 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 | 3 | 4 |
| CAMB `k_per_logint` | 10 | 50 | 75 | 100 |

The default is cosmic shear. Use `--probe 3x2pt` for 3×2pt.

### Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step 1:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Run the check with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/check_fom_convergence.py --mpi

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi

The run directory contains `fisher/fom_accuracy.tsv`, the effective
settings, and the lists of measured and omitted columns.

**Step 3:** Reproduce the two measured four-setting tables, each with a
new `--output` folder. Each run writes `fisher/fom_accuracy.tsv`. The
commands below use the macOS launcher. On Linux, use the `mpirun`
options of Step 2.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe shear \
        --output projects/des_y3/chains/fom_accuracy/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/des_y3/chains/fom_accuracy/3x2pt

The ΛCDM rows use the same runs because the fiducial already has
$`w_0=-1, w_a=0`$.

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
describe how the snapshot is protected. In this project, the manifest
check also refuses to run when a file under `frozen/` was added or
removed, not only edited. Cobaya still loads the likelihood classes
with their default YAML files, but the frozen configurations override
every option and parameter they list. The project `frozen/` folder
holds:

| `frozen/` entry | holds |
|---|---|
| `frozen_config_example*.py` | the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the data vectors, covariances, n(z), and masks of both data sets, plus the synthetic and baryonic-feedback data vectors the tests evaluate against |
| `reference_chi2.json` | the twelve reference χ² values, one per configuration and intrinsic-alignment model |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | refined vectors and precision for the [50 broad and 25 focused points](#nmodels_check), written by `--nmodels` and `--nmodels-focused` |
| `EXAMPLE_EVALUATE{1,2,3,4}.yaml` | copies kept only to compare the live examples with the snapshot |

The data vectors of this project are real data (the DES-Y3 and DES-Y1
measurements), and the example cosmology is not a best fit of either.
So the $`\chi^2`$ there is far from its minimum, where it responds
linearly to very small numerical changes
([why that matters](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
Every variant therefore compares with a data vector generated at the
fiducial point when the snapshot was made, one pair per data set:

| data | NLA vector | TATT vector | generated from |
|------|-----------|-------------|----------------|
| DES-Y3 | `frozen/data/synthetic_des_y3.dataset` | `frozen/data/tatt_des_y3.dataset` | the 3×2pt model |
| DES-Y1 | `frozen/data/synthetic_des_y1.dataset` | `frozen/data/tatt_des_y1.dataset` | the DES-Y1 3×2pt model |

Within a data set, the full 3×2pt vector serves every probe, and the
masks select the parts of each probe. At its own minimum, the
$`\chi^2`$ responds quadratically, so the drift and accuracy numbers
keep their meaning.

## :interrobang: FAQ: Why does the non-Limber clustering subtract a separable-growth term? <a name="gg_growth_fix"></a>

Below the cap `lmax_nonlimber` (225 here), CosmoLike computes the
non-Limber clustering spectrum as

```math
C_\ell = C_\ell^{\rm FFTLog}(P_{\rm lin}) + C_\ell^{\rm Limber}(P_\delta) - C_\ell^{\rm Limber}(P_{\rm lin}),
```

an exact FFTLog projection of the linear power spectrum, plus the part
that linear theory misses, computed in the Limber approximation. Where
the Limber approximation holds (high $`\ell`$), the first and third
terms must converge to the same number and cancel, which leaves the
Limber $`C_\ell^{gg}`$. The FFTLog term needs a separable linear
spectrum, $`(D(a)/D(a_{\rm piv}))^2 P_{\rm lin}(k, a_{\rm piv})`$,
fixed at a pivot scale factor $`a_{\rm piv}`$ of each lens bin. The
subtracted Limber term therefore uses the same separable form.

The CAMB $`P_{\rm lin}(k, a)`$ would not cancel the FFTLog term,
because massive neutrinos make its growth depend on scale. A pair of
terms that does not cancel leaves an offset in every $`C_\ell^{gg}`$
below the switch to Limber. The scale-dependent part of the growth stays in
the Limber $`P_\delta`$ term, where the split puts it. The non-Limber
galaxy–galaxy lensing spectrum (`adopt_limber_gs: 0`) uses the same
separable form.

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The `_meta` block of
`frozen/reference_chi2.json` records when the references were
generated.

From the main `Cocoa/` folder, with the Conda cocoa environment active:

**Step 1:** Activate Cocoa.

    source start_cocoa.sh

**Step 2:** Rebuild the snapshot.

    python ./projects/des_y3/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant (twelve
values) and rewrites the manifest. It does not write the
baryonic-feedback vectors of `test_matter_power.py`. It keeps the
stored vectors of the [N-random-models check](#nmodels_check).
Regenerate the [two reference archives](#nmodels_running) with
`--nmodels` and `--nmodels-focused` when their refined settings or input
coordinates change. E5 reads its benchmark and joint point tables from
the separate `tests/fisher_reference/` directories.

**Step 3:** Write the baryonic-feedback vectors.

    python ./projects/des_y3/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.

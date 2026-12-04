# Data-vector and likelihood tests

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory.

These tests check that the DES Y3 likelihood reads its inputs
correctly, that parameter and setting changes update the predictions,
and that the numerical settings are accurate enough for the data
vector. Separate comparisons test the hybrid emulated pipelines (EMUL2)
against CAMB; no DES Y3 example combines EMUL2 with Planck, so this
project has no CMB-spectrum comparison.

The project ships two generations of DES data, and the tests cover
both: tests 1-8, 11-14 and 27-30 run on the DES-Y3 data set
(`des_y3_real.dataset`), tests 15-26 on the DES-Y1 data set
(`des_y1_real.dataset`), through the same `des_y3.*` likelihood
classes. Each uses its data set's covariance, mask and n(z) with a
synthetic data vector ([Appendix](#frozen_copy)). Numbers 9 and
10 are unused.

Most checks build each model in its own worker subprocess: the Y1 and
Y3 data sets have different masked dimensions and n(z) table lengths,
and the cosmolike C layer aborts the whole process when a second
configuration with different dimensions initializes after the first.
The photo-z, non-Limber, cache and N-random-models checks build models in the
pytest process itself. The isolation is internal; the commands below
stay the same.

Numerical accuracy is measured by the prediction difference:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction on the retained data rows, and $`C`$ is the measurement
covariance. A numerical setting passes when $`\Delta\chi^2 < 0.2`$ at
every tested point.

The frozen-reference checks also catch a race condition: a bug where
evaluating several points in a row corrupts a later result through
leftover internal state or colliding OpenMP threads. The accuracy checks
of `test_accuracy.py` and the E5 hybrid-emulator comparison are
advisory: they report their distances without a pass limit. Every other
check asserts its stated condition.

The mechanism of every shared check family is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what DES Y3 runs and what it
measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [HPC core suite and MPI accuracy campaign](#hpc_mpi_accuracy)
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
    1. [Reading the FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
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

Under unittest the `--high` and `--mask` options below do not exist;
the FAST-PT and Halofit vs EE2 checks then run at their defaults
unless `COCOA_FASTPT_HIGH` and `COCOA_FASTPT_MASK` are exported.

### HPC core suite and MPI accuracy campaign <a name="hpc_mpi_accuracy"></a>

From the `Cocoa/` directory after `source start_cocoa.sh`, submit one job:

```bash
sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example adjusted to UofA and requests an exclusive 96-core node.
It runs the ordinary data-vector pytest suite at four OpenMP threads,
excluding the duplicate native integration class. It then runs the native
scan at 12 MPI ranks × 8 threads, the timed cost grid at 12 ranks × 4
threads, and refinement at 2 ranks × 4 threads. Every rank uses one BLAS
thread. The 12-rank cost grid uses 48 of the allocated cores; this is a
conservative placement pending a UofA binding check. The same job's saved
native selection is used in the refined comparison. DES Y3 also evaluates local ×4 and ×5 accuracy-only reference vectors
at two OpenMP threads before the four-thread refinement; those vectors
carry no timing claim.

Results go to fresh
`projects/des_y3/chains/mpi_accuracy/$SLURM_JOB_ID/` leaves. The
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
files mark completed stages; the SLURM log name also contains the job ID.
An advisory project lock prevents concurrent submissions of this script;
ordinary pytest may write project-default files. Do not overlap a manual
pytest run with this job.

The script redraws the native figure from `$run_dir/native` and gives
refinement `$run_dir/native/native_integration_selection.txt`. To
redraw after the job, replace `JOB_ID` with the ID printed by `sbatch`.

**Step 1:** Redraw the native integration figure:

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py --redraw-native projects/des_y3/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure:

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --replot projects/des_y3/chains/mpi_accuracy/JOB_ID/cost_refined
```

Pass your site's account or partition with `sbatch` options if required;
no personal allocation is hardcoded. Under one hour on a 96-core node is
an unmeasured target, and the job requests four hours of scheduler time.

The job also runs standard FoM screens and bounded Fisher contour
calibrations for shear and 3×2pt. These use separate fresh outputs because
the standard FoM and contour benchmark can have different fiducials.
Shear uses seven MPI ranks, 3×2pt uses five, and each rank uses four
OpenMP threads; these placements are UofA examples, not measured scaling
results. The job redraws the refined cost figure from its saved record.

The E5 emulator comparison and standalone N-model regeneration remain
separate; use the commands under [E5](#emulator_running) and
[N-model plots](#nmodels_figure). This script does not execute every
standalone diagnostic in this guide.

## The tests <a name="the_tests"></a>

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    DES_A2_1: 0.05
    DES_BTA_1: 0.05
    DES_A2_2: -1.51541

The frozen data and reference values feed the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

The test modules group related calculations. This project's
configurations and test numbers:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | DES-Y3 | cosmic shear | 1-4 |
| `test_examples.py` | DES-Y3 | 3x2pt | 5-8 |
| `test_examples.py` | DES-Y3 | 2x2pt (`des_y3.combo_2x2pt`) | 11-14 |
| `test_examples.py` | DES-Y1 | cosmic shear | 15-18 |
| `test_examples.py` | DES-Y1 | 3x2pt | 19-22 |
| `test_examples.py` | DES-Y1 | 2x2pt (`des_y3.combo_2x2pt`) | 23-26 |
| `test_matter_power.py` | DES-Y3 | the sweep: shear; 3x2pt (`des_y3.combo_3x2pt`); 2x2pt (`des_y3.combo_2x2pt`) | 27, 28, 29 |
| `test_matter_power.py` | DES-Y3 | race | 30 |

Tests 9 and 10 are not used: the numbering follows the shared
convention, where they are the frozen FAST-PT reference checks
this project does not ship.

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3x2pt and 2x2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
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

Input and state-update checks catch implementation errors. Numerical
convergence checks establish whether a calculation meets the
$`\Delta\chi^2 < 0.2`$ target. Comparisons between different physical
models (HMCode2020 against EuclidEmulator2, for example) report their
differences; they do not require those models to agree within the
numerical tolerance.

Run the twenty-four frozen regressions for cosmic shear, 2×2pt and 3×2pt
on both data sets:

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_examples.py
```

Read the frozen and current fit χ² at the same parameters (allowed drift
0.2), then the fresh and tenth evaluation of that point (allowed drift
$10^{-4}$). A failure in the latter suggests dependence on evaluation
order.

### CAMB settings of the checks <a name="camb_baseline"></a>

The frozen configurations, the fiducial accuracy checks, the N-random-models
check, the hybrid-emulator benchmark and the default tier of the FoM
convergence check all use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3x2pt), which are the same in all four DES Y3 and DES Y1 examples.
The high-accuracy side of the accuracy and N-random-models
checks raises them to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax`
50 Mpc⁻¹. The pushed likelihood requests power to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹, which sets the
effective CAMB transfer cutoff.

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

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt);
here the internal FFTLog grid holds 1,100 points, plus 200 per unit
of `internal_accuracyboost` above 1. Test 27 runs the sweep on cosmic
shear, test 28 on the 3x2pt likelihood (`des_y3.combo_3x2pt`) and
test 29 on the 2x2pt likelihood (`des_y3.combo_2x2pt`). In test 28
the frozen configuration fixes the one-loop bias amplitudes
(`DES_B2_*`) at zero, so the sweep scores the intrinsic-alignment
tables alone on the wider data vector; in test 29 clustering carries
no intrinsic alignment, so the TATT tables are scored through
galaxy-galaxy lensing alone.

The masks `--mask` accepts here (it also reruns the Halofit vs EE2
checks NL1-NL2): `frozen` (the default) keeps the baseline mask of
the frozen contract (533 of the 900 data points); `ones` keeps every
point (no scale cuts), the strictest comparison.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

> [!NOTE]
> With one shared grid and no upsampling (the first row of the table
> below), the difference reaches $\Delta\chi^2 = 4.3$ across the prior.

| output table (points) | internal grid (points) | max Δχ² | Runtime / first row |
|---|---|---|---|
| 1,100 | 1,100 (shared) | 4.32 | 1.00 |
| 1,024,900 (`accuracyboost: 1`, the default) | 1,100 (the default) | 0.000948 | 1.40 |
| 2,048,900 (`accuracyboost: 2`) | 1,300 (`internal_accuracyboost: 2`) | 0.000892 | 1.60 |

Runtime ratios use the first row of this table as the baseline, with the
same timed scope and machine. They compare sampling costs within this
project; absolute runtimes depend on the machine.

![The 30 comparison points, colored by the per-point difference](cfastpt_vs_fastpt_points.png)

Measured:

- Test 28 (3x2pt): max $\Delta\chi^2 = 0.0010$ at the defaults,
  $0.000013$ at the pushed camb/cosmolike settings.
- Test 29 (2x2pt): $0.00010$ and $0.000001$, the mildest of the
  three, with the TATT tables entering through galaxy-galaxy
  lensing alone.
- `--mask=ones` (no scale cuts, all 900 points weighted): every
  sweep still passes. Cosmic shear measures max
  $\Delta\chi^2 = 0.055$ at the default camb/cosmolike settings,
  3x2pt 0.062, and 2x2pt 0.011; at the pushed settings they fall
  to 0.00004, 0.00006, and 0.00003.

The default-settings values are insensitive to the FAST-PT boosts
(cosmic shear's 0.055 is fifty-seven times its baseline-mask
value): the unmasked small scales amplify cosmolike's default
integration error, not a FAST-PT grid deficiency.

> [!NOTE]
> The fastpt defaults hold this accuracy on their own; raising the
> boosts is a convergence test, not a need. cfastpt (`IA_code: 0`)
> remains the reference implementation.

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

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** NL1 predicts DES Y3 cosmic shear and NL2 predicts its full
3×2pt data vector at ten common cosmologies. At each point, the same
linear CAMB power, intrinsic alignments, redshift distributions and
scale cuts enter three calculations of the nonlinear matter power.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The squared distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the
survey precision for the selected mask. The feedback comparison includes
both the change of gravity-only prescription and the response to feedback.
These are physical model differences. The checks require finite,
nonnegative distances and verify that activating feedback changes the
predicted data vector. The median and range below cover the ten
cosmologies with the frozen survey mask.

| Probe | Gravity-only HMCode2020, median (range) | HMCode2020 with feedback, median (range) |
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
retain $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The `--mask=ones` option repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --redraw projects/des_y3/chains/nonlinear_comparison/frozen
```

### The EE2 modification tests <a name="ee2_tests"></a>

<a name="ee2_race"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa reuses
the emulator and its trained coefficients across cosmologies. Its C++
implementation interpolates independent redshift, wavenumber and principal
component entries in parallel, with no shared mutable interpolation
accelerator. Bilinear interpolation replaces bicubic interpolation, so
agreement in the final shear prediction must be measured.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

The matched comparison uses ten cosmic-shear NLA cosmologies under the
frozen DES Y3 mask. Its largest prediction distance is
$`3.51\times10^{-8}`$ (limit 0.2). The race check returns to the
fiducial after nine other evaluations; fresh and repeated fit χ² agree
to eight printed decimals.

Time just the boost returned to the likelihood on the same 111-redshift
by 1,500-wavenumber grid. Each implementation gets one warm-up followed
by ten changing cosmologies with one BLAS thread. The table gives the
change in mean boost time relative to the original serial implementation.
Negative values mean faster execution. CAMB and the survey projection
are outside this timer.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −84% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays across these thread counts.
The largest difference from the original boost was 0.58% on this grid.
The color below gives the separate shear prediction distance after
projection and application of the survey covariance.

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

**Step 3:** Redraw without evaluating cosmologies from that run's saved
vectors and timing record.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/des_y3_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Emulator provider checks (`test_emul2.py`) <a name="advisory_checks"></a>

DES Y3 checks the actual EMUL2 providers in its four EMUL2 Evaluate and
four EMUL2 MCMC examples. Each model must produce finite predictions,
satisfy its theory requirements using the intended emulator providers
and preserve the requested number of OpenMP threads. DES Y3 has no
E1–E4 frozen emulator-score regressions. E5 measures the full
EMUL2–CAMB prediction distance on the two
[joint point samples](#emulator_benchmarks).

**Step 1:** Run the provider checks from the [activated environment](#run_tests).

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_emul2.py -k test_emul2_runtime_providers
```

Read the provider mapping for `emulmps` (matter power), `emulbaosn`
(distances) and `emulrdrag` (sound horizon). The final two thread counts
must equal your configured count. A missing provider, nonfinite
prediction or wrong count fails this wiring check.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, the notebook can query the normalized response
per logarithmic wavenumber of a shear spectrum $C_\ell$ or correlation
$\xi_\pm(\theta)$. Its cumulative response is the fraction of the
*absolute* response up to a chosen wavenumber. These diagnostics describe
a measurement's sensitivity; running them does not remove any survey bins.

**Run the four shear checks.**

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite Fourier and
  real-space responses and compare individual queries with the matching
  entries from a batch calculation.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses. The EE
  and $\xi_+$ arrays must stay between $-10^{-6}$ and 1.01, allowing
  integration error near the endpoints. For the populated EE entries the
  largest cutoff must give at least the smallest-cutoff result, to
  $10^{-6}$. The Fourier grid includes $\ell=3$ and 10 to exercise the
  low-multipole integration branch.

**Plot the shear responses.** Evaluate the frozen shear model and save the
PNG and its adjacent array file:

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

The default uses 497 log-spaced wavenumbers plus the three test nodes.
The top panels show where each signed response peaks; each curve is
divided by its largest absolute value over the displayed range. The
lower panels show the accumulated fraction of the full absolute response
from low to high wavenumber. For source bins 1 and 2 at 56.6 arcmin, modes
up to $k=0.2\,h\,\mathrm{Mpc}^{-1}$ contribute 81% of the absolute
$\xi_+$ response and 2.2% of the $\xi_-$ response. [Saved curves](figures/scale_cut_responses.npz)

**Clustering scale cuts.** The UV-fraction cut splits each lens-bin
spectrum at $`k_{\rm max}/D(z)`$, with $D(z)$ the linear growth normalized
at zero redshift, and projects both parts into angular
bins. It keeps large-angle bins until the high-wavenumber fraction reaches
5%. `TestWggScaleCut` checks that the IR and UV parts sum to $`w(\theta)`$,
that lowering the scale threshold keeps nested angular bins, and that
disabling the cut restores the prediction.

**Step 1:** Run the Limber, FKEM and low-rank SVD projections together.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC line-of-sight integration settings on the focused
   cosmology and nuisance draws.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks).
   Measure how changes to CAMB and native grids affect the prediction,
   first one control at a time and then with all refinements combined.
3. [Validate the accepted complete baseline on 75 saved points](#nmodels_check)
   to measure the combined error away from the fiducial.

At each point increase only the number of integration nodes, holding
CAMB, input power, physical parameters and survey precision fixed.
The focused points set the accuracy needed for MCMC; the tails guide postprocessing.

`integration_accuracy` is the global integration-accuracy level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance; raising the level increases the number of
nodes of every radial integral. Level 0 still uses a nonzero number of
nodes:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of one
observable only:

| Observable | Key | Shipped | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 2 |

The native scan changes the line-of-sight integration nodes while holding
CAMB, the other likelihood controls, physical parameters and the DES Y3
masked covariance fixed. It tests cosmic shear, 2×2pt and 3×2pt, each with
NLA and TATT. The 17 settings vary the global `integration_accuracy` level
and the local shear, galaxy–shear and galaxy multipliers (`_ss`, `_gs`,
`_gg`). All use the example's CAMB controls, HMCode2020 and
$`N_{\rm eff}=3.046`$. The nominal reference is level 7 with local
multipliers (2, 2, 2); an independent level-7 (4, 4, 4) grid checks its
stability. These use 16,384 and 32,768 nodes per native rule, respectively.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses 25 focused and 25 broad-prior
draws per configuration, varying cosmology and nuisance parameters
together. The MCMC settings must give $`\Delta\chi^2<0.2`$ at every
focused point.

> [!NOTE]
> Pending: the DES Y3 `test_accuracy.py` has no focused native check
> (`-k focused_native_accuracy` selects nothing), so the focused results
> at the MCMC settings are to be measured.

#### Broad-prior stress points <a name="native_integration_selection"></a>

The ten deterministic stress points come from the [50 broad TATT
draws](#nmodels_check): five with the largest normalized $`A_s b_i^2`$
across lens bins, three with the largest alignment redshift exponent among
the remaining points, then two with the largest measured complete-model
$`\Delta\chi^2`$ among those left. They include seeds 147 and 137. Every
candidate must give $`\Delta\chi^2<0.2`$ against **both** references at all
ten points in all six families. Reference grid drift is at most 0.0185.

#### Refinement for postprocessing <a name="native_integration_results"></a>

Two of 17 candidates pass. Level 7 with unit local multipliers has the
lowest summed native time: **50.0% below the nominal reference**, measured
after warm-up at eight OpenMP threads and one BLAS thread. Its largest
distance is 0.0746 against the nominal reference and 0.1672 against the
finer grid (both 3×2pt TATT). The gray band marks these **native integration
controls selected for postprocessing** at the ten tested broad points with
other controls fixed. It makes no claim about every point in the full prior
or the complete-model settings; the [cost diagnostic](#accuracy_cost)
measures the latter at a separate broad point.
[Six family tables and selection](figures/native_integration_selection.txt) ·
[Per-seed distances to both references and grid drift](figures/native_reference_stability.json)

<img src="figures/native_integration_candidates.png" width="900" alt="DES Y3: 17 native integration settings, largest errors across ten broad points in six families, and time changes relative to level 7 with local multipliers of 2">

The upper panel shows each family's largest distance across the ten points;
a marker above the dashed line means at least one point fails. The lower
panel gives each family's time change relative to its own nominal reference.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa loaded
(`source start_cocoa.sh`). The broad-prior timing comparison requires
eight OpenMP threads and one BLAS thread.

**Step 1:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py \
  -k native_integration
```

**Step 3:** Redraw the published plot from its measured text tables without model runs.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py \
  --redraw-native projects/des_y3/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

[Mechanism, setting meanings and cost order](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy):
check A0, which runs first, changes one accuracy parameter at a time
on the DES-Y3 3x2pt NLA configuration, so a large $\Delta\chi^2$ can
be attributed to the parameter causing it; A1-A12 re-evaluate cosmic
shear, 3x2pt and 2x2pt, in NLA and TATT, on the DES-Y3 data (A1-A6)
and on the DES-Y1 data (A7-A12), with every setting pushed at once.
The quick `test_accuracy_controls.py` checks accepted and rejected native
`integration_accuracy` levels in separate processes, including the error text.

This project's pushed values:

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

The nested-grid construction `accuracyboost` refines is commented in
`likelihood/_cosmolike_prototype_base.py`. This project's
`internal_accuracyboost` default, 1.0, keeps the convolution grid
equal to the output table: the exact single-grid path. The lsst_y1
scan measured $\Delta^T C^{-1} \Delta \le 10^{-9}$ against that path
for grid fractions down to 0.27.

Use the activated `Cocoa/` directory and setup in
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

The [native scan](#native_integration_accuracy) holds CAMB and other
likelihood controls fixed. This separate 3×2pt TATT diagnostic evaluates
broad seed 147 with the **complete** model. It measures one change at a time
and the native-selected L7(1,1,1) setting, both alone and with the raised
controls in the table above. All prediction distances use the same masked
precision. Each time is the mean of ten changing cosmology and nuisance
points after warm-up, with four OpenMP threads and one BLAS thread.

The broad-tail comparator raises every listed control and multiplies all
three local native rules by 4 at level 10. Its node count is 32,768 per
rule. An independent accuracy-only local×5 vector at two OpenMP threads
uses 40,960 nodes per rule. The local×4 vector at two threads was bitwise
identical to the four-thread timed vector; its distance to local×5 is
$`\Delta\chi^2=0.006315`$. The reference check therefore resolves this
broad seed 147 at the 0.2 threshold. Local×5 has no reported timing; all
timing comparisons remain four-thread measurements. This broad-tail check is
separate from the [75-point raised-reference baseline](#nmodels_check).

Relative to local×4, the MCMC baseline scores $`\Delta\chi^2=14307.1`$.
Native L7(1,1,1) alone scores 2.48491 and fails. With the other controls
raised, it scores **0.165760** against local×4 and **0.152606** against
local×5, passing both. The high-controls local×1 setting also passes both
(0.168562 and 0.155477) and has the lowest measured full-model time among
the passing cases: **34.5% below** the four-thread local×4 comparator
(CosmoLike time **75.3% below**). The native L7(1,1,1) plus raised-controls
case is 34.0% and 75.2% below the comparator. These are seed 147 results,
not a claim over every prior point. Blue circles pass the dual-reference
0.2 rule, orange crosses fail it; the gray reference is zero by definition.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Masked target vectors](figures/accuracy_diagnostic/vectors.npz)

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="DES Y3 seed 147: validated complete-model distances to high-controls level 10 local ×4, checked against local ×5, and relative four-thread full and CosmoLike timings for 33 measured configurations">

To reproduce the measurement from activated `Cocoa/`, choose fresh output folders and run each step in order. Each command uses one BLAS thread.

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

Redraw the published figure without model calls:

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/des_y3/tests/data_vector/figures/accuracy_diagnostic
```

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
Use the DES Y3 3×2pt `EXAMPLE_EVALUATE2.yaml` settings (TATT) and its
saved [50 broad points](../nmodels_points_example2.npz) plus
[25 Fisher-focused points](../nmodels_focused_example2.npz).

Compare each MCMC-settings prediction with the saved prediction at the same
point using the [combined refinements](#accuracy_checks). Both sides use
the same 533 retained rows and survey covariance. The advisory target is
$`\Delta\chi^2<0.2`$.

The MCMC prediction keeps the CAMB settings of the evaluation YAML,
as its samplers run them:

| MCMC CAMB control | Value |
| --- | ---: |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| Requested `kmax` (Mpc⁻¹) | 10 |

The effective MCMC cutoff is 10 Mpc⁻¹.
The pushed model takes each numerical CAMB control as the larger of the
example's value and the pushed one, so it never lowers a control. It
requests `kmax: 50` Mpc⁻¹ in CAMB and reaches 120 Mpc⁻¹ because
CosmoLike requests power to `kmax_boltzmann × accuracyboost`.

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare all 75 MCMC-settings predictions with the saved vectors.

```bash
python -m pytest -s projects/des_y3/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints the two group summaries and writes the figure and plotted
values. `COCOA_ACCURACY_NMODELS_FIGURES` selects another figure directory.

**Refresh the saved vectors.** To reproduce the pinned raised-reference
vectors with the same point banks and numerical settings, regenerate the
broad and focused archives in that order.

**Step 1:** Regenerate the broad archive.

```bash
python projects/des_y3/tests/generate_frozen_reference.py --nmodels example2
```

**Step 2:** Regenerate the focused archive.

```bash
python projects/des_y3/tests/generate_frozen_reference.py --nmodels-focused example2
```

A changed model or accuracy setting needs a new broad score table and
Fisher-focused input: the focused table pins the broad archive hash and
will refuse a different one. Rebuild those inputs before regenerating its
reference; do not repin the manifest to bypass the check.

#### How the points are drawn <a name="nmodels_draw"></a>

All 30 sampled cosmology and nuisance coordinates vary. The broad bank
retains 30 original valid rows from seeds 137–186; 20 rows outside the
current joint prior were replaced using seeds 187–206. The priors enforce
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$, with each lens bin
normalized by its fiducial amplitude in the evaluation YAML.

#### The N-random-models figure <a name="nmodels_figure"></a>

Circles denote broad-prior draws and triangles denote Fisher-focused joint
draws. The amplitude axis shows the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens bins. The dashed
line marks $`\Delta\chi^2=0.2`$; colors saturate at 1. The upper-middle
panel shows 68% and 95% marginalized Fisher contours in $`\Omega_m`$ and
$`10^9 A_s`$, and the upper-right panel zooms on those contours. A point
outside a two-dimensional contour can still lie inside the full
30-dimensional focused selection.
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
raised-reference vectors and masked precision. Each test run evaluates the
MCMC-settings vectors against them. **All 25 focused points pass** (maximum
$`\Delta\chi^2=0.0129`$); **17 of 50 broad points pass** (median 0.914,
maximum $`1.44\times10^4`$ at seed 147). The broad result warns against
assuming the MCMC setting is accurate throughout the sampled prior.

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the default-versus-pushed
$\Delta\chi^2$ with each feedback method on, one advisory check per
method; check BF0 additionally runs the one-setting-at-a-time scan
with the Akino SP(k) feedback on, so a large delta names the setting
causing it. The drift tests (BD) pin each method's frozen prediction
(`generate_frozen_reference.py --baryons`), one test per method.

Every checked configuration is measurable by construction: the
BACCOemu check evaluates with `omegab: 0.049`, inside that emulator's
baryon-density training box, whose floor sits exactly above the
fiducial `omegab: 0.04`; and the double-power-law point is chosen to
keep the baryon fraction inside SP(k)'s calibrated band over the full
redshift grid.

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

An accuracy report measures the change under refinement. A drift failure
compares the same feedback method with its own stored prediction.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
change one convention for reading the source and lens redshift
distributions and compare the prediction with the default using
$`\Delta\chi^2`$. The cosmology and nuisance parameters stay fixed.
Restoring the default must recover the original vector bit for bit in
the same process.

| Setting | DES Y3 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

The default reads the z column of the n(z) files as left bin edges, so
each tabulated value sits at the center of its bin. The sample-point
alternative places the value at the recorded redshift, half a bin
width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

`scripts/README.md` lists the DES FITS files the n(z) tables come from
and how to write the tables with either z column.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 1.03\times10^{-4}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 4.1\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 2.12\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 0.291`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Either interpolant change is far below the survey's statistical
precision; the half-bin z-column reading is the one convention that
matters at this precision.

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
reconstructed, then restores the original curves and bin means bit for
bit.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
keep the cosmology, nuisance parameters and CAMB spectra fixed. Change
one projection and measure $`\Delta\chi^2`$ on the retained data rows
using the full covariance. Only the selected probe may change, and
restoring the default must recover the original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance; it is accurate at high multipoles $`\ell`$ and for broad
redshift kernels. For either switch, `1` uses Limber at every
multipole, and `0` uses the non-Limber calculation below the cap
`lmax_nonlimber`: there CosmoLike projects the linear power with
spherical Bessel functions and adds the remaining nonlinear correction
in Limber (the FKEM method).

| Observable | Setting | DES Y3 default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `1` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `1` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.0` |

Galaxy–galaxy lensing defaults to Limber (`adopt_limber_gs: 1`) because
its lensing kernel is broad and the measured difference below is far
below the survey's statistical precision. Galaxy clustering defaults to
the exact projection (`adopt_limber_gg: 0`): the narrow lens
distributions make the Limber approximation fail at low $`\ell`$ for the
clustering auto spectra.

Galaxy-galaxy lensing, measured:

- $\Delta\chi^2 = 0.012$ for the Y3 3x2pt data vector (example2),
  far below the survey's statistical precision; the largest pairs,
  (3,2) and (4,2), contribute 0.007 and 0.006. The test requires
  $\Delta\chi^2 = 0.01204$ within 5%.

Across the prior box used for this scan ($\Omega_m$ in $[0.2, 0.5]$,
$w_0 + w_a$ in $[-3, -0.01]$; 25 drawn and 5 held models, seed base
137) with the examples' amplitude cut, which keeps the ratio
$(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8$ over the sampled
lens bins, the Limber choice holds at every held model (maximum
$\Delta\chi^2 = 0.152$ at cap 150) but not at every
drawn one: 10 of 25 drawn models are at or above 0.2, with a maximum
of $\Delta\chi^2 = 0.842$. The drawn models above 0.2 carry large NLA
amplitudes or redshift powers (`DES_A1_1`, `DES_A1_2`, flat in
$[-5, 5]$, reaching 4.8 in magnitude) and are accepted: the
galaxy-shear intrinsic-alignment (GI) term carries a Limber error 2 to
3 times the clustering one, because the intrinsic shear follows the
tidal field, and it grows with the IA amplitudes while the covariance
stays fiducial.

Galaxy clustering, measured:

- $\Delta\chi^2 = 9.26$ for the Y3 3x2pt data vector (example2), against
  0.012 for the same comparison in galaxy-galaxy lensing. The test requires
  $\Delta\chi^2 = 9.262$ within 5%.
- Lens bins 4, 3, 2, 1, 0 contribute 4.56, 2.44, 1.75, 0.61, 0.19
  (each bin's block alone).

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

**Low-rank clustering.** `TestNonLimberLowrankGG` switches FKEM to SVD
and back at the frozen DES-Y3 3×2pt NLA point. Only clustering may
change; the final FKEM vector must reproduce the first bit for bit.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG
```

**Radial endpoint.** `test_nonlimber_endpoint.py` checks the radial
endpoint `nonlimber_zmax`: this project's value is 4.0, values below 4.0
are rejected, and returning to 4.0 restores the prediction bit for bit.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber_endpoint.py
```

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector") and rebuilds a table only when its group changes. The test
walks a ladder of sectors in one process: three steps each of
cosmology, intrinsic alignment, source photo-z shifts, lens photo-z
shifts and shear calibration. Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. Returning to the final point after a
step that moves every sector at once must reproduce the stored vector
and $`\chi^2`$. Each shear-calibration step must rescale the
prediction by the analytic factor $`(1+m_i)(1+m_j)`$ to a relative
error of $`10^{-12}`$, where $`m_i`$ and $`m_j`$ are the multiplicative
shear calibrations of source bins $`i`$ and $`j`$. An identical update
must preserve the vector bit for bit.

| 3x2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes, so its steps
exercise the FAST-PT tables that NLA never uses.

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
change settings in an initialized likelihood, as a notebook does
between evaluations, and compare the prediction bit for bit with a
fresh process that saw only the final settings. When a change would
invalidate the loaded data layout, the test instead checks the native
refusal that names the required reinitialization.

The sequences start from the DES Y3 cosmic-shear example (four source
bins) and the 3x2pt example (five lens bins), in NLA and TATT. They
change the redshift bin counts, intrinsic alignment, galaxy bias, the
linear or nonlinear power selection and the `antilles-2`
baryonic-feedback scenario. They also rebuild the DES Y1 cosmic-shear
model and check that a second model begins from its own settings in the
same process.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Read each `change` line for the operation and its arguments. For a
supported update, the number of entries and `in-process == fresh` compare
the current vector with an independent process at that setting. A
rejected change passes only when the child exits with an error and the
test finds the required diagnostic. The summary prints that message.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The non-Limber engines compare each block of 16 multipoles with Limber.
Once a bin passes its tolerance, later blocks use Limber. A parameter
change can move that hand-off and introduce a step in a Fisher derivative.
DES Y3 uses cap 225 and tolerances `nonlimber_tolerance_gg: 0.002` and
`nonlimber_tolerance_gs: 0.01`. Galaxy–shear uses Limber here, so only
the clustering tolerance changes the prediction. At `accuracyboost: 3`,
the two effective tolerances are 0.0004 and 0.002. Fisher derivatives
set both to zero; Fourier data vectors never take this exit.

At the CPL NLA point in `EXAMPLE_EVALUATE6.yaml`, disabling both exits
moves only $w(\theta)$ by $\Delta\chi^2=8.1181\times10^{-4}$, below the
0.1 test bound. The same comparison gives
$2.0030\times10^{-4}$ at cap 150 and $7.2323\times10^{-4}$ at cap 200.
The production-tolerance vector is unchanged across caps 150–225 to
numerical precision. With the exit off, cap 150 versus 225 differs by
$6.3718\times10^{-4}$. The shared nine-case suite checks the frozen
score, tolerance round trip, invalid inputs, accuracy scaling, derivative
noise, FKEM hand-offs and SVD against FKEM at caps 150 and 200. The
five-point stencil noise is the whitened fourth difference in
$\sqrt{\chi^2}$ units.

Measured with 4 OpenMP threads, $\sigma$ in $\sqrt{\chi^2}$ units:

| stencil noise σ | w₀ | wₐ | `DES_B1_5` |
|---|---|---|---|
| default tolerances, cap 225 (production) | 7.355e-4 | 9.000e-4 | 1.523e-3 |
| tolerance 0, cap 225 | 2.165e-4 | 9.001e-4 | 1.466e-12 |
| tolerance 0, cap 150 | 2.083e-4 | 9.001e-4 | 1.475e-12 |
| tolerance 0, cap 200 | 2.144e-4 | 9.001e-4 | 1.473e-12 |

The $w_0$ noise falls from $7.355\times10^{-4}$ to
$2.165\times10^{-4}$ when the exit is disabled. At cap 200, SVD's
$w_0$ noise is 1.02 times FKEM's, within the test's 1.4 bound.

**Step 1:** Run the tolerance checks.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

<a name="matter_emulator_prior"></a>

**Mechanism.** Compare the candidate emulator's predictions with CAMB at
the same saved cosmologies and nuisance values. Score the prediction
differences using the benchmark mask and covariance.

CAMB supplies the reference distances and matter power. EMUL2 supplies
its own distances, matter power, sound horizon and σ₈. Both routes use
the H₀ values in the saved point tables.

[compare_emulator_camb.py](../compare_emulator_camb.py) reads the saved
[benchmark](../fisher_reference/) and its 25 broad and 25 focused joint points,
applies $`0.2 < \Omega_m < 0.475`$ and $`0.89 \le n_s \le 1.04`$,
with $`\sum m_\nu=0.06`$ eV.
Both saved samples vary cosmology and nuisance coordinates jointly; CAMB
and EMUL2 receive the same nuisance values at each row. Both routes use
plain `mead2020`.

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also carry the support caps of the EMUL2 examples, and
the test folds them into the same box:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The Fisher calibration and bounded contours cover the benchmark's wider
prior. The E5 focused table is drawn from its saved bounded samples **after**
applying the exact support priors of the matched EMUL2 example. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are
listed as not scored. Broad random draws outside support or the window are
drawn again; saved focused draws are filtered by the exact support cuts,
then CAMB $`\sigma_8`$ is evaluated and out-of-window candidates are replaced
deterministically before the 25-row table is published. A failed calculation
is kept for E5 to report.

### Saved comparison figures <a name="emulator_figures"></a>

The saved tables intersect this range with the benchmark priors. CAMB uses
one massive species with $\sum m_\nu=0.06$ eV. The current E5 design evaluates
25 broad points (open symbols) and 25 focused points (filled symbols) per probe.
The solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions.

The current benchmarks request CAMB `AccuracyBoost: 1.05`,
`k_per_logint: 10` and `kmax: 10`. The completed advisory E5 run scored
all 25 broad and 25 focused rows in both probes, with no support or
$`\sigma_8`$ exclusions:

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
retain every score and eligibility flag; their matching `summary.txt`
files are in the same folder. Broad failures show that the emulator does
not meet $`\Delta\chi^2<1`$ over all sampled prior points. Focused success
describes only these 25 Fisher-region points, not a posterior overlap test.

The six panels plot $`10^9 A_s`$ against $`\Omega_m`$, $`H_0`$,
$`\Omega_b`$, $`n_s`$, $`w_0`$ and $`w_0+w_a`$. Shape and color encode
the score bin; open and filled markers distinguish broad and focused rows.
The Fisher contours describe the saved approximation, whose final FoM
screen is below 1% for each target.

<img src="figures/emulator_precision.png" alt="Current DES Y3 shear E5 comparison: 25 broad and 25 focused rows against CAMB, with bounded Fisher contours" width="900">

<a name="emulator_3x2pt"></a>

**Full 3×2pt**

The [3×2pt benchmark](../fisher_reference/3x2pt/) uses Evaluate 2's full
optical selection and paired nuisance values. Its matched Fisher forecast
uses the same retained data vector and marginalizes over the sampled
nuisance parameters. Its broad and focused joint points come from the
3×2pt reference; the focused points follow its bounded Fisher distribution.

The current result is the 3×2pt pair of rows in the table above. Its
focused sample scores 25/25 below one; three broad prior rows exceed one.

<img src="figures/emulator_precision_3x2pt.png" alt="Current DES Y3 3×2pt E5 comparison: 25 broad and 25 focused rows against CAMB, with bounded Fisher contours" width="900">

Add `--probe 3x2pt` to the standalone comparison command in
[Running the comparison](#emulator_running).

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5, the pytest wrapper of this comparison in `test_emul2.py`, reads the
saved `benchmark.yaml` in [fisher_reference/](../fisher_reference/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls.

**Physics guard.** Each benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

Both references carry the required physics metadata, 25+25 joint point
tables, and [focused-draw provenance](../fisher_reference/focused_provenance.json).
The advisory E5 pair completed in 210.86 s with all 50 requested rows
scored in each probe. Its broad-region failures are reported in the
[measured table](#emulator_figures).

The accuracy test evaluates CAMB and the candidate at the saved
[25 broad and 25 focused points](../fisher_reference/) and stores both
vectors, the covariance-weighted error, and point status. Both routes use
the same sampled nuisance values at each row. Missing CAMB predictions or a
comparison with no valid vectors fails E5. Large prediction errors are
reported in advisory mode. The strict standalone command also checks the threshold.

```bash
python -m pytest projects/des_y3/tests/data_vector/test_emul2.py -k e5
```

### Running the comparison <a name="emulator_running"></a>

The installed emulator code and trained models are used by default. For
separate candidate checkouts, use the following commands from activated
Cocoa. The nonlinear files must exist under `emulmps/w0wa_mead2020/`
in the selected data checkout.

**Step 1:** select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/emulators_code
```

**Step 2:** select the candidate model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step 3:** choose the OpenMP thread count. The driver keeps BLAS
at one thread and sets TensorFlow before importing the numerical libraries.

```bash
export OMP_NUM_THREADS=4
```

**Step 4:** run the comparison.

```bash
python projects/des_y3/tests/compare_emulator_camb.py --advisory
```

A custom draw uses seed $`137+i`$ for row $`i`$. Use `--seed` and `--models`
to request a new draw. The selected examples disable HOD galaxy spectra
and halo-model intrinsic alignments, so the observables use total matter.
The prediction difference includes the emulated distances and power, as
well as any differences in wavenumber coverage and extrapolation.

The comparison statistic is the squared difference between predictions
weighted by the project's masked precision matrix,
$`\delta m^T C^{-1}\delta m`$. Omit `--advisory` to enforce the standalone
threshold of $`\Delta\chi^2 < 1`$.
Failed evaluations keep their original point indices.

The driver writes these files under a new `chains/matter_emulator_points/` run directory.
`points.txt`, the two prediction arrays, `precision.npy`, `status.txt`,
`distances.txt`, `likelihood_relevance.txt`, and `summary.txt`. The source
YAML, effective reference YAML and provenance identify the inputs.
An explicit output directory resumes the same comparison checkpoints. Agreement at these points is useful for
an importance-sampling proposal, but does not establish adequate overlap
or effective sample size for an actual posterior chain.

The default example uses observed DES Y3 cosmic-shear data.
The likelihood-relevance table gives each CAMB fit penalty relative to the
best of the same prior draws, using each row's sampled nuisance values. This
can show that large emulator differences occur away from the better fits
on this slice. It is not a profile-likelihood or marginalized-posterior
exclusion test, and the prior draws are not posterior samples.

<!-- hybrid-emulator figure -->

<a name="emulator_mpi"></a>**Run with MPI.** 
For MPI, run from the main `Cocoa/` directory with the environment activated.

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

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.
Use `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR` to select the candidate
network installation.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step 1:** From activated Cocoa, redraw a completed comparison directory.

```bash
python projects/des_y3/tests/compare_emulator_camb.py --plot-only /path/to/run
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables anew:

| Table | How the run draws it |
| --- | --- |
| `prior_25_joint.txt` | 25 joint prior draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25_joint.txt` | 25 joint draws from the bounded Fisher distribution after matched EMUL2 support cuts and CAMB $`\sigma_8\in[0.6,1.0]`$ screening, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher; on Linux, use the `mpirun` options of that section.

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

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step 2:** To redraw only the focused table from an existing bounded
Fisher sample, use the same support-filtered generator. The paths below
are the saved calibrations for the published references:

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

The command writes the candidate `focused_25_joint.txt`, `reference.json`,
`focused_provenance.json` and `focused_selection.json` without changing the
broad table or Fisher matrix. The published
[shear](../fisher_reference/focused_provenance.json) and
[3×2pt](../fisher_reference/3x2pt/focused_provenance.json) provenance records
give the bounded-sample, benchmark, matched EMUL2 example and point-table
SHA-256 hashes. Their selection records count rejected Fisher-bound,
EMUL2-support and CAMB-window candidates and identify selected source rows.
The shear draw replaced one out-of-window candidate; the 3×2pt draw replaced
none. A second shear run from the saved sample produced a byte-identical
focused table.

**Step 3:** Review the candidate table and provenance, and the contours if
the full Fisher run was used. Then replace the corresponding files under
`tests/fisher_reference/`.

## FoM convergence <a name="fom-convergence"></a>

**Result.** The saved full Fisher matrices use the example settings with
both non-Limber early exits off. The four-setting screen re-evaluates
selected derivatives at higher accuracy. Its first raised setting is a
candidate for a future full Fisher calculation, not the setting of the
saved full matrices:

| Control | Examples (MCMC) | First raised setting |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` (cosmic shear) | 1 | 2 |
| CosmoLike `integration_accuracy` (3×2pt) | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` (galaxy clustering) | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0.002, 0.01 | off (0, 0) |

Every derivative stage turns the early exit off because its switch
multipole can move with the parameters and add steps to a finite difference
([non-Limber early-exit checks](#nonlimber_tolerance)). The clustering cap
stays at 225 and local integration multipliers stay at one.

### Reading the FoM changes along the ladder <a name="fom_ladder_results"></a>

The [shear](../fisher_reference/fom_accuracy.tsv) and
[3×2pt](../fisher_reference/3x2pt/fom_accuracy.tsv) runs measure three
FoM targets: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$ with dark energy
marginalized; and the same amplitude–density pair with dark energy fixed.
Their fiducial is $`w_0=-1, w_a=0`$, so the fixed-dark-energy target is
the ΛCDM target in the same run. Entries are estimated **percentage** changes
from selected derivative noise; a negative value means the earlier setting
gave a larger FoM. CAMB and CosmoLike change together.

| Probe | FoM pair | Default → Higher | Higher → Highest | Highest → Highest+1 |
| --- | --- | ---: | ---: | ---: |
| Shear | $`(w_0,w_a)`$ | +0.292685% | −0.010532% | +0.006138% |
| Shear | $`(10^9 A_s,\Omega_m)`$, dark energy free | +0.193525% | +0.055374% | +0.008824% |
| Shear | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.072894% | +0.082487% | +0.004469% |
| 3×2pt | $`(w_0,w_a)`$ | −0.096801% | −0.008999% | −0.001797% |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, dark energy free | −0.092977% | −0.007033% | −0.001355% |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.033294% | −0.000296% | +0.000011% |

All six last steps pass the 1% rule; the largest is 0.008824%. The
largest Higher → Highest change is 0.082487%. These are estimates from
selected derivatives, not a full Fisher recalculation at each setting.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters after the nuisance parameters are allowed
to vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$, where $`C_{\mathrm{pair}}`$ is the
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
fiducial, so it needs a fiducial at $`w_0=-1`$, $`w_a=0`$: the standard
forecast runs at the Evaluate fiducial and removes the dark-energy rows
and columns before inverting the Fisher matrix. Gaussian prior curvature
enters the Fisher matrix, and prior bounds limit the stencil positions.
The full local Fisher matrix uses each benchmark's MCMC accuracy and
physical prescription.

**Mechanism.** The test disables non-Limber early exit throughout the
baseline and every refinement. It computes the full derivative matrix at
the default accuracy. Fourth differences of the five predictions used
for each derivative estimate numerical noise. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. The 3×2pt benchmark uses an absolute step of $`10^{-4}`$ for the
lens-bin 2 photo-z shift `DES_DZ_L2`. All steps fit inside the priors.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathsf T}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the selected pair; taking its 2×2 block from the **full inverse**
$`S`$ marginalizes the other parameters. For the ΛCDM row, remove the
dark-energy coordinates before the inverse.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the selected pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix, and each entry in
$`a_q`$ is a fourth-difference estimate of the noise for one selected
derivative at setting $`q`$, weighted by the inverse data covariance. The FoM
uses the selected pair's block of $`S_q`$. All refinements reevaluate the
same selected derivatives. Their noise estimates use the same selection
at the default and higher settings. The reported estimate evaluates these
small matrices directly, not the first-order formula above: the FoM ratio
of setting $`q`$ to the default is
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$.

Only the default setting needs every derivative; the higher settings
reuse $`F_0`$ and measure the selected $`a_j`$. Both sides of the ratio
use the same selected derivatives, so $`F_0`$ itself need not be
noise-free. This estimates convergence under the diagonal-noise model;
it does not establish the absolute FoM accuracy. Noise in the other
derivatives and smooth shifts of any derivative remain unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

The check runs the four settings below and passes
when the estimated FoM change between the last two
(Highest → Highest+1) is below 1%. It keeps the non-Limber radial boost
at its example value of one; this check does not test a larger radial boost.

All Fisher derivatives run with both non-Limber early-exit tolerances
set to zero when the interface supports them. This keeps a small
parameter shift from changing where a projection stops. Ordinary
emulator and CAMB comparison vectors use the benchmark tolerances.
The screen reports the three targets of the Result
block and passes only when every target passes.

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

Run from the main `Cocoa/` directory with the Cocoa environment activated.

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
settings, and the measured and omitted columns.

**Step 3:** Reproduce the two measured four-setting tables with fresh
`--output` folders. Each run writes `fisher/fom_accuracy.tsv`. The commands
below use the macOS launcher; on Linux, use the `mpirun` options of Step 2.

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

The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen);
here the manifest check also refuses to run when a file under
`frozen/` was added or removed, not only edited. Cobaya still loads
the likelihood classes with their default yaml files, but the frozen
configurations override every option and parameter they list. This
project's `frozen/` holds:

| `frozen/` entry | holds |
|---|---|
| `frozen_config_example*.py` | the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the data vectors, covariances, n(z), and masks of both data sets, plus the synthetic and baryonic-feedback data vectors the tests evaluate against |
| `reference_chi2.json` | the twelve reference χ² values, one per configuration and intrinsic-alignment model |
| `nmodels_example2.npz` | the stored points and high-accuracy vectors of the [N-random-models check](#nmodels_check), written by `--nmodels` |
| `emulator_precision/` | broad (`prior_50.txt`) and focused (`focused_25.txt`) cosmology tables; no test reads them (the hybrid-emulator test reads its tables from `fisher_reference/`) |
| `EXAMPLE_EVALUATE{1,2,3,4}.yaml` | snapshots kept only so a human can diff how the live examples drifted since the freeze |

This project's shipped data vectors are real data (the DES-Y3 and
DES-Y1 measurements), and the example cosmology is not a best fit of
either, so the $\chi^2$ there sits far from the minimum, where it
responds linearly to tiny numerical changes
([why that matters](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
Every variant therefore evaluates against a data vector generated at
the fiducial point when the snapshot was created, one pair per data
set:

| data | NLA vector | TATT vector | generated from |
|------|-----------|-------------|----------------|
| DES-Y3 | `frozen/data/synthetic_des_y3.dataset` | `frozen/data/tatt_des_y3.dataset` | the 3x2pt model |
| DES-Y1 | `frozen/data/synthetic_des_y1.dataset` | `frozen/data/tatt_des_y1.dataset` | the DES-Y1 3x2pt model |

Within a data set the full-length 3x2pt vector serves every probe
(the masks select their sections); at its own minimum the $\chi^2$
response is quadratic and the drift and accuracy numbers stay
meaningful.

## :interrobang: FAQ: Why does the non-Limber clustering subtract a separable-growth term? <a name="gg_growth_fix"></a>

Below the cap `lmax_nonlimber` (225 here) cosmolike's `C_cl_tomo` computes

$$C_\ell = C_\ell^{\rm FFTLog}(P_{\rm lin}) + C_\ell^{\rm Limber}(P_\delta) - C_\ell^{\rm Limber}(P_{\rm lin}),$$

an exact FFTLog projection of the linear power spectrum plus, in the
Limber approximation, what linear theory misses. Where the Limber
approximation holds (high $\ell$) the first and third terms must
converge to the same number and cancel, leaving the Limber
$C_\ell^{gg}$. The FFTLog term needs a separable linear spectrum,
$(D(a)/D(a_{\rm piv}))^2 P_{\rm lin}(k, a_{\rm piv})$, anchored at a
pivot scale factor $a_{\rm piv}$ of each lens bin, so the subtracted
Limber term uses the identical separable form.

CAMB's $P_{\rm lin}(k, a)$ would not cancel the FFTLog term: massive
neutrinos make its growth scale dependent, and an uncancelled pair
leaves an offset in every $C_\ell^{gg}$ below the switch to Limber.
The scale-dependent part of the growth stays in the Limber $P_\delta$
term, where the split puts it. The non-Limber galaxy-galaxy lensing
spectrum of `C_gs_tomo` (`adopt_limber_gs: 0`) uses the same
separable form.

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze.

We assume users are in the Conda cocoa environment from a previous
`conda activate cocoa` command, that the shell is bash, and that the
current folder is the cocoa main folder `cocoa/Cocoa`.

**Step 1:** activate the private Python environment by sourcing
the script `start_cocoa.sh`

    source start_cocoa.sh

**Step 2:** rebuild the snapshot

    python ./projects/des_y3/tests/generate_frozen_reference.py --overwrite

It deletes `frozen/`, rebuilds it from the current project, prints the
twelve new reference $\chi^2$ values, and rewrites the manifest. It does
not regenerate the baryonic-feedback vectors of the drift tests. It keeps the stored vectors of the
[N-random-models check](#nmodels_check) (`frozen/nmodels_example2.npz`);
regenerate those with `--nmodels` when that check asks for it. No step
writes `frozen/emulator_precision/`, so `--overwrite` removes it.

**Step 3:** regenerate the baryonic-feedback vectors and re-pin
the manifest

    python ./projects/des_y3/tests/generate_frozen_reference.py --baryons

Review the printed $\chi^2$ values against the committed references
before committing: they define what every later test run compares
against.

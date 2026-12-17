# Data-vector and likelihood tests

# Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#run_tests)
3. [Numerical accuracy](#numerical_accuracy)
4. [Accuracy requirement: ΛCDM vs w0wa](#lcdm_w0wa_accuracy)
5. [The non-Limber checks](#nonlimber_checks)
6. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
7. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
8. [FoM convergence](#fom-convergence)
9. [Frozen regression and likelihood checks](#frozen_regression)
10. [The sector-ladder cache check](#cache_ladder)
11. [Setting sequences](#setting_sequences)
12. [The photo-z convention checks](#photoz_conventions)
13. [Baryonic feedback checks](#baryon_checks)
14. [Frozen emulator checks](#advisory_checks)
15. [Scale-cut diagnostics](#scale_cut_diagnostics)
16. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
17. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
18. [The EE2 modification tests](#ee2_tests)

### Common questions

19. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: What does each test file do?](#test_files)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
20. [Appendices about the settings and the stored inputs](#appendix_inputs)
    1. [FAQ: Which CAMB settings do the checks use?](#camb_baseline)
    2. [FAQ: What does this project's snapshot hold?](#frozen_copy)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project,
and look for a few types of bugs. Many of them are shared: the same test
code runs in several CosmoLike projects, and only the project's
examples, data and settings change. Two pages of Cosmolike Core explain
the shared checks once, and this guide names them in words:

- the Cosmolike Core README, section "The shared data-vector checks",
  says what each shared check tests;
- the shared test units README of Cosmolike Core explains the method of
  the accuracy checks, the run of the tests and every command that
  differs across projects only by the project name.

This guide gives the DES Y3 survey facts, settings, results and
figures, and the commands that differ. The tests fall into four
categories:

1. **Numerical accuracy.** Finding numerical settings accurate enough
   for computing the data vector. The checks score candidate settings
   at the fiducial point of each example, at *focused points* drawn
   from a Fisher forecast, which select the MCMC settings, and at *broad
   points* drawn from the priors, which select the postprocessing
   (*post*) settings. The shared test units README of Cosmolike Core,
   section "Test points and the selection rule", defines the points and
   the rule.
2. **Emulators.** The *EMUL2* emulator pipeline is compared with CAMB.
   The pipeline is hybrid because it emulates only the CAMB output while
   CosmoLike still computes the projections.
3. **General checks.** These checks must never fail, otherwise any
   production result is compromised: the DES Y3 likelihood reads its
   inputs correctly; a change of a parameter or a setting updates the
   prediction; CFASTPT agrees with the original Python FAST-PT code; and
   the prediction at a point stays the same after other cosmologies,
   which a race condition or leftover cache state would break.
4. **Sensitivity to physics choices.** The category measures how the
   likelihood changes between HMCode2020 and EuclidEmulator2 for the
   nonlinear matter power spectrum. These comparisons report the
   differences; they do not require agreement within the numerical
   tolerance.

**The DES Y3 points.** DES Y3 has four source bins and five lens bins.
Examples 1 to 4 and their samplers use TATT intrinsic alignments,
examples 5 to 8 use NLA (7 and 8 on the DES Y1 data), and the checks
run both NLA and TATT. Every 3×2pt focused and broad point satisfies
the two external priors of the 3×2pt example:

- $`\Omega_b h^2 < 0.035`$;
- $`\big(10^9 A_s/2.1\big) \,\max_{i=1,\dots,5}\big(b_1^{(i)}/b_{1,\rm fid}^{(i)}\big)^2 \le 8`$.

Here $`h = H_0/(100\ \mathrm{km\,s^{-1}\,Mpc^{-1}})`$, $`A_s`$ is the
amplitude of the primordial scalar power spectrum (fiducial
$`10^9 A_s = 2.1`$), $`b_1^{(i)}`$ the linear galaxy bias of lens bin
$`i`$ and $`b_{1,\rm fid}^{(i)}`$ its fiducial value. The appendix
section [FAQ: What do the survey terms mean?](#terms) defines the DES Y3
bins, probes and likelihoods.

## Test input and output <a name="test_io"></a>

Every output of the tests goes below the project's `chains/` folder,
`projects/des_y3/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/native_integration/`; commands keep the full path, because they
run from `Cocoa/`. The tests read the baseline copies of the examples in
`tests/baseline_yamls/`, and a test run writes only into its own run
folder, `chains/data_vector_tests/<run>/` (the shared test units README
of Cosmolike Core, section "Running a project's data-vector tests").

The checks use the CAMB settings of the baseline copies (the MCMC
settings) unless a section says otherwise; the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists
them. One check reads the root examples by design, because it tests the
files users run: `test_w0wa_accuracy.py --validate-production` checks
that the w0wa MCMC examples use the selected settings.

## Regression against a frozen snapshot <a name="test_snapshots"></a>

Development must not drift the results over time. The regression
checks compare results with a saved snapshot of the project, kept in
`tests/frozen/`; a $`\chi^2`$ check fails only when the $`\chi^2`$
moves from its frozen value by 0.2 or more. The Cosmolike Core README,
section "Frozen references and the race check", explains them.

The basic regression checks of `test_examples.py` use three
configurations of the snapshot, each one fixed parameter point with the
likelihood and settings of a baseline example:

1. cosmic shear (`EXAMPLE_EVALUATE1.yaml`);
2. 3×2pt (`EXAMPLE_EVALUATE2.yaml`);
3. 2×2pt (the same 3×2pt example, evaluated with the 2×2pt likelihood).

Each configuration runs the frozen-reference check and the
race-condition (OpenMP threading) check, with NLA and with TATT. The
TATT variants set the parameters of Table 1. Table 2 gives the test
numbers of each file, and the appendix section
[FAQ: What does this project's snapshot hold?](#frozen_copy) lists the
files of the snapshot.

**Table 1.** Parameters of the TATT variants of the frozen
configurations.

| Parameter | Value |
| --- | ---: |
| `IA_model` | 1 (TATT) |
| `DES_A2_1` ($`A_2^1`$) | 0.05 |
| `DES_BTA_1` ($`b_{\rm TA}`$) | 0.05 |
| `DES_A2_2` ($`A_2^2`$) | -1.51541 |

**Table 2.** Configurations and test numbers of each test file.

| File | Data | Configuration | Test numbers |
|---|---|---|---|
| `test_examples.py` | DES Y3 | cosmic shear | 1-4 |
| `test_examples.py` | DES Y3 | 3×2pt | 5-8 |
| `test_examples.py` | DES Y3 | 2×2pt | 11-14 |
| `test_matter_power.py` | DES Y3 | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | DES Y3 | EE2 race condition | 19 |

## How accurate is accurate enough <a name="accuracy_rule"></a>

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps, and $`C`$
is the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point: the MCMC settings at the
fiducial and the focused points, the post settings at the broad points.

The limit follows the model-validation rules of the DES Y3 methods
paper (Krause et al. 2021,
[arXiv:2105.13548](https://arxiv.org/abs/2105.13548), section "Model
Validation"). The shared test units README of Cosmolike Core, section
"Reading a prediction comparison", explains the limit and why it is
much harder to keep at the broad points than near the fiducial.

# Running the tests <a name="run_tests"></a>

One script, [run_end_to_end.sh](run_end_to_end.sh), runs every check of
this guide in a fixed order and writes all its results into one run
folder. Each section's "Running" subsection gives the commands of its
own steps, for a user who wants to rerun one part by hand. Run the
commands of the shared test units README of Cosmolike Core, section
"Running the end-to-end tests", with `COCOA_PROJECT=des_y3`. Table 25
of the appendix section [FAQ: What does each test file do?](#test_files)
lists what each test file does. On a cluster, the appendix section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy) submits
the run as one Slurm job.

**The order of the scripts.** The shared test units README of Cosmolike
Core, FAQ "What does the end-to-end run do?", describes the stages. In
DES Y3 they run these scripts:

- **Stage 0, checks**: `generate_frozen_reference.py`, the shared unit
  tests and the w0wa replays of `test_w0wa_accuracy.py`.
- **Stage 1, samples**: `fisher_region.py` and
  `generate_frozen_reference.py` (the section
  [Cosmologies and nuisance parameters](#native_integration_points)).
- **Stage 2, selections**, in this order:
  1. the non-Limber MCMC setting (`nonlimber_settings_scan.py`);
  2. the native integration (`test_accuracy.py`);
  3. the non-Limber postprocessing setting (`nonlimber_settings_scan.py` again);
  4. Limber at every multipole (`nonlimber_limber_scan.py`);
  5. its TATT variant for galaxy–galaxy lensing (`galaxy_shear_limber_scan.py`);
  6. the radial grid density (`nonlimber_boost_scan.py`);
  7. the galaxy-bias engines (`test_nonlimber.py`);
  8. the grid checks (`accuracy_grid_scan.py`);
  9. the joint refinement of `lmax_nonlimber` and the integration level
     (`nonlimber_joint_refinement.py`).
- **Stage 3, fiducial checks**: pytest of this folder,
  `generate_photoz_convention_figure.py`,
  `test_scale_cut_diagnostics.py` and `test_matter_power.py`.
- **Stage 4**: the [N-random-models check](#nmodels_check)
  (`generate_frozen_reference.py`, `test_accuracy.py`).
- **Stage 5**: the [CAMB and CosmoLike cost diagnostic](#accuracy_cost)
  (`test_accuracy.py`, `cost_diagnostic_table.py`).
- **Stage 6**: [ΛCDM against w0waCDM](#lcdm_w0wa_accuracy), the
  CosmoLike postprocessing and the combined postprocessing score
  (`test_w0wa_accuracy.py`, `score_w0wa_broad_baseline.py`,
  `score_w0wa_table1_post.py`).
- **Stage 7**: the [hybrid-emulator test](#hybrid-emulator-accuracy-test)
  (`compare_emulator_camb.py`).
- **Stage 8**: the [FoM convergence](#fom-convergence) screens, only with
  `--with-fisher` (`check_fom_convergence.py`).
- **Stage 9**: the figures (the `plot_*.py` scripts).

With `--with-fisher`, [run_fisher_summaries.sh](run_fisher_summaries.sh)
also computes the Fisher summaries of cosmic shear with both alignment
models and of 3×2pt with NLA; the N-random-models summary covers 3×2pt
with TATT. The 2×2pt accuracy checks use their own mask and the 3×2pt
settings. The grid checks of stage 2 refine one lookup table at a time
(the shared test units README of Cosmolike Core, section "Grid
checks"); run them with the commands of its section "Running the grid
checks", with `COCOA_PROJECT=des_y3`.

## Running only the pytest checks <a name="run_pytest"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running only the pytest checks", with `COCOA_PROJECT=des_y3`.
The scans of stages 2, 5 and 6 are scripts, not pytest tests, so pytest
selects no setting.

# Numerical accuracy <a name="numerical_accuracy"></a>

The three checks of this group measure the numerical accuracy of the
project's settings: each compares a prediction at candidate settings
with a much more accurate reference and scores the difference as
$`\Delta\chi^2`$ (the section
[How accurate is accurate enough](#accuracy_rule)). The shared test
units README of Cosmolike Core, section "The survey accuracy checks",
explains their method; this group gives the DES Y3 settings and
results.

**How the three checks build on one another**

1. Choose the MCMC and postprocessing settings of the line-of-sight
   integration, in the section
   [Native integration accuracy](#native_integration_accuracy).
2. Carry those settings into the fiducial checks of the section
   [Accuracy checks](#accuracy_checks), which raise the CAMB and
   CosmoLike settings one at a time and then all together.
3. Test the accepted settings at the focused, broad and held points of
   the section [The N-random-models check](#nmodels_check). This
   measures the combined error away from the fiducial point.

## Native integration accuracy <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight that CosmoLike computes as a weighted sum at a finite number
of fixed Gauss–Legendre nodes in comoving distance. This section tests
only these integrations: it raises the number of nodes and keeps CAMB,
the input power, the physical parameters and the survey precision
fixed. The key `integration_accuracy` sets the global integration
level, and one key per observable multiplies its node count:
`integration_accuracy_ss` (cosmic shear), `integration_accuracy_gs`
(galaxy–galaxy lensing) and `integration_accuracy_gg` (galaxy
clustering). The shared test units README of Cosmolike Core, section
"Native integration accuracy", explains the node counts.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. They use the MCMC settings of the baseline copies.

<!-- results: native_settings -->
**Table 3.** Integration settings of the native check and their
largest $`\Delta\chi^2`$ against the reference, over cosmic shear and
3×2pt with NLA and TATT (the broad row also covers 2×2pt). The last
column gives the distance of the reference from the finer reference. A
dash: the scan has no record of that combination, or the column's
setting is the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | :---: | :---: | :---: | :---: |
| `integration_accuracy` | 0 | 4 | 7 | 7 |
| `integration_accuracy_ss` | 1 | 1 | 2 | 4 |
| `integration_accuracy_gs` | 1 | 1 | 2 | 4 |
| `integration_accuracy_gg` | 1 | 1 | 2 | 4 |
| Largest Δχ², 25 focused points | 0.079 | – | – | 8.9×10⁻⁶ |
| Largest Δχ², 25 broad points | 3.84 | 0.090 | – | 3.1×10⁻⁴ |

The scan stops at the first candidate that passes at the focused
points, so the post setting has no focused-point value. A small
distance in the last column shows that the reference has converged.

The project's examples ship the MCMC column, the setting the tests
select ([cosmic shear selection](figures/focused_native_selection_shear.txt) ·
[3×2pt selection](figures/focused_native_selection_3x2pt.txt)). The
selection is measured on the DES Y3 configurations; the DES Y1
examples (`EXAMPLE_EVALUATE7.yaml`, `EXAMPLE_EVALUATE8.yaml` and
their samplers) carry the same values.

### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The focused and broad draws vary the cosmology and the nuisance
parameters together, and every candidate integration setting is
evaluated at the same points. The focused points of each probe are
draws from that probe's Fisher forecast, cut to the priors, saved in:

- cosmic shear: [tests/fisher_reference/focused_nuisance_25.npz](../fisher_reference/focused_nuisance_25.npz);
- 3×2pt: [tests/fisher_reference/3x2pt/focused_nuisance_25.npz](../fisher_reference/3x2pt/focused_nuisance_25.npz).

Each draw keeps every parameter of the Fisher draw, so the correlations
of the cosmology with the alignment amplitudes, photo-z shifts, shear
calibrations and, for 3×2pt, lens biases survive. The NLA and TATT
families of each probe use separate draws, saved in the same file.

<!-- results: native_focused -->
**Table 4.** Maximum Δχ² at the 25 focused points. MCMC vs reference:
the MCMC setting against the reference; MCMC vs finer reference:
against the finer reference; reference vs finer reference: the
convergence of the two references (the settings of Table 3).

| Likelihood | MCMC vs<br>reference | MCMC vs<br>finer reference | Reference vs<br>finer reference |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 0.078 | 0.079 | 8.3×10⁻⁶ |
| Cosmic shear, TATT | 0.079 | 0.079 | 8.9×10⁻⁶ |
| 3×2pt, NLA | 0.012 | 0.012 | 6.2×10⁻¹¹ |
| 3×2pt, TATT | 0.011 | 0.011 | 1.2×10⁻¹⁰ |

The records give the $`\Delta\chi^2`$ at each focused point:

- cosmic shear: [NLA](figures/focused_shear_nla.txt) ·
  [TATT](figures/focused_shear_tatt.txt) ·
  [focused selection](figures/focused_native_selection_shear.txt);
- 3×2pt: [NLA](figures/focused_3x2pt_nla.txt) ·
  [TATT](figures/focused_3x2pt_tatt.txt) ·
  [focused selection](figures/focused_native_selection_3x2pt.txt).

### Broad-prior points <a name="native_integration_selection"></a>

The [native scan](test_accuracy.py) reads the 25 joint broad-prior
points of the [3×2pt table](../fisher_reference/3x2pt/prior_25_joint.txt),
in their row order, and each likelihood keeps only the parameters it
samples. These points also vary $`w_0`$ and $`w_a`$. They reach
parameter values far from the fiducial: large $`A_s`$, $`\Omega_m`$,
lens biases $`b_1^{(i)}`$ and alignment amplitudes. The check evaluates
each point for cosmic shear, 2×2pt and 3×2pt, with NLA and with TATT.

<a name="native_integration_results"></a>

<!-- results: native_broad -->
**Table 5.** Maximum Δχ² at the 25 broad points: the MCMC and the
postprocessing settings of Table 3, each against the reference, and
the reference against the finer reference. The broad and the focused
point sets differ, so the maxima of this table and Table 4 must not be
compared row by row.

| Likelihood | MCMC vs<br>reference | Postprocessing vs<br>reference | Reference vs<br>finer reference |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 1.95 | 0.079 | 2.7×10⁻⁴ |
| Cosmic shear, TATT | 2.17 | 0.079 | 2.8×10⁻⁴ |
| 2×2pt, NLA | 0.73 | 4.6×10⁻⁵ | 9.9×10⁻¹³ |
| 2×2pt, TATT | 2.79 | 4.6×10⁻⁵ | 3.6×10⁻¹¹ |
| 3×2pt, NLA | 2.73 | 0.090 | 3.1×10⁻⁴ |
| 3×2pt, TATT | 3.84 | 0.090 | 3.1×10⁻⁴ |

The records give the $`\Delta\chi^2`$ at each broad point:

- the [selection record](figures/native_integration_selection.txt) and
  the [reference stability](figures/native_reference_stability.json);
- cosmic shear: [NLA](figures/native_integration_shear_nla.txt) ·
  [TATT](figures/native_integration_shear_tatt.txt);
- 2×2pt: [NLA](figures/native_integration_2x2pt_nla.txt) ·
  [TATT](figures/native_integration_2x2pt_tatt.txt);
- 3×2pt: [NLA](figures/native_integration_3x2pt_nla.txt) ·
  [TATT](figures/native_integration_3x2pt_tatt.txt).

### Finding the MCMC and postprocessing settings <a name="native_setting_scan"></a>

The scan orders the candidates by their number of integration nodes,
galaxy nodes first, and selects with the rule of the shared test units
README of Cosmolike Core, section "Test points and the selection rule".
The DES Y3 examples set nonzero magnification coefficients
(`DES_BMAG_1` to `DES_BMAG_5`), so every lens bin integrates over two
panels. At level 0 with unit multipliers, one multipole then reads the
power spectrum at 96 cosmic-shear nodes once, at 64 galaxy–galaxy
lensing nodes in each of the two panels of the five lens bins (640
reads) and at 128 clustering nodes in each panel (1280 reads). The
shared FAQ "Why do galaxy nodes cost more than shear nodes?" explains
the count.

<img src="figures/native_integration_candidates.png" width="900" alt="DES Y3: 20 native settings, worst broad-point errors, and runtime relative to level 7 with local multipliers of 2">

**Figure 1.** The 20 native settings: largest error at the 25 broad
points (upper panel) and change of the mean
CosmoLike time relative to level 7 with local multipliers of 2 (lower
panel). The candidates are drawn in the order the selection goes
through them, from the fewest Gauss–Legendre nodes to the most. The
gray band marks the setting selected for postprocessing.
[Selection record](figures/native_integration_selection.txt)

**How to read Figure 1 and Table 5.** The gray band of Figure 1 marks
the postprocessing setting: the first candidate of the scan order with
$`\Delta\chi^2 < 0.2`$ at every broad point of every likelihood. A
marker above the 0.2 line means that at least one broad point fails,
not that every point fails. Each distance is measured against the
reference of Table 3, with CAMB and the other likelihood settings
fixed. Table 5 gives the largest distance of the postprocessing setting
for each likelihood; its last column gives the distance of the
reference from the finer reference, which must stay far below
$`\Delta\chi^2 = 0.2`$ for the reference to count as converged.

The section
[CAMB and CosmoLike cost diagnostic](#accuracy_cost) tests these
settings together with the other numerical settings at one point, the
3×2pt broad point of the [N-random-models check](#nmodels_check) with
the largest MCMC distance. The MCMC settings pass at every focused
point, so a failure at this far-out point does not require raising
them.

### Running the native integration check <a name="native_integration_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the native integration check", with
`COCOA_PROJECT=des_y3`. The reference settings need far more memory
than the MCMC settings: check the memory before a long run (the
appendix section [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)).
The steps below redraw Figure 1.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The redraw
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Redraw Figure 1 from a saved selection table,
`native_integration_selection.txt`. The shared steps write it to
`chains/native_integration`; an end-to-end run writes it to
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures` (replace the
folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py \
  --redraw-native projects/des_y3/chains/native_integration
```

The command writes `native_integration_candidates.png` into the same
folder.

#### Per-observable multiplier test <a name="native_multiplier_test"></a>

Each observable has its own multiplier, `integration_accuracy_ss`,
`integration_accuracy_gs` or `integration_accuracy_gg`, which scales
its number of integration nodes on top of the global level. This test
checks that each key reaches the integral of its own observable and no
other, at the frozen 3×2pt point, and that the code notices a change.
In DES Y3, galaxy clustering uses the non-Limber FKEM method and
galaxy–galaxy lensing uses Limber by default, so a second case of the
test also turns FKEM on for galaxy–galaxy lensing; both check that the
multipliers reach the Limber integrals FKEM uses as inputs. The shared
test units README of Cosmolike Core, section "The per-observable
multiplier check", lists every assertion; run its commands with
`COCOA_PROJECT=des_y3`.

## Accuracy checks <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
section [Native integration accuracy](#native_integration_accuracy).
At the frozen fiducial, each reports the $`\Delta\chi^2`$ between the
prediction at the MCMC settings and the prediction after a change of
numerical settings; they change no project setting. There are two
kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all the settings of Table 6 together, for
  cosmic shear, 2×2pt and 3×2pt, each with NLA and with TATT, in the
  DES Y3 and in the DES Y1 configurations. The combined distance
  includes the cross terms between the changes of all settings.

The Cosmolike Core README, FAQ "Which accuracy settings are
available?", explains what each key of Table 6 refines, the CAMB keys
included.

<a name="accuracy_raised_settings"></a>

<!-- results: raised_settings -->
**Table 6.** Settings of the combined accuracy checks: the high
controls, raised from the MCMC settings of the baseline copies.

| Setting | MCMC value | Raised value |
| --- | :---: | :---: |
| `accuracyboost` (cosmolike) | 1 | 3 |
| `integration_accuracy` (cosmolike) | 0 | 10 |
| `internal_accuracyboost` (cosmolike) | 1 | 2 |
| `lmax` (cosmolike) | 50000 | 200000 |
| `kmax_boltzmann` (cosmolike) | 5 | 40 |
| `AccuracyBoost` (CAMB) | 1.05 | 2 |
| `k_per_logint` (CAMB) | 10 | 50 |
| `kmax` (CAMB) | 10 | 50 |

The key `internal_accuracyboost` sets the density of the convolution
grid of CFASTPT, the C code of the one-loop spectra, as a multiple of
its output grid. Every likelihood YAML of this project and the notebook
wrappers set it to the MCMC value of Table 6, which selects the exact
single-grid calculation: the two grids are the same grid, and no spline
moves the terms from one grid onto the other.

### CAMB and CosmoLike cost diagnostic <a name="accuracy_cost"></a>

The native integration check already chose the postprocessing
integration setting. The cost diagnostic finds which of the other
CosmoLike and CAMB settings must also be raised for postprocessing, and
at what cost, at one point: the 3×2pt broad point with the largest MCMC
distance in the N-random-models record. It scores every configuration
against the same fully refined prediction, with the same point, mask
and covariance. The shared test units README of Cosmolike Core, section
"The N-random-models check", explains this postprocessing search and
its timings; DES Y3 draws the result as Figure 2.

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="DES Y3 3×2pt broad point with the largest MCMC distance: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 13 measured configurations">

**Figure 2.** Prediction distances of the measured configurations at
the 3×2pt broad point with the largest MCMC distance (left), against
the high-controls reference with integration level 10 and local
multipliers ×4, checked against local ×8. The two cost panels have
different denominators: the CAMB + CosmoLike time, as a percentage
change from the full time of the ×4 reference (middle), and the
CosmoLike time, as a percentage change from the CosmoLike time of the
×4 reference (right).

**How to read Figure 2.** The rows give the MCMC setting, the
postprocessing setting of the native scan alone, each remaining
CosmoLike and CAMB control raised alone on top of it, and all of them
raised together. A configuration passes only when it stays below
$`\Delta\chi^2 = 0.2`$ against both references; its CAMB + CosmoLike
panel gives the price. The two cost panels are percentages of different
reference times, so they cannot be subtracted from each other. When no
raised control brings the postprocessing setting below
$`\Delta\chi^2 = 0.2`$, the remaining error at this point does not come
from the controls this diagnostic varies, and the broad points stay
report-only.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json)

### Running the accuracy checks <a name="accuracy_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the N-random-models check", parts "Run the quick
fiducial checks" and "Run the postprocessing search", with
`COCOA_PROJECT=des_y3`. The quick fiducial checks run the single-setting
scan, the combined checks of the DES Y3 and DES Y1 configurations and
the test of the accepted range of `integration_accuracy`. The
postprocessing search writes `chains/accuracy_cost_base/` and
`chains/accuracy_cost_refined/`; its last step prints the record as a
table. The steps below redraw Figure 2 instead.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The redraw
evaluates no model, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Redraw the measured panels of Figure 2 without
evaluating any models. After an end-to-end run, the folder is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/accuracy_diagnostic`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/des_y3/chains/accuracy_cost_refined
```

## The N-random-models check <a name="nmodels_check"></a>

The checks before this one each change one family of settings. This
check raises every setting of Table 6 at the same time and compares the
MCMC prediction of the 3×2pt example, which uses TATT, with that refined
prediction at many saved points, not only at the fiducial, so it measures the
combined numerical error across the region the chains sample. The
[focused points](#the_tests) must keep $`\Delta\chi^2 < 0.2`$; the broad
and held points at or above 0.2 are reported with their distances. The
combined comparison cannot tell which setting caused a discrepancy. The
Cosmolike Core README and the shared test units README of Cosmolike
Core, both in the section "The N-random-models check", explain the
check.

**Where the two predictions read their settings.**

- The MCMC prediction reads the baseline copy of the Evaluate YAML,
  [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml);
  in an end-to-end run, it reads the run's working copy. These are the
  MCMC values of Table 6 and the MCMC column of Table 3, with the CAMB
  settings of the appendix section
  [FAQ: Which CAMB settings do the checks use?](#camb_baseline).
- The refined prediction uses the raised settings of Table 6, set in
  [the project test settings](../cocoa_test_utils.py) and by the shared
  high-accuracy CAMB settings.

The run prints the settings each prediction resolved. The CAMB transfer
limits are a quick check: the requested and effective limits are 10 and
10 Mpc⁻¹ at the MCMC settings, and 50 and 120 Mpc⁻¹ at the refined
settings. The test also checks the resolved configurations, the input
coordinates, the archive hashes and the masked precision; if one of
them does not match, inspect the changed input.

### How the points are drawn <a name="nmodels_draw"></a>

The broad draws vary the cosmological parameters, the TATT alignment
parameters ($`A_1^1`$, $`A_1^2`$, $`A_2^1`$, $`A_2^2`$, $`b_{\rm TA}`$)
and the linear biases $`b_1^{(1)}, \dots, b_1^{(5)}`$ of the five lens
bins inside the priors of the 3×2pt example, its two external priors of
the section [Overview of the tests](#the_tests) included. The held
draws keep $`\Omega_m`$, $`A_s`$ and $`b_1^{(1)}, \dots, b_1^{(5)}`$ at
the evaluation point (the fiducial) and vary the other parameters. Both
keep the shear calibrations and the photo-z shifts at their fiducial
values, with $`w_0=-1`$ and $`w_a=0`$. The focused points are drawn
from a ΛCDM Fisher matrix at the same fiducial, with the two
dark-energy parameters fixed and every other sampled cosmology,
alignment, lens bias, photo-z and shear calibration parameter drawn
together. The point tables record each row's seed, and the loader
checks their checksums and every prior of the example. The integration
and emulator accuracy checks use their own sets of broad and focused
points.
[50 broad and held inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

### The N-random-models figure <a name="nmodels_figure"></a>

![Distances for 50 prior and 25 focused DES Y3 3×2pt predictions](accuracy_nmodels75_example2_seed137.png)

**Figure 3.** Distances of the 3×2pt MCMC predictions from the refined
predictions at the 50 broad and held points and the 25 focused points,
in the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes.

**How to read Figure 3.** The amplitude axis is the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens bins. The
overlaid contours are marginalized in $`\Omega_m`$ and $`10^9 A_s`$.
The intrinsic-alignment panel repeats the points over $`A_1^1`$ and
$`A_1^2`$. The $`\Delta\chi^2`$ color scale runs from $`10^{-3}`$ to
10, with arrows for values outside.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

### Measured N-random-models results <a name="nmodels_results"></a>

Figure 3 draws the distance of every point at the MCMC settings; the
record of all distances gives each point's group (broad, held or
focused) and its $`\Delta\chi^2`$. The section
[CAMB and CosmoLike cost diagnostic](#accuracy_cost) studies the broad
point with the largest MCMC distance. The focused native test (the
section [Cosmologies and nuisance parameters](#native_integration_points))
isolates the integration error at fixed CAMB.
[All 75 distances](accuracy_nmodels75_example2_seed137.txt) ·
[Focused vectors at MCMC settings](accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Running the N-random-models check <a name="nmodels_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the N-random-models check", Steps :one: and :two:,
with `COCOA_PROJECT=des_y3`. They compare the MCMC predictions with the
saved refined vectors and draw Figure 3 into the folder of
`COCOA_ACCURACY_NMODELS_FIGURES`. The steps below redraw Figure 3 from
its saved measurements.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The redraw
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Create the output folder.

```bash
mkdir -p projects/des_y3/chains/plot_nmodels
```

**Step :three:**: Redraw Figure 3 without running CAMB or CosmoLike.

```bash
python projects/des_y3/tests/generate_frozen_reference.py \
  --plot-nmodels example2 \
  --output projects/des_y3/chains/plot_nmodels/accuracy_nmodels75_example2.png
```

It reads the [75 scores](accuracy_nmodels75_example2_seed137.txt), the
two point tables, the frozen fiducial and the conditional ΛCDM contour.

# Accuracy requirement: ΛCDM vs w0wa <a name="lcdm_w0wa_accuracy"></a>

The section [The N-random-models check](#nmodels_check) measures the
full MCMC setting in ΛCDM: its example 2 fixes $`w_0=-1`$ and
$`w_a=0`$. The section
[Native integration accuracy](#native_integration_accuracy) uses w0wa
points but holds CAMB fixed. This check measures the full MCMC setting
of the w0wa MCMC examples, `mcmc/EXAMPLE_MCMC3.yaml` (cosmic shear)
and `mcmc/EXAMPLE_MCMC4.yaml` (3×2pt), with both dark-energy parameters
free. The w0wa Fisher region extends farther in $`\Omega_m`$ than the
ΛCDM region, so settings that are accurate in ΛCDM need not be accurate
in w0waCDM. The shared test units README of Cosmolike Core, section
"The w0waCDM checks", explains the method: its "limited N-random-models
check in w0waCDM" is the check of this section, and its "native
integration accuracy in w0waCDM" is the section
[CosmoLike integration for postprocessing](#cosmolike_postprocessing).

Figure 4 places 25 ΛCDM points and 25 w0wa points drawn near each
model's expected posterior (the focused sets); every point respects
the priors, parameter ranges and cuts of `mcmc/EXAMPLE_MCMC4.yaml`. The
gray region of Figure 4 shows the visible part of its independent
$`-2<w_0\leq-0.01`$ and $`-3\leq w_0+w_a<-0.4`$ ranges, and the points
obey the example's $`0.2<\Omega_m<0.475`$ prior. The ΛCDM region is a
point at $`(w_0,w_a)=(-1,0)`$ in its right panel.

The [saved w0wa Fisher reference](../fisher_reference/mcmc_w0wa/3x2pt/reference.json)
was computed with CAMB + HMCode2020 at the common ΛCDM fiducial
$`(\Omega_m,10^9A_s,w_0,w_a)=(0.3,2.1,-1,0)`$; its derivative steps
passed the convergence check. The
[25 saved focused coordinates](../fisher_reference/mcmc_w0wa/3x2pt/focused_25_joint.txt)
are drawn from the joint 95% Fisher region subject to the exact prior
of the example. Figure 4 plots the same rows.

![DES Y3 ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

**Figure 4.** The 25 ΛCDM and 25 w0wa focused points over each model's
Fisher ellipses.

The [full-setting comparison](test_w0wa_accuracy.py) scores, for each
likelihood, the focused points, which set the MCMC requirement, and the
broad points, which show where a finished chain may need more accurate
postprocessing. Every point is a **w0wa model**: "the ΛCDM numerical
setting" means the numerical controls of the baseline copy of the ΛCDM
example, applied to the same w0wa parameters.

The ladder of DES Y3 starts at the ΛCDM numerical setting (`base`) and
ends at the scoring reference `finer`; Table 7 lists the controls of
every row. The `high` row lowers the local multipliers,
`kmax_boltzmann` and the CAMB controls of `finer`. The
`reference_stability` field of each probe's `results.json` (linked
below Table 8) gives the distance between `high` and `finer` at the
focused points. It must stay far below $`\Delta\chi^2 = 0.2`$ for
`finer` to count as stable.

<!-- results: w0wa_controls -->
**Table 7.** Controls of the w0wa scan: the ΛCDM numerical setting
(`base`), the stricter candidates in ladder order, the stability
reference `high` and the scoring reference `finer`. The last two
columns apply to 3×2pt only (cosmic shear has no non-Limber terms), and
shear skips the two 3×2pt-only rows. The `base` early exits are the
values the project ships, the tests' selection (Table 14).

| Setting | Integration level (local ×) | `accuracy`<br>`boost` | `internal_`<br>`accuracyboost` | `kmax_`<br>`boltzmann` | `lmax` | CAMB<br>`AccuracyBoost`<br>`k_per_logint`<br>`kmax` | Non-Limber cap | Early exits gg/gs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0 (×1) | 1 | 1 | 5 | 50,000 | 1.05<br>10<br>10 | 225 | 0.001/0.0002 |
| `zero_early_exit` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 50,000 | 1.05<br>10<br>10 | 225 | off |
| `cap400` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 50,000 | 1.05<br>10<br>10 | 400 | off |
| `kmax10` | 0 (×1) | 1 | 1 | 10 | 50,000 | 1.05<br>10<br>10 | 400 | off |
| `camb2` | 0 (×1) | 1 | 1 | 10 | 50,000 | 2<br>50<br>50 | 400 | off |
| `high` | 10 (×1) | 3 | 2 | 40 | 200,000 | 2<br>50<br>50 | 400 | off |
| `finer` | 10 (×2) | 3 | 2 | 60 | 200,000 | 3<br>70<br>70 | 400 | off |

<!-- results: w0wa_selected -->
**Table 8.** The selected w0wa settings at the 25 focused and 25
broad points. The broad column gives the largest $`\Delta\chi^2`$
and, in parentheses, the number of the 25 broad points at or above
0.2.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 7.4×10⁻⁴ | 1,510 (8) |
| 3×2pt | the ΛCDM numerical setting | 0.016 | 192 (19) |

**How to read Table 8.** The scan goes through the rows of Table 7 in
order. The selected setting is `base` when it stays below
$`\Delta\chi^2 = 0.2`$ at every focused point, else the first stricter
candidate of the ladder that does. A stricter candidate can also
replace either as an affordable upgrade, under the rule of the shared
test units README of Cosmolike Core, section "The limited
N-random-models check in w0waCDM"; the `affordable` and `median_gain`
fields of the records give the affordable candidates and their median
gains.
[Cosmic shear scores](w0wa_accuracy/shear/results.json) ·
[3×2pt scores](w0wa_accuracy/3x2pt/results.json)

![DES Y3 ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

**Figure 5.** Distances of the ΛCDM and w0wa MCMC predictions from the
`finer` reference at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the postprocessing setting.

The planes and the $`\Delta\chi^2`$ color scale follow Figure 3 (the
section [The N-random-models figure](#nmodels_figure)).

## CosmoLike integration for postprocessing <a name="cosmolike_postprocessing"></a>

The scan of Table 7 raises CosmoLike and CAMB controls together. The
scan here isolates CosmoLike at the 25 broad w0wa points: CAMB keeps
the MCMC settings of the w0wa example in every candidate and in the
reference, and every candidate requests the same k range from CAMB. A
difference between two candidates therefore comes from CosmoLike
alone. The scan walks the candidates of the shared section "Native
integration accuracy in w0waCDM" in their fixed order and keeps the
first eligible candidate with $`\Delta\chi^2 < 0.2`$ at every broad
point. Table 9 lists its two references; the finer reference is
report-only and measures the stability of the reference.

**Table 9.** The references of the CosmoLike postprocessing
scan. The last three rows apply to 3×2pt only.

| Setting | Reference | Finer reference |
| --- | ---: | ---: |
| `integration_accuracy` | 7 | 7 |
| `integration_accuracy_ss` | 2 | 4 |
| `integration_accuracy_gs` | 2 | 4 |
| `integration_accuracy_gg` | 2 | 4 |
| `accuracyboost` | 3 | 3 |
| `internal_accuracyboost` | 2 | 2 |
| `lmax` | 200000 | 200000 |
| `lmax_nonlimber` | 800 | 800 |
| `nonlimber_tolerance_gg` | 0 (early exit off) | 0 (early exit off) |
| `nonlimber_tolerance_gs` | 0 (early exit off) | 0 (early exit off) |

<!-- results: cosmolike_postprocessing -->
**Table 10.** The CosmoLike controls at the 25 broad w0wa
points: the largest $`\Delta\chi^2`$, with the number of points at or
above 0.2 in parentheses, and the stability of the reference. An
integration setting is written as the four values
(`integration_accuracy`, `integration_accuracy_ss`,
`integration_accuracy_gs`, `integration_accuracy_gg`). A selected
setting keeps the MCMC `lmax_nonlimber` and early exits unless its cell
names a cap.

| Likelihood | MCMC setting:<br>largest $`\Delta\chi^2`$ | Selected setting | Selected setting:<br>largest $`\Delta\chi^2`$ | Reference vs finer:<br>largest $`\Delta\chi^2`$ |
| --- | ---: | --- | ---: | ---: |
| Cosmic shear | 1,508 (8) | `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and integration (7, 1, 1, 1) | 0.079 (0) | 0.073 |
| 3×2pt | 192 (19) | `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and integration (5, 1, 1, 1) | 0.10 (0) | 4.6×10⁻⁴ |

**How to read Table 10.** The number in parentheses counts the broad
points at or above 0.2. A selected setting with 0 passes at every
broad point; any other count means that no eligible candidate passes
and the scan printed a warning. The records list every candidate of
the scan order with the same two numbers, so they show which controls
carry the broad tail. The last column gives the distance of the
reference from the finer reference.
[Shear record](w0wa_accuracy/shear/cosmolike_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)

## Running the ΛCDM vs w0wa checks <a name="lcdm_w0wa_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the w0waCDM checks", with `COCOA_PROJECT=des_y3`. Its
part "Run the limited N-random-models check in w0waCDM" draws Figure 4,
scores the rows of Table 7 and draws Figure 5; its part "Run the native
integration check in w0waCDM" writes the records of Table 10. In the
end-to-end run, [score_w0wa_table1_post.py](score_w0wa_table1_post.py)
also scores the selected CosmoLike controls and the raised CAMB settings
together at the same points.

# The non-Limber checks <a name="nonlimber_checks"></a>

At low multipoles CosmoLike can replace the Limber approximation of
galaxy–galaxy lensing and galaxy clustering by a non-Limber
calculation, FKEM, which projects the linear part of the power spectrum
exactly and adds the rest in Limber. The shared test units README of
Cosmolike Core, section "The non-Limber checks", gives the equations
and the method of each test. In DES Y3 these checks decide where the
project keeps the non-Limber calculation for MCMC:

- galaxy clustering keeps it at low multipoles, because Limber moves
  the prediction far above the accuracy target $`\Delta\chi^2 < 0.2`$;
- galaxy–galaxy lensing uses Limber at every multipole, which stays
  below the target at every focused point.

Table 11 lists the non-Limber settings of the project. The
quadratic-bias study and the endpoint test run with their own
non-Limber settings. The shared test units README of Cosmolike Core
lists the settings of both checks in the sections "Low-rank
clustering" and "The radial endpoint", and names a few values by
role, such as "study cap"; Table 12 gives this project's value of
each.

<!-- results: nonlimber_defaults -->
**Table 11.** Non-Limber settings and their DES Y3 defaults.

| Observable | Setting | DES Y3 default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `1` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `1` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4` |

<!-- results: nonlimber_check_values -->
**Table 12.** This project's values of the settings that the shared
tables of the quadratic-bias study name by role, one row per value.

| Setting | Value |
| --- | :---: |
| study cap | `225` |
| example's cap | `225` |
| stability cap of the settings scan | `600` |
| reference cap of the settings scan | `800` |
| `integration_accuracy` of the Fisher stage | `4` |
| CAMB settings of the Fisher stage | those of the example |

At the frozen 3×2pt fiducial, the pytest checks compare the two
projections for one probe at a time:

- Galaxy–galaxy lensing (the default is Limber, `adopt_limber_gs: 1`):
  the distance between the Limber default and the non-Limber
  calculation must agree with the pinned record within 5%. In
  overlapping bins, intrinsic alignments couple the source shapes to
  the lens density.
- Galaxy clustering (the default is non-Limber, `adopt_limber_gg: 0`):
  the distance between the non-Limber default and Limber at every
  multipole must agree with its stored value within 5%.

The saved per-block measurements give the largest lens–source blocks
of galaxy–galaxy lensing and the distance of each lens bin changed
alone. Read the total before inspecting the bin contributions, which
omit the cross terms between bins.
[Saved per-block measurements](figures/nonlimber_projection_contributions_example2.json)

Away from the fiducial, the Limber check of the shared test units
README of Cosmolike Core, section "Limber at every multipole", scores
Limber at every multipole for one observable at a time, at the focused
points and at the broad and held points of the
[N-random-models check](#nmodels_check), and decides each switch for
MCMC and for postprocessing. The two records give, for each
observable, the largest distance, the points at or above 0.2 and the
decision. A TATT variant repeats the galaxy–galaxy lensing comparison
at the same points.
[MCMC decision](figures/nonlimber_limber_scan_focused.txt) ·
[Postprocessing decision](figures/nonlimber_limber_scan.txt) ·
[TATT variant](figures/galaxy_shear_limber_scan.json)

## Low-rank clustering <a name="nonlimber_lowrank"></a>

The low-rank engine factorizes the full galaxy power spectrum of each
lens bin with a truncated singular-value decomposition (SVD) and
projects every term exactly; FKEM projects only the linear part
exactly. The shared test units README of Cosmolike Core, section
"Low-rank clustering", explains both engines. The engine switch takes
the frozen 3×2pt NLA point from FKEM (`lmax_nonlimber: 225`) to rank-5
SVD (`nonlimber_lowrank_lmax: 150`), then back to FKEM.

**The quadratic-bias study.** The study frees the quadratic bias
$`b_2`$ independently in the five lens bins, with $`-3<b_2<3`$, and
keeps the linear-bias priors and amplitude cuts. At integration level
0, it compares FKEM with SVD ranks 5 and 16, all with the MCMC cap,
225, and both early exits off. Its broad and focused points vary the
sampled cosmology and nuisance parameters together; the focused points
come from its own Fisher matrix, around a fiducial with nonzero bias in
every bin, whose derivatives use CosmoLike's `accuracyboost: 2` and
`integration_accuracy: 4`.

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

**Figure 6.** Distances between the FKEM and rank-16 SVD clustering
engines, with five independent quadratic biases, at 25 broad and 25
focused points.

The contours in Figure 6 apply the priors and marginalize the other
parameters. The study passes when FKEM and rank-16 SVD stay below 0.2
at every focused point; the broad points are reported. The engine
distances record holds, for each pair of engines, the largest distance
at the focused and at the broad points and the number of points below
0.2. Agreement between the engines measures their consistency, not
their absolute accuracy.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias225/bias_comparison.json)

The end-to-end run repeats the engine comparison at two more matched
values of `lmax_nonlimber`, 600 and 800: the stability cap and the
reference cap of the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance). The
pass rule is the one of the MCMC cap. The run also gives the distance
of each engine at each cap from the same engine at cap 225, and
`bias_comparison_cap<cap>.png` draws Figure 6 for each cap. Where one
engine moves far from itself at cap 225 while the other stays close,
that engine carries the cap dependence at that point.

## Radial endpoint <a name="nonlimber_endpoint"></a>

The project sets the end of the non-Limber radial grid,
`nonlimber_zmax`, to the library default and minimum (Table 11). The
endpoint test checks that the endpoint behaves as a setting of its own
(the shared test units README of Cosmolike Core, section "The radial
endpoint"): it compares each prediction in a running process with one
from a new process, for both alignment models and both clustering
engines. Each invalid value must make the native code exit with an
error and print `must be finite and >= 4.0`; the notebook wrapper
rejects invalid values itself before applying the change.

## Running the non-Limber checks <a name="nonlimber_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the non-Limber checks", with `COCOA_PROJECT=des_y3`.
They run the fiducial projection checks, the engine switch, the
endpoint check, the quadratic-bias study (Figure 6, written into
`chains/nonlimber_bias_study/`), the radial grid density scan and the
transition checks of the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance). The
Limber check away from the fiducial runs with the commands of its
section "Running the Limber check", with the same value.

# The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Two criteria decide where a spectrum switches from FKEM to Limber:
`lmax_nonlimber`, written $`\ell_{\max,\rm NL}`$ in equations, and the
early exits, `nonlimber_tolerance_gg` (clustering) and
`nonlimber_tolerance_gs` (galaxy–galaxy lensing). An early exit can
move by one block of multipoles between two nearby parameter values and
put a step into a Fisher derivative. The shared test units README of
Cosmolike Core, section "The non-Limber to Limber transition", explains
both criteria. Three checks test them in DES Y3:

- **Stencil check.** The test uses the
  [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml), with
  $`w(a)=w_0+w_a(1-a)`$, at its fiducial $`w_0=-1`$, $`w_a=0`$. It
  evaluates a five-point stencil in $`w_0`$, $`w_a`$ and the linear bias
  $`b_5`$ of the highest lens bin (`DES_B1_5`), and takes the fourth
  difference of the predictions; an early-exit switch inside the
  stencil shows up there. The test passes when:
  - the noise estimate $`\sigma`$, the covariance-weighted norm of the
    fourth difference divided by $`\sqrt{70}`$, stays below 0.002 (the
    shared test units README of Cosmolike Core, section "Checking a
    Fisher figure of merit", defines it);
  - the rank-five SVD noise exceeds the FKEM noise by at most 40% at
    the same $`\ell_{\max,\rm NL}`$.
- **Settings scan** (`nonlimber_settings_scan.py`). Every row of
  `lmax_nonlimber` and early-exit tolerances is scored against
  `lmax_nonlimber: 800` with both exits off. The MCMC
  setting is chosen on the 25 focused points, the postprocessing setting
  on the 50 broad and held points. The scan also reports the distance
  between cap 600 and the cap-800 reference at every point; this
  stability comparison is report-only.
- **Joint refinement.** Integration level and cap are refined together,
  against level 7 with cap 400 and both exits off, at the 50 broad
  and held points and three boundary points near $`\Omega_m=0.475`$.

<!-- results: stencil_exits -->
**Table 13.** Stencil check: the noise estimate $`\sigma`$, the
covariance-weighted norm of the fourth difference divided by
$`\sqrt{70}`$, at integration level 0 with both exits off (bound
0.002). The first column gives the engine and $`\ell_{\max}`$, the
value of `lmax_nonlimber`; $`b_5`$ is the linear bias of lens bin 5
(`DES_B1_5`).
[Record](figures/nonlimber_stencil_level0.json)

| Engine, $`\ell_{\max}`$ | $`w_0`$ | $`w_a`$ | $`b_5`$ |
| --- | ---: | ---: | ---: |
| FKEM, 225 | 9.4×10⁻⁴ | 1.9×10⁻⁴ | 2.7×10⁻¹³ |

<!-- results: nonlimber_settings_scan -->
**Table 14.** Settings scan against the reference
(`lmax_nonlimber: 800`, both early exits off). Each row gives a
setting, the points it is scored at and its largest $`\Delta\chi^2`$.
A setting is $`\ell_{\max}`$, the value of `lmax_nonlimber`, and the
early-exit tolerances gg (clustering) and gs (galaxy–galaxy lensing).
For the broad and held points, the number in parentheses counts the
points at or above 0.2.
[MCMC selection](nonlimber_settings_scan_focused.txt) ·
[Broad comparison](figures/nonlimber_settings_scan.txt)

| Setting | Points | Max $`\Delta\chi^2`$ |
| --- | --- | ---: |
| MCMC: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 25 focused | 4.1×10⁻³ |
| MCMC: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 50 broad and held | 0.057 (0) |
| Post: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 50 broad and held | 0.057 (0) |
| $`\ell_{\max}=600`$, both exits off (stability) | 25 focused | 4.9×10⁻⁵ |
| $`\ell_{\max}=600`$, both exits off (stability) | 50 broad and held | 6.5×10⁻⁴ |

The project ships the MCMC early exits of the first row of Table 14
(`likelihood/combo_3x2pt.yaml`), the values the tests select. The
selection is measured on the DES Y3 configuration and covers every
3×2pt example, the DES Y1 `EXAMPLE_EVALUATE8.yaml` and its samplers
included.

**Table 15.** Joint refinement: maximum $`\Delta\chi^2`$.

| Setting, against level 7 at cap 400 | 50 broad | 3 boundary |
| --- | ---: | ---: |
| No committed joint-refinement record yet: the next end-to-end run writes it | – | – |

**How to read Tables 14 and 15.** The MCMC row must stay below
$`\Delta\chi^2 = 0.2`$ at every focused point. The postprocessing row
is the first setting of the scan order, at least as strict as the MCMC
one, that stays below that limit at every broad and held point; the
broad record names it. The stability rows give the distance of
$`\ell_{\max,\rm NL}=600`$ from the reference ($`\ell_{\max,\rm NL}=800`$),
which must stay far below 0.2 for the reference to count as converged.
Table 15 compares settings with the joint reference at the broad
points and at the boundary points; its rows separate the error of
`lmax_nonlimber` from that of the integration level.

## Running the tolerance checks <a name="nonlimber_tolerance_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the non-Limber checks", part "Run the transition
checks", with `COCOA_PROJECT=des_y3`: the settings scan (Table 14), the
joint refinement (Table 15) and the tests of the native setters of the
tolerances. The stencil check of Table 13 runs with the commands of its
section "Running the FoM checks", part "Run the stencil check".

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions (Table 17). Every [focused point](#the_tests)
must keep that distance below 0.2 for both probes; the broad points are
reported with their distances.

The driver, [compare_emulator_camb.py](../compare_emulator_camb.py),
compares a pure EMUL2 prediction with a CAMB prediction at the broad
and focused points of each probe, with the same $`H_0`$, HMCode2020
prescription, mask and survey precision. The shared test units README
of Cosmolike Core, section "Testing a hybrid emulator", explains the
comparison.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis box of the shared section and the emulator support cuts (the
parameter range in which the emulators were trained). Saved points and
plots keep the ranges recorded when they were made. A benchmark can
include the EMUL2 support priors of Table 16 in its `prior` block; the
two saved benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), include
only `emulator_omegabh2_cap`. The other sampled parameters keep the
project priors.

<!-- results: emul2_caps -->
**Table 16.** The EMUL2 support priors that the hybrid-emulator test
accepts in the `prior` block of a benchmark, and the bound each sets:
the joint baryon-density cap ($`h = H_0/100`$), then the one-parameter
caps, whose bounds the test adds to its box of allowed values. The test
refuses a prior of the same name with another expression.

| Prior | Bound |
| --- | --- |
| `emulator_omegabh2_cap` | $`\Omega_b h^2 < 0.035`$ |
| `emulator_ns_cap` | $`n_s \le 1.0625`$ |
| `emulator_w_cap` | $`w_0 \ge -1.35`$ |
| `emulator_w0pwa_cap` | $`w_0 + w_a \le -0.7`$ |

## Saved comparison figures <a name="emulator_figures"></a>

Both benchmarks use the MCMC settings of the examples (the appendix
section [FAQ: Which CAMB settings do the checks use?](#camb_baseline)
lists the CAMB ones), with the early-exit tolerances of each example.
Each row of Table 17 contains 25 draws: broad from the whole prior,
focused from the bounded Fisher sample near the fiducial.

<!-- results: emul2_distances -->
**Table 17.** Distance between the EMUL2 and CAMB predictions at the
same MCMC settings.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.057 | 268 | 17 | 21 |
| Shear, focused | 7.0×10⁻⁴ | 0.012 | 25 | 25 |
| 3×2pt, broad | 0.16 | 278 | 15 | 22 |
| 3×2pt, focused | 0.021 | 0.066 | 25 | 25 |

[Shear broad summary](figures/e5_shear/summary.txt) ·
[Shear focused summary](figures/e5_shear/local/summary.txt) ·
[3×2pt broad summary](figures/e5_3x2pt/summary.txt) ·
[3×2pt focused summary](figures/e5_3x2pt/local/summary.txt) ·
[Per-point distances](figures/e5_shear/distances.txt)

![DES Y3 cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Figure 7.** Distances between the EMUL2 and CAMB cosmic-shear
predictions at 25 broad and 25 focused points.

![DES Y3 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

**Figure 8.** Distances between the EMUL2 and CAMB full 3×2pt
predictions at 25 broad and 25 focused points.

The Fisher contours of Figures 7 and 8 marginalize the nuisance
parameters.

<!-- end hybrid-emulator figure -->

## Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The pytest version of the comparison lives in `test_emul2.py`; the
scripts, figures and run folders call this test E5. It reads the saved
`benchmark.yaml` for [cosmic shear](../fisher_reference/) or
[full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings, and contains the CAMB block of its
example, which the physics guard of the shared section checks.

The shear calibration uses 227 data rows that pass the mask and 20
parameters with derivatives. The full 3×2pt calibration uses 533 rows
and 30 parameters. Each uses its own precision matrix and nuisance
priors. For clustering, the bounded Fisher samples also apply the
amplitude–bias cut of the 3×2pt example (the section
[Overview of the tests](#the_tests)). The NLA calibration fixes the
TATT-only coefficients $`A_2^1`$, $`A_2^2`$ and $`b_{\rm TA}`$
(`DES_A2_1`, `DES_A2_2`, `DES_BTA_1`).

Each probe reads its own `prior_25_joint.txt` and
`focused_25_joint.txt`. The [shear
record](../fisher_reference/joint_points.json) and [3×2pt
record](../fisher_reference/3x2pt/joint_points.json) identify the broad
seeds and the rows of the bounded sample that each point came from.

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=des_y3`. The same section redraws a saved comparison.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark: the point tables `prior_25_joint.txt` and
`focused_25_joint.txt` and the record `reference.json`, in a folder
below `chains/`. It leaves `tests/fisher_reference/` unchanged, and the
end-to-end run does not run it. The shared test units README of
Cosmolike Core, section "Running the hybrid-emulator comparison", part
"Regenerate a saved Fisher calibration", gives the commands, with
`COCOA_PROJECT=des_y3`.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number. A derivative
subtracts nearby predictions, so it amplifies their numerical noise:
numerical steps that the likelihood tolerates can still bias a
derivative. The Fisher settings are therefore selected separately from
the MCMC settings: the Fisher setting is the first setting of the
ladder above the MCMC settings for which every more accurate setting
changes every estimated FoM by less than 1%. The shared test units
README of Cosmolike Core, section "Checking a Fisher figure of merit",
explains the three FoM targets, the noise model and this rule.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 19. The ladder of Table 19
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 18 compares the bold row
with the examples.

<!-- results: fisher_controls -->
**Table 18.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts. Cosmic shear has no galaxy clustering, so its non-Limber
early exits do not change its prediction. The rows after the
early-exit row list the settings that every row of the FoM ladder
(Table 19) keeps at the MCMC value. Mpc⁻¹: the unit of a wavenumber.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0.002, 0.01 | off (0, 0) |
| CosmoLike `lmax_nonlimber` | 225 | 225 |
| CosmoLike `integration_accuracy_ss` | 1 | 1 |
| CosmoLike `integration_accuracy_gs` | 1 | 1 |
| CosmoLike `integration_accuracy_gg` | 1 | 1 |
| CosmoLike `lmax` | 50000 | 50000 |
| CosmoLike `kmax_boltzmann` (Mpc⁻¹) | 5 | 5 |
| CAMB `kmax` (Mpc⁻¹) | 10 | 10 |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together (Table 18). It
also turns the non-Limber early exit off for every derivative: a switch
multipole that moves with the parameters puts steps into the
finite-difference derivatives
(the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off, and every row of the ladder keeps the settings that
Table 18 lists after the early-exit row.

The likelihood requests the matter power up to `accuracyboost` ×
`kmax_boltzmann`, and the larger of this request and the CAMB `kmax`,
the maximum transfer wavenumber, wins (the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline)).
Table 19 gives the resulting limit of each row.
[FoM driver](../check_fom_convergence.py)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks the three FoM targets of the shared section
separately.

<!-- results: fom_ladder -->
**Table 19.** The FoM ladder. The bold row is the Fisher setting. The
CAMB column gives `AccuracyBoost` / `k_per_logint`. The matter-power
column gives the largest wavenumber of the matter power: the larger of
`accuracyboost` × `kmax_boltzmann` and the CAMB `kmax`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three targets.

| CosmoLike `accuracyboost` | Integration level | CAMB | Matter power up to (Mpc⁻¹) | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | 10 | — | — |
| **2** | **4** | **2/50** | **10** | **0.30%** | **0.11%** |
| 3 | 5 | 3/75 | 15 | 0.082% | 3.7×10⁻³% |
| 4 | 6 | 4/100 | 20 | 9.5×10⁻³% | 2.8×10⁻³% |

**How to read Table 19.** The bold row is the selected Fisher setting
of both probes' records: the first row whose later rows change every
estimated FoM by less than 1% for each of the three targets; Table 18
lists its controls. A column here is the derivative of
the data vector with respect to
one parameter. The shear check refines nine of its 16 numerical
columns and computes four shear-calibration columns analytically.
The 3×2pt check refines nine of its 30 numerical columns. The check
does not constrain smooth shifts of the derivatives or the noise in the
columns it does not refine.

## Running the FoM checks <a name="fom_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the FoM checks", with `COCOA_PROJECT=des_y3`. They
reproduce the records of Table 19 and run the stencil check of
Table 13.

# Frozen regression and likelihood checks <a name="frozen_regression"></a>

These checks catch unintended changes to the predictions. The frozen
regression tests evaluate the cosmic-shear, 2×2pt and 3×2pt
configurations at fixed parameters and compare each χ² with the value
stored in `tests/frozen/` (the section
[Regression against a frozen snapshot](#test_snapshots)). The
likelihood check computes the 3×2pt χ² again with NumPy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

## Running the frozen regression and likelihood checks <a name="frozen_regression_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen regression and likelihood checks", with
`COCOA_PROJECT=des_y3`.

# The sector-ladder cache check <a name="cache_ladder"></a>

Between evaluations, CosmoLike reuses the internal tables whose input
parameters did not change, and a reuse bug returns a prediction that
belongs to an earlier parameter point. This check walks a ladder of
parameter changes, sector by sector, and requires every step to change
the prediction and the reversed ladder to reach the same final vector
bit for bit. The Cosmolike Core README explains the check in its
section "The sector-ladder cache check". In DES Y3 the ladder runs on
the two 3×2pt models of Table 20.

**Table 20.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

## Running the sector-ladder cache check <a name="cache_ladder_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The sector-ladder cache check", with `COCOA_PROJECT=des_y3`.

# Setting sequences <a name="setting_sequences"></a>

Interactive work, a notebook for example, changes settings on an
already initialized likelihood instead of restarting Python, and a
missed internal reset would then leave part of the prediction at the
old setting. This check requires bit-for-bit agreement with a clean
start for every supported change, and a clear refusal for every change
the loaded data layout cannot survive. The Cosmolike Core README
explains the shared mechanism in its section "Setting sequences".

The sequences start from the cosmic-shear example (four source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

## Running the setting sequences <a name="setting_sequences_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Setting sequences", with `COCOA_PROJECT=des_y3`. For example,
the source-bin sequence reports:

```text
step 2: 1000 entries, in-process == fresh
PASS step 2: exact equality, no numerical tolerance
step 3: 640 entries, in-process == fresh
PASS step 3: exact equality, no numerical tolerance
```

Here the number of source bins goes back from five to four.

# The photo-z convention checks <a name="photoz_conventions"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors. The analysis reads the source and lens redshift
distributions $`n(z)`$ from tabulated files, which do not state where
each tabulated value sits inside its bin or how to interpolate between
rows. This check changes one convention at a time at the frozen
cosmic-shear fiducial and measures how much each alternative moves the
prediction; Table 21 lists the conventions. The interpolation
alternatives sit far below the survey precision; only the half-bin
shift of the z-column reading matters. The Cosmolike Core README
explains the shared mechanism in its section "Photo-z convention
checks".

**Table 21.** Redshift-distribution conventions: the default and the
tested alternatives.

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
each alternative and the default again (Table 22).

<!-- results: photoz_conventions -->
**Table 22.** Fit χ² of the default convention and distance of each
alternative from it, at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | χ² = 1.2×10⁻⁴, the [frozen reference](../frozen/reference_chi2.json) |
| linear | Δχ² = 5.0×10⁻⁴ |
| Steffen | Δχ² = 2.6×10⁻⁵ |
| Z_MID | Δχ² = 0.36 |

[Saved measured values](figures/photoz_conventions_example1.json)

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

**Figure 9.** Change of the cosmic-shear prediction when the code
reads the z column of the n(z) files as sample points (`Z_MID`) instead
of left bin edges (`Z_LOW`).

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

**Figure 10.** Change of the cosmic-shear prediction with linear and
Steffen interpolation of n(z), against the cubic spline.

## Redshift-table state <a name="nz_cache_roundtrip"></a>

The round-trip check runs on synthetic redshift histograms, without
CAMB: changing one reading convention, reconstruction or interpolation
choice must update the sampled curves and their bin means, and
restoring it must recover the original values bit for bit.

## Running the photo-z convention checks <a name="photoz_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with `COCOA_PROJECT=des_y3`.
Its Step :three: draws Figures 9 and 10 into
`chains/generate_photoz_convention_figure/`. The steps below run only
the checks of the histogram-plus-Akima reconstruction (Akima: a local
cubic interpolation that limits overshoot), on uniform and irregular
redshift bins.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times; the step compares one thread with this count.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the histogram-plus-Akima reconstruction checks.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nz_cache_roundtrip.py::test_histogram_reader_refinement
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_histogram_reader_refinement[False-3]
  PASS uniform histogram: preparation factor 3, lookup refinements agree at rtol=atol=2e-13; requested thread limits 1 and 4 give exactly equal results
PASSED
...
============================== 6 passed in 0.10s ===============================
```

Its cases compare 2,001 evaluation points. Each pass line
gives the bin spacing and the preparation factor. A finer lookup table
must agree within relative and absolute tolerances of
$`2\times10^{-13}`$. Going from one OpenMP thread to the configured
thread count must give exactly equal arrays.

# Baryonic feedback checks <a name="baryon_checks"></a>

Baryonic feedback is the change of the small-scale matter power by gas
processes in halos, which the likelihood represents with optional
feedback models. These checks measure the numerical error of the MCMC
settings with each feedback model turned on, and they confirm that each
feedback prediction still equals its frozen value. The Cosmolike Core
README explains the shared mechanism in its section "Baryonic feedback:
accuracy and drift".

## Running the baryonic feedback checks <a name="baryon_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Baryonic feedback checks", with `COCOA_PROJECT=des_y3`.

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value
in the [reference scores](../frozen/reference_chi2.json). The
repeatability checks evaluate the same point on its own and again after
nine other evaluations, and compare the two scores. The distance
between the EMUL2 and CAMB predictions belongs to the section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

## Running the frozen emulator checks <a name="advisory_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen emulator checks", with `COCOA_PROJECT=des_y3`. The
same section says how to read a frozen-score result and a
repeatability result.

# Scale-cut diagnostics <a name="scale_cut_diagnostics"></a>

A scale cut removes the data points that depend on wavenumbers outside
the trusted range of the matter-power model, and choosing one requires
knowing which wavenumbers each observable responds to. These
diagnostics compute that response; they describe the sensitivity of the
measurement and remove no survey bins. The shared test units README of
Cosmolike Core, section "Scale-cut diagnostics", defines the responses
and the clustering cut.

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, the check computes the response of the shear
spectra $`C_\ell`$ and correlation functions $`\xi_\pm(\theta)`$ to
the matter power at each wavenumber.

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 11.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses; bottom: cumulative fraction of the
absolute response.

In the top panels of Figure 11, each curve is divided by its largest
absolute value over the plotted range; the cumulative fraction in the
lower panels runs from low to high wavenumber. The default grid has 497
logarithmically spaced wavenumbers plus the three wavenumbers of the
pytest checks ($`k`$ = 0.05, 0.2 and 1 $`h/\mathrm{Mpc}`$). Refining
from 252 to 500 total samples barely changes the interpolated signed
curves, so the grid has converged.

For source bins 1 and 2 at 54 arcmin,
modes up to $`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give most of the absolute
$`\xi_+`$ response and almost none of the $`\xi_-`$ response (Figure 11,
bottom).
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The UV-fraction cut splits the power spectrum of each lens bin at
$`k_{\rm max}/D(z)`$, with $`k_{\rm max}`$ the cut at $`z = 0`$, into
a low-wavenumber (IR) and a high-wavenumber (UV) part, and keeps
angular bins, from large angles down, until the UV fraction reaches 5%.
The test runs the cut with Limber, FKEM and low-rank SVD (the section
[The non-Limber checks](#nonlimber_checks) defines them).

**Which modes contribute to clustering at a nonzero quadratic bias?**
The test evaluates FKEM and rank-16 SVD at the fiducial of the
quadratic-bias study of the section
[Low-rank clustering](#nonlimber_lowrank). It sets `lmax_nonlimber` and
`nonlimber_lowrank_lmax` both to 250 and turns both early exits off
(the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance));
Figure 12 shows the result.

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber caps](figures/nonlimber_bias225/clustering_windows.png)

**Figure 12.** High-wavenumber (UV) fraction of the clustering power and
of the angular correlation in the third lens bin, for FKEM and rank-16
SVD with `lmax_nonlimber` and `nonlimber_lowrank_lmax` both set to 250.

For each cutoff $`k_{\rm cut}`$ (a value of $`k_{\rm max}`$ above: the cut
at $`z = 0`$ in $`h\,\mathrm{Mpc}^{-1}`$, applied at $`k_{\rm cut}/D(z)`$),
the native code splits the signal
into the IR and UV terms, and Figure 12 plots the fraction
$`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$ at 513 logarithmically spaced
cutoffs. The survey mask stays fixed.
[Arrays for all five lens bins](figures/nonlimber_bias225/clustering_windows.npz)

## Running the scale-cut diagnostics <a name="scale_cut_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", with `COCOA_PROJECT=des_y3`. Its
Steps :three: and :four: draw Figure 11. The steps below recompute
Figure 12.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Recompute the window curves and Figure 12 in a fresh
directory.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output projects/des_y3/chains/nonlimber_bias_study
```

**Step :three:**: Redraw from the saved arrays without evaluating a
model. After an end-to-end run, the study folder is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/nonlimber_bias225`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output projects/des_y3/chains/nonlimber_bias_study
```

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. Test NL1 predicts
cosmic shear and test NL2 the full 3×2pt data vector at the same ten
cosmologies, with gravity-only HMCode2020, with HMCode2020 and feedback
at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$, and with EE2, and scores each
HMCode prediction against the EE2 prediction on the selected mask. The
Cosmolike Core README, section "Nonlinear matter power from HMCode2020
and EuclidEmulator2", lists the three prescriptions. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback. Table 23 gives the median
and the range of each distance over the cosmologies, with the frozen
survey mask.

<!-- results: hmcode2020_vs_ee2 -->
**Table 23.** Distance of each HMCode2020 prediction from EE2 over ten
cosmologies.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 0.40 (0.013–1.07) | 0.68 (0.10–1.50) |
| 3×2pt | 3.99 (0.20–11.7) | 3.78 (0.52–11.0) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 13.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at ten cosmologies.
[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

## Running the HMCode2020 and EuclidEmulator2 comparison <a name="halofit_ee2_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "HMCode2020 and EuclidEmulator2", with `COCOA_PROJECT=des_y3`.
Its Step :three: redraws Figure 13; after an end-to-end run of DES Y3,
the two tables it reads are in
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures`.

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
The shared checks (the Cosmolike Core README, section "The CFASTPT vs FAST-PT sweep")
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

Test 15 runs the sweep on cosmic shear, test 16 on the 3×2pt likelihood
and test 17 on the 2×2pt likelihood. In test 16, the frozen
configuration fixes the one-loop bias amplitudes (`DES_B2_*`) at zero.
The sweep therefore scores only the intrinsic-alignment tables, on the
larger data vector. In test 17, the sweep scores the TATT tables
through galaxy–galaxy lensing alone.

`--mask` accepts two options:

- `frozen` (default): the scale-cut mask of the frozen snapshot
  (`data/3x2pt_baseline.mask`), which keeps 533 of the 900 data
  points;
- `ones`: keeps every point.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
entry of Table 24 is the largest prediction distance from CFASTPT over
those points, with the frozen mask. The refined calculation doubles
the two grid boosts of the Python FAST-PT block from 1 to 2:
`accuracyboost`, the density of its output table, and
`internal_accuracyboost`, the density of its convolution grid.

<!-- results: fastpt_grid_accuracy -->
**Table 24.** Largest distance from CFASTPT over 30 TATT points, at the
MCMC CAMB and CosmoLike settings, with the default and the refined
FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 3.1×10⁻⁵ | 2.4×10⁻⁵ |
| 3×2pt | 3.4×10⁻⁵ | 2.6×10⁻⁵ |
| 2×2pt | 3.5×10⁻⁶ | 3.8×10⁻⁶ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

**Figure 14.** CFASTPT against the default and the refined FAST-PT grids
at 30 TATT points, at the MCMC and at the raised numerical settings.

Table 24 lists the largest distance at the MCMC settings, with the
default and the refined FAST-PT grids; Figure 14 shows both the MCMC
and the raised numerical settings. The test requires every recorded
distance to stay below $`\Delta\chi^2 = 0.2`$. Figure 14 draws values recorded as zero at
$`5\times10^{-7}`$.

## Running the CFASTPT vs FASTPT comparison <a name="cfastpt_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare the two implementations at the default CAMB and
CosmoLike settings.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep
```

**Step :three:**: Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep --high=1
```

**Step :four:**: Redraw the committed comparison into
`chains/plot_fastpt_sweep/`. After an end-to-end run, the record is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/fastpt_grid_comparison.json`
(replace the first path in the command below).

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/des_y3/chains/plot_fastpt_sweep/fastpt_grid_comparison.png
```

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build, which constructs the
emulator once, caches its data, evaluates in parallel and interpolates
bilinearly instead of bicubically. The change of interpolation is why
the comparison checks the final shear prediction of that build against
the unmodified EE2 code. The README of the modified build,
`external_modules/code/euclidemu2/README.md`, section "Cocoa
modifications to EuclidEmulator2", has the details, and the Cosmolike
Core README, section "The EE2 modification tests", explains the tests.

In DES Y3, pytest runs the repeated-evaluation check (test 19): the
fiducial with EE2 evaluated on its own and again after nine other
cosmologies must give the same fit χ². The pytest comparison of the two
builds runs in the LSST Y1 project, because the EE2 code is the same in
every project; here the script mode `--ee2-benchmark` of
`test_matter_power.py` compares them on the DES Y3 inputs (Figure 15)
and requires the shear prediction distance to stay below
$`\Delta\chi^2 = 0.2`$ at every cosmology.

Cocoa returned identical boost arrays at 1, 4 and 5 OpenMP threads.
On the likelihood's grid of 111 redshifts by 1,500 wavenumbers, the
boost differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 15.** Ten shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.

In Figure 15, the color gives the shear prediction distance Δχ²,
computed after the projection with the survey covariance.

## Running the EE2 modification tests <a name="ee2_tests_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
comparison with the unmodified code times EE2 at its own thread counts.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the repeated-evaluation check with EE2.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py::TestEE2Race
```

**Step :three:**: Compare the Cocoa build with the unmodified EE2 code
in a new folder.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --ee2-benchmark projects/des_y3/chains/ee2_benchmark
```

**Step :four:**: Redraw without evaluating cosmologies, from the saved
vectors and record of Step :three:. After an end-to-end run, the folder
is `chains/data_vector_tests/JOB_ID/tests/data_vector/figures/ee2_modifications`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py --redraw-ee2 projects/des_y3/chains/ee2_benchmark
```

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

## :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins, four
  source bins (whose shapes are measured) and five lens bins (whose
  positions are counted).
- **Probes**: the two-point correlation functions of the data vector.
  $`\xi_\pm(\theta)`$ (cosmic shear) correlate the shapes of source
  galaxies in two source bins; $`\gamma_t(\theta)`$ (galaxy–galaxy
  lensing) is the tangential shear of source galaxies around lens
  galaxies; $`w(\theta)`$ (galaxy clustering) correlates the positions of
  lens galaxies.
- **Cosmic shear, 2×2pt, 3×2pt**: the likelihoods. Cosmic shear uses
  $`\xi_\pm`$; 2×2pt uses $`\gamma_t`$ and $`w(\theta)`$; 3×2pt uses all three.
- **Intrinsic alignments in DES Y3**: examples 1 to 4 use TATT and
  examples 5 to 8 NLA; the checks run both. The NLA amplitude and redshift
  index are `DES_A1_1` and `DES_A1_2` ($`A_1^1`$, $`A_1^2`$); TATT adds
  `DES_A2_1`, `DES_A2_2` and `DES_BTA_1` ($`A_2^1`$, $`A_2^2`$,
  $`b_{\rm TA}`$).

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2 and EMUL2; $`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
native; w0waCDM and CPL; and the FoM.

## :interrobang: FAQ: What does each test file do? <a name="test_files"></a>

**Table 25.** What each test file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race-condition check). |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings at focused and broad points; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| [test_w0wa_accuracy.py](test_w0wa_accuracy.py) | Score the full MCMC settings against a stable refined calculation at 25 focused and 25 broad w0wa points for shear and 3×2pt. |
| [score_w0wa_broad_baseline.py](score_w0wa_broad_baseline.py) | Score the ΛCDM MCMC settings on the same 25 broad w0wa points and compare them with the selected w0wa settings. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and check the EE2 race condition; as a script, compare the Cocoa EE2 build with the unmodified EE2 code. |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_scale_cut_diagnostics.py](test_scale_cut_diagnostics.py) | Compute the response of the shear spectra to each matter-power scale and check its cumulative fraction. |
| [test_nonlimber.py](test_nonlimber.py) | Split each clustering spectrum at a wavenumber cut and check the retained angular bins. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [nonlimber_limber_scan.py](nonlimber_limber_scan.py) | Compare Limber at every multipole with the non-Limber calculation, one observable at a time, at the focused and at the broad and held points; select `adopt_limber_gs` and `adopt_limber_gg`. |
| [galaxy_shear_limber_scan.py](galaxy_shear_limber_scan.py) | Repeat the galaxy–galaxy lensing Limber comparison with TATT at the same points. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_cache_transitions.py](test_cache_transitions.py) | Switch the angular binning, the baryon PCs or a FAST-PT table in one process; require the same prediction or a refusal that names the fix. |
| [test_emul2.py](test_emul2.py) | Check that no EMUL2 yaml can call CAMB and that the hybrid-emulator point tables hold 25 broad and 25 focused points inside the emulator box; run the frozen and hybrid emulator comparisons. |
| [test_fisher_noise.py](test_fisher_noise.py) | Check the shared Fisher-noise functions on a toy Fisher matrix. |

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is this project's SLURM example for
the University of Arizona (UofA) cluster: one node, 18 MPI ranks × 5
OpenMP threads, nine ranks per socket. It requests the `high_priority`
partition, `user_qos_timeifler` QoS and `timeifler` account; `sbatch`
options override them. Follow the shared test units README of
Cosmolike Core, FAQ "How do I run the data-vector tests on a cluster?",
with `COCOA_PROJECT=des_y3`, and check the memory with its estimate
step first. On a laptop, even one rank may not fit the finest settings
of the tests: run those steps on a cluster.

The shared FAQs "How do I move a run to a laptop?" and "How do I resume
a run or repeat a step?" cover the rest of a cluster run. The run
changes no yaml: its `recommended_settings.tsv` lists the settings the
run selected, and users copy them into their own yamls.

# Appendices about the settings and the stored inputs <a name="appendix_inputs"></a>

The shared test units README of Cosmolike Core, FAQ "What are the
stored references and receipts?", explains the reference store
`tests/data_vector/references/`, when a stored reference is reused and
how to force a recompute.

## :interrobang: FAQ: Which CAMB settings do the checks use? <a name="camb_baseline"></a>

The MCMC settings are the CAMB settings of the baseline copies of the
examples (`tests/baseline_yamls/EXAMPLE_EVALUATE1.yaml` for cosmic
shear, `tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml` for 3×2pt), equal
to the examples' pinned set and listed in Table 26.

The refined side of the accuracy and N-random-models checks raises
them to the CAMB values of Table 6 (the section
[Accuracy checks](#accuracy_checks)).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 26.** CAMB settings of the baseline copies of the examples (the MCMC settings).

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

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a><a name="refreeze"></a>

The shared checks (the Cosmolike Core README, section "Frozen references and the race check")
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a fully resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples. Table 27 lists the saved files.

**Table 27.** Saved files of the snapshot.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | DES Y3 cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_example7.py`, `frozen_config_example8.py`, `frozen_config_example8_2x2pt.py` | The DES Y1 configurations of the accuracy checks |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for the 50 broad and held points and the 25 focused points of the section [The N-random-models check](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2,7,8}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the six example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_des_y3.dataset`
(DES Y1: `frozen/data/tatt_des_y1.dataset`),
a synthetic data vector generated when the snapshot was made
(the Cosmolike Core README section
"Frozen references and the race check"
explains why).

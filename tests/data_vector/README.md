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
    2. [FAQ: What does each file do?](#test_files)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
20. [Appendices about the settings and the stored inputs](#appendix_inputs)
    1. [FAQ: Which CAMB settings do the checks use?](#camb_baseline)
    2. [FAQ: What does this project's snapshot hold?](#frozen_copy)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project,
and look for a few types of bugs. The same test code runs in several
CosmoLike projects. The shared test units README of Cosmolike Core,
section "Running a project's data-vector tests", sorts the tests into
four categories (numerical accuracy, emulators, general checks and
sensitivity to physics choices) and names the pages that explain the
shared checks once. This guide gives the DES Y3 survey facts,
settings, results and figures, and the commands that differ.

The accuracy checks score candidate settings at the fiducial point of
each example, at *focused points* drawn from a Fisher forecast, which
select the MCMC settings, and at *broad points* drawn from the priors,
which select the postprocessing (*post*) settings. The shared section
"Test points and the selection rule" defines the points and the rule.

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

The regression checks compare results with a saved snapshot of the
project, kept in `tests/frozen/`. The shared test units README of
Cosmolike Core, section "Frozen regression and likelihood checks",
gives the drift each check allows.

The basic regression checks of `test_examples.py` use three
configurations of the snapshot, each one fixed parameter point with the
likelihood and settings of a baseline example:

1. cosmic shear (`EXAMPLE_EVALUATE1.yaml`);
2. 3×2pt (`EXAMPLE_EVALUATE2.yaml`);
3. 2×2pt (the same 3×2pt example, evaluated with the 2×2pt likelihood).

Each configuration runs the frozen-reference check and the
race-condition (OpenMP threading) check, with NLA and with TATT. The
TATT variants set the parameters of Table 1, a weak TATT point: its
tidal amplitudes $`A_2`$ and $`b_{\rm TA}`$ are 0.05, so they check the
tidal second-order terms only weakly. The TATT rows of the
[native integration accuracy](#native_integration_accuracy) checks
start from that point too, so it stays unchanged.

The 3×2pt configuration also checks two additional points of the
snapshot, each in a process of its own:

- the strong TATT point ([record](../frozen/strong_tatt_example2.json)),
  the maximum a posteriori point of a DES Y6 cosmic-shear TATT chain,
  converted to the CosmoLike pivot redshift $`z = 0.62`$;
- the higher-order point ([record](../frozen/higher_order_example2.json)),
  with NLA, a nonzero quadratic bias $`b_2`$, magnification bias in the
  non-Limber galaxy–galaxy lensing, and point masses.

Each of the two checks passes when its $`\chi^2`$ stays within 0.2 of
the saved value and the [prediction distance](#accuracy_rule) of the
full data vector from its saved copy is below 0.2. The comments of
`tests/cocoa_test_utils.py` give the values of both points and the
pivot conversion. Table 2 gives the test numbers of each file, and the
appendix section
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
| `test_examples.py` | DES Y3 | 3×2pt, strong TATT point | - |
| `test_examples.py` | DES Y3 | 3×2pt, higher-order point | - |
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

The shared test units README of Cosmolike Core, section "Reading a
prediction comparison", gives the origin of the limit, the
model-validation rules of the DES Y3 methods paper, and why it is much
harder to keep at the broad points than near the fiducial.

# Running the tests <a name="run_tests"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the end-to-end tests", with `COCOA_PROJECT=des_y3`:
[run_end_to_end.sh](run_end_to_end.sh) runs every check of this guide
in a fixed order and writes all its results into one run folder. The
appendix section [FAQ: What does each file do?](#test_files) lists the
files of this folder that differ from the shared list. On a cluster,
the appendix section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy) submits
the run as one Slurm job.

**The order of the scripts.** The shared test units README of Cosmolike
Core, FAQ "What does the end-to-end run do?", describes the stages. In
DES Y3 they run these scripts:

- **Stage 0, checks**: the check of the baseline yamls
  (`check_frozen_inputs.py`), the shared unit tests and the w0wa
  replays of `test_w0wa_accuracy.py`.
- **Stage 1, samples** (the section
  [Cosmologies and nuisance parameters](#native_integration_points)):
  `fisher_region.py` and the replay check of the focused draws
  (`check_frozen_inputs.py`).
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
  (`test_accuracy.py`).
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
also computes the ΛCDM Fisher summaries of cosmic shear with both
alignment models and of 3×2pt with NLA; the N-random-models summary
covers 3×2pt with TATT. Each summary reads the run's working copy of its
example, `<run>/yamls/EXAMPLE_EVALUATE<N>.yaml`, and writes into
`survey_fisher/<label>/fom_summary/` of the run folder:

- `shear_tatt`: cosmic shear with TATT, example 1;
- `shear_nla`: cosmic shear with NLA, example 5;
- `3x2pt_nla`: 3×2pt with NLA, example 6.

The runner passes the working copy as an absolute path, because the
Fisher route reads a relative `--configuration` from the project folder,
not from the run folder. Examples 5 and 6 are w0wa examples with NLA;
`--lcdm` fixes $`w_0=-1`$ and $`w_a=0`$ in the Fisher calculation. The
ΛCDM selections never write the working copies of examples 5 and 6, so
example 5 keeps its `integration_accuracy: 1`.

The 2×2pt accuracy checks use their own mask and the 3×2pt
settings. Run the grid checks of stage 2 with the commands of the
shared test units README of Cosmolike Core, section "Running the grid
checks", with `COCOA_PROJECT=des_y3`.

**Resuming a run.** `--resume RUN_FOLDER` runs the unfinished steps
again (the shared FAQ "How do I resume a run or repeat a step?"). In
DES Y3 it also handles the outputs of interrupted steps and the
finished steps that read them:

- **Stage 1**, the Fisher summaries (`fisher_summary_nmodels`,
  `fisher_summary_emulator_*` and `fisher_summary_lcdm_*`):
  - `fisher_region.py` refuses an output folder that is not empty.
    Before an unfinished summary runs again, the runner moves its
    partial folder to `incomplete/<step>_<YYYYMMDDTHHMMSS>` in the run
    folder. Publishing never copies `incomplete/`.
  - A summary that wrote all its files but failed the 1% FoM limit (a
    `failed` verdict in `fisher/fom_accuracy.tsv`) is a failed test, not
    a partial folder. The run warns and goes on, and a resume keeps the
    folder and does not compute it again. The step stays unfinished, so
    the run ends with status 1. To compute it again, first move its
    folder out of the run folder. [publish_run.sh](publish_run.sh)
    refuses the run until `--accept-failed STEP` names that step.
  - Inside a run, `fisher_region.py --install` still writes such a
    failed E5 or N-models summary into the run's copy of `tests/`, which
    the later steps read. Run by hand, outside a test run, it exits with
    the failed status and writes nothing into `tests/`.
- **Stage 2**: a finished copy or plot step runs again when a scan it
  reads is unfinished. For example, an unfinished `integration_scan`
  makes `integration_install` run again, and an unfinished
  `grid_broad_*` step makes `grid_install` and `grid_plot` run again.
  The non-Limber, Limber and bias-study install steps follow the same
  rule.
- **Stage 3**: the HMCode2020 versus EE2 figure (`nonlinear_figure`) is
  drawn again when the pytest step that writes its tables
  (`fiducial_pytest`) is unfinished.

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
only these integrations.

The key `integration_accuracy` sets the global integration level, and
one key per observable multiplies its node count: `integration_accuracy_ss`
(cosmic shear), `integration_accuracy_gs` (galaxy–galaxy lensing) and
`integration_accuracy_gg` (galaxy clustering). Larger values add
Gauss–Legendre nodes: the integrals become more accurate and slower.
The shared test units README of Cosmolike Core, section "Native
integration accuracy", explains the node counts.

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

The NLA and TATT families of each probe use separate draws, saved in
the same file.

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

The scan walks the candidates in the order of the shared test units
README of Cosmolike Core, section "Native integration accuracy", and
selects with its rule. The MCMC setting is the first candidate with
$`\Delta\chi^2 < 0.2`$ at every focused point (Table 4); the
postprocessing setting is the first candidate, at least as strict as
the MCMC one key by key, with $`\Delta\chi^2 < 0.2`$ at every broad
point of every likelihood (Table 5).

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

**How to read Figure 1.** The gray band marks the postprocessing
setting. A marker above the 0.2 line means that at least one broad
point fails, not that every point fails. Each distance is measured
against the reference of Table 3, with CAMB and the other likelihood
settings fixed.

The section
[CAMB and CosmoLike cost diagnostic](#accuracy_cost) tests these
settings together with the other numerical settings at one point, the
3×2pt broad point of the [N-random-models check](#nmodels_check) with
the largest MCMC distance. A failure at this far-out point does not
require raising the MCMC settings, which Table 4 checks at the focused
points.

### Running the native integration check <a name="native_integration_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the native integration check", with
`COCOA_PROJECT=des_y3`; its Step :five: redraws Figure 1 from a saved
selection table. The reference settings need far more memory than the
MCMC settings: check the memory before a long run (the appendix section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)).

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

In the combined checks, the raised prediction also extends the
non-Limber radial grid to `nonlimber_zmax: 4.5`, because the shifted
DES Y1 source distributions reach $`z = 4.04`$, above the shipped
endpoint 4. The MCMC predictions, the single-setting scan and the
N-random-models check keep the shipped value.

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

Every likelihood YAML of this project and the notebook wrappers set
`internal_accuracyboost` to the MCMC value of Table 6, the single-grid
FAST-PT calculation of the shared test units README of Cosmolike Core,
section "Grid checks".

### CAMB and CosmoLike cost diagnostic <a name="accuracy_cost"></a>

The cost diagnostic is the postprocessing search of the shared test
units README of Cosmolike Core, section "The N-random-models check": at
the 3×2pt broad point with the largest MCMC distance, it finds which
CosmoLike and CAMB settings must be raised on top of the postprocessing
integration setting, and at what cost. DES Y3 draws the result as
Figure 2.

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
panel gives the price.

The two cost panels are percentages of different reference times, so
they cannot be subtracted from each other. When no raised control brings
the postprocessing setting below $`\Delta\chi^2 = 0.2`$, the remaining
error at this point does not come from the controls this diagnostic
varies, and the broad points stay report-only.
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

This check raises every setting of Table 6 at the same time and
compares the MCMC prediction of the 3×2pt example, which uses TATT,
with that refined prediction at the [focused points](#the_tests), which
must keep $`\Delta\chi^2 < 0.2`$, and at the broad and held points,
which are reported. The Cosmolike Core README and the shared test units
README of Cosmolike Core, both in the section "The N-random-models
check", explain the check.

In an end-to-end run, a failed check does not stop the run. The test
writes Figure 3, its distances and the focused MCMC vectors before it
applies the focused limit. The `nmodels` step then only warns, the later
stages run, and the run ends with status 1.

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
limits are a quick check: the effective limit is the larger of
`accuracyboost` × `kmax_boltzmann` and the CAMB `kmax`, with the MCMC
or the raised values of Table 6. The test also checks the resolved
configurations, the input coordinates, the archive hashes and the
masked precision; if one of them does not match, inspect the changed
input.

### How the points are drawn <a name="nmodels_draw"></a>

The broad draws vary the cosmological parameters, the TATT alignment
parameters ($`A_1^1`$, $`A_1^2`$, $`A_2^1`$, $`A_2^2`$, $`b_{\rm TA}`$)
and the linear biases $`b_1^{(1)}, \dots, b_1^{(5)}`$ of the five lens
bins inside the priors of the 3×2pt example, its two external priors of
the section [Overview of the tests](#the_tests) included. The held
draws keep $`\Omega_m`$, $`A_s`$ and $`b_1^{(1)}, \dots, b_1^{(5)}`$ at
the evaluation point (the fiducial) and vary the other parameters. Both
keep the shear calibrations and the photo-z shifts at their fiducial
values, with $`w_0=-1`$ and $`w_a=0`$.

The focused points are drawn from a ΛCDM Fisher matrix at the same
fiducial, with the two dark-energy parameters fixed and every other
sampled cosmology, alignment, lens bias, photo-z and shear calibration
parameter drawn together.

The point tables record each row's seed, and the loader checks their
checksums and every prior of the example. The integration and emulator
accuracy checks use their own sets of broad and focused points.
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

The refined focused archive is a historical record. It was computed from
an earlier 30-parameter focused point table that still varied
$`w_0`$ and $`w_0+w_a`$ (the sampled `w` and `w0pwa`), so its recorded
point-table checksum differs from the
current 28-parameter table above. The focused vectors at MCMC settings
come from the current table.

### Running the N-random-models check <a name="nmodels_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the N-random-models check", Steps :one: and :two:,
with `COCOA_PROJECT=des_y3`. They compare the MCMC predictions with the
saved refined vectors and draw Figure 3 into the folder of
`COCOA_ACCURACY_NMODELS_FIGURES`. The steps below redraw Figure 3 from
its saved measurements.

Rerunning the comparison and reading the saved files are different tasks:

- **Reading the saved files or redrawing Figure 3** (the steps below)
  needs only the committed files.
- **Rerunning the comparison with pytest** needs reference banks that
  match the current point tables. The loader compares each table's
  checksum with the one the archive records. The committed archives in
  `tests/frozen/` (`nmodels_example2.npz` and
  `nmodels_focused_example2.npz`) record earlier tables, so a direct run
  with them refuses both banks before it evaluates any prediction.
- **The project driver**
  [`run_numerical_accuracy.sh`](run_numerical_accuracy.sh) rebuilds both
  reference banks in its run folder first (Stage 4, steps
  `nmodels_frozen_broad` and `nmodels_frozen`) and then runs the check.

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
python projects/des_y3/tests/data_vector/plot_nmodels_accuracy.py \
  --example example2 \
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
free.

The shared test units README of Cosmolike Core, section "The w0waCDM
checks", explains the method. Its section "The limited N-random-models
check in w0waCDM" is the check of this section, and its section "Native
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

The ladder of the [full-setting comparison](test_w0wa_accuracy.py)
starts at the ΛCDM numerical setting (`base`) and
ends at the scoring reference `finer`; Table 7 lists the controls of
every row. The `high` row lowers the local multipliers,
`kmax_boltzmann` and the CAMB controls of `finer`. The
`reference_stability` field of each probe's `results.json` (linked
below Table 8) gives the distance between `high` and `finer` at the
focused points.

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
order and selects with the rule of the shared test units README of
Cosmolike Core, section "The limited N-random-models check in
w0waCDM", affordable upgrades included; the `affordable` and
`median_gain` fields of the records give the affordable candidates and
their median gains.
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

The scan of Table 7 raises CosmoLike and CAMB controls together; the
scan here isolates CosmoLike at the 25 broad w0wa points. It walks the
candidates of the shared test units README of Cosmolike Core, section
"Native integration accuracy in w0waCDM", in their fixed order and
selects with its rule. Table 9 lists its two references; the finer
reference is report-only.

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

**How to read Table 10.** A selected setting with 0 in parentheses
passes at every broad point; any other count means that no eligible
candidate passes and the scan printed a warning. The records list every
candidate of the scan order with the same two numbers, so they show
which controls carry the broad tail.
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
galaxy–galaxy lensing, galaxy clustering and cosmic shear by a
non-Limber calculation, FKEM, which projects the linear part of the
power spectrum exactly and adds the rest in Limber. The shared test
units README of Cosmolike Core, section "The non-Limber checks", gives
the equations and the method of each test.

In DES Y3, galaxy clustering keeps the non-Limber calculation at low
multipoles (Table 11). Galaxy–galaxy lensing (Table 11) and cosmic
shear use Limber at every multipole. For cosmic shear, every likelihood
yaml sets `adopt_limber_ss: 1`, and no example changes it. The Limber
records below give the distances behind these choices.

Table 11 lists the non-Limber settings of the project. The
quadratic-bias study and the endpoint test run with their own
non-Limber settings. The shared test units README of Cosmolike Core
lists the settings of both checks in the sections "Low-rank
clustering" and "The radial endpoint", and names a few values by
role, such as "study cap"; Table 12 gives this project's value of
each.

<!-- results: nonlimber_defaults -->
**Table 11.** Non-Limber settings and their DES Y3 defaults. A larger
`lmax_nonlimber` or `nonlimber_accuracyboost` is more accurate.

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
| example's value of `nonlimber_accuracyboost` | `1` |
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
README of Cosmolike Core, section "Limber at every multipole", decides
each switch for MCMC and for postprocessing at the focused, broad and
held points of the [N-random-models check](#nmodels_check). The two
records give, for each observable, the largest distance, the points at
or above 0.2 and the decision. For cosmic shear, the MCMC decision
keeps Limber (`adopt_limber_ss: 1`), the value the likelihood yamls
ship. A TATT variant,
`galaxy_shear_limber_scan.py`, repeats the galaxy–galaxy lensing
comparison at the same points.
[MCMC decision](figures/nonlimber_limber_scan_focused.txt) ·
[Postprocessing decision](figures/nonlimber_limber_scan.txt) ·
[TATT variant](figures/galaxy_shear_limber_scan.json)

## Low-rank clustering <a name="nonlimber_lowrank"></a>

The low-rank engine factorizes the full galaxy power spectrum of each
lens bin with a truncated singular-value decomposition (SVD); the
shared test units README of Cosmolike Core, section "Low-rank
clustering", explains it and FKEM. The engine switch takes the frozen
3×2pt NLA point from FKEM, at the cap of Table 11, to rank-5 SVD with
the `nonlimber_lowrank_lmax` of the likelihood yaml, then back to
FKEM.

**The quadratic-bias study.** The study of the shared section frees
the quadratic bias $`b_2`$ independently in the five lens bins, with
$`-3<b_2<3`$, and compares FKEM with SVD ranks 5 and 16 at the study
cap of Table 12, which also gives the settings of its Fisher stage.

The study computes cosmic shear with FKEM (`adopt_limber_ss: 0`), unlike
the likelihoods of this project, which use Limber shear. A comparison of
two engines at one cap leaves cosmic shear and galaxy–galaxy lensing
exactly unchanged, so only clustering enters it. A comparison of two caps
can also change cosmic shear and galaxy–galaxy lensing, and its distance
uses the full survey precision.

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

**Figure 6.** Distances between the FKEM and rank-16 SVD clustering
engines, with five independent quadratic biases, at 25 broad and 25
focused points.

The contours in Figure 6 apply the priors and marginalize the other
parameters. The engine distances record holds, for each pair of
engines, the largest distance at the focused and at the broad points
and the number of points below 0.2.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias225/bias_comparison.json)

The end-to-end run repeats the comparison at the stability and
reference caps of Table 12, those of the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance), and
`bias_comparison_cap<cap>.png` draws Figure 6 for each cap. Where one
engine moves far from itself at the study cap while the other stays
close, that engine carries the cap dependence at that point.

## Radial endpoint <a name="nonlimber_endpoint"></a>

The project sets the end of the non-Limber radial grid,
`nonlimber_zmax`, to the library default and minimum (Table 11). The
endpoint test of the shared test units README of Cosmolike Core,
section "The radial endpoint", runs its sequences for both alignment
models and both clustering engines. Each invalid value must make the
native code exit with an error and print `must be finite and >= 4.0`;
the notebook wrapper rejects invalid values itself before applying the
change.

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

The shared test units README of Cosmolike Core, section "The
non-Limber to Limber transition", explains the two criteria that decide
where a spectrum switches from FKEM to Limber: `lmax_nonlimber`,
written $`\ell_{\max,\rm NL}`$ in equations, and the early exits,
`nonlimber_tolerance_gg` (clustering) and `nonlimber_tolerance_gs`
(galaxy–galaxy lensing). The cosmic-shear early exit,
`nonlimber_tolerance_ss`, acts only on FKEM shear
(`adopt_limber_ss: 0`), so it does not change the Limber shear of the
DES Y3 examples.

Three checks test `lmax_nonlimber` and the galaxy early exits in
DES Y3:

- **Stencil check.** The test uses the
  [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml), with
  $`w(a)=w_0+w_a(1-a)`$, at its fiducial $`w_0=-1`$, $`w_a=0`$. It
  evaluates a five-point stencil in $`w_0`$, $`w_a`$ and the linear bias
  $`b_5`$ of the highest lens bin (`DES_B1_5`), and takes the fourth
  difference of the predictions (the shared test units README of
  Cosmolike Core, section "Checking a Fisher figure of merit"). The
  test passes when:
  - its noise estimate $`\sigma`$ stays below 0.002;
  - the rank-five SVD noise exceeds the FKEM noise by at most 40% at
    the same $`\ell_{\max,\rm NL}`$.
- **Settings scan** (`nonlimber_settings_scan.py`). Every row of
  `lmax_nonlimber` and early-exit tolerances is scored against the
  reference cap of Table 12 with both exits off. The MCMC
  setting is chosen on the 25 focused points, the postprocessing setting
  on the 50 broad and held points. The scan also reports the distance
  between the stability cap and the reference cap of Table 12 at every
  point; this stability comparison is report-only.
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

**How to read Tables 14 and 15.** The rows of Table 14 follow the
selection rule of the shared section; the broad record names the
postprocessing row, and the stability rows check that the reference
has converged. Table 15 compares settings with the joint reference at
the broad points and at the boundary points; its rows separate the
error of `lmax_nonlimber` from that of the integration level.

## Running the tolerance checks <a name="nonlimber_tolerance_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the non-Limber checks", part "Run the transition
checks", with `COCOA_PROJECT=des_y3`: the settings scan (Table 14), the
joint refinement (Table 15) and the tests of the native setters of the
tolerances. The stencil check of Table 13 runs with the commands of its
section "Running the FoM checks", part "Run the stencil check".

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood. The
driver, [compare_emulator_camb.py](../compare_emulator_camb.py),
evaluates EMUL2 and CAMB at the same saved broad and focused points of
each probe and reports the distance $`\Delta\chi^2`$ between the two
predictions (Table 17). Every [focused point](#the_tests) must keep
that distance below 0.2 for both probes; the broad points are reported
with their distances. The shared test units README of Cosmolike Core,
section "Testing a hybrid emulator", explains the comparison.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

The shared section "Testing a hybrid emulator" gives the bounds that
every comparison applies. A benchmark can include the EMUL2 support
priors of Table 16 in its `prior` block; the two saved benchmarks,
shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), include
only `emulator_omegabh2_cap`.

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

The shared section "Testing a hybrid emulator" describes the saved
benchmarks, `benchmark.yaml` for [cosmic shear](../fisher_reference/)
and [full 3×2pt](../fisher_reference/3x2pt/), and the physics guard
that checks their CAMB blocks. The pytest version of the comparison
lives in `test_emul2.py`; the scripts, figures and run folders call
this test E5.

The shear calibration uses 227 data rows that pass the mask and 20
parameters with derivatives. The full 3×2pt calibration uses 533 rows
and 30 parameters; its bounded Fisher samples apply the amplitude–bias
cut of the [Overview of the tests](#the_tests). The NLA calibration
fixes the TATT-only coefficients $`A_2^1`$, $`A_2^2`$ and
$`b_{\rm TA}`$ (`DES_A2_1`, `DES_A2_2`, `DES_BTA_1`).

[Shear point record](../fisher_reference/joint_points.json) ·
[3×2pt point record](../fisher_reference/3x2pt/joint_points.json) ·
[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=des_y3`. The same section redraws a saved comparison.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

The shared test units README of Cosmolike Core, section "Running the
hybrid-emulator comparison", part "Regenerate a saved Fisher
calibration", prepares a new contour calibration of one benchmark below
`chains/`; run its commands with `COCOA_PROJECT=des_y3`.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number. A derivative
amplifies the numerical noise of the predictions it subtracts, so the
Fisher settings are selected separately from the MCMC settings. The
shared test units README of Cosmolike Core, section "Checking a Fisher
figure of merit", explains the FoM targets, the noise model, the
selection rule and why every derivative turns the non-Limber early
exits off.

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
setting raises the CosmoLike and CAMB settings together and turns the
non-Limber early exits off for every derivative (Table 18; the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)). The
first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB, and every row keeps the settings that
Table 18 lists after the early-exit row. Table 19 gives the largest
wavenumber of the matter power of each row.
[FoM driver](../check_fom_convergence.py)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

<!-- results: fom_ladder -->
**Table 19.** The FoM ladder. The bold row is the Fisher setting. The
CAMB column gives `AccuracyBoost` / `k_per_logint`. The matter-power
column gives the largest wavenumber of the matter power: the larger of
`accuracyboost` × `kmax_boltzmann` and the CAMB `kmax`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three targets.

| CosmoLike `accuracyboost` | Integration level | CAMB | Matter power up to (Mpc⁻¹) | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | 10 | – | – |
| **2** | **4** | **2/50** | **10** | **0.30%** | **0.11%** |
| 3 | 5 | 3/75 | 15 | 0.082% | 3.7×10⁻³% |
| 4 | 6 | 4/100 | 20 | 9.5×10⁻³% | 2.8×10⁻³% |

**How to read Table 19.** The bold row is the
`# selected Fisher setting` of both probes' records; Table 18 lists its
controls. Each refined row recomputes only some derivative columns (the
shared section "Checking a Fisher figure of merit"). The records list
the columns each probe refines (`Measured`) and those it keeps from the
baseline (`Omitted`):
[cosmic shear](../fisher_reference/forecast_shear/fisher/refined_accuracy/selected_noise_definition.txt) ·
[3×2pt](../fisher_reference/forecast_3x2pt/fisher/refined_accuracy/selected_noise_definition.txt).
The shear check computes the shear-calibration columns analytically.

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
broadband colors. This check changes one reading convention of the
tabulated redshift distributions $`n(z)`$ at a time, at the frozen
cosmic-shear fiducial, and measures how much each alternative moves the
prediction; Table 21 lists the conventions. The shared test units
README of Cosmolike Core, section "The photo-z convention checks",
explains the conventions and the check.

**Table 21.** Redshift-distribution conventions: the default and the
tested alternatives.

| Setting | DES Y3 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

Table 22 gives the distance of each alternative from the default.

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

The round-trip check of the redshift tables runs on synthetic
histograms, without CAMB (the shared section "The photo-z convention
checks"). DES Y3 adds checks of the histogram-plus-Akima
reconstruction (Akima: a local cubic interpolation that limits
overshoot), on uniform and irregular redshift bins.

## Running the photo-z convention checks <a name="photoz_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with `COCOA_PROJECT=des_y3`.
Its Step :three: draws Figures 9 and 10, and its Step :five: runs the
histogram-plus-Akima reconstruction checks alone.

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

These diagnostics compute which wavenumbers of the matter power each
observable responds to, the information that choosing a scale cut
needs; they remove no survey bins. The shared test units README of
Cosmolike Core, section "Scale-cut diagnostics", defines the responses
and the clustering cut.

**Which matter-power scales contribute to shear?** Figure 11 shows the
response of the shear spectra $`C_\ell`$ and correlation functions
$`\xi_\pm(\theta)`$ to the matter power at each wavenumber, at the
frozen TATT cosmic-shear fiducial.

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 11.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses, each divided by its largest absolute
value over the plotted range; bottom: cumulative fraction of the
absolute response, from low to high wavenumber.

Refining the wavenumber grid of the shared section from 252 to 500
total samples barely changes the interpolated signed curves, so the
default grid has converged.

For source bins 1 and 2 at 54 arcmin,
modes up to $`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give most of the absolute
$`\xi_+`$ response and almost none of the $`\xi_-`$ response (Figure 11,
bottom).
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The shared section "Scale-cut diagnostics" defines the UV-fraction cut
of clustering, which the test runs with Limber, FKEM and low-rank SVD
(the section [The non-Limber checks](#nonlimber_checks) defines them).

**Which modes contribute to clustering at a nonzero quadratic bias?**
Figure 12 shows the UV fraction of FKEM and rank-16 SVD at the fiducial
of the quadratic-bias study of the section
[Low-rank clustering](#nonlimber_lowrank), with `lmax_nonlimber` and
`nonlimber_lowrank_lmax` both at the study cap of Table 12 and both
early exits off (the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)).

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber caps](figures/nonlimber_bias225/clustering_windows.png)

**Figure 12.** High-wavenumber (UV) fraction of the clustering power and
of the angular correlation in the third lens bin, for FKEM and rank-16
SVD with `lmax_nonlimber` and `nonlimber_lowrank_lmax` both at the
study cap.

[Arrays for all five lens bins](figures/nonlimber_bias225/clustering_windows.npz)

## Running the scale-cut diagnostics <a name="scale_cut_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", with `COCOA_PROJECT=des_y3`. Its
Steps :three: and :four: draw Figure 11, and its Steps :six: and
:seven: recompute and redraw Figure 12.

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. The shared test
units README of Cosmolike Core, section "HMCode2020 and
EuclidEmulator2", describes tests NL1 (cosmic shear) and NL2 (3×2pt)
and the three predictions they compare; Table 23 gives the DES Y3
distances, median and range over ten cosmologies, with the frozen
survey mask.

<!-- results: hmcode2020_vs_ee2 -->
**Table 23.** Distance of each HMCode2020 prediction from EE2 over ten
cosmologies.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 0.40 (0.013–1.08) | 0.68 (0.10–1.52) |
| 3×2pt | 3.78 (0.24–11.60) | 3.80 (0.64–11.20) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 13.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at ten cosmologies.
[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

## Running the HMCode2020 and EuclidEmulator2 comparison <a name="halofit_ee2_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "HMCode2020 and EuclidEmulator2", with `COCOA_PROJECT=des_y3`.
Its Step :three: redraws Figure 13.

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT, the code that computes the
one-loop perturbation-theory tables of TATT and of nonlinear galaxy
bias; FASTPT is the Python implementation. The shared test units README
of Cosmolike Core, section "The CFASTPT vs FASTPT comparison",
describes the sweep on cosmic shear, 3×2pt and 2×2pt and the saved
comparison of the FAST-PT grids. In DES Y3, tests 15, 16 and 17 of
`test_matter_power.py` run the sweep on cosmic shear, 3×2pt and 2×2pt,
and the 3×2pt sweep fixes the one-loop bias amplitudes `DES_B2_*` at
zero.

`--mask` accepts two options:

- `frozen` (default): the scale-cut mask of the frozen snapshot
  (`data/3x2pt_baseline.mask`), which keeps 533 of the 900 data
  points;
- `ones`: keeps every point.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

Each entry of Table 24 is the largest prediction distance from CFASTPT
over the 30 TATT points of the saved comparison (the shared section
"The CFASTPT vs FASTPT comparison"), with the default and the refined
FAST-PT grids.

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
Values recorded as zero are drawn at $`5\times10^{-7}`$.

Table 24 lists the largest distance at the MCMC settings; Figure 14
shows both the MCMC and the raised numerical settings.

## Running the CFASTPT vs FASTPT comparison <a name="cfastpt_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The CFASTPT vs FASTPT comparison", with
`COCOA_PROJECT=des_y3`; its Step :four: redraws Figure 14. DES Y3 runs
the data-vector sweep from `test_matter_power.py`, so Steps :two: and
:three: of that section become these two commands. The independent
unprojected kernel comparison lives in `test_fastpt.py`.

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

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The shared test units
README of Cosmolike Core, section "The EE2 modification tests", says
what the build changes and when the tests pass. In DES Y3, the pytest
class `TestEE2Race` holds only the repeated-evaluation check (test 19).
The pytest comparison of the two builds runs in the LSST Y1 project,
because the EE2 code is the same in every project; here the script mode
`--ee2-benchmark` of `test_matter_power.py` compares them on the DES Y3
inputs (Figure 15).

Cocoa returned identical boost arrays at 1, 4 and 5 OpenMP threads.
On the record's grid of 111 redshifts by 1,500 wavenumbers, the
boost differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference. The likelihood's grid has 179 redshifts below z = 10.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 15.** Ten shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.
Color: the shear prediction distance Δχ², computed after the projection
with the survey covariance.

## Running the EE2 modification tests <a name="ee2_tests_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The EE2 modification tests", with `COCOA_PROJECT=des_y3`: its
`-k TestEE2` selects `TestEE2Race`, its Step :three: compares the two
builds and its Step :four: redraws Figure 15.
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

## :interrobang: FAQ: What does each file do? <a name="test_files"></a>

The shared test units README of Cosmolike Core, FAQ "What does each
file of a data-vector folder do?", lists the files that every project
keeps in `tests/data_vector/`. Table 25 lists the files this folder
adds, and the file that DES Y3 uses differently.

**Table 25.** The files of `tests/data_vector/` that the shared list
does not hold or that DES Y3 uses differently.

| File | What it does |
| --- | --- |
| [FIGURES.md](FIGURES.md) | Show every saved figure of this folder, the figures of this guide first. |
| [conftest.py](conftest.py) | Set one BLAS thread and the OpenMP threads of the tests before pytest collects the checks of this folder. |
| [run_fisher_summaries.sh](run_fisher_summaries.sh) | With `--with-fisher`, compute the ΛCDM Fisher summaries of cosmic shear with TATT and with NLA and of 3×2pt with NLA; the end-to-end run sources it. |
| [galaxy_shear_limber_scan.py](galaxy_shear_limber_scan.py) | Repeat the galaxy–galaxy lensing Limber comparison with TATT at the points of the N-random-models check. |
| [test_accuracy_controls.py](test_accuracy_controls.py) | Check, without a cosmology, that the raised integration levels of the accuracy checks lie in the accepted range and that the native code accepts and refuses the right levels. |
| [test_fisher_inputs.py](test_fisher_inputs.py) | Check the priors of the ΛCDM Fisher examples: one amplitude–bias cut per lens bin, none for cosmic shear, and the lens parameters of the focused draws. |
| [test_run_records.py](test_run_records.py) | Check that the records of the end-to-end run reach the later stages that read them, without a full scan. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations (tests 15 to 17). |
| [test_matter_power.py](test_matter_power.py) | Check the EE2 race condition with pytest (test 19); as a script, compare the Cocoa EE2 build with the unmodified EE2 code. |

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is this project's Slurm example for
one node of the University of Arizona (UofA) cluster: 18 MPI ranks × 5
OpenMP threads, nine ranks per socket. It pins the example UofA
partition, QoS and account. Follow the shared test units README of
Cosmolike Core, FAQ "How do I run the data-vector tests on a cluster?",
with `COCOA_PROJECT=des_y3`: it checks the memory first and overrides
those three settings for another site.

On a laptop, even one rank may not fit the finest settings of the
tests: run those steps on a cluster. The shared FAQs "How do I move a
run to a laptop?" and "How do I resume a run or repeat a step?" cover
the rest of a cluster run. The run
changes no yaml: its `recommended_settings.tsv` lists the settings the
run selected, and users copy them into their own yamls, or ask an AI
assistant to do the transfer.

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

The shared test units README of Cosmolike Core, FAQ "What does a
frozen reference contain?", lists the files of a snapshot, and the
Cosmolike Core README, section "Frozen references and the race check",
describes how the snapshot is protected. The DES Y3 snapshot holds
those files and adds the DES Y1 configurations of the accuracy checks:

- `frozen_config_example7.py`, `frozen_config_example8.py` and
  `frozen_config_example8_2x2pt.py`, with the copies
  `EXAMPLE_EVALUATE7.yaml` and `EXAMPLE_EVALUATE8.yaml`;
- `data/tatt_des_y1.dataset`, the synthetic TATT vector of the DES Y1
  configurations; the DES Y3 ones use `data/tatt_des_y3.dataset`.

It also holds the records of the two additional DES Y3 3×2pt points,
`strong_tatt_example2.json` and `higher_order_example2.json`, with their
saved vectors `data/strong_tatt_example2.modelvector` and
`data/higher_order_example2.modelvector`.

The data files of the examples are real measurements, of DES Y3 and of
DES Y1, so the fit $`\chi^2`$ of the frozen point sits far from its
minimum. The NLA variants therefore also evaluate against synthetic
vectors, made with NLA at the fiducial point when the snapshot was
made: `data/synthetic_des_y3.dataset` and
`data/synthetic_des_y1.dataset`.

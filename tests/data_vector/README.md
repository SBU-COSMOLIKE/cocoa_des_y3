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
19. [Appendix](#appendix)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project,
and they also look for bugs. They fall into four groups:

- **Numerical accuracy.** The numerical settings are accurate enough for
  the data vector in three regions of parameter space:
  - the fiducial point;
  - the focused points: Gaussian draws from the covariance of a Fisher
    forecast, 13 inside the joint 68% region and 12 between the 68% and
    95% contours, where the MCMC walkers concentrate. A draw is kept
    only when it respects the analysis prior and the emulator box (the
    parameter range in which the emulators were trained);
  - the broad points, which cover the whole prior.
- **Emulators.** The hybrid emulator pipeline, called EMUL2, is compared
  with CAMB. The pipeline is hybrid because it emulates only the CAMB
  part: neural-network emulators replace CAMB, while CosmoLike still
  computes the projections.
- **Bugs.** For example:
  - the DES Y3 likelihood reads its inputs correctly;
  - a change of a parameter or a setting updates the prediction;
  - the C version of FAST-PT (CFASTPT) agrees with the original Python
    code;
  - a prediction stays the same when the same point is evaluated again
    after other cosmologies, which a race condition or leftover state
    would change.
- **Sensitivity to physics choices.** The tests measure how much the
  likelihood changes between sensible choices of physics, such as
  HMCode2020 and EuclidEmulator2 for the nonlinear matter power spectrum.
  These comparisons report the differences; they do not require
  agreement within the numerical tolerance.

Every output of the tests goes below the project's `chains/` folder,
`projects/des_y3/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/native_integration/`; commands keep the full path, because they
run from `Cocoa/`.

The tests do not read the example yamls at the project root, but
baseline copies of those examples in `tests/baseline_yamls/`, which only
developers change, so every result in this folder can be reproduced
from the yaml that produced it. Each test record lists every setting it
used, and a report lists every setting in which a user's example differs
from its baseline copy.

The checks use the CAMB settings of the
baseline copies of the examples (the MCMC settings) unless a section
says otherwise; the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists them. One check
reads the root examples by design, because it tests the files users
run: `test_w0wa_accuracy.py --validate-production` checks that the
w0wa MCMC examples use the selected settings.

The tests compare their results with a saved snapshot of the project,
kept in `tests/frozen/`. It holds:

- the frozen configurations, each a fully resolved Cobaya configuration
  with its evaluation point;
- the data they read: data vectors, covariance, redshift distributions,
  masks, and the generated TATT and feedback vectors;
- the reference $`\chi^2`$ of every configuration and variant;
- the refined vectors of the points of the section
  [The N-random-models check](#nmodels_check).

The appendix section
[FAQ: What does this project's snapshot hold?](#frozen_copy) lists the
files, and the appendix section
[FAQ: How can maintainers refresh the snapshot?](#refreeze) rebuilds the
snapshot after a deliberate change.

Throughout this guide, "native" refers to the CosmoLike C library, as
opposed to CAMB and the Python wrappers. The appendix section
[FAQ: What do the terms of this guide mean?](#terms) defines the terms
this guide uses.

Many checks read the snapshot (the diagram below). The basic regression
checks of `test_examples.py` use three of its configurations, each one
fixed parameter point with the likelihood and settings of a baseline
example: cosmic shear (`EXAMPLE_EVALUATE1.yaml`), 3×2pt
(`EXAMPLE_EVALUATE2.yaml`) and 2×2pt (the same 3×2pt example, evaluated
with the 2×2pt likelihood). Each of these configurations has four
tests: the frozen-reference check and the race-condition (OpenMP
threading) check, each run with the intrinsic-alignment models NLA
(nonlinear alignment) and TATT (tidal alignment and tidal torquing).

- The frozen-reference check computes $`\chi^2`$ at the frozen point and
  requires it to stay within 0.2 of the value saved in the snapshot, so
  a change of the code or of its inputs shows up.
- The race-condition check evaluates the fiducial point after nine other
  cosmologies and requires the same $`\chi^2`$ as a fresh evaluation. A
  race condition is a bug in which several evaluations in a row corrupt
  a later result; the cause is leftover internal state or OpenMP threads
  that write to the same memory, and either shows up here.

The CosmoLike core README explains both checks in its section
"Frozen references and the race check". The TATT variants set the
parameters of Table 1.

**Table 1.** Parameters of the TATT variants of the frozen
configurations.

| Parameter | Value |
| --- | ---: |
| `IA_model` | 1 (TATT) |
| `DES_A2_1` ($`A_2^1`$) | 0.05 |
| `DES_BTA_1` ($`b_{\rm TA}`$) | 0.05 |
| `DES_A2_2` ($`A_2^2`$) | -1.51541 |

The frozen data and reference values are the inputs of the regression
and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

Each test file groups related calculations. Table 2 gives the
configurations and test numbers; the appendix section
[FAQ: What does each test file do?](#test_files) describes each file.

**Table 2.** Configurations and test numbers of each test file.

| File | Data | Configuration | Test numbers |
|---|---|---|---|
| `test_examples.py` | DES Y3 | cosmic shear | 1-4 |
| `test_examples.py` | DES Y3 | 3×2pt | 5-8 |
| `test_examples.py` | DES Y3 | 2×2pt | 11-14 |
| `test_matter_power.py` | DES Y3 | frozen FAST-PT reference | 9-10 |
| `test_matter_power.py` | DES Y3 | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | DES Y3 | EE2 comparison and race condition | 18-19 |

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

This limit follows the model-validation rules of the DES Y3 methods
paper (Krause et al. 2021, [arXiv:2105.13548](https://arxiv.org/abs/2105.13548),
section "Model Validation"). There, a change of the model that moves the
data vector by $`\Delta\chi^2 < 0.2`$, without refitting, is
insignificant. A change with $`\Delta\chi^2 < 1`$ is not
negligible, but it is small enough that importance sampling of the
baseline chain measures its effect on the parameters. Numerical errors
are such a change, so the same limits apply to them.

These tests relax the rule in one way. The 0.2 limit holds at the
fiducial point and inside the 95% Fisher contour, where the MCMC
walkers concentrate. Far from that region, in the broad prior, the MCMC
setting may exceed it.

Keeping $`\Delta\chi^2 < 0.2`$ is much harder across the broad prior
than near the fiducial, for three reasons.
First, the broad points reach parameter values far from the fiducial (large
$`A_s`$, $`\Omega_m`$ or intrinsic-alignment amplitudes, for example),
where the signal is larger, while the covariance stays at its fiducial
value. A numerical error that is a fixed fraction of the signal then
gives a $`\Delta\chi^2`$ that grows with the square of the signal.

Second, at those values more of the signal also comes from small scales and high
multipoles, where the integration grids and the multipole range chosen
near the fiducial are least accurate.

Third, some parameter values make the integrals harder in ways
specific to the physics they switch on. Large intrinsic-alignment
parameters are one example. An alignment amplitude that grows steeply
with redshift can make the intrinsic-alignment terms of the
highest-redshift source bins much larger than the lensing signal, so a
small relative error in those integrals becomes a large
$`\Delta\chi^2`$.

The postprocessing settings, applied when the chain is
importance-sampled, are chosen to bring every broad point back below
0.2, and the tests check the result at every broad point. Importance
sampling has its own limit: it only reweights the points the chain
already holds, so it cannot correct a large shift of the posterior,
which would need points the chain never drew. The chain rarely visits
the far regions where the MCMC settings fail, so such a shift is not
expected; a user who is unsure can run the whole MCMC at the
postprocessing settings.

Most checks pass or fail. A failed check shows as `FAILED` in pytest,
with the condition it broke and the measured value. The end-to-end run
records the failure, goes on with the other tests, and skips every step
that would write a yaml or a record from the failed result. A few
checks, the accuracy and emulator comparisons, are advisory: they
report their distances and never fail.

The w₀wₐ comparison measures paired CosmoLike and CAMB times in this run.
After one warm-up evaluation, each MPI rank keeps a point with its timing
partners across the candidate settings. The other tests report times for
diagnosis. See [the accuracy comparison](#lcdm_w0wa_accuracy).

Many checks are shared: the same test code runs in several CosmoLike
projects, and only the project's examples, data and settings change. The
CosmoLike core README explains how each shared check works, in its
section "The shared data-vector checks".
This guide records what DES Y3 runs and what it measured.

A test run writes only into its own folder under `chains/`, so it
never changes a file of the project.
After the run, a user can apply its recommended settings to the project
yamls, and a developer can publish its records into `tests/`; the
appendix section [FAQ: What happens after a cluster run?](#hpc_details) gives both
commands.

A user can also run the checks on their own examples. The pytest option
`--yamls FOLDER` makes the checks that load an example while they run,
such as the hybrid-emulator checks of `test_emul2.py`, read another
folder with the same layout; with `--yamls projects/des_y3`, they test the
user's own examples. The frozen-snapshot checks keep the baseline
copies.

# Running the tests <a name="run_tests"></a>

One script, [run_end_to_end.sh](run_end_to_end.sh), runs every check of
this guide in a fixed order and writes all its results into one run
folder. Each section's "Running" subsection gives the commands of its own
steps, for a user who wants to rerun one part by hand. Table 29 of the
appendix section [FAQ: What does each test file do?](#test_files) lists
what each test file does.

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:**: Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Set the OpenMP threads, the MPI ranks and one BLAS
thread. `OMP_NUM_THREADS` is the threads per rank. The race-condition
checks require at least two threads (four below). The steps that measure times need
five OpenMP threads (or every core of a machine with fewer); their
sections say so. The interactive driver uses `COCOA_RANKS` when set.
Otherwise it uses `SLURM_NTASKS` in a Slurm allocation or two ranks
outside Slurm. Ranks × `OMP_NUM_THREADS` = cores used.

- Linux

      export OMP_NUM_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :three:**: Check the scripts and saved inputs before a long run.
[check_end_to_end.sh](check_end_to_end.sh) checks that every run script
parses and every Python script of the run starts, runs the no-model mode
of the steps that have one, and redraws the plots from the committed
records.

```bash
source projects/des_y3/tests/data_vector/check_end_to_end.sh
```

**Step :four:**: Run every check.

```bash
source projects/des_y3/tests/data_vector/run_end_to_end.sh
```

The options:

- `--resume DIR`: continue the run folder `DIR`, running only its
  unfinished steps;
- `--with-fisher`: compute the Fisher summaries (stage 1) and the FoM
  screens (stage 8) again;
- `--recompute-references`: recompute the stored reference vectors (the
  appendix section
  [FAQ: What are the stored references and receipts?](#reference_store));
- `LAST_STAGE=N` (an environment variable): skip every stage numbered
  above `N`.

The run writes only into `chains/data_vector_tests/<run>/`:
one log per step in `logs/`, the state of each step in `progress.txt`, the
working copies of the yamls in `yamls/`, the run's copy of the published
records in `tests/` and one line per step in `summary.txt`. A failed test is recorded and the run goes on; a failed
setup step stops it. On a cluster, the section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy) submits
the run as one Slurm job; check its [memory](#memory_estimate) first.

The appendix section [FAQ: What does the end-to-end run do?](#run_stages)
lists the stages of the run and the scripts of each.

With `--with-fisher`, [the additional summaries](run_fisher_summaries.sh)
cover shear with both alignment models and 3×2pt with NLA. The N-models
summary already covers 3×2pt with TATT. The 2×2pt accuracy check uses its
own mask and the 3×2pt settings. [The grid checks](accuracy_grid_scan.py)
vary the redshift, wavenumber, lensing efficiency and FAST-PT grids.

## Running only the pytest checks <a name="run_pytest"></a>

pytest collects the `test_*.py` files of this folder, including the long
N-random-models check and the EMUL2 against CAMB comparison.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
race-condition checks need at least two threads.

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

**Step :two:**: Run every pytest check of this folder.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector
```

`-s` shows the diagnostics a check prints and `-v` prints the name and
status of each test. The scans of stages 2, 5 and 6 (the appendix
section [FAQ: What does the end-to-end run do?](#run_stages)) are
scripts, not pytest tests, so this command does not select settings; the broad native
integration scan runs only with `COCOA_TEST_NATIVE_SCAN=1` (the section
[Running the native integration check](#native_integration_running)).

# Numerical accuracy <a name="numerical_accuracy"></a>

The three checks of this group measure the numerical accuracy of the
project's settings: each compares a prediction at candidate settings
with a much more accurate reference prediction and scores the
difference as $`\Delta\chi^2`$ (the section
[Overview of the tests](#the_tests)).

**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused points of cosmology and nuisance parameters, in the section
   [Native integration accuracy](#native_integration_accuracy).
2. Carry those settings into the fiducial checks of the section
   [Accuracy checks](#accuracy_checks), which change the CAMB and native grids one control at a time and then
   all together.
3. Test the accepted settings at 75 points, in the section
   [The N-random-models check](#nmodels_check): 25 focused points, 25
   [broad points](#the_tests) and 25 broad points with some parameters
   held at their fiducial values. This measures the combined error
   away from the fiducial point.

## Native integration accuracy <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight, which the CosmoLike C library computes as a weighted sum at a
finite number of nodes. This section tests that integration: it compares
candidate integration settings with a much finer reference, at
integration level 7, and requires the MCMC setting to keep
$`\Delta\chi^2 < 0.2`$ at the [focused points](#the_tests). The
CosmoLike core README explains the shared mechanism in its section
"Accuracy checks".

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The points in the tails of the prior guide the
settings for postprocessing (the section
[Overview of the tests](#the_tests)).

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. The configurations keep the frozen survey and
intrinsic-alignment inputs. They use the MCMC settings of the baseline copies; the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists the CAMB ones.
The baseline copies state every option of the likelihood class.

The key `integration_accuracy` sets the global integration level
$`L`$. Each $`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral, following a fixed ladder for each
observable (Table 3). The counts are per panel; a lens bin of
galaxy–galaxy lensing or clustering has up to two panels.

**Table 3.** Gauss–Legendre nodes per radial panel at each
integration level $`L`$ (the columns).

| Observable | 0 | 1 | 2 | 3 | 4 | 5 | 6 | ≥ 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmic shear | 96 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| Galaxy–galaxy lensing | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| Galaxy clustering | 128 | 256 | 512 | 1024 | 1024 | 2048 | 4096 | 8192 |

On top of the global level, one key per observable multiplies its node
count (Table 4):

- `integration_accuracy_ss`: cosmic shear (ss, source–source);
- `integration_accuracy_gs`: galaxy–galaxy lensing (gs, lens galaxies–source);
- `integration_accuracy_gg`: galaxy clustering (gg).

An observable $`X`$ (ss, gs or gg) then integrates with

```math
N_X = \left\lceil N_L(X)\, f_X \right\rceil
```

nodes, where $`N_L(X)`$ is the ladder value of $`X`$ at level $`L`$,
$`f_X`$ the value of `integration_accuracy_X`, and $`\lceil\cdot\rceil`$
rounds up to an integer. For example, `integration_accuracy: 2`
with `integration_accuracy_gs: 4` gives galaxy–galaxy lensing
256 × 4 = 1024 nodes, while cosmic shear and clustering keep their
own multipliers.

<!-- results: native_settings -->
**Table 4.** Integration settings of the native check and their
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

The MCMC setting must keep $`\Delta\chi^2 < 0.2`$ at the focused
points; the postprocessing setting is the first candidate of the scan
order that keeps it at every broad point. The scan stops at the first
candidate that passes, so it has no record of the later candidates. A
small distance in the last column shows that the reference has
converged.

The project's examples ship the MCMC column, the setting the tests
select ([cosmic shear selection](figures/focused_native_selection_shear.txt) ·
[3×2pt selection](figures/focused_native_selection_3x2pt.txt)). The
selection is measured on the DES Y3 configurations; the DES Y1
examples (`EXAMPLE_EVALUATE7.yaml`, `EXAMPLE_EVALUATE8.yaml` and
their samplers) carry the same values.

### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses **25 focused and 25 broad
points per configuration**. Each draw varies the cosmology and the
nuisance parameters together. The points are drawn once, from a fixed
seed that the test saves, and every candidate integration setting is
evaluated at these same points, so a difference between two
candidates comes from the setting alone. The broad points are shared
by every likelihood; the section
[Broad-prior points](#native_integration_selection)
describes them.

The focused points of each probe are 25 draws from that probe's Fisher
forecast, saved in:

- cosmic shear: [tests/fisher_reference/focused_nuisance_25.npz](../fisher_reference/focused_nuisance_25.npz);
- 3×2pt: [tests/fisher_reference/3x2pt/focused_nuisance_25.npz](../fisher_reference/3x2pt/focused_nuisance_25.npz).

The points keep every parameter of the bounded Fisher draws (Gaussian
draws from the Fisher forecast, kept only inside the priors) that
produced them. The correlations with the alignment amplitudes, photo-z
shifts, shear calibration and, for 3×2pt, lens biases therefore survive.

<!-- results: native_focused -->
**Table 5.** Maximum Δχ² at the 25 focused points. MCMC vs reference:
the MCMC setting against the reference; MCMC vs finer reference:
against the finer reference; reference vs finer reference: the
convergence of the two references (the settings of Table 4).

| Likelihood | MCMC vs<br>reference | MCMC vs<br>finer reference | Reference vs<br>finer reference |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 0.078 | 0.079 | 8.3×10⁻⁶ |
| Cosmic shear, TATT | 0.079 | 0.079 | 8.9×10⁻⁶ |
| 3×2pt, NLA | 0.012 | 0.012 | 6.2×10⁻¹¹ |
| 3×2pt, TATT | 0.011 | 0.011 | 1.2×10⁻¹⁰ |

The NLA and TATT families of each probe use separate draw banks, saved
in the same file; each record row keeps its index in the Fisher sample.
The records give the $`\Delta\chi^2`$ at each focused point:

- cosmic shear: [NLA](figures/focused_shear_nla.txt) ·
  [TATT](figures/focused_shear_tatt.txt) ·
  [focused selection](figures/focused_native_selection_shear.txt);
- 3×2pt: [NLA](figures/focused_3x2pt_nla.txt) ·
  [TATT](figures/focused_3x2pt_tatt.txt) ·
  [focused selection](figures/focused_native_selection_3x2pt.txt).

### Broad-prior points <a name="native_integration_selection"></a>

The [native scan](test_accuracy.py) reads the 25 joint broad-prior
points of the [3×2pt table](../fisher_reference/3x2pt/prior_25_joint.txt).
It retains the original row order and only the parameters sampled by
each likelihood. The first ten changing evaluations measure time after
warm-up. The remaining evaluations reuse the CAMB prediction when the
cosmology stays fixed and the integration rule changes.

The broad points reach parameter values far from the fiducial: large
$`A_s`$ (the primordial amplitude), $`\Omega_m`$, lens biases $`b_i`$
and alignment amplitudes. There, the same relative integration error
gives a larger $`\Delta\chi^2`$ (the section
[Overview of the tests](#the_tests)). At each point, the
check compares every candidate integration setting with the level-7
reference, with CAMB and every other setting fixed (the section
[Finding the MCMC and postprocessing settings](#native_setting_scan)).

The check evaluates each point for cosmic shear, 2×2pt and 3×2pt, with
NLA and with TATT.

<a name="native_integration_results"></a>

<!-- results: native_broad -->
**Table 6.** Maximum Δχ² at the 25 broad points: the MCMC and the
postprocessing settings of Table 4, each against the reference, and
the reference against the finer reference. The broad and the focused
point sets differ, so the maxima of this table and Table 5 must not be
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

The scan goes through 20 candidate integration settings in a fixed
order, from the fewest Gauss–Legendre nodes (the cheapest) to the
most, with CAMB fixed. The MCMC setting is the first candidate with
$`\Delta\chi^2 < 0.2`$ at every focused point. The postprocessing
setting is the first eligible candidate with $`\Delta\chi^2 < 0.2`$
at every broad point of every likelihood; a candidate is eligible
when it also passes against the finer reference and no control lies
below the MCMC floor (the largest MCMC control of the tested
likelihoods).

The scan orders the candidates by the integration nodes they use,
counted with the node rule and ladder of the section
[Native integration accuracy](#native_integration_accuracy), in two
groups: the galaxy nodes $`G = N_{\rm gs} + N_{\rm gg}`$
(galaxy–galaxy lensing plus clustering) and the shear nodes
$`S = N_{\rm ss}`$.

**Why galaxy nodes are compared first.** Cosmic shear reads the matter
power spectrum once per node and shares it across all its source bins.
Galaxy–galaxy lensing and clustering read it again inside each lens
bin, so a galaxy node costs several times more than a shear node.
The appendix section
[FAQ: Why do galaxy nodes cost more than shear nodes?](#node_cost) works this out
with the Limber sums the code evaluates.

The scan therefore sorts the candidates by G first and by S only when
G is equal; the level and the multipliers break the remaining ties.
The order depends only on the settings, never on a timing, so the
first candidate that passes is the one with the fewest nodes. The
ordered list starts at:

- level 0 with multipliers (1, 1, 1): G = 64 + 128 = 192, S = 96;
- level 0 with (2, 1, 1): G = 192, S = 192;
- level 0 with (4, 1, 1): G = 192, S = 384.

G is equal for the three candidates, so the shear nodes set their
order.

<img src="figures/native_integration_candidates.png" width="900" alt="DES Y3: 20 native settings, worst broad-point errors, and runtime relative to level 7 with local multipliers of 2">

**Figure 1.** The 20 native settings: largest error at the 25 broad
points (upper panel) and change of the mean
CosmoLike time relative to level 7 with local multipliers of 2 (lower
panel). The candidates are drawn in the order the selection goes
through them, from the fewest Gauss–Legendre nodes to the most. The
gray band marks the setting selected for postprocessing.
[Selection record](figures/native_integration_selection.txt)

In the upper panel of Figure 1, a marker above the 0.2 line means that
at least one broad point fails, not that every point fails. The broad
points are separate from the focused MCMC checks.

**How to read Figure 1 and Table 6.** The gray band of Figure 1 marks
the postprocessing setting: the first candidate of the scan order with
$`\Delta\chi^2 < 0.2`$ at every broad point of every likelihood. Each
distance is measured against the reference of Table 4, with CAMB and the
other likelihood settings fixed.

Table 6 gives the largest distance of the postprocessing setting for
each likelihood. Its last column gives the distance of the reference
from the finer reference, which must stay far below
$`\Delta\chi^2 = 0.2`$ for the reference to count as converged at
these points.

The section
[CAMB and CosmoLike cost diagnostic](#accuracy_cost) tests these
settings together with the other numerical settings at one point, the
3×2pt broad point of the [N-random-models check](#nmodels_check) with
the largest MCMC distance. The MCMC settings pass at every focused
point, so a failure at this far-out point does not require raising
them.

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings:
>
> - On a cluster node, run the steps that compute these references with
>   fewer MPI ranks and more OpenMP threads per rank, and request the
>   node's whole memory. A job that Slurm stops with `OUT_OF_MEMORY`
>   needs fewer ranks per node and a longer time limit.
> - On a laptop, run these steps with one or two ranks.
>
> The largest table is the galaxy–galaxy lensing table
> (`C_gs_tomo_limber_work` in `cosmolike/cosmo2D.c`). Each MPI rank holds
> 10 × (lens bins) × (multipoles) × (nodes) double-precision numbers in
> it. At integration level 7 each radial panel holds 8,192
> Gauss–Legendre nodes, times the observable's multiplier, and a lens
> bin can use two panels.
>
> With multiplier 4 that is 5.2 MB per lens bin and multipole: five lens
> bins and a thousand multipoles need 26 GB per rank for this table alone.

### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Steps :three: and :four: measure times, so
they use five OpenMP threads (or every core of a machine with fewer)
and one BLAS thread; the cost search of Step :three: refuses another
count. Step :two: accepts any count.

**Step :one:**: Set five OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the MCMC settings at the focused points of the
four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:**: Compare the cost and accuracy of the MCMC and
postprocessing settings on the two joint samples (broad and focused).

```bash
COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_accuracy.py -k test_native_cost_search
```

Each probe uses its first ten focused points. The reports
`cost_shear.txt` and `cost_3x2pt.txt` record the native likelihood
costs for NLA and TATT, in `chains/native_integration/`.

**Step :four:**: Measure the broad-point errors and native costs.

```bash
COCOA_TEST_NATIVE_SCAN=1 python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `chains/native_integration`.

**Step :five:**: Redraw Figure 1 from a saved selection table,
`native_integration_selection.txt`. Step :four: writes it to
`chains/native_integration`; an end-to-end run writes
it to `chains/data_vector_tests/JOB_ID/tests/data_vector/figures`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py \
  --redraw-native projects/des_y3/chains/native_integration
```

The command writes `native_integration_candidates.png` into the same
folder.

#### Per-observable multiplier test <a name="native_multiplier_test"></a>

**What it tests.** Each observable has its own multiplier,
`integration_accuracy_ss`, `integration_accuracy_gs` or
`integration_accuracy_gg`, which scales its number of
integration nodes on top of the global level. This test checks the
wiring of those keys: that each one reaches the integral of its own
observable and no other, and that the code notices every change. A key
that changed the wrong part of the data vector, or a cache that kept an
old result, would pass every accuracy check.

**How.** The test takes the frozen 3×2pt configuration at its frozen
point, at integration level 0. The setter changes only the integration
rules, after Cobaya has supplied the power spectra, so every comparison
shares the same spectra, redshift distributions and parameters; only
the quadrature changes. It then checks that:

- raising one multiplier to 2 changes that observable's block of the
  data vector ($`\xi_\pm`$ for ss, $`\gamma_t`$ for gs, $`w(\theta)`$ for
  gg) and leaves every other block identical bit for bit;
- for every FKEM projection, the multiplier also reaches both Limber
  inputs. The frozen model uses FKEM for gg. A second test also enables
  FKEM for gs;
- setting the multiplier back to 1 restores the first vector bit for
  bit, so no cache keeps the old result;
- setting `integration_accuracy_gs: 2` in the yaml and through the
  accuracy setter of the notebook wrapper gives the same vector bit for
  bit;
- a multiplier of 0, −1, nan or inf stops the run with an error that
  names the setting and says it must be finite and positive.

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

**Step :two:**: Run the test.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_projection_quadrature.py
```

## Accuracy checks <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
section [Native integration accuracy](#native_integration_accuracy).
They read the frozen
configuration, report differences and do not change the project
settings.

At the frozen fiducial, each check reports the $`\Delta\chi^2`$ (the
section [Overview of the tests](#the_tests)) between the
prediction at the MCMC settings and the prediction after a change of
numerical settings, with the same nuisance parameters. There are two
kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT, in the DES Y3 and in the
  DES Y1 configurations.

The combined checks use the values of Table 7. The Cosmolike Core
README, FAQ "Which accuracy settings are available?", explains what
each key of Table 7 refines, the CAMB keys included.

<a name="accuracy_raised_settings"></a>

<!-- results: raised_settings -->
**Table 7.** Settings of the combined accuracy checks: the high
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

At the frozen fiducial, Step :two: of
[Running the accuracy checks](#accuracy_running) prints the combined
distance of cosmic shear, 2×2pt and 3×2pt, each with NLA and with
TATT. The combined distance includes the cross terms between the
changes of all settings.

The key `internal_accuracyboost` sets the density of the convolution
grid of CFASTPT, the C code of the one-loop spectra, as a multiple of
its output grid, so a higher value is finer. Every likelihood YAML of
this project and the notebook wrappers set `internal_accuracyboost: 1.0`,
which selects the exact single-grid calculation: the two grids are the
same grid, and no spline moves the terms from one grid onto the other.
The default of the C library, 0.5, applies only when no caller sets
the value.

### CAMB and CosmoLike cost diagnostic <a name="accuracy_cost"></a>

**Diagnose a missed target.** The single-setting scan compares each
prediction with the MCMC baseline. To see whether a change moves the
prediction *toward* the reference, the cost diagnostic scores every
candidate against the same fully refined prediction. It uses the same
point, mask and covariance for every candidate.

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
raised together. A row with $`\Delta\chi^2 < 0.2`$ removes the error at
this point, and its CAMB + CosmoLike panel gives the price. The two cost
panels are percentages of different reference times, so they cannot be
subtracted from each other.

When no raised control brings the postprocessing setting below
$`\Delta\chi^2 = 0.2`$, the remaining error at this point does not come
from the controls this diagnostic varies, and the broad points stay
report-only (the section [Overview of the tests](#the_tests)). The
record names the point and holds every distance and time.

In Figure 2, a configuration passes only when it stays below
$`\Delta\chi^2 = 0.2`$ against both references. Each timing is a mean over ten different
cosmology and nuisance points, with five OpenMP threads and one BLAS
thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json)

The accuracy of the MCMC settings for w0wa dark energy has its own
scripted test, in the section
[Accuracy requirement: ΛCDM vs w0wa](#lcdm_w0wa_accuracy)
(`test_w0wa_accuracy.py`, first `--preflight`, then `--run`).

### Running the accuracy checks <a name="accuracy_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The cost diagnostic at the end of this
section measures times and sets five threads in its own first step.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The checks
before the cost diagnostic accept any thread count.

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

**Step :two:**: Run the single-setting scan and the combined checks of
the DES Y3 and DES Y1 configurations.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py \
    -k 'TestAccuracyAdvisory and not nmodels'
```

**Step :three:**: Test the accepted range of `integration_accuracy`,
the level that selects the number of integration nodes, without
evaluating a cosmology.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

The output (excerpt):

```text
test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
  PASS integration_accuracy=-1: accepted
  PASS integration_accuracy=0: accepted
  PASS integration_accuracy=10: accepted
  PASS integration_accuracy=62: accepted
    ...
PASSED
============================== 1 passed in 0.70s ===============================
```

Each trial runs in its own child process. Every tested level in
$`[-126,126]`$, endpoints included, must exit successfully. At
$`\pm127`$, the trial must exit with a nonzero status *and* print
`must be in [-126, 126]`. A crash for another reason fails the check.
The output lists the accepted and rejected levels.

**Run the cost diagnostic** (the section
[CAMB and CosmoLike cost diagnostic](#accuracy_cost)).

**Step :one:**: Set five OpenMP threads and one BLAS thread. The
diagnosis and its refinement measure times and refuse another count. On
a machine with fewer than five cores, set `OMP_NUM_THREADS` to the
number of cores.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Measure the 3×2pt broad point with the largest MCMC
distance in the N-random-models record against the high-controls
vector with local multipliers ×1. The high controls are the values of
Table 7. Choose a new output directory. To list the configurations
first, use `--dry-run` without `--output`.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest \
  --native-selection projects/des_y3/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/des_y3/chains/accuracy_cost_base
```

**Step :three:**: Score the saved vectors again against the
high-controls reference with local multipliers ×4. Check that reference
independently against ×8. Measure the setting selected by the native
scan with the other controls raised. The step reproduces the published
record without rerunning the first control grid.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest --refine-from projects/des_y3/chains/accuracy_cost_base \
  --native-selection projects/des_y3/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/des_y3/chains/accuracy_cost_refined
```

**Step :four:**: Redraw the measured panels of Figure 2 without
evaluating any models. After an end-to-end run, the folder is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/accuracy_diagnostic`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/des_y3/chains/accuracy_cost_refined
```

The cost diagnostic itself also runs for another dark-energy model in
the code. Pass `--config` (a CAMB benchmark YAML of the model),
`--point` (a YAML file with the value of every sampled parameter) and
`--timing-points` (a header and one row inside the model's priors)
and `--native-selection` (the native integration record).
Start with `--dry-run`, then replace it with `--output <new folder>`.
Check that the refined reference of that model has converged:
the frozen ΛCDM scores and the emulator training range apply only to
the physics and parameters they were made for.

## The N-random-models check <a name="nmodels_check"></a>

The N-random-models check compares the MCMC prediction with a refined
prediction at many saved random points in parameter space, not only at
the fiducial. A setting chosen at one point can hide an error at
another, so this check measures the combined numerical error across
the region that the chains sample. The [focused points](#the_tests)
must keep $`\Delta\chi^2 < 0.2`$; the broad points that exceed 0.2
are reported with their distances. The CosmoLike core README explains
the shared mechanism in its section
"The N-random-models check".

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. Put the accepted MCMC settings in the baseline copy of the Evaluate
   YAML, [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml).
   Only a
   reviewed developer commit changes it; applying a report after the
   run (the section [FAQ: What happens after a cluster run?](#hpc_details)) changes the
   user's yamls. In this project, these are the MCMC values of
   Table 7 and the MCMC column of Table 4; the appendix section
   [FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists the CAMB
   settings. A deliberate change of these settings also requires refreshing the
   affected fiducial snapshot (the appendix section
   [FAQ: How can maintainers refresh the snapshot?](#refreeze)).
2. The 75-point check reads that baseline copy (in a test run, the
   run's working copy). Its refined prediction uses the raised settings
   of Table 7, set in
   [the project test settings](../cocoa_test_utils.py) and by the shared
   high-accuracy CAMB settings. Keep these settings equal to Table 7.
3. Run the command of [Running the N-random-models check](#nmodels_running).
   Check the printed MCMC settings for CosmoLike, the CAMB boost and the
   requested and effective transfer limits (10/10 Mpc⁻¹). The reference
   generator prints the refined settings (50/120 Mpc⁻¹). The focused
   test checks the resolved baseline and refined configurations, the
   input coordinates, the archive hashes and the masked precision. If
   one of them does not match, inspect the changed input before
   regenerating references.

The combined comparison cannot tell which setting caused a
discrepancy.

The first 50 points are 25 broad draws and 25 held draws. A held draw
is a broad point with some parameters held at their fiducial values
(the evaluation point). The other 25 points, the focused points, are
drawn from a ΛCDM Fisher matrix (the section
[How the points are drawn](#nmodels_draw)). The integration and
emulator accuracy checks use their own sets of 25 broad and 25 focused
points.
[50 broad and held inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

### How the points are drawn <a name="nmodels_draw"></a>

The 50 broad and held points satisfy the priors. The table starts
from a draw with seeds 137–186: it keeps the 32 rows of that draw that
satisfy the priors in their positions and replaces the other 18 with
independent draws, seeds 187–204. For each row, the table records its
seed, its row and seed in the first draw, and the Git revision and
SHA-256 checksum of that first archive. The loader
checks the table checksum and all scalar and joint priors, including
$`0.89\leq n_s\leq1.04`$ and $`\Omega_m<0.475`$.

The 25 broad draws vary the cosmological parameters, the NLA amplitude
$`A_1^1`$ and redshift slope $`A_1^2`$, and the linear biases
$`b_1, \dots, b_5`$ of the five lens bins. Each lens bin $`i`$ satisfies
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2\leq8`$, where $`A_s`$ is the
amplitude of the primordial scalar power spectrum and "fid" marks a
fiducial value. The 25 held draws keep $`\Omega_m`$, $`A_s`$ and
$`b_1, \dots, b_5`$ fixed at the evaluation point (the fiducial). They
vary $`H_0`$, $`\Omega_b`$, $`n_s`$, $`A_1^1`$ and $`A_1^2`$. All 50 rows use the fiducial shear calibration and
photo-z shifts, with $`w_0=-1`$ and $`w_a=0`$. The three extra boundary
points of the non-Limber study belong to the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance).

The 25 focused rows are drawn from a Fisher matrix at the same ΛCDM
fiducial, with the
two dark-energy parameters fixed and the remaining 27 cosmology, alignment,
lens bias, photo-z and shear calibration parameters drawn together.
[Focused coordinates, precision and proposal indices](../nmodels_focused_example2.npz)

### The N-random-models figure <a name="nmodels_figure"></a>

In Figure 3, the amplitude axis is the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens bins. The
overlaid contours are marginalized in $`\Omega_m`$ and $`10^9 A_s`$: a
point selected inside the 27-dimensional focused region can lie outside
a two-dimensional 95% contour. The intrinsic-alignment panel repeats
the points over $`A_1^1`$ and $`A_1^2`$. The $`\Delta\chi^2`$ color
scale runs from $`10^{-3}`$ to 10, with arrows for values outside.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

![Distances for 50 prior and 25 focused DES Y3 3×2pt predictions](accuracy_nmodels75_example2_seed137.png)

**Figure 3.** Distances of the 3×2pt MCMC predictions from the refined
predictions at the 50 broad and held points and the 25 focused points,
in the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes.

### Measured N-random-models results <a name="nmodels_results"></a>

Figure 3 draws the distance of every point at the MCMC settings; the
record of all 75 distances (linked below) gives each point's group
(broad, held or focused) and its $`\Delta\chi^2`$. The focused points
must stay below 0.2; the broad and held points at or above 0.2 are
reported. The section [CAMB and CosmoLike cost diagnostic](#accuracy_cost)
studies the broad point with the largest MCMC distance. The focused
native test (the section
[Cosmologies and nuisance parameters](#native_integration_points))
isolates the integration error at fixed CAMB.
[All 75 distances](accuracy_nmodels75_example2_seed137.txt) ·
[Focused vectors at MCMC settings](accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Running the N-random-models check <a name="nmodels_running"></a>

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

**Step :two:**: Compare predictions at the MCMC settings with the saved
vectors.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py -k nmodels
```

To update the references on purpose, use the same environment and
record the accepted settings. The commands below evaluate the saved
input points. They do not draw new points or change the saved input
files. If you replace the broad reference or the saved scores, the
focused input file must also record the hashes of the replacement
files. These steps use the threads set at the start of this section.

**Refresh the saved vectors.**

**Step :one:**: Recompute and save the refined predictions.

```bash
python projects/des_y3/tests/generate_frozen_reference.py --nmodels
```

**Step :two:**: Refresh the refined predictions for the 25 focused
inputs.

```bash
python projects/des_y3/tests/generate_frozen_reference.py --nmodels-focused example2
```

The environment variable `COCOA_ACCURACY_NMODELS_FIGURES` sets the
folder of Figure 3. If it is unset, the figure goes to the system
temporary folder. The run then changes no project file.

**Redraw Figure 3.**

Use the activated `Cocoa/` directory.

**Step :one:**: Redraw the published Figure 3 from its saved
measurements, to a new output path.

```bash
python projects/des_y3/tests/generate_frozen_reference.py \
  --plot-nmodels example2 --output /tmp/des_nmodels75.png
```

The command reads the [75 scores](accuracy_nmodels75_example2_seed137.txt),
the two point tables, the frozen fiducial and the conditional ΛCDM
contour. It does not run CAMB or CosmoLike. To measure other numerical
settings, run the prediction comparison of the section
[Running the N-random-models check](#nmodels_running).

# Accuracy requirement: ΛCDM vs w0wa <a name="lcdm_w0wa_accuracy"></a>

The section [The N-random-models check](#nmodels_check) measures the
full MCMC setting at 50 broad and 25 focused points of ΛCDM: its example 2 fixes
$`w_0=-1`$ and $`w_a=0`$. The section
[Native integration accuracy](#native_integration_accuracy)
uses w0wa points but holds CAMB fixed, so it does not measure the full
MCMC setting there. The full-setting check below varies both dark-energy
coordinates for examples 3 and 4. The w0wa Fisher region extends farther in
$`\Omega_m`$ than the ΛCDM region, so an accurate ΛCDM setting alone
does not establish accuracy throughout the w0wa focus.

Figure 4 places 25 ΛCDM points and 25 w0wa points drawn near each
model's expected posterior (the focused sets); every
point respects example 4's priors, parameter ranges and cuts. The gray region of Figure 4
shows the visible part of its independent $`-2<w_0\leq-0.01`$ and
$`-3\leq w_0+w_a<-0.4`$ ranges, and the points obey the example's
$`0.2<\Omega_m<0.475`$ prior. The ΛCDM region is a point at
$`(w_0,w_a)=(-1,0)`$ in its right panel.

The [saved w0wa Fisher reference](../fisher_reference/mcmc_w0wa/3x2pt/reference.json)
was computed with CAMB + HMCode2020 at the common ΛCDM fiducial
$`(\Omega_m,10^9A_s,w_0,w_a)=(0.3,2.1,-1,0)`$; its derivative steps
passed the convergence check. The
[25 saved focused coordinates](../fisher_reference/mcmc_w0wa/3x2pt/focused_25_joint.txt)
are drawn from the joint 95% Fisher region subject to the exact example 4
prior. Figure 4 plots the same rows.

![DES Y3 ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

**Figure 4.** The 25 ΛCDM and 25 w0wa focused points over each model's
Fisher ellipses.

The [full-setting comparison](test_w0wa_accuracy.py) evaluates two
point sets for each likelihood. The **25 focused points** of this check draw cosmology
and nuisance parameters together from the Fisher approximation to the
posterior, inside the example's actual priors. They set the MCMC
accuracy requirement: every $`\Delta\chi^2`$ must be below 0.2. The
**25 broad points** draw from the allowed prior and show where a
finished chain may need more accurate postprocessing.

Every point in the table is a **w0wa model**. “The ΛCDM numerical
setting” means the numerical controls from the baseline copy of the
ΛCDM example, applied to the same w0wa parameters; it does not fix
$`w_0`$ or $`w_a`$. For each point, the $`\Delta\chi^2`$ (the section
[Overview of the tests](#the_tests)) compares that setting's prediction
with a high-resolution prediction at the identical parameters and
survey inputs.

The script calls the high-resolution reference `finer`; Table 8 lists
its controls and those of every candidate. The `high` candidate lowers
the local multipliers, `kmax_boltzmann` and the CAMB controls of
`finer`. The `reference_stability` field of each probe's `results.json`
(linked below Table 9) gives the distance between `high` and `finer` at
the focused points. It must stay far below $`\Delta\chi^2 = 0.2`$ for
`finer` to count as stable.

<!-- results: w0wa_controls -->
**Table 8.** Controls of the w0wa scan: the ΛCDM numerical setting
(`base`), the stricter candidates in ladder order, the stability
reference `high` and the scoring reference `finer`. The last two
columns apply to 3×2pt only (cosmic shear has no non-Limber terms), and
shear skips the two 3×2pt-only rows. The `base` early exits are the
values the project ships, the tests' selection (Table 15).

| Setting | Integration level (local ×) | `accuracy`<br>`boost` | `internal_`<br>`accuracyboost` | `kmax_`<br>`boltzmann` | `lmax` | CAMB<br>`AccuracyBoost`<br>`k_per_logint`<br>`kmax` | Non-Limber cap | Early exits gg/gs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0 (×1) | 1 | 1 | 5 | 50,000 | 1.05<br>10<br>10 | 225 | 0.001/0.0002 |
| `zero_early_exit` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 50,000 | 1.05<br>10<br>10 | 225 | off |
| `cap400` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 50,000 | 1.05<br>10<br>10 | 400 | off |
| `kmax10` | 0 (×1) | 1 | 1 | 10 | 50,000 | 1.05<br>10<br>10 | 400 | off |
| `camb2` | 0 (×1) | 1 | 1 | 10 | 50,000 | 2<br>50<br>50 | 400 | off |
| `high` | 10 (×1) | 3 | 2 | 40 | 200,000 | 2<br>50<br>50 | 400 | off |
| `finer` | 10 (×2) | 3 | 2 | 60 | 200,000 | 3<br>70<br>70 | 400 | off |

**Accuracy of the selected w0wa settings.** The scan goes through the
ladder of stricter candidates, shortest run time first, starting at
the ΛCDM numerical setting (the rows of Table 8, in order). Table 9
reports the selected setting of each probe.

<!-- results: w0wa_selected -->
**Table 9.** The selected w0wa settings at the 25 focused and 25
broad points. The broad column gives the largest $`\Delta\chi^2`$
and, in parentheses, the number of the 25 broad points at or above
0.2.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 7.4×10⁻⁴ | 1,510 (8) |
| 3×2pt | the ΛCDM numerical setting | 0.016 | 192 (19) |

**How to read Table 9.** The selected setting is `base` when it stays
below $`\Delta\chi^2 = 0.2`$ at every focused point, else the first stricter candidate of
the ladder that does; an affordable upgrade, defined below, can replace
either.

The scan allows an **affordable upgrade**: a slightly stricter, more
conservative MCMC setting is worth taking when it costs little run time
and clearly improves accuracy. A stricter candidate replaces the base
when both conditions hold:

- it adds less than 10%, or less than 0.01 s, per evaluation in both
  CosmoLike and CAMB time, on ten paired changing points;
- it lowers the median $`\Delta\chi^2`$ of the focused or the broad rows
  by at least 0.1.

The rule times CosmoLike and CAMB, not the whole Cobaya step; the
CosmoLike timer includes the likelihood call after CAMB, receiving and
interpolating $`P(k)`$ included.

Table 9 names the selected setting of each probe, an upgrade when one
qualified; the `affordable` and `median_gain` fields of the records
give the affordable candidates and their median gains.
[Cosmic shear scores](w0wa_accuracy/shear/results.json) ·
[3×2pt scores](w0wa_accuracy/3x2pt/results.json)

The scan also names a postprocessing setting, the `post` field of each
record, and scores it at the broad points (the `broad.post` field). The
per-point records for a new run are under
`tests/data_vector/w0wa_accuracy/<probe>/` in the run folder. The matching
timings stay in `w0wa_timings/<probe>/timing.json` outside the published records.

![DES Y3 ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

**Figure 5.** Distances of the ΛCDM and w0wa MCMC predictions from the
`finer` reference at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the postprocessing setting.

The run writes Figure 5 to `tests/data_vector/w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png` inside its output folder.

The planes and the $`\Delta\chi^2`$ color scale follow Figure 3 (the
section [The N-random-models figure](#nmodels_figure)).

## CosmoLike integration for postprocessing <a name="cosmolike_postprocessing"></a>

The scan of Table 8 raises CosmoLike and CAMB controls together. The
scan here isolates CosmoLike at the same 25 broad w0wa points. CAMB
keeps the MCMC settings of the w0wa example in every candidate and in
the reference. The candidates also request the same k range from CAMB:
the product `kmax_boltzmann` × `accuracyboost` stays equal. A
difference between two candidates therefore comes from CosmoLike alone.

The scan walks its candidates in the fixed order of Table 10.
Each row is one family of candidates; the other CosmoLike settings keep
their MCMC values.

**Table 10.** The candidates of the CosmoLike postprocessing
scan, in scan order.

| Row | Candidates |
| ---: | --- |
| 1 | each integration setting of the native scan (the section [Finding the MCMC and postprocessing settings](#native_setting_scan)) |
| 2 | `accuracyboost` 2 |
| 3 | `accuracyboost` 3 |
| 4 | `internal_accuracyboost` 2 |
| 5 | `lmax` 200000 |
| 6 | rows 3, 4 and 5 together, at the MCMC integration setting |
| 7 | row 6 with each integration setting of row 1 |
| 8 | 3×2pt only: `lmax_nonlimber` 400, 600 or 800, each with both early exits off |
| 9 | 3×2pt only: each setting of row 8 with row 6 and each integration setting of row 1 |

A candidate is eligible only when it is at least as strict, key by key,
as the MCMC setting of the w0wa example and as the ΛCDM postprocessing
settings of the other scans. Table 11 lists the two references.
The finer reference is report-only and measures the stability of the
reference.

**Table 11.** The references of the CosmoLike postprocessing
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

The scan keeps the first eligible candidate with
$`\Delta\chi^2 < 0.2`$ at every broad point. When none passes, it
keeps the eligible candidate with the lowest maximum $`\Delta\chi^2`$
(ties: the smaller median, then the earlier candidate) and prints a
warning. The result shows how much of the broad-point $`\Delta\chi^2`$
excess better CosmoLike settings remove in the regions where more
accurate CAMB settings do not help, such as the intrinsic-alignment
tails.

<!-- results: cosmolike_postprocessing -->
**Table 12.** The CosmoLike controls at the 25 broad w0wa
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

The run's shear and 3×2pt records, each named `cosmolike_postprocessing.txt`,
keep every candidate's scores, times and controls, each with a JSON
copy next to it.

**How to read Table 12.** The number in parentheses counts the broad
points at or above 0.2. A selected setting with 0 passes at every
broad point; any other count means that no eligible candidate passes
and the scan printed a warning. The records list every candidate of
the scan order (the grid rows, the single-control rows and the
combined rows) with the same two numbers, so they show which controls
carry the broad tail. The last column gives the distance of the
reference from the finer reference.

## Running the ΛCDM vs w0wa checks <a name="lcdm_w0wa_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set five OpenMP threads and one BLAS thread. The
paired-time step measures times, so it uses five threads, or every core
of a machine with fewer (set `OMP_NUM_THREADS` to that count). The
thread comparison needs at least two threads. The blocks also set
`NUMEXPR_NUM_THREADS=1`, which `test_w0wa_accuracy.py` requires.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Redraw Figure 4 and the focused coordinates from saved
inputs.

```bash
python projects/des_y3/tests/data_vector/plot_lcdm_w0wa_space.py
```

The [numerical runner](run_numerical_accuracy.sh) starts with the saved
Fisher points. It repeats the predictions with one and multiple CosmoLike
threads, measures paired costs for both probes, and checks the full
settings at 25 focused and 25 broad points per probe. The
[combined postprocessing score](score_w0wa_table1_post.py) scores the
selected CosmoLike controls and the raised CAMB settings together at
the same points. The independent finer
reference must cover the selected non-Limber range.

Steps :three: to :five: run for one probe at a time, in order and with
the same OpenMP thread count. Replace `PROBE` with `shear` or `3x2pt`.

**Step :three:**: Check that every candidate is deterministic, with one
and with several CosmoLike threads.

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe PROBE --preflight
```

**Step :four:**: Measure the paired times.

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe PROBE --retime
```

**Step :five:**: Score the candidates at the focused and broad points.

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe PROBE --run
```

**Score the native integration grid at the 25 broad points**
(the section
[CosmoLike integration for postprocessing](#cosmolike_postprocessing)).
These steps use the threads set at the start of this section; the scan
records times, and five threads keep them comparable between runs.

**Step :one:**: Score the native grid at the 25 broad points. The
commands show cosmic shear; for 3×2pt, write `--probe 3x2pt`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/data_vector/test_w0wa_accuracy.py \
        --probe shear --cosmolike-postprocessing --mpi

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/data_vector/test_w0wa_accuracy.py \
        --probe shear --cosmolike-postprocessing --mpi

To repeat either scan in an existing run, use the `progress.txt` and
`--resume` instructions in [How the run works](#how-the-run-works).

# The non-Limber checks <a name="nonlimber_checks"></a>

CosmoLike projects the three-dimensional matter power onto the
measured angular correlations either exactly (the non-Limber
calculation) or with the Limber approximation, defined below. These
checks measure how much the projection choice changes the prediction,
and they decide where this project keeps the exact calculation:

- galaxy clustering keeps it at low multipoles, because Limber moves
  the prediction far above the accuracy target $`\Delta\chi^2 < 0.2`$;
- galaxy–galaxy lensing keeps the Limber projection, which stays below
  the target at every focused point.

The CosmoLike core README explains the shared mechanism in its section
"Non-Limber checks".

The test keeps the cosmology, nuisance parameters and CAMB spectra
fixed. It changes one projection and measures the change as
$`\Delta\chi^2`$. Only the
selected probe may change, and restoring the default must recover the
original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance. It is accurate at high multipoles $`\ell`$ and for broad
redshift kernels.

For either switch of Table 13, `1` uses Limber at every multipole. `0`
uses the non-Limber calculation below the multipole cap
`lmax_nonlimber`, written $`\ell_{\max,\rm NL}`$ in equations. There,
CosmoLike projects the linear power with spherical Bessel functions. It
adds the remaining nonlinear correction in Limber. This calculation is
the FKEM method (Fang, Krause, Eifler and MacCrann,
[arXiv:1911.11947](https://arxiv.org/abs/1911.11947)).

<!-- results: nonlimber_defaults -->
**Table 13.** Non-Limber settings and their DES Y3 defaults.

| Observable | Setting | DES Y3 default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `1` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `1` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4` |

At the frozen 3×2pt fiducial, the test compares the two projections
for one probe at a time:

- Galaxy–galaxy lensing (the default is Limber, `adopt_limber_gs: 1`):
  the distance between the Limber default and the non-Limber
  calculation must agree with the pinned record within 5%; the pin is
  measured again after a settings change. In overlapping bins,
  intrinsic alignments couple the source shapes to the lens density.
- Galaxy clustering (the default is non-Limber, `adopt_limber_gg: 0`):
  the distance between the non-Limber default and Limber at every
  multipole must agree with its stored value within 5%.

Step :one: of [Running the non-Limber checks](#nonlimber_running)
prints both distances. The saved per-block measurements give the
largest lens–source blocks of galaxy–galaxy lensing and the distance
of each lens bin changed alone. Read the total before inspecting the
bin contributions, which omit the cross terms between bins.
[Saved per-block measurements](figures/nonlimber_projection_contributions_example2.json)

Away from the fiducial, the same one-switch comparison runs at the 25
focused points and at the 50 broad and held points of the
[N-random-models check](#nmodels_check), against the MCMC setting with
both switches at their non-Limber value. The MCMC setting keeps Limber
for an observable only when Limber stays below $`\Delta\chi^2 = 0.2`$
at every focused point. The postprocessing setting keeps it only when
Limber also stays below that limit at every broad and held point.

Table 13 lists the MCMC switches. The two records give, for each
observable, the largest distance, the points at or above 0.2 and the
decision. A TATT variant repeats the galaxy–galaxy lensing comparison
at the same points.
[MCMC decision](figures/nonlimber_limber_scan_focused.txt) ·
[Postprocessing decision](figures/nonlimber_limber_scan.txt) ·
[TATT variant](figures/galaxy_shear_limber_scan.json)

## Low-rank clustering <a name="nonlimber_lowrank"></a>

The low-rank SVD engine computes the non-Limber clustering projection
from a singular-value decomposition truncated at a chosen rank. The
test switches the frozen 3×2pt NLA point from FKEM
(`lmax_nonlimber: 225`) to rank-5 SVD (`nonlimber_lowrank_lmax: 150`),
then back to FKEM.

**Does the clustering-engine difference persist with quadratic galaxy bias?**
The quadratic-bias study frees the quadratic bias $`b_2`$ independently
in the five lens bins, with $`-3<b_2<3`$, and keeps the linear-bias
priors and amplitude cuts. At integration level 0, it compares FKEM
with SVD ranks 5 and 16, all with the MCMC cap, 225, and both early
exits off.

The fiducial $`b_2`$ of each bin comes from its linear bias $`b_1`$
through the fit of
[Lazeyras et al. 2016](https://arxiv.org/abs/1511.01096) (Eq. 5.2):

```math
b_2 = 0.412 - 2.143\,b_1 + 0.929\,b_1^2 + 0.008\,b_1^3 .
```

The flat prior $`-3<b_2<3`$ bounds the draws. The points are seeded
draws, saved in `bias_points.npz`; no person chooses them.

The sampled cosmology and nuisance parameters vary together,
at 25 broad draws and at 25 focused draws inside a joint 95% Fisher
ellipsoid.
The Fisher matrix approximates the local curvature of the likelihood
around a fiducial with nonzero bias in every bin. Its derivatives use
CosmoLike's `accuracyboost: 2` and `integration_accuracy: 4`. Only clustering changes, and
the distance uses the full survey precision.

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

**Figure 6.** Distances between the FKEM and rank-16 SVD clustering
engines, with five independent quadratic biases, at 25 broad and 25
focused points.

The contours in Figure 6 apply the priors and marginalize the other
parameters.

The study passes when FKEM and rank-16 SVD stay below 0.2 at every
focused point; the broad points are reported. The engine distances
record holds, for each pair of engines, the largest distance at the
focused and at the broad points and the number of points below 0.2.
Step :seven: of the reproduction below doubles the radial sampling at
the two worst points and prints the engine difference there. Agreement
between the engines measures their consistency, not their absolute
accuracy.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias225/bias_comparison.json)

**Does the agreement hold at the reference caps?**
The quadratic-bias engine step of the end-to-end run
([run_end_to_end.sh](run_end_to_end.sh)) compares FKEM with SVD ranks 5
and 16 at the same 50 points with free $`b_2`$, at two more matched
values of `lmax_nonlimber`: 600 and 800. These are the stability cap and
the reference cap of the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance).

The pass rule is the one of the MCMC cap: $`\Delta\chi^2<0.2`$ at all
25 focused points; the broad points are reported. The run also gives
the distance of each engine at each cap from the same engine at cap
225.
`bias_comparison.json` holds the maxima and the counts below 0.2 of
every pair, and `bias_comparison_cap<cap>.png` draws Figure 6 for each
cap. The step's receipt ([FAQ: What are the stored references and receipts?](#reference_store))
records the caps, so a change of the MCMC cap makes the end-to-end run
repeat the study.

The broad results at the added caps are report-only. Where one engine
moves far from itself at cap 225 while the other stays close, that
engine carries the cap dependence at that point.

## Radial endpoint <a name="nonlimber_endpoint"></a>

The endpoint check tests that moving the maximum redshift of the
non-Limber radial grid changes the radial range and not the number of
nodes.

The project sets $`z_{\max}=4.0`$, the library default and minimum
(Table 13). The test
changes the endpoint in a running process. It compares each prediction
with one from a new process, for both alignment models and both
clustering engines. Endpoints must be finite and at least 4.0: each
invalid value must make the native code exit with an error and print
`must be finite and >= 4.0`. The notebook wrapper rejects invalid
values itself before applying the change.

## Running the non-Limber checks <a name="nonlimber_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
projection, engine and endpoint checks measure no times, so the thread
count does not change their results.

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

**Step :two:**: Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberGG::test_nonlimber_gg
  delta chi2 report (example2, NLA):
    non-Limber (default): chi2 = 0.000000 (frozen reference 0.000000)
    delta^T C^-1 delta = ... (pinned 9.26401)
    ...
PASSED
...
```

**Run the engine switch** (the section
[Low-rank clustering](#nonlimber_lowrank)). These steps use the threads
set at the start of this section.

**Step :one:**: Run the engine switch.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
  engine report (example2, NLA):
    FKEM (default): chi2 = 0.000000 (frozen reference 0.000000)
    ...
PASSED
...
```

The printed `delta^T C^-1 delta` line gives the difference between the
engines at integration level 0. To pass, the
difference must agree with the project reference within 10%, only
clustering entries may change, and switching back must recover the
FKEM vector bit for bit.

<details><summary>Reproduce the engine comparison</summary>

These steps use the threads set at the start of this section.

**Step :one:**: Check the model and the priors, with output to a new
directory.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output /tmp/des_bias225
```

**Step :two:**: Check the five quadratic-bias derivatives.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output /tmp/des_bias225
```

**Step :three:**: Build the local Fisher matrix.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output /tmp/des_bias225
```

**Step :four:**: Draw the broad and focused points.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study points --output /tmp/des_bias225
```

**Step :five:**: Draw the bounded, marginalized Fisher contours for the
plot.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output /tmp/des_bias225
```

**Step :six:**: Compare the engines on those same rows.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output /tmp/des_bias225
```

**Step :seven:**: (optional) Double the radial sampling at the two
worst points.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study radial --output /tmp/des_bias225
```

**Step :eight:**: Redraw the point comparison of Figure 6 from the
saved scores without model evaluations. After an end-to-end run, the
study folder is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/nonlimber_bias225`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output /tmp/des_bias225
```

</details>

**Run the endpoint check** (the section
[Radial endpoint](#nonlimber_endpoint)). These steps use the threads
set at the start of this section.

**Step :one:**: Run the endpoint check.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

The output (excerpt):

```text
test_nonlimber_endpoint.py::TestNonLimberEndpoint::test_default_and_accuracy_independence
...
5 passed ...
```

# The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The non-Limber clustering and galaxy–galaxy lensing engines compare
their result with Limber after each block of 16 multipoles. Once a bin
or bin pair agrees within its tolerance, the remaining blocks use
Limber; this switch is the early exit. A parameter change can move it
by one block and put a step into a Fisher derivative. At native boosts
above one, the code divides each nonzero tolerance by
$`1+2(\mathrm{boost}-1)`$. Fourier data vectors always compute their
full multipole range.

Three checks test the caps and tolerances:

- **Stencil check.** The test uses the
  [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml), with
  $`w(a)=w_0+w_a(1-a)`$, at its fiducial $`w_0=-1`$, $`w_a=0`$. It
  evaluates a five-point stencil in $`w_0`$, $`w_a`$ and the linear bias
  $`b_5`$ of the highest lens bin (`DES_B1_5`), and takes the fourth
  difference of the predictions; an early-exit switch inside the
  stencil shows up there. The test passes when:
  - the noise estimate $`\sigma`$ of the section
    [What the FoM measures](#fom_definition), the covariance-weighted
    norm of the fourth difference divided by $`\sqrt{70}`$, stays below
    0.002;
  - the rank-five SVD noise exceeds the FKEM noise by at most 40% at
    the same $`\ell_{\max,\rm NL}`$.
- **Settings scan** (`nonlimber_settings_scan.py`). Every row of
  `lmax_nonlimber` and early-exit tolerances is scored against
  `lmax_nonlimber: 800` with both exits off. The MCMC
  setting is chosen on the 25 focused points, the postprocessing setting
  on the 50 broad points. The scan also reports the distance between
  cap 600 and the cap-800 reference at every point; this stability
  comparison is report-only.
- **Joint refinement.** Integration level and cap are refined together,
  against level 7 with cap 400 and both exits off, at the 50 broad
  points and three boundary points near $`\Omega_m=0.475`$.

<!-- results: stencil_exits -->
**Table 14.** Stencil check: the noise estimate $`\sigma`$, the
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
**Table 15.** Settings scan against the reference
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

The project ships the MCMC early exits of the first row of Table 15
(`likelihood/combo_3x2pt.yaml`), the values the tests select. The
selection is measured on the DES Y3 configuration and covers every
3×2pt example, the DES Y1 `EXAMPLE_EVALUATE8.yaml` and its samplers
included.

**Table 16.** Joint refinement: maximum $`\Delta\chi^2`$.

| Setting, against level 7 at cap 400 | 50 broad | 3 boundary |
| --- | ---: | ---: |
| No committed joint-refinement record yet: the next end-to-end run writes it | – | – |

**How to read Tables 15 and 16.** The MCMC row must stay below
$`\Delta\chi^2 = 0.2`$ at every focused point. The postprocessing row
is the first setting of the scan order, at least as strict as the MCMC
one, that stays below that limit at every broad and held point; the
broad record names it. The stability rows give the distance of
$`\ell_{\max,\rm NL}=600`$ from the reference ($`\ell_{\max,\rm NL}=800`$),
which must stay far below 0.2 for the reference to count as converged.

Table 16 compares settings with the joint reference at the broad
points and at the boundary points; its rows separate the error of
`lmax_nonlimber` from that of the integration level.

## Running the tolerance checks <a name="nonlimber_tolerance_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set five OpenMP threads per MPI process (or every core
of a machine with fewer) and one BLAS thread. The scan measures times;
any count gives the same $`\Delta\chi^2`$, and five keeps the times
comparable between runs.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Reproduce the cap and tolerance comparison at the 50
points: every row scored against cap 800, plus the cap-600 stability
check. The output lists the timing of every measured setting.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/des_y3/tests/data_vector/nonlimber_settings_scan.py --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/des_y3/tests/data_vector/nonlimber_settings_scan.py --mpi
```

</details>

**Step :three:**: Test the native setters, the bit-for-bit restoration
and the five-point derivative statistic (the fourth-difference norm)
for $`w_0`$, $`w_a`$ and `DES_B1_5`, with FKEM and rank-five SVD.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberTolerance::test_1_default_reproduces_native_chi2
  production tolerances (gg, gs) = (0.001, 0.0002), expected (0.001, 0.0002)
PASSED
...
```

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions (Table 18). Every [focused point](#the_tests)
must keep that distance below 0.2 for both probes; the broad points are
reported with their distances.

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at 25 broad and 25 focused
points per probe. Each point sets the cosmology and the nuisance
parameters together. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. The selected
likelihoods use the total matter power. Differences come from the
emulated physics, the wavenumber range and the extrapolation beyond
it.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits of Table 17 and the emulator support cuts (the
parameter range in which the emulators were trained). Saved points and
plots keep the ranges recorded when they were made.

**Table 17.** Analysis limits of the comparison points and the EMUL2
support caps that the two saved benchmarks add.

| Parameter | Analysis limit | EMUL2 cap |
| --- | --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 | – |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior | nₛ ≤ 1.0625 (`emulator_ns_cap`) |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 | – |
| Hubble constant | H₀ < 85 km/s/Mpc | – |
| Present dark-energy equation of state in CPL | w₀ > −2 | w₀ ≥ −1.35 (`emulator_w_cap`) |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 | w₀ + wₐ ≤ −0.7 (`emulator_w0pwa_cap`) |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 | – |

The two saved benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), also
include the support caps of the EMUL2 examples, the last column of
Table 17. The test adds them to the same box of allowed values.
So the Fisher matrix, its bounded samples, the contours and the focused
points stay inside the emulator range. The other sampled parameters
keep the project priors. The test refuses a supplied point table with a
row outside the box, caps included.

The test lists rows outside the other EMUL2 support cuts, or with CAMB
$`\sigma_8`$ outside $`[0.6, 1.0]`$, as unscored. A supplied row keeps
its coordinates and status. Users can check new draws for a calibration
against these limits before they save the sample.

## Saved comparison figures <a name="emulator_figures"></a>

The Fisher contours of Figures 7 and 8 marginalize the nuisance
parameters.

Both benchmarks use the MCMC settings of the examples (the appendix
section [FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists the CAMB
ones), with the early-exit tolerances of each example.
Each summary also counts the points with a nonfinite prediction and
the points outside the CAMB $`\sigma_8`$ window, which are not scored.

Each row of Table 18 contains 25 draws: broad from the whole prior,
focused from the bounded Fisher sample near the fiducial.

<!-- results: emul2_distances -->
**Table 18.** Distance between the EMUL2 and CAMB predictions at the
same MCMC settings.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.057 | 268 | 17 | 21 |
| Shear, focused | 7.0×10⁻⁴ | 0.012 | 25 | 25 |
| 3×2pt, broad | 0.16 | 278 | 15 | 22 |
| 3×2pt, focused | 0.021 | 0.066 | 25 | 25 |

The distances are differences between EMUL2 and CAMB at the same MCMC
settings; the native check of the section
[Native integration accuracy](#native_integration_accuracy), by
contrast, changes only the integration settings.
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

<!-- end hybrid-emulator figure -->

## Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The pytest version of the comparison lives in `test_emul2.py`; the
scripts, figures and run folders call this test E5. It reads the saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, the
comparison, the FoM screen (the section
[FoM convergence](#fom-convergence)) and the regeneration (the section
[Regenerating the saved reference](#fisher_reference_regeneration))
refuse a benchmark whose
CAMB block is different. The comparison also refuses a saved reference, or a
focused table taken from one, if its recorded physics is different or
missing. The error message names the file, each difference and the
regeneration command.

The shear calibration uses 227 data rows that pass the mask and 20
parameters with derivatives. The full 3×2pt calibration uses 533 rows
and 30 parameters. Each uses its own precision matrix and nuisance
priors. For clustering, the bounded Fisher samples also apply the five
joint amplitude–bias cuts of the 3×2pt example. The NLA model has no
response to the TATT-only parameters.

Each probe reads its own `prior_25_joint.txt` and `focused_25_joint.txt`.
The NLA calibration fixes the TATT-only coefficients $`A_2^1`$,
$`A_2^2`$ and $`b_{\rm TA}`$ (`DES_A2_1`, `DES_A2_2`, `DES_BTA_1`). The [shear
record](../fisher_reference/joint_points.json) and [3×2pt
record](../fisher_reference/3x2pt/joint_points.json) identify the broad
seeds and the rows of the bounded sample that each point came from. In
advisory mode, the comparison still needs CAMB predictions and at least
one valid pair. It saves both vectors and reports the points above the threshold
($`\Delta\chi^2 = 1`$ by default).

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
By default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
comparison measures no times.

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

**Step :two:**: Before a comparison, run the YAML, provider and
point-table checks.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_emul2.py \
  -k 'TestEmul2YamlsUseOnlyEmulators or test_emul2_runtime_providers or TestBenchmarkTables'
```

The output (excerpt):

```text
test_emul2.py::TestEmul2YamlsUseOnlyEmulators::test_numbered_emul2_theory_uses_only_emulators
PASSED
...
================ 9 passed, 5 deselected, 32 warnings in 19.20s =================
```

The runtime check prints each YAML, the Cobaya theory block that
provides each quantity, a positive $`\sigma_8(0)`$ and the OpenMP
thread counts. Both evaluations must use the configured threads. A
provider failure names the theory connection to inspect; a table
failure names an invalid coordinate or sample count.

**Step :three:**: Run one of these alternatives.

- Pytest

      python -m pytest -s -v projects/des_y3/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/des_y3/tests/compare_emulator_camb.py --advisory \
        --output projects/des_y3/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/des_y3/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/compare_emulator_camb.py --mpi --advisory

The options of the driver do the following:

- `--probe 3x2pt`: run the full 3×2pt comparison. In the serial
  command, also change the output directory from `emulator_check/shear`
  to `emulator_check/3x2pt`.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 1`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.

The comparison plot shows the saved 68% and 95% bounded Fisher
contours, with the nuisance parameters marginalized. The saved
reference records the Fisher matrix, priors, fiducial and data
selection.

- `--fisher-reference`: select another saved reference directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:**: Redraw the serial run of
[Running the comparison](#emulator_running) from its saved points,
distances and contours. After an end-to-end run, the comparison folders
are `chains/data_vector_tests/JOB_ID/e5_shear` and
`e5_3x2pt` instead.

```bash
python projects/des_y3/tests/compare_emulator_camb.py --plot-only projects/des_y3/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark. It runs the quick FoM screen of the section
[FoM convergence](#fom-convergence)
and draws bounded Fisher samples. With the standard number of samples,
it writes `prior_25_joint.txt` and `focused_25_joint.txt` tables, with
every coordinate named, to the output directory. The point tables in
the repository keep the selection recorded in each probe's
`joint_points.json`; the hybrid-emulator comparison reads these rows
directly.

`reference.json` records the physics of the run and how the run drew
both tables. The calibration does not accept `--ladder`, the
`check_fom_convergence.py` option that selects a named accuracy ladder
for the quick screen. It generates
its own tables.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
calibration measures no times; set the count per MPI rank.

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

**Step :two:**: Compute a candidate reference for one probe. The
commands show cosmic shear; for 3×2pt, write `--probe 3x2pt` and end
the output folder with `3x2pt` instead of `shear`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/des_y3/chains/fisher_reference_candidate/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/des_y3/chains/fisher_reference_candidate/shear

The run writes the candidate to `reference/` inside the output folder.
It does not change `tests/fisher_reference/`. The end-to-end run does not
run this calibration; with `RECOMPUTE_FISHER_SUMMARIES=1` it recomputes
the Fisher-focused region with `tests/fisher_region.py compute`.

**Step :three:**: Before installing the contour files, check the candidate
calibration against the physics, data selection and priors of the
probe. Keep the saved joint comparison points and their provenance
records as they are.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number
([What the FoM measures](#fom_definition)).

A derivative subtracts nearby predictions, so it amplifies their
numerical noise: numerical steps that the likelihood tolerates can
still bias a derivative. The Fisher settings are therefore selected
separately from the MCMC settings. A setting is accepted when every
more accurate setting of the ladder changes every estimated FoM by less
than 1%.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 21. The ladder of Table 21
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 19 compares the bold row
with the examples.

<!-- results: fisher_controls -->
**Table 19.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts. Cosmic shear has no galaxy clustering, so its non-Limber
early exits do not change its prediction.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0.002, 0.01 | off (0, 0) |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together (Table 19). It
also turns the non-Limber early exit off for every derivative: a switch
multipole that moves with the parameters puts steps into the
finite-difference derivatives
(the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off, and every row of the ladder keeps the settings of
Table 20.

**Table 20.** The settings that every row of the FoM ladder
keeps.

| Setting | Value |
| --- | ---: |
| `lmax_nonlimber` | 225 |
| `integration_accuracy_ss` | 1 |
| `integration_accuracy_gs` | 1 |
| `integration_accuracy_gg` | 1 |
| `lmax` | 50000 |
| `kmax_boltzmann` (Mpc⁻¹) | 5 |
| CAMB `kmax`, the maximum transfer wavenumber (Mpc⁻¹) | 10 |

The likelihood requests the matter power up to `accuracyboost` ×
`kmax_boltzmann`, and the larger of this request and the CAMB `kmax`
wins (the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline)). The
effective limits are therefore 10, 10, 15 and 20 Mpc⁻¹ in the rows of
Table 21.
[FoM driver](../check_fom_convergence.py) · the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks the three FoM targets of Table 22 separately (the
section [What the FoM measures](#fom_definition)).

In Table 21, the CAMB column gives `AccuracyBoost` / `k_per_logint`.
The last two columns give the largest absolute estimated FoM change
relative to the previous row, over the three targets.

<!-- results: fom_ladder -->
**Table 21.** The FoM ladder. The bold row is the Fisher setting.

| CosmoLike `accuracyboost` | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **4** | **2/50** | **0.30%** | **0.11%** |
| 3 | 5 | 3/75 | 0.082% | 3.7×10⁻³% |
| 4 | 6 | 4/100 | 9.5×10⁻³% | 2.8×10⁻³% |

**How to read Table 21.** The bold row is the selected Fisher setting
of both probes' records: the first row whose later rows change every
estimated FoM by less than 1% for each of the three targets; Table 19
lists its controls. A column here is the derivative of
the data vector with respect to
one parameter. The shear check refines nine of its 16 numerical
columns and computes four shear-calibration columns analytically.
The 3×2pt check refines nine of its 30 numerical columns. The check
does not constrain smooth shifts of the derivatives or the noise in the
columns it does not refine. The bounded contours of the
hybrid-emulator comparison use a separate calibration.

The forecast samples $`(w_0,w_0+w_a)`$, and the notebooks use
$`(w_0,w_a)`$; the derivative stencils point in different directions
in the two coordinate systems (the section
[What the FoM measures](#fom_definition)).

## What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det S_{\mathrm{pair}}}`$. Here $`S_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix $`S = F^{-1}`$ for that
pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports the three targets of Table 22 from the same Fisher matrix.

**Table 22.** The three FoM targets.

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix. The
contour calibration of the hybrid-emulator comparison uses the same
fiducial, $`w_0=-1`$, $`w_a=0`$.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings with a five-point stencil: the predicted data vectors
$`d_{-2}, d_{-1}, d_0, d_{+1}, d_{+2}`$ at the parameter values
$`\theta_0 + n\,\epsilon`$, $`n = -2, \dots, 2`$, with $`\theta_0`$ the
fiducial value and $`\epsilon`$ the step. The derivative is

```math
\frac{\partial d}{\partial\theta} \simeq \frac{d_{-2} - 8\,d_{-1} + 8\,d_{+1} - d_{+2}}{12\,\epsilon} .
```

By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. All
steps fit inside the priors.

To estimate the numerical noise, the test takes the fourth difference
of the same five predictions,

```math
\Delta^4 d = d_{+2} - 4\,d_{+1} + 6\,d_0 - 4\,d_{-1} + d_{-2} .
```

For a smooth prediction the fourth difference scales as $`\epsilon^4`$,
so halving the step divides it by $`2^4 = 16`$; at a small step, what
remains is mostly numerical noise. If each prediction carries
independent noise of the same size $`\sigma`$, the fourth difference
carries $`\sqrt{1^2+4^2+6^2+4^2+1^2} = \sqrt{70}`$ times that noise. The
test therefore estimates the noise of one prediction as

```math
\sigma = \sqrt{\frac{(\Delta^4 d)^{\mathsf T}\,C^{-1}\,\Delta^4 d}{70}} ,
```

with $`C`$ the data covariance: the covariance-weighted norm of the
fourth difference divided by $`\sqrt{70}`$. The noise of the derivative
follows as $`a = \tfrac{130}{144}\,(\sigma/\epsilon)^2`$, where
$`130/144`$ is the sum of the squared stencil weights
$`(1, -8, 8, -1)/12`$.

## Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the
derivatives of the predicted data vector with respect to all
cosmological and nuisance parameters. With data covariance $`C`$ and
Gaussian-prior precision $`P`$, the baseline calculation gives
$`F_0=D^{\mathrm{T}}C^{-1}D+P`$, $`S=F_0^{-1}`$ and
$`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$ labels the two
parameters of the target pair (for the CPL target, $`w_0`$ and $`w_a`$).
Taking its 2×2 block from the **full inverse** $`S`$
includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$. Here
$`j`$ runs over all sampled parameters, $`e_j`$ is the numerical error of
the derivative with respect to parameter $`j`$, and
$`\langle\cdot\rangle`$ is the average over noise realizations (the
section [What the FoM measures](#fom_definition) gives the estimate
from the fourth difference).

To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the target pair. The factor $`\frac{1}{2}`$ comes from the
square root in the FoM.

Noise therefore matters most in the derivatives with large weights
$`R_j^2\sigma_j^2`$. The test refines only those selected
derivatives at each higher setting.

The estimate assumes that the derivative errors have zero mean and are
uncorrelated. At each setting $`q`$, it adds the noise estimates of the
selected columns, weighted by the inverse covariance, to the diagonal
of the full baseline Fisher matrix:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`\mathrm{diag}(a_q)`$ is the diagonal matrix that holds the noise
estimate $`a_j`$ at setting $`q`$ for each selected column $`j`$ and zero
for the other columns. The test computes the reported ratio
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. The numerator uses the noise estimates at the refined
settings; the denominator uses the same columns at the baseline
settings. Only the baseline needs all derivatives. A small change of
the ratio shows convergence within the noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

## Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost (`nonlimber_accuracyboost`) stays fixed. The targets
and fiducials are those of the section
[What the FoM measures](#fom_definition).

## Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The FoM
checks measure no times; set the count per MPI rank.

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

**Step :two:**: Check the Fisher arithmetic without CAMB, on synthetic
matrices and data vectors.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_fisher_noise.py
```

The output (excerpt):

```text
test_fisher_noise.py::test_toy_example_of_the_note
  toy: R_o^2 = 0.333333, first order 0.05 against exact ratio 1.0408
PASSED
...
============================== 13 passed in 1.46s ==============================
```

For a worked 3×3 matrix, the test prints the first-order estimate and
the exact FoM ratio. With synthetic noise, the mean estimated variance
divided by the injected variance should be consistent with 1. For a
smooth vector, halving the stencil spacing should reduce the
fourth-difference estimate by a factor of 16.

The same file checks the exact shear-calibration derivatives against
five-point evaluations. It also checks bounded Gaussian draws, including
a coupled amplitude cut. These assertions test the estimator; the next
sections measure the numerical forecast itself.

**Step :three:**: Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/des_y3/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/des_y3/chains/fom_ladder/shear

**Step :four:**: Reproduce the 3×2pt forecast with the same short
global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/des_y3/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/des_y3/chains/fom_ladder/3x2pt

Each run writes its derivative settings, selected columns and
estimates to `fisher/fom_accuracy.tsv` and to the settings files next
to it.

# Frozen regression and likelihood checks <a name="frozen_regression"></a>

These checks catch unintended changes to the predictions. The frozen
regression tests evaluate each example at fixed parameters and compare
its χ² with the value stored in `tests/frozen/` (the section
[Overview of the tests](#the_tests)). The
likelihood check computes the 3×2pt χ² again with numpy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

## Running the frozen regression and likelihood checks <a name="frozen_regression_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
race-condition check needs at least two threads.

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

**Step :two:**: Run the twelve frozen regression tests for cosmic
shear, 2×2pt and 3×2pt.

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

The output (excerpt):

```text
test_examples.py::TestExample1CosmicShear::test_1_chi2_matches_frozen_reference
  evaluating the fiducial point ...
------------------------------------------------------------------
TEST 1: example1 (cosmic shear, NLA) chi2 vs frozen reference
  chi2 (this run)     = 0.000000
  frozen reference    = 0.000000
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
    ...
PASSED
...
======================== 12 passed in 147.37s (0:02:27) ========================
```

**Step :three:**: Check the mask and the likelihood calculation
independently.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_native_likelihood.py
```

The output (excerpt):

```text
test_native_likelihood.py::test_mask_data_and_quadratic_form
PASSED
...
============================== 2 passed in 5.41s ===============================
```

The test reads the mask, the data vector and the covariance named in
the frozen 3×2pt `.dataset` file. It keeps the rows that pass the mask
and solves $`C\,x = r`$ with numpy for a known residual $`r`$. The
compiled likelihood must give the same
$`\chi^2 = r^{\mathsf T} C^{-1} r`$. A reader that inverts the full
covariance, instead of the block of kept rows, fails the test.

A second check scores the theory vector returned by the likelihood
again and requires the same Cobaya log-likelihood at that point.

# The sector-ladder cache check <a name="cache_ladder"></a>

Between evaluations, CosmoLike reuses the internal tables whose input
parameters did not change instead of rebuilding everything, and a
reuse bug returns a prediction that belongs to an earlier parameter
point. This check requires exact cache behavior: every parameter step
must change the prediction, and the same ladder walked in reverse must
reach the same final vector bit for bit. The CosmoLike core README
explains the shared mechanism in its section
"The sector-ladder cache check".

CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration).

A second model walks the ladder in reverse order. After a step that
changes every sector at once, a return to the final point must
reproduce the stored vector and $`\chi^2`$.

Each shear-calibration step changes the multiplicative shear
calibrations $`m_i`$ of the source bins $`i`$. The step must multiply
each entry of the prediction by the ratio of its new to its old
calibration factor, with a relative error of at most $`10^{-12}`$. The
factor of an entry depends on its probe:

- cosmic shear ($`\xi_\pm`$ of source bins $`i`$ and $`j`$): $`(1+m_i)(1+m_j)`$;
- galaxy–galaxy lensing ($`\gamma_t`$ with source bin $`j`$): $`(1+m_j)`$;
- galaxy clustering ($`w(\theta)`$): no factor, so these entries stay the same.

Setting the parameters to the values they already have must keep the
vector the same bit for bit.

**Table 23.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

## Running the sector-ladder cache check <a name="cache_ladder_running"></a>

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

**Step :two:**: Run the cache checks. Run one of these alternatives.

NLA and TATT:

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

NLA only:

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

The output (excerpt):

```text
test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
  example2, NLA: forward parameter order. Cobaya caching is bypassed; native caches are tested.
    changing As_1e9, H0, omegam
      step 1: PASS data vector changed after the parameter update
      step 2: PASS data vector changed after the parameter update
    ...
PASSED
========================= 1 passed in 63.52s (0:01:03) =========================
```

# Setting sequences <a name="setting_sequences"></a>

Interactive work, a notebook for example, changes settings on an
already initialized likelihood instead of restarting Python, and a
missed internal reset would then leave part of the prediction at the
old setting. This check requires bit-for-bit agreement with a clean
start for every supported change, and a clear refusal for every change
the loaded data layout cannot survive. The CosmoLike core README
explains the shared mechanism in its section
"Setting sequences".

The comparison runs against a new process that saw only the final
settings, and a refusal must print a message that names the required
reinitialization.

The sequences start from the cosmic-shear example (four source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

**Native table ownership.** A loaded table belongs to the configuration
that installed it: after a switch, the prediction must stay valid or
the native code must stop with a message that names the fix. The
ownership check runs eight
transitions, each in its own worker process, for loaded survey data,
angular bins, baryon principal components and FAST-PT tables.

## Running the setting sequences <a name="setting_sequences_running"></a>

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

**Step :two:**: Run the setting sequences.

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

For example, the source-bin sequence reports:

```text
step 2: 1872 entries, in-process == fresh
PASS step 2: exact equality, no numerical tolerance
step 3: 1300 entries, in-process == fresh
PASS step 3: exact equality, no numerical tolerance
```

Here the number of source bins goes back from five to four.

**Step :three:**: (optional) List the exact pytest node IDs that can be
selected, without evaluating a model.

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/des_y3/tests/data_vector/test_cache_consistency.py
```

The output (excerpt):

```text
data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_tatt
data_vector/test_cache_consistency.py::TestSettingSequences::test_S10_second_model_after_initial_setup
...
13 tests collected in 0.01s
```

The empty `addopts` turns off the default verbose options of the
project for the listing. To run one test, copy a printed
`file::class::method` after `pytest -s -v`, with the project path of
Step :two:.

**Step :four:**: Run the transitions of the ownership check.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_cache_transitions.py::test_native_cache_transition
```

The output (excerpt):

```text
test_cache_transitions.py::test_native_cache_transition[data-]
  PASS data: all reset and restoration assertions passed
PASSED
...
============================== 8 passed in 45.07s ==============================
```

Each case name is printed in brackets. Valid round trips must exit
with status zero. Wrong bin edges, missing baryon components and
out-of-date FAST-PT tables must exit with status 1 and print the
message for that case. The pass line says which outcome the test checked.

# The photo-z convention checks <a name="photoz_conventions"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors, and the analysis reads the resulting source and lens
redshift distributions $`n(z)`$ from tabulated files. Those files do
not state where each tabulated value sits inside its bin or how to
interpolate between rows, so the code fixes these conventions, and
this check measures how much each alternative convention moves the
prediction. The interpolation alternatives sit far below the survey
precision; only the half-bin shift of the z-column reading matters.
The CosmoLike core README explains the shared mechanism in its section
"Photo-z convention checks".

The test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process. Table 24 lists the conventions.

**Table 24.** Redshift-distribution conventions: the default and the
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
each alternative and the default again (Table 25).

<!-- results: photoz_conventions -->
**Table 25.** Fit χ² of the default convention and distance of each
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
CAMB. It changes one reading convention, reconstruction or
interpolation choice at a time; the sampled curves and their bin means
must update, and restoring the choice must recover the original values
bit for bit.

## Running the photo-z convention checks <a name="photoz_running"></a>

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

**Step :two:**: Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

The output (excerpt):

```text
test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
  chi2 report (example1, NLA):
    default: chi2 = 0.000000 (frozen reference 0.000000)
    linear  : delta^T C^-1 delta vs default = 4.964492e-04
    steffen : delta^T C^-1 delta vs default = 2.559389e-05
    Z_MID   : delta^T C^-1 delta vs default = 3.546734e-01
PASSED
...
```

**Step :three:**: (optional) Regenerate Figures 9 and 10 in a new
output folder, which keeps the published images intact.

```bash
python projects/des_y3/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/des_photoz
```

- The command writes `/tmp/des_photoz/photoz_zmid_dxi.png` and
  `/tmp/des_photoz/photoz_interp_dxi.png`.
- Without `--output-dir`, it overwrites the two published PNGs next to
  the script in `tests/data_vector/`.

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default cubic spline with left bin edges, the
sample-point (`Z_MID`) reading, linear interpolation and Steffen
interpolation. Each panel compares one pair of source bins with the
default prediction. The command does not save the prediction vectors.
Each figure run therefore evaluates the models again.

**Run the redshift-table state checks** (the section
[Redshift-table state](#nz_cache_roundtrip)). These steps use the
threads set at the start of this section.

**Step :one:**: Run the synthetic histogram checks. Run one of these
alternatives.

Every synthetic histogram check:

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nz_cache_roundtrip.py
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_zmid_convention_round_trip[False-0-3]
PASSED
...
============================== 16 passed in 0.27s ==============================
```

Each test name gives the choice under test, and each pass line names
the restored convention or interpolation.

Only the histogram-plus-Akima reconstruction, on uniform and irregular
redshift bins:

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nz_cache_roundtrip.py::test_histogram_reader_refinement
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_histogram_reader_refinement[False-3]
  PASS uniform histogram: preparation factor 3, lookup refinements agree at rtol=atol=2e-13; requested thread limits 1 and 8 give exactly equal results
PASSED
...
============================== 6 passed in 0.15s ===============================
```

Its six cases compare 2,001 evaluation points. Each pass line
gives the bin spacing and the preparation factor. A finer lookup table
must agree within relative and absolute tolerances of
$`2\times10^{-13}`$. Going from one OpenMP thread to the configured
thread count must give exactly equal arrays.

# Baryonic feedback checks <a name="baryon_checks"></a>

Baryonic feedback is the change of the small-scale matter power by
gas processes in halos, which the likelihood represents with optional
feedback models. These checks measure the numerical error of the MCMC
settings with each feedback model turned on, and they confirm that
each feedback prediction still equals its frozen value. The CosmoLike
core README explains the shared mechanism in its section
"Baryonic feedback: accuracy and drift".

The test script labels the accuracy checks BF and the drift tests BD.

The suppression-table check applies an external
suppression table to the nonlinear power. It checks that the linear
power stays the same and that clearing the table restores the
nonlinear power of the default calculation.

## Running the baryonic feedback checks <a name="baryon_running"></a>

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

**Step :two:**: Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

The output (excerpt):

```text
test_matter_power.py::TestBaryonAccuracyAdvisory::test_bf0_one_knob_at_a_time
  building the default model (spk akino) ...
  evaluating (writes the synthetic vector) ...
  building the pushed model (accuracyboost 1->3) ...
  evaluating against the synthetic vector ...
    ...
PASSED
...
================= 8 passed, 17 deselected in 250.87s (0:04:10) =================
```

**Step :three:**: Check the frozen feedback predictions and the external
suppression table.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"
```

The output (excerpt):

```text
test_matter_power.py::TestBaryonDrift::test_bd1_spk_power_law
  evaluating the fiducial point ...
------------------------------------------------------------------
DRIFT: BD1: SP(k), power-law fb relation
  chi2 against the frozen feedback vector = 0.000000
    ...
PASSED
...
================ 8 passed, 17 deselected, 2 warnings in 57.11s =================
```

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value.
The repeatability checks evaluate the same point on its own and again
after nine other evaluations, with the configured OpenMP threads, and
compare the two scores. The test script labels the drift checks E1
(shear) and E3 (3×2pt), and the repeatability checks E2 and E4.

The repeatability check compares scores at one thread setting; the
distance between the EMUL2 and CAMB predictions belongs to the section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

## Running the frozen emulator checks <a name="advisory_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
repeatability checks compare scores at this thread count.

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

**Step :two:**: Run the drift and repeatability checks of cosmic shear
and 3×2pt.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The shear check printed:

```text
  chi2 (this run)     = 0.000934
  frozen reference    = 0.000934
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
```

The absolute drift of the score must be below 0.2. If the check
fails, inspect these items before you replace any reference:

- the frozen input;
- the [reference score](../frozen/reference_chi2.json);
- the installed emulator weights;
- the likelihood settings.

**Read a repeatability result.** For the same shear model:

```text
  fresh-model chi2    = 0.00093358
  10th of 10 in a row = 0.00093358
  |delta chi2|        = 0.00000000   (consistent)
```

The two scores must agree within $`10^{-4}`$. If they do not, rerun the
reported pytest node (the `file::class::method` name of the test) with
the same thread settings. Then inspect the cached state that the
parameter changes in between leave behind.

# Scale-cut diagnostics <a name="scale_cut_diagnostics"></a>

A scale cut removes the data points that depend on wavenumbers outside
the trusted range of the matter-power model, and choosing one requires
knowing which wavenumbers each observable responds to. These
diagnostics compute that response for the shear observables; they
describe the sensitivity of the measurement and remove no survey bins.
The checks require finite responses and cumulative responses that stay
between $`-10^{-6}`$ and 1.01, with the margins allowing for
integration error near the endpoints.

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, a notebook can compute the response of a shear
spectrum $`C_\ell`$ or correlation function $`\xi_\pm(\theta)`$ to the
matter power at each wavenumber, per logarithmic wavenumber and
normalized. The cumulative response is the fraction of the *absolute*
response below a chosen wavenumber.

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 11.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses; bottom: cumulative fraction of the
absolute response.

The default grid has 497 logarithmically spaced wavenumbers plus the
three wavenumbers of the pytest checks ($`k`$ = 0.05, 0.2 and
1 $`h/\mathrm{Mpc}`$). Refining from 252 to 500 total samples barely
changes the interpolated signed curves, so the grid has converged.

In the top panels of Figure 11, each curve is divided by its largest
absolute value over the plotted range; the cumulative fraction in the
lower panels runs from low to high wavenumber. For source bins 1 and 2 at 54 arcmin,
modes up to $`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give most of the absolute
$`\xi_+`$ response and almost none of the $`\xi_-`$ response (Figure 11,
bottom).
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The UV-fraction cut splits the power spectrum of each lens bin at
$`k_{\rm max}/D(z)`$ into a low-wavenumber (IR, infrared) and a
high-wavenumber (UV, ultraviolet) part. Here $`k_{\rm max}`$ is the cut
at $`z = 0`$, in $`h\,\mathrm{Mpc}^{-1}`$, and $`D(z)`$ is the linear
growth factor normalized at zero redshift. The cut projects both parts into angular bins and keeps
bins, from large angles down, until the UV fraction reaches 5%.

The test runs the cut with three projection methods: Limber, FKEM and
low-rank SVD (the section [The non-Limber checks](#nonlimber_checks)
defines them).

**Which modes contribute to clustering at a nonzero quadratic bias?**
The pytest command of the clustering scale cuts (the section
[Running the scale-cut diagnostics](#scale_cut_running)) only runs
assertions. A separate calculation evaluates FKEM and rank-16 SVD at the
same fiducial with nonzero quadratic bias. It sets `lmax_nonlimber` and
`nonlimber_lowrank_lmax` both to 250 and turns both early exits off
(the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance));
Figure 12 shows the result.
The section [The non-Limber checks](#nonlimber_checks) gives the model
and the biases.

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

**Step :two:**: Run the shear checks.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py
```

The output (excerpt):

```text
test_scale_cut_diagnostics.py::test_dlnC_ss_dlnk
PASSED
...
============================== 4 passed in 5.04s ===============================
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space and compare single calculations with the
  matching batch entries.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

For nonempty EE entries, the result at the largest cutoff must be at
least that at the smallest, within $`10^{-6}`$. The Fourier grid includes
$`\ell=3`$ and 10 to test the low-multipole integration branch.

**Step :three:**: Evaluate the frozen shear model and save the
shear-response PNG, with an array file next to it.

```bash
python projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/scale_cut_responses.png
```

**Step :four:**: Redraw from the arrays of Step :three: without
evaluating a model. After an end-to-end run, the figure is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/scale_cut_responses.png`
(replace the path in the command below).

```bash
python projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/scale_cut_responses.png
```

**Run the clustering scale cuts** (the section
[Clustering scale cuts](#clustering_scale_cuts)). These steps use the
threads set at the start of this section.

**Step :one:**: Run the Limber, FKEM and low-rank SVD projections
together.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

The output lists the residual $`w_{\rm IR}+w_{\rm UV}-w`$, the maximum
UV fraction and each lens bin's smallest kept angle. With the cut off,
the code must recover the unfiltered $`w(\theta)`$: exactly for Limber,
within the test tolerances for the non-Limber engines. A tighter cut
must keep a subset of a looser cut's angular bins.
Restoring the original settings must recover the initial data vector
bit for bit.

Part of the output for the FKEM engine (the Limber and SVD blocks have
the same lines):

```text
    FKEM: driver 0.037 s, 5 lens bins x 26 angular bins
    FKEM, lens bin 0: max |w - w_gg_tomo|/max|w_gg_tomo| = 1.91e-05
    ...
    FKEM, k_max = 0.1: max |w_IR + w_UV - w|/(|w_IR| + |w_UV|) = 3.491e-14
    ...
    FKEM: w_gg_scale_cuts_tomo, 13 cuts in 0.49 s
    FKEM, k_max = 20.0: max UV fraction = 1.972e-04
    FKEM, lens bin 0: theta_min [arcmin] = 900 900 516 516 167 133 106 67.3 53.7 42.8 34.1 21.7 2.83
    ...
PASSED
```

**Step :two:**: Recompute the window curves and Figure 12 in a fresh
directory.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output /tmp/des_bias225
```

**Step :three:**: Redraw from the saved arrays without evaluating a
model. After an end-to-end run, the study folder is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/nonlimber_bias225`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output /tmp/des_bias225
```

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. These checks measure
that difference where the analysis sees it, in the predicted data
vectors, as the distance $`\Delta\chi^2`$ with the survey precision.
Because two models are compared, the pass conditions are structural:
the distances must be finite and nonnegative, and turning feedback on
must change the prediction.

**Mechanism.** Test NL1 predicts cosmic shear and test NL2 predicts the
full 3×2pt data vector, at the same ten cosmologies. At each point,
three calculations of the nonlinear matter power use the same linear
CAMB power, intrinsic alignments, redshift distributions and scale
cuts. Table 26 lists the three calculations.

**Table 26.** The three nonlinear prescriptions.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$, where EE2 has no boost, the EE2 prediction uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

Each HMCode prediction is scored against the EE2 prediction with the
$`\Delta\chi^2`$ of the section
[Overview of the tests](#the_tests), on the selected
mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

The medians and ranges of Table 27 run over the ten cosmologies, with
the frozen survey mask.

<!-- results: hmcode2020_vs_ee2 -->
**Table 27.** Distance of each HMCode2020 prediction from EE2 over ten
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

**Step :two:**: Run cosmic shear and 3×2pt with the frozen survey mask.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The output (excerpt):

```text
test_matter_power.py::TestHalofitVsEE2::test_nl1_halofit_vs_ee2_cosmic_shear
  EE2 cosmology  1/10 evaluated (1.51 s)
  EE2 cosmology  2/10 evaluated (1.40 s)
  EE2 cosmology  3/10 evaluated (1.42 s)
  EE2 cosmology  4/10 evaluated (1.43 s)
    ...
PASSED
...
================= 2 passed, 23 deselected in 116.88s (0:01:56) =================
```

The two files in `chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step :three:**: Redraw the prediction distances from the two saved
tables: in `chains/nonlinear_comparison/frozen` after
Step :two:, in
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures`
after an end-to-end run.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --redraw projects/des_y3/chains/nonlinear_comparison/frozen
```

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
The shared checks (the CosmoLike core README, section "The CFASTPT vs FAST-PT sweep")
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

Test 15 runs the sweep on cosmic shear, test 16 on the 3×2pt likelihood
and test 17 on the 2×2pt likelihood. In test 16, the frozen
configuration fixes the one-loop bias amplitudes (`DES_B2_*`) at zero.
The sweep therefore scores only the intrinsic-alignment tables, on the
larger data vector. In test 17, the sweep scores the TATT tables
through galaxy–galaxy lensing alone.

The frozen FAST-PT checks also compare the fit χ² with its own frozen
reference (allowed drift 0.2) and print the difference of the two fit χ² values, FAST-PT minus
CFASTPT, next to its frozen value.

`--mask` accepts two options:

- `frozen` (default): the scale-cut mask of the frozen snapshot
  (`data/3x2pt_baseline.mask`), which keeps 533 of the 900 data
  points;
- `ones`: keeps every point.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
entry of Table 28 is the largest prediction distance from CFASTPT over
those points, with the frozen mask. The refined calculation doubles
the two grid boosts of the Python FAST-PT block from 1 to 2:
`accuracyboost`, the density of its output table, and
`internal_accuracyboost`, the density of its convolution grid.

<!-- results: fastpt_grid_accuracy -->
**Table 28.** Largest distance from CFASTPT over 30 TATT points, at the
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

Table 28 lists the largest distance at the MCMC settings, with the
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
  -k "TestCfastptVsFastptSweep or TestFastptTatt"
```

The output (excerpt):

```text
test_matter_power.py::TestFastptTatt::test_9_fastpt_example1_tatt
  evaluating the fiducial point ...
------------------------------------------------------------------
TEST 9: example1 (cosmic shear, TATT+FASTPT) chi2 vs frozen reference
  chi2 (this run, FASTPT)  = 0.006439
    ...
PASSED
...
================= 5 passed, 20 deselected in 77.91s (0:01:17) ==================
```

**Step :three:**: Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep or TestFastptTatt" --high=1
```

**Step :four:**: Redraw the saved comparison. After an end-to-end run,
the record is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/fastpt_grid_comparison.json`
(replace both paths in the command below).

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.png
```

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The original code:

- rebuilt the emulator at every call;
- ran its interpolation loops serially;
- could not hold the 111 redshifts the likelihood requests in its fixed
  101-redshift buffer;
- leaked memory.

The Cocoa build constructs the emulator once, caches its data,
evaluates in parallel and interpolates bilinearly instead of
bicubically. The change of interpolation is why these tests compare the
final shear prediction of that build with the unmodified EE2 code. The
README of the modified build, `external_modules/code/euclidemu2/README.md`,
section "Cocoa modifications to EuclidEmulator2", has the details.

The tests pass when:

- the shear prediction distance stays below $`\Delta\chi^2 = 0.2`$ at
  every cosmology (Figure 15);
- the repeated-evaluation check gives the same result after nine other
  cosmologies.

The CosmoLike core README explains the shared mechanism in its section
"The EE2 modification tests".

EE2 multiplies the linear matter power by a nonlinear boost. The
Cocoa C++ implementation interpolates the redshift, wavenumber and
principal-component entries in parallel, and the threads share no
interpolation state that they modify.

The modified build keeps its C++ implementation in `src/emulator.cxx`
and its Python interface in `src/euclidemu2.pyx`, under
`external_modules/code/euclidemu2/`.

Cocoa returned identical boost arrays at 1, 4 and 5 OpenMP threads.
On the likelihood's grid of 111 redshifts by 1,500 wavenumbers, the
boost differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference.
In Figure 15, the color gives the shear prediction distance Δχ²,
computed after the projection with the survey covariance.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 15.** Ten shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.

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

**Step :two:**: Run the comparison with the unmodified EE2 code and the
repeated-evaluation check.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py::TestEE2Modifications
```

The output (excerpt):

```text
test_matter_power.py::TestEE2Modifications::test_x18_ee2_modifications_vs_original
  cocoa cosmology  1/10
  cocoa cosmology  2/10
  cocoa cosmology  3/10
  cocoa cosmology  4/10
    ...
PASSED
...
========================= 2 passed in 63.99s (0:01:03) =========================
```

The first check prints the ten shear prediction distances to the
unmodified EE2 code and their maximum. Pytest skips the check
if the local checkout lacks commit `ff59f66` of the unmodified code. The
second check evaluates the fiducial on its own and again after nine
other evaluations. The two fit χ² values agree to eight printed
decimals.

**Step :three:**: Repeat the matched comparison in a new directory.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/des_ee2
```

**Step :four:**: Redraw without evaluating cosmologies, from the saved
vectors and record of Step :three:. After an end-to-end run, the folder
is `chains/data_vector_tests/JOB_ID/tests/data_vector/figures/ee2_modifications`
(replace the folder in the command below).

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/des_ee2
```

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendix <a name="appendix"></a>

## :interrobang: FAQ: What do the terms of this guide mean? <a name="terms"></a>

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
- **IA, NLA, TATT**: intrinsic alignments (IA) are the alignments of
  galaxy shapes by the tidal field, which add to the lensing signal. NLA
  (nonlinear alignment) models them with an amplitude $`A_1^1`$ and a
  redshift power-law index $`A_1^2`$. TATT (tidal alignment and tidal
  torquing) adds a tidal-torquing amplitude $`A_2^1`$, its index $`A_2^2`$
  and a density weighting $`b_{\rm TA}`$. The examples of this project
  use TATT; the checks run both models.
- **Limber, non-Limber, FKEM**: the Limber approximation projects the
  three-dimensional power spectrum with one wavenumber per distance; a
  non-Limber projection keeps the integral over wavenumber, with
  spherical Bessel functions. FKEM is the non-Limber method of Fang,
  Krause, Eifler and MacCrann ([arXiv:1911.11947](https://arxiv.org/abs/1911.11947)),
  explained in the section [The non-Limber checks](#nonlimber_checks).
- **Early exit**: below `lmax_nonlimber`, the non-Limber calculation of a
  lens bin or a lens–source pair stops once it agrees with Limber within
  a tolerance (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`); the
  section
  [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
  explains it.
- **EE2**: EuclidEmulator2, an emulator of the gravity-only nonlinear
  matter power spectrum.
- **EMUL2**: the hybrid emulator pipeline; neural-network emulators
  replace CAMB, while CosmoLike computes the projections.
- **$`\Delta\chi^2`$**: the distance between two predicted data vectors,
  weighted by the survey covariance (the section
  [Overview of the tests](#the_tests)).
- **MCMC and postprocessing settings**: the MCMC settings are the
  numerical settings a chain (Markov chain Monte Carlo) runs with. The
  postprocessing (post) settings are stricter settings applied after the
  chain, when its samples are evaluated again and reweighted (importance
  sampling).
- **w0waCDM, CPL**: ΛCDM with a dark-energy equation of state that
  changes with the scale factor $`a`$, $`w(a) = w_0 + w_a(1 - a)`$, the
  Chevallier–Polarski–Linder (CPL) form. ΛCDM is $`w_0 = -1`$, $`w_a = 0`$.
- **FoM**: the figure of merit of a Fisher forecast, the inverse area of
  the forecast ellipse of a parameter pair (the section
  [What the FoM measures](#fom_definition)).

## :interrobang: FAQ: What does the end-to-end run do? <a name="run_stages"></a>

The run is ten stages. `run_end_to_end.sh` holds stage 0 and sources four
part scripts for the others: [run_numerical_accuracy.sh](run_numerical_accuracy.sh)
(stages 1, 2, 4, 5 and 6), [run_frozen_regression.sh](run_frozen_regression.sh)
(stage 3), [run_hybrid_emulator.sh](run_hybrid_emulator.sh) (stage 7) and
[run_fom_convergence.sh](run_fom_convergence.sh) (stage 8). Stage 9, the
figures, runs at the end of the part each figure belongs to.

- **Stage 0, checks**: the workers, the baseline yamls, the unit tests and
  the w0wa replays (`generate_frozen_reference.py`, the shared unit tests,
  `test_w0wa_accuracy.py`).
- **Stage 1, samples**: the test points, drawn from the Fisher summaries
  (`fisher_region.py`, `generate_frozen_reference.py`; the section
  [Cosmologies and nuisance parameters](#native_integration_points)).
- **Stage 2, selections**: the MCMC and postprocessing settings
  (sections [Native integration](#native_integration_accuracy),
  [non-Limber checks](#nonlimber_checks)), in this order:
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
- **Stage 3, fiducial checks**: the frozen snapshots, FAST-PT, the photo-z
  conventions, the scale cuts and HMCode2020 against EE2 (pytest of this
  folder, `generate_photoz_convention_figure.py`,
  `test_scale_cut_diagnostics.py`, `test_matter_power.py`; the section
  [Frozen regression and likelihood checks](#frozen_regression)).
- **Stage 4**: the [N-random-models check](#nmodels_check)
  (`generate_frozen_reference.py`, `test_accuracy.py`).
- **Stage 5**: the [CAMB and CosmoLike cost diagnostic](#accuracy_cost)
  (`test_accuracy.py`, `cost_diagnostic_table.py`).
- **Stage 6**: [ΛCDM against w0waCDM](#lcdm_w0wa_accuracy), the
  CosmoLike postprocessing and the combined postprocessing score
  (`test_w0wa_accuracy.py`, `score_w0wa_broad_baseline.py`,
  `score_w0wa_table1_post.py`).
- **Stage 7**: the [hybrid-emulator test](#hybrid-emulator-accuracy-test),
  EMUL2 against CAMB (`compare_emulator_camb.py`).
- **Stage 8**: the [FoM convergence](#fom-convergence) screens, only with
  `--with-fisher` (`check_fom_convergence.py`).
- **Stage 9**: the figures (the `plot_*.py` scripts).

After a run, [publish_run.sh](publish_run.sh) copies its records into
`tests/` (developers, [Publishing a run's records](#publish_run)), and
[update_readme_results.py](update_readme_results.py) writes every table
and figure of this guide from them ([Updating every figure and table of
this README](#readme_update)).

## :interrobang: FAQ: What does each test file do? <a name="test_files"></a>

**Table 29.** What each test file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race-condition check). |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings at focused and broad points; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| [test_w0wa_accuracy.py](test_w0wa_accuracy.py) | Score the full MCMC settings against a stable refined calculation at 25 focused and 25 broad w0wa points for shear and 3×2pt. |
| [score_w0wa_broad_baseline.py](score_w0wa_broad_baseline.py) | Score the ΛCDM MCMC settings on the same 25 broad w0wa points and compare them with the selected w0wa settings. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and the Cocoa EE2 build with the unmodified EE2 code. |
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
| [update_readme_results.py](update_readme_results.py) | Redraw every figure and write every result table of this README from a run (section [Updating every figure and table of this README](#readme_update)). |

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster: one node, 18 MPI ranks × 5 OpenMP
threads, 9 ranks per socket, because each rank's threads must sit on
one socket of a 94-usable-core node (47 per socket). It is not adapted
to run on several nodes. The script requests
the `high_priority` partition, `user_qos_timeifler` QoS and `timeifler`
account. You can override these defaults with `sbatch` options.

<a name="memory_estimate"></a>**Before you submit: check the memory.** The finest settings of the
tests allocate large tables in every MPI rank (the warning in
[Running the native integration check](#native_integration_running)).
`estimate_memory.py` (in CosmoLike's `shared_test_units/`) reads the project's test settings, without building a model or starting
MPI, and prints the largest table estimate per rank and the total for
each rank count you give, against the memory of the machine.

**Step :one:**: Print the memory estimate of each rank count.

```bash
python external_modules/code/cosmolike_core/shared_test_units/estimate_memory.py projects/des_y3 --ranks 1 4 10 18 --memory-gib 450
```

`--memory-gib 450` is the memory of one node of the UofA example. Inside
a Slurm job the script reads the job's memory itself; on a laptop, omit
the option and it reads the memory available at start. A rank count
marked `OVER BUDGET` does not fit: use fewer MPI ranks, more OpenMP
threads per rank and a longer time limit. The estimate covers the
largest projection tables only, so leave room for CAMB, Python and the
other stages. On a laptop, even one rank may not fit the finest
settings: run those steps on a cluster.

**With a batch job:**

**Step :one:**: Check the scripts and saved inputs. From the main
`Cocoa/` directory with Cocoa activated (`source start_cocoa.sh`):

```bash
source projects/des_y3/tests/data_vector/check_end_to_end.sh
```

**Step :two:**: Submit one job. It runs the four
[parts of the tests](#run_tests) in one folder; the first run builds
missing TATT summaries before drawing native integration points. Run
one of these alternatives.

With the saved Fisher references:

```bash
sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
```

With the Fisher references and the FoM screens recomputed
(`--with-fisher`):

```bash
sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch --with-fisher
```

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=18 --ntasks-per-node=18 --ntasks-per-socket=9 \
  --cpus-per-task=5 --exclusive --time=24:00:00
```

**Step :two:**: Set 18 MPI ranks, five OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=18 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/des_y3/tests/data_vector/run_end_to_end.sh
```

The terminal shows each step and its result. The `STEP LOGS` line gives
the directory containing `<step>.log`: the launch commands, the MPI
bindings and the detailed output.

**What you get.** Results go to
`chains/data_vector_tests/<job id>/`, where
`summary.txt` lists every step with status and time. Resume an
interrupted run with `--resume`. The run computes with working copies
of the baseline yamls and lists, in `recommended_settings.tsv`, the
settings in which those copies end up differing; the apply and publish
commands, and `progress.txt`, are in the appendix section
[FAQ: What happens after a cluster run?](#hpc_details), and the update
of every figure and table of this README from the run in
[Updating every figure and table of this README](#readme_update).

## :interrobang: FAQ: What happens after a cluster run? <a name="hpc_details"></a>

In every command, replace `JOB_ID` with the ID that `sbatch` prints.

### Moving a run to a laptop

The run folder holds every record and figure, so a laptop can read the
results without the cluster.

**Step :one:**: On the cluster, from the activated `Cocoa/` folder,
pack the run folder. Run one of these alternatives. Keep the reference
store for publication, resuming or reuse by a later run; when none of
these is needed, the smaller archive leaves it out.

With the reference store:

```bash
tar -C projects/des_y3/chains/data_vector_tests -cJf des_y3_run_JOB_ID.tar.xz JOB_ID
```

Without the reference store:

```bash
tar -C projects/des_y3/chains/data_vector_tests --exclude='*/data_vector/references' -cJf des_y3_run_JOB_ID.tar.xz JOB_ID
```

**Step :two:**: Print the checksum of the archive.

```bash
sha256sum des_y3_run_JOB_ID.tar.xz
```

**Step :three:**: On the laptop, from the activated `Cocoa/` folder, copy
the archive (`HOST` is the cluster login and `PATH_TO_COCOA` its
`Cocoa/` folder).

```bash
rsync -avP HOST:PATH_TO_COCOA/des_y3_run_JOB_ID.tar.xz .
```

**Step :four:**: Check that the checksum matches the one printed in
Step :two:.

```bash
shasum -a 256 des_y3_run_JOB_ID.tar.xz
```

**Step :five:**: Unpack it.

```bash
mkdir -p projects/des_y3/chains/data_vector_tests
```

```bash
tar -C projects/des_y3/chains/data_vector_tests -xJf des_y3_run_JOB_ID.tar.xz
```

The run is then at `chains/data_vector_tests/JOB_ID/`, where
the commands below read it. Git does not track `chains/`.

### Applying a report after the run

The run changes no yaml: its `recommended_settings.tsv` lists the
settings the run selected. The command below writes them into the
project's yamls: into an example yaml that states the setting, else
into the likelihood yaml (`likelihood/*.yaml`) that holds its default,
and into the w0wa MCMC examples. It never writes `tests/baseline_yamls/`.
Run it only if you decide to adopt the selection.

```bash
python projects/des_y3/tests/data_vector/apply_selected_settings.py --from-report projects/des_y3/chains/data_vector_tests/JOB_ID/recommended_settings.tsv --change-log projects/des_y3/chains/data_vector_tests/JOB_ID/yaml_changes.tsv
```

**Review the yaml changes before you commit.**

If a yaml changed after the run, the command leaves that yaml as it is,
prints the key's value in the file, in the run and in the report, and
exits with status 1. Apply that line of `recommended_settings.tsv` by
hand.

### Publishing a run's records (developers) <a name="publish_run"></a>

The published records under `tests/` change only when a developer
publishes a run:

```bash
source projects/des_y3/tests/data_vector/publish_run.sh projects/des_y3/chains/data_vector_tests/JOB_ID
```

It copies the run's records, figures and new reference-store entries
into `tests/`; copies the text records of the hybrid-emulator test
(`e5_<probe>/` of the run folder) and of the FoM screens (`fom_<probe>/`)
into their published folders; copies the run's working yamls into
`tests/baseline_yamls/`; and lists the changed files. Review them with
`git diff` before you commit.

### How the run works <a name="how-the-run-works"></a>

**Before the run.** [check_end_to_end.sh](check_end_to_end.sh) checks
that the scripts parse and answer `--help`, runs the steps that have a
no-model mode and redraws the committed figures; the w0wa
postprocessing figure needs the records of both probes, which the
first full run supplies. It prints the number of failed checks.

**Settings.** `COCOA_RANKS`, `OMP_NUM_THREADS`, `COCOA_RUN_NAME` and
`LAST_STAGE`; the header of [run_end_to_end.sh](run_end_to_end.sh)
explains them and the options.

**Resuming a run.** `--resume RUN_FOLDER` runs the unfinished steps in
order; the worker preflight runs at every start, since a resume can sit
on a new allocation. To rerun a finished step:

1. Set its `1` to `0` in `progress.txt`, or delete its lines.
2. If the step crashed, delete the output folder it left.
3. Source `run_end_to_end.sh --resume RUN_FOLDER` again.

**When the run stops.**

- A failed setup step (one whose output later steps read, such as the
  run's yaml copies) stops the run.
- A failed test is recorded in `summary.txt`; the run continues.

**What the run writes.** Everything goes into the run folder
`chains/data_vector_tests/<run>/`; Table 30 lists its bookkeeping
files, and the sections that use the other files describe them.

**Table 30.** The bookkeeping files of a run folder.

| File | What it holds |
| --- | --- |
| `summary.txt` | the commits of each start, then one line per step: stage, name, status, seconds |
| `progress.txt` | `<step> 1` (finished) or `<step> 0` lines; the last line of a step is its state |
| `logs/<step>.log` | the output of each step |

**Notes.** The scripts read the yaml copies and records from the run
folder, never from the repository: `git status` stays clean after the
run. Never start two runs of the same project at the same time. The
SLURM log file name contains the job ID.

### Updating every figure and table of this README <a name="readme_update"></a>

Apart from Table 16, no result in this README is typed by hand. Each
result table follows a line `<!-- results: KEY -->` (invisible on
GitHub) and is written from a run's records by
[update_readme_results.py](update_readme_results.py); each figure is
redrawn from the same records by its producer. The text explains how to
read each table and repeats none of its numbers, so it stays correct
when a new run changes the tables. One command does the whole update,
from the run's tar or from its extracted folder.

**Step :one:**: Write every table and figure of the run into one
folder.

```bash
python projects/des_y3/tests/data_vector/update_readme_results.py --run des_y3_run_JOB_ID.tar.xz
```

A tar is extracted into `chains/data_vector_tests/JOB_ID/`
(a folder there is used as it is). The output goes to
`chains/readme_results/JOB_ID/`:

- `README_results.md`: every table under its key, ready to paste over
  the table that follows the same key in this README;
- `figures/`, `w0wa_accuracy/` and the three images next to this
  README (Figures 3, 9 and 10): every figure, under the path this
  README uses.

The terminal lists each figure as redrawn, copied from the run (the
photo-z figures, which need a model, and the hybrid-emulator figures,
which come from the run's `e5_<probe>/` folders) or FAILED, and each
table it could not write, with the record it misses. It exits with
status 1 if anything failed.

**Step :two:**: Install the tables and figures.

```bash
python projects/des_y3/tests/data_vector/update_readme_results.py --run projects/des_y3/chains/data_vector_tests/JOB_ID --install
```

It replaces the table after each marker of this README and copies the
figures into `tests/data_vector/`. Review the change with `git diff`
and commit it with the records of
[Publishing a run's records](#publish_run). Table 16 (the joint
refinement) has no marker: update it by hand from the records of the
joint-refinement step.

### What the job does not compute

- The bounded Fisher contour calibrations that define the
  Fisher-focused region of the hybrid-emulator test, unless
  `--with-fisher` runs `tests/fisher_region.py compute`
  before the focused draws (see the section
  [Regenerating the saved reference](#fisher_reference_regeneration)).
- The Fisher matrix of the quadratic-bias study, unless `--with-fisher`
  is given; without it the run draws the study's
  points from the published Fisher matrix.
- The refreeze of the frozen snapshot (see the section
  [FAQ: How can maintainers refresh the snapshot?](#refreeze)).

## :interrobang: FAQ: What are the stored references and receipts? <a name="reference_store"></a>

The accuracy scans compare each candidate setting with a much stricter
reference calculation, and that reference takes most of their run time,
so computed references are stored and reused.

**What is stored.** `tests/data_vector/references/` keeps the reference
vectors in Git LFS, with a plain-text `manifest.json` that lists each
entry's setting, points and checksums. An entry's key holds the
likelihood and step, the resolved numerical settings, the ordered
parameter points and the model physics; a change to any of these means
a new prediction. A stored entry whose file is only a Git LFS pointer
is computed again.

The w0wa selection stores three references per probe, and its CosmoLike
postprocessing scan two more (Table 31).

**Table 31.** The stored references of the w0wa checks, per probe.

| Entry | Points | Role |
| --- | --- | --- |
| `high` | 25 focused | stability reference: stricter than every candidate |
| `finer` | 25 focused | scoring reference (raises the k range, the integration levels and CAMB once more); every candidate is scored against it |
| `broad_finer` | 25 broad | the `finer` setting at the broad points |
| `post_reference`, `post_finer` | 25 broad | the two references of the CosmoLike postprocessing scan |

**When a stored reference is reused.**

- A scan looks in the current run and the published store for an entry
  with a matching key.
- For a missing w0wa reference, the tests also search earlier runs
  under this project's `chains/data_vector_tests/`: the earlier step
  must have finished successfully, with matching computation sources,
  key, stored numbers and checksums. The new run checks the mask,
  precision matrix and number of rows against a fresh prediction before
  saving a copy; keep the earlier run folder intact until the copy or
  publication is complete.
- Any change the key cannot see is the user's responsibility; Table 32
  sorts the usual changes.

The comparison schedules the focused and broad predictions together
over the MPI ranks, and trials that differ only in the per-probe
integration multipliers can reuse CAMB; neither changes which setting
is selected.

**How to force a recompute.** Pass `--recompute-references` to a scan,
to `run_end_to_end.sh` or to `run_uofa.sbatch`. With `--resume` it acts
only on the steps that still run, so a full recompute needs a new run
folder. A run writes new entries into its own store
(`tests/data_vector/references/` of the run folder), and
`publish --kind run` copies them into the committed store.

**Table 32.** What a change does to the stored references.

| Rechecked or recomputed without an option (the key or the computation sources change) | Needs `--recompute-references` | No recompute needed |
| --- | --- | --- |
| An edit of the CosmoLike C code or the project interface | A rebuild with another compiler or other library versions | An edit of a test or plot script |
| An update of CAMB or Cobaya | Any other change outside the key that can move the numbers | An edit of a README, comment or notebook |
| New data files, covariance, scale cuts or masks | | A comment in a yaml file |
| A physics setting: HMCode version, $`N_{\rm eff}`$, dark-energy model | | A selection rule or threshold (candidates are always computed again) |
| A reference setting of a scan | | A file of another project |
| A new sample (a focused or broad table) | | |

A reused vector is not always bit-identical to a new calculation; it
agrees within the cross-process computation noise of the store (about
$`10^{-11}`$ in $`\Delta\chi^2`$ for a TATT vector), far below every
test limit. This command re-evaluates the first point of one stored
reference and prints the difference as a $`\Delta\chi^2`$.

**Step :one:**: Re-evaluate the first point of one stored reference.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py --check-reference-store
```

**Receipts.** A receipt is a small file, `receipt.json`, that some
steps write next to their records: the checksums of the code, settings,
points and inputs the result was computed from. The end-to-end run
repeats such a step only when its receipt differs from the current
state, or with `--recompute-references`.

## :interrobang: FAQ: Which CAMB settings do the checks use? <a name="camb_baseline"></a>

The MCMC settings are the CAMB settings of the baseline copies of the
examples (`tests/baseline_yamls/EXAMPLE_EVALUATE1.yaml` for cosmic
shear, `tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml` for 3×2pt), equal
to the examples' pinned set and listed in Table 33.

The refined side of the accuracy and N-random-models checks raises
them to the CAMB values of Table 7 (the section
[Accuracy checks](#accuracy_checks)).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 33.** CAMB settings of the baseline copies of the examples (the MCMC settings).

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

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared checks (the CosmoLike core README, section "Frozen references and the race check")
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a fully resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples. Table 34 lists the saved files.

**Table 34.** Saved files of the snapshot.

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
(the CosmoLike core README section
"Frozen references and the race check"
explains why).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The file
`frozen/reference_chi2.json` also records when the references were
generated.

From the activated Cocoa directory of the section
[Running the tests](#run_tests):

**Step :one:**: Rebuild the snapshot.

    python ./projects/des_y3/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant
(fourteen values) and rewrites the manifest. It does not write the
baryonic-feedback vectors of `test_matter_power.py`.

The command keeps the stored vectors of the section
[The N-random-models check](#nmodels_check). Regenerate the
two reference archives (the section
[Running the N-random-models check](#nmodels_running)) when their
refined settings
or input coordinates change. The hybrid-emulator comparison reads its
benchmark and joint point tables from the separate
`tests/fisher_reference/` directories.

**Step :two:**: Write the baryonic-feedback vectors.

    python ./projects/des_y3/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.

## :interrobang: FAQ: Why do galaxy nodes cost more than shear nodes? <a name="node_cost"></a>

This FAQ counts the cost of the Limber integrals. In the Limber
approximation, CosmoLike computes an angular power spectrum as an
integral over the scale factor $`a`$ that it evaluates with
Gauss–Legendre nodes $`a_p`$ and weights $`w_p`$. In this project these
Limber integrals give cosmic shear and galaxy–galaxy lensing
(`adopt_limber_gs: 1`) at every multipole; galaxy clustering uses them
above `lmax_nonlimber` and in the Limber terms of FKEM.

CosmoLike measures distances in units of $`c/H_0`$. For two source bins
$`i`$ and $`j`$, cosmic shear ($`\kappa\kappa`$, from the lensing
convergence $`\kappa`$ of each source bin) is

```math
C^{\kappa\kappa}_{ij}(\ell) = \int da\,\frac{d\chi/da}{\chi^2}\,
W_i(a)\,W_j(a)\,P\!\left(\frac{\ell+1/2}{\chi(a)},\,a\right)
\approx \sum_p w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

where $`\ell`$ is the multipole, $`\chi(a)`$ the comoving distance,
$`d\chi/da`$ its derivative taken as a positive number
($`1/(a^2 H/H_0)`$ in these units), $`W_i`$ the lensing weight of source
bin $`i`$ and $`P`$ the nonlinear matter power spectrum at wavenumber
$`k = (\ell+1/2)/\chi(a)`$. The integral runs over the scale factors
where both weights are nonzero. At each node the
code computes $`\chi`$, $`d\chi/da`$ and the growth factor once, then
reads $`P`$ at every multipole in one batched table read, which is the
expensive step.

Cosmic shear places one set of nodes over the whole source redshift
range, and every pair of source bins uses it. In the sum above, only
$`W_i(a_p)\,W_j(a_p)`$ changes from pair to pair, and the code stores
these weights once per bin and node. The 10 pairs of the four source
bins therefore reuse the same $`P`$ reads and add only a product and a
sum each.

Galaxy–galaxy lensing ($`g\kappa`$) between lens bin $`i`$ and source
bin $`j`$, and galaxy clustering ($`gg`$) of lens bin $`i`$, have the same
form,

```math
C^{g\kappa}_{ij}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W^g_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
\qquad
C^{gg}_{ii}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
\left[W^g_i(a_p)\right]^2 P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

with the galaxy weight $`W^g_i`$ of lens bin $`i`$, but the sum runs over
nodes $`p \in i`$ placed inside that lens bin's narrow redshift range.
Each lens bin has its own nodes, at its own redshifts, so the code reads
$`P`$ again for every lens bin.

The galaxy weight of lens bin $`i`$ has two terms:

```math
W^g_i(a) = b_i\,W^{\rm gal}_i(a) + b^{\rm mag}_i\,W^{\mu}_i(a),
\qquad
W^{\rm gal}_i = n_i\big(z(a)\big)\,\frac{dz}{d\chi},
\qquad
W^{\mu}_i = \frac{3}{2}\,\Omega_m\,\frac{\chi(a)}{a}\,g_i(a).
```

Here $`b_i`$ is the linear galaxy bias of lens bin $`i`$, $`b^{\rm mag}_i`$
its magnification coefficient, $`n_i(z)`$ its normalized redshift
distribution and $`g_i(a)`$ the lensing efficiency of the lens sample of
bin $`i`$. Because distances are in units of $`c/H_0`$, the factor
$`(H_0/c)^2`$ of $`W^{\mu}_i`$ equals 1 and $`dz/d\chi = H(z)/H_0`$.

The first term, the galaxies themselves, is nonzero only inside the
bin's n(z) range, $`a_{\min,i} \le a \le a_{n(z),i}`$. The second,
magnification, uses $`g_i`$: the matter in front of the bin bends the
light of its galaxies, so the term is nonzero all the way from the bin
to the observer.

When $`b^{\rm mag}_i \neq 0`$, the integration range therefore widens
to the near edge of the source sample,
$`a_{\max} = 1/(1 + z_{\min,\rm source})`$. Let $`N`$ be the number of
nodes of one Gauss–Legendre rule at the chosen level and multiplier.
One rule spread over that whole range would put only a small fraction
of its nodes inside the narrow n(z) range, where the first term lives.
The code therefore uses two panels, a full rule on
$`[a_{\min,i},\, a_{n(z),i}]`$ and a second full rule on
$`[a_{n(z),i},\, a_{\max}]`$: $`2N`$ nodes instead of $`N`$.

DES Y3's examples include magnification, so every lens bin with a
foreground has two panels, and the counts below double.

At level 0 with unit multipliers, the number of power-spectrum reads
per multipole is:

- cosmic shear: 96 nodes, read once: **96**;
- galaxy–galaxy lensing: 64 nodes in each of the two panels of the five
  lens bins: **640**;
- galaxy clustering: 128 nodes in each of the two panels of the five lens
  bins: **1280**.

Doubling the shear multiplier adds 96 reads; doubling the
galaxy–galaxy lensing multiplier adds 640. That is why the scan of
integration settings (the section
[Finding the MCMC and postprocessing settings](#native_setting_scan))
counts galaxy nodes first.

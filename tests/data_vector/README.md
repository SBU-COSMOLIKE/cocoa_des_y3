# Data-vector and likelihood tests

# Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#run_tests)
3. [Native integration accuracy](#native_integration_accuracy)
4. [Accuracy checks](#accuracy_checks)
5. [The N-random-models check](#nmodels_check)
6. [Accuracy requirement: ΛCDM vs w0wa](#lcdm_w0wa_accuracy)
7. [The non-Limber checks](#nonlimber_checks)
8. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
9. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
10. [FoM convergence](#fom-convergence)
11. [Frozen regression and likelihood checks](#frozen_regression)
12. [The sector-ladder cache check](#cache_ladder)
13. [Setting sequences](#setting_sequences)
14. [The photo-z convention checks](#photoz_conventions)
15. [Baryonic feedback checks](#baryon_checks)
16. [Frozen emulator checks](#advisory_checks)
17. [Scale-cut diagnostics](#scale_cut_diagnostics)
18. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
19. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
20. [The EE2 modification tests](#ee2_tests)
21. [Appendix](#appendix)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project,
and they also look for bugs. They fall into four groups:

- **Numerical accuracy.** The numerical settings are accurate enough for
  the data vector in three regions of parameter space:
  - the fiducial point;
  - the focused points: Gaussian draws from the covariance of a Fisher
    forecast, 13 inside the joint 68% region and 12 between the 68% and
    95% contours, the region where the MCMC walkers concentrate their
    inference; a draw is kept only when it respects the analysis prior
    and the emulator box (the parameter range in which the emulators
    were trained);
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

The tests do not read the example yamls at the project root, but
baseline copies of those examples in `tests/baseline_yamls/`, which only
developers change, so every result in this folder can be reproduced
from the yaml that produced it. Each test record lists every setting it
used, and a report lists every setting in which a user's example differs
from its baseline copy. The checks use the CAMB settings of the
baseline copies of the examples (the MCMC settings) unless a section
says otherwise; the appendix section
[CAMB settings of the checks](#camb_baseline) lists them. One check
reads the root examples by design, because it tests the files users
run: `test_w0wa_accuracy.py --validate-production` checks that the
w0wa MCMC examples use the selected settings.

The tests compare their results with a saved snapshot of the project,
kept in `tests/frozen/`. It holds the frozen configurations, each a
complete Cobaya configuration with its evaluation point; the data they
read (data vectors, covariance, redshift distributions, masks, and the
generated TATT and feedback vectors); the reference $`\chi^2`$ of
every configuration and variant; and the refined vectors of the
points of the section
[The N-random-models check](#nmodels_check). The appendix section
[FAQ: What does this project's snapshot hold?](#frozen_copy) lists the
files. Throughout this guide, "native" refers to the CosmoLike C
library, as opposed to CAMB and the Python wrappers.

Many checks read the snapshot (the diagram below). The basic regression
checks of `test_examples.py` use three of its configurations, each one
fixed parameter point with the likelihood and settings of a baseline
example: cosmic shear (`EXAMPLE_EVALUATE1.yaml`), 3×2pt
(`EXAMPLE_EVALUATE2.yaml`) and 2×2pt (the same 3×2pt example, evaluated
with the 2×2pt likelihood). Each of these configurations has four
tests: the frozen-reference check and the race check, each run with the
two intrinsic-alignment models, NLA (nonlinear alignment) and TATT
(tidal alignment and tidal torquing).

- The frozen-reference check computes $`\chi^2`$ at the frozen point and
  requires it to stay within 0.2 of the value saved in the snapshot, so
  a change of the code or of its inputs shows up.
- The race check evaluates the fiducial point after nine other
  cosmologies and requires the same $`\chi^2`$ as a fresh evaluation. A
  race condition is a bug in which several evaluations in a row corrupt
  a later result; the cause is leftover internal state or OpenMP threads
  that write to the same memory, and either shows up here.

The CosmoLike core README explains both checks in its section
[Frozen references and the race check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
The TATT variants set these parameters:

    IA_model: 1
    DES_A2_1: 0.05
    DES_BTA_1: 0.05
    DES_A2_2: -1.51541

The frozen data and reference values are the inputs of the regression
and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

Each test file groups related calculations. Table 1 gives the
configurations and test numbers; the appendix section
[What each test file does](#test_files) describes each file.

**Table 1.** Configurations and test numbers of each test file.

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
value; a numerical error that is a fixed fraction of the signal then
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

Most checks pass or fail. A failed check shows as FAILED in pytest,
with the condition it broke and the measured value. The end-to-end run
records the failure, goes on with the other tests, and skips every step
that would write a yaml or a record from the failed result. A few
checks, the accuracy and emulator comparisons, are advisory: they
report their distances and never fail.

Many checks are shared: the same test code runs in several CosmoLike
projects, and only the project's examples, data and settings change. The
CosmoLike core README explains how each shared check works, in its
section [The shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks).
This guide records what DES Y3 runs and what it measured.

A test run writes only into its own folder under `chains/`, which the
repository does not track, so it never changes a file of the project.
After the run, a user can apply its recommended settings to the project
yamls, and a developer can publish its records into `tests/`; the
appendix section [Cluster run details](#hpc_details) gives both
commands.

A user can also run the checks on their own examples. The pytest option
`--yamls FOLDER` makes the checks that load an example while they run,
such as the hybrid-emulator checks of `test_emul2.py`, read another
folder with the same layout; with `--yamls projects/des_y3`, they test the
user's own examples. The frozen-snapshot checks keep the baseline
copies.

# Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:**: Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :three:**: Run the data-vector tests.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector
```

The pytest options do the following:

- `-s`: show the diagnostics that a check prints;
- `-v`: print the name and status of each test.

The standalone commands in this guide use the same setup. Some checks
run in a child process. The parent test checks the exit status and the
assertions. An error message printed by the C library does not by itself mean
that a check failed: the parent's exit-status and assertion checks
decide.

To run every test as one SLURM job on a cluster, see the appendix
section [Running the tests on a cluster](#hpc_mpi_accuracy).

# Native integration accuracy <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight, which the CosmoLike C library computes as a weighted sum at a
finite number of nodes. This section tests that integration: it compares
candidate integration settings with a much finer reference, at
integration level 7, and requires the MCMC setting to keep
$`\Delta\chi^2 < 0.2`$ at the [focused points](#the_tests). The
CosmoLike core README explains the shared mechanism in its section
[Accuracy checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy).

**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused points of cosmology and nuisance parameters.
2. Carry those settings into the fiducial checks of the section
   [Accuracy checks](#accuracy_checks), which change the CAMB and native grids one control at a time and then
   all together.
3. Test the accepted settings at 75 points, in the section
   [The N-random-models check](#nmodels_check): 25 focused points, 25
   [broad points](#the_tests) and 25 broad points with some parameters
   held at their fiducial values. This measures the combined error
   away from the fiducial point.

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The focused points set the accuracy needed for MCMC.
The points in the tails of the prior guide the settings for
postprocessing, which reweights a finished chain with another
likelihood setting.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. The configurations keep the frozen survey and
intrinsic-alignment inputs. They use the MCMC settings of the baseline copies; the appendix section
[CAMB settings of the checks](#camb_baseline) lists the CAMB ones.
The baseline copies state every option of the likelihood class.

`integration_accuracy` sets the global integration level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral, following a fixed ladder for each
observable (per panel; a lens bin of galaxy–galaxy lensing or
clustering has up to two panels):

    level L:                 0     1     2     3     4     5     6    >=7
    cosmic shear:           96   128   256   512  1024  2048  4096  8192
    galaxy-galaxy lensing:  64   128   256   512  1024  2048  4096  8192
    galaxy clustering:     128   256   512  1024  1024  2048  4096  8192

On top of the global level, three keys multiply the node count of a
single observable (Table 2). An observable X then integrates with

```math
N_X = \left\lceil N_L(X)\, f_X \right\rceil
```

nodes, where $`N_L(X)`$ is the ladder value at level
$`L`$ = `integration_accuracy` and $`f_X`$ is the multiplier of $`X`$
(`integration_accuracy_ss`, `integration_accuracy_gs` or
`integration_accuracy_gg`). For example, `integration_accuracy: 2`
with `integration_accuracy_gs: 4` gives galaxy–galaxy lensing
256 × 4 = 1024 nodes, while cosmic shear and clustering keep their
own multipliers.

**Table 2.** Integration keys, their MCMC settings and the reference of
the scan.

| Observable | Key | MCMC setting | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 2 |

The scan uses level 7 with local multipliers of 2 as its reference,
with 16384 nodes per integral. A finer setting, level 7 with
multipliers of 4, checks that the reference has converged: the two references agree far
below the 0.2 limit (the last column of Tables 5 and 6).

## Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses **25 focused and 25 broad
points per configuration**. Each draw varies the cosmology and the
nuisance parameters together. The points are drawn once, from a fixed
seed that the test saves, and every candidate integration setting is
evaluated at these same points, so a difference between two
candidates comes from the setting alone. A separate comparison covers the ten stress points: ten demanding
points taken from the 50-point numerical-accuracy check (the section
[Broad-prior stress points](#native_integration_selection) states how
they are chosen). The MCMC settings must give $`\Delta\chi^2<0.2`$
at every focused point.

For cosmic shear and 3×2pt, the focused points of each probe are read
from the saved hybrid-emulator point tables (the section
[Benchmarks and the physics guard](#emulator_benchmarks)). The points
keep
the complete rows of the bounded NLA Fisher draws that produced them,
so the correlations with the alignment amplitudes, photo-z shifts,
shear calibration and, for 3×2pt, lens biases survive. Samples from a
posterior can also supply points for this comparison.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

The largest level-0 distances over the 25 focused points were:

- cosmic shear: Δχ² = 1.4×10⁻³ (NLA) and 1.6×10⁻³ (TATT);
- 3×2pt: Δχ² = 6.2×10⁻³ (NLA) and 6.3×10⁻³ (TATT).

TATT reuses the NLA draws of each
probe and fixes its three extra coefficients at `DES_A2_1=0.05`,
`DES_BTA_1=0.05` and `DES_A2_2=-1.51541`. The TATT evaluations
therefore test the TATT response on the NLA draws. A separately sampled
TATT posterior would also vary the extra nuisance directions. Each
saved row keeps its row index in the Fisher sample.
[Shear NLA](figures/focused_shear_nla.txt) ·
[Shear TATT](figures/focused_shear_tatt.txt) ·
[3×2pt NLA](figures/focused_3x2pt_nla.txt) ·
[3×2pt TATT](figures/focused_3x2pt_tatt.txt)

## Broad-prior stress points <a name="native_integration_selection"></a>

This check measures the line-of-sight integration error in the prior
tails, where it is largest. At each stress point it compares the
prediction of a candidate integration setting with the level-7
reference, with CAMB and every other setting fixed, and scores the
difference as $`\Delta\chi^2`$. The section
[The 20-setting scan](#native_setting_scan)
selects the postprocessing setting as the first candidate below 0.2 at
every stress point of every likelihood; the MCMC requirement stays with
the focused points of
[Cosmologies and nuisance parameters](#native_integration_points).

The tail check takes ten demanding points from the 50 broad and held
points of the section [The N-random-models check](#nmodels_check), in
addition to the standard 25 broad points per configuration. Here $`A_s`$ is the primordial
amplitude, $`b_i`$ the linear bias of lens bin $`i`$, and "fid" marks
the fiducial value.

- Five points maximize $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ over
  the five lens bins.
- Five points keep $`\Omega_m`$, $`A_s`$ and the biases fixed and
  maximize the redshift slope of the alignment amplitude, `DES_A1_2`.

The check evaluates each point for cosmic shear, 2×2pt and 3×2pt, with
NLA and with TATT. A warm-up evaluation at the fiducial fills the
caches before the ten measurements.
[Source coordinates and seeds](../nmodels_points_example2.npz)

Table 3 lists the stress points that this guide names. $`A_1`$ is the
NLA alignment amplitude `DES_A1_1`, and `DES_A1_2` is its redshift
slope. The amplitude ratio is the largest
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ over the five lens bins. A
broad point varies all its parameters; a held point keeps
$`\Omega_m`$, $`A_s`$ and the five lens biases at the fiducial.

**Table 3.** Stress points named in this guide. Seeds name the rows of
the saved point table.
[All coordinates and seeds](../nmodels_points_example2.npz) ·
[Amplitude ratios](accuracy_nmodels75_example2_seed137.txt)

| Point | Seed | Draw | $`\Omega_m`$ | $`10^9A_s`$ | Amplitude ratio | $`A_1`$ | `DES_A1_2` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Broad point with $`A_1=-3.99`$ | 191 | broad | 0.416 | 3.43 | 3.2 | −3.99 | −1.01 |
| Broad point with $`A_1=-4.91`$ | 192 | broad | 0.263 | 2.65 | 3.6 | −4.91 | −4.05 |
| Broad point with $`A_1=-4.26`$ | 175 | broad | 0.432 | 2.41 | 2.9 | −4.26 | −4.57 |
| Held point with $`A_1=+4.23`$ | 174 | held | 0.300 | 2.10 | 1.0 | +4.23 | −0.88 |

Two of the high-amplitude points show why each draw must keep its own
correlated nuisance-parameter values instead of fixing them at the
fiducial. The broad points with $`A_1=-3.99`$ (seed
191) and $`A_1=-4.91`$ (seed 192) lie outside the marginal 95% Fisher
ellipses of alignment amplitude and redshift slope, for both probes.
[Alignment coordinates and marginal ellipses](figures/native_ia_fisher_ellipses.json)

At level 0 with unit multipliers, the point with $`A_1=-3.99`$ gives
the largest 3×2pt distances of the ten points, Δχ² = 3.44 (NLA) and
4.46 (TATT). The point with $`A_1=-4.91`$ gives Δχ² = 0.37 (NLA) and
0.38 (TATT).
[3×2pt NLA broad scan](figures/native_integration_3x2pt_nla.txt) ·
[3×2pt TATT broad scan](figures/native_integration_3x2pt_tatt.txt)

## Shear refinement for postprocessing <a name="native_integration_results"></a>

At the MCMC setting, some stress points fail the 0.2 limit, so
postprocessing needs a refined setting. This check asks whether raising
only the shear integration nodes is enough: it evaluates the ten stress
points at the refined candidate, compares each prediction with a
refined reference at the same parameters and survey precision, and
scores the difference as $`\Delta\chi^2`$.

Results for the postprocessing setting of cosmic shear and 3×2pt:
level 0 with `integration_accuracy_ss: 4` (`gs` and `gg` stay at 1).
The reference is level 7 with unit local multipliers.

**Table 4.** Maximum $`\Delta\chi^2`$ at the ten stress points.
[Per-seed distances](figures/native_shear_refinement.json),
[3×2pt distances and native run times](figures/native_postprocessing_ss_cost.txt).

| Likelihood | Max $`\Delta\chi^2`$, MCMC setting | Max $`\Delta\chi^2`$, postprocessing setting |
| --- | --- | --- |
| Cosmic shear, NLA | 3.2 | $`4.0\times10^{-4}`$ |
| Cosmic shear, TATT | 4.2 | $`4.1\times10^{-4}`$ |
| 3×2pt, NLA | 3.4 | $`4.7\times10^{-3}`$ |
| 3×2pt, TATT | 4.5 | $`4.7\times10^{-3}`$ |
## Per-observable multiplier test <a name="native_multiplier_test"></a>

The test raises `integration_accuracy_ss`, `integration_accuracy_gs`
and `integration_accuracy_gg` to 2, one at a time, at the frozen 3×2pt
fiducial.

**Step :one:**: Double one multiplier at a time.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_projection_quadrature.py
```

Only the block of the raised observable may change; every other entry
must stay the same bit for bit. For gs and gg, both Limber inputs of
the FKEM split must change too.

Resetting the multiplier to 1 must restore the vector. Setting
`integration_accuracy_gs: 2` in the YAML and through the notebook
setter must give the same result. The values 0, −1, nan and inf must
stop the run with an error message. The message names the setting and
says that it must be finite and positive.

The output:

```text
test_projection_quadrature.py::test_probe_quadrature_round_trip PASSED
test_projection_quadrature.py::test_invalid_probe_quadrature_factor[integration_accuracy_ss-0] PASSED
test_projection_quadrature.py::test_invalid_probe_quadrature_factor[integration_accuracy_gs--1] PASSED
test_projection_quadrature.py::test_invalid_probe_quadrature_factor[integration_accuracy_gg-nan] PASSED
test_projection_quadrature.py::test_invalid_probe_quadrature_factor[integration_accuracy_gs-inf] PASSED
============================== 5 passed in 6.06s ===============================
```

## The 20-setting scan <a name="native_setting_scan"></a>

The 20-setting scan measures the native accuracy and cost with CAMB
fixed. It walks a fixed selection order, from the fewest
Gauss–Legendre nodes up, and selects the first eligible setting with
$`\Delta\chi^2<0.2`$ at every stress point of every likelihood. A
setting is eligible when it also passes against the finer reference
and no control lies below the MCMC floor (level 0, unit multipliers).
The timings are reported only; the selection does not read them. These
measurements are advisory and apply to postprocessing.
[20-setting scan](figures/native_integration_selection.txt)

<img src="figures/native_integration_candidates.png" width="900" alt="DES Y3: 20 native settings, worst stress-point errors, and runtime relative to level 7 with local multipliers of 2">

**Figure 1.** The 20 native settings: largest error at the ten
stress points (upper panel) and change of the mean
CosmoLike time relative to level 7 with local multipliers of 2 (lower
panel). The gray band marks the setting selected for postprocessing.

In the upper panel of Figure 1, a marker above the 0.2 line means that
at least one stress point fails, not that every point fails. These
stress points are separate from the focused MCMC checks.

Tables 5 and 6 give three numerical comparisons:

- the MCMC setting (level 0, local multipliers 1, 1, 1) against the
  reference (level 7, local 2, 2, 2);
- the MCMC setting against the finer reference (level 7, local 4, 4, 4);
- the reference against the finer reference, which tests the
  convergence of the two refined calculations.

Table 5 uses the 25 focused points of the section
[Cosmologies and nuisance parameters](#native_integration_points).
Table 6 uses the ten stress points of the section
[Broad-prior stress points](#native_integration_selection). The two
point sets differ, so their maxima must not be compared row by row.

**Table 5.** Maximum Δχ² at the 25 focused points.

| Likelihood | MCMC vs<br>reference | MCMC vs<br>finer reference | Reference vs<br>finer reference |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 1.4×10⁻³ | 1.4×10⁻³ | 7.8×10⁻¹² |
| Cosmic shear, TATT | 1.6×10⁻³ | 1.6×10⁻³ | 9.0×10⁻¹² |
| 3×2pt, NLA | 6.2×10⁻³ | 6.2×10⁻³ | 8.1×10⁻¹² |
| 3×2pt, TATT | 6.3×10⁻³ | 6.3×10⁻³ | 9.4×10⁻¹² |

**Table 6.** Maximum Δχ² at the ten stress points.

| Likelihood | MCMC vs<br>reference | MCMC vs<br>finer reference | Reference vs<br>finer reference |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 3.22 | 3.22 | 6.8×10⁻⁹ |
| Cosmic shear, TATT | 4.23 | 4.23 | 6.8×10⁻⁹ |
| 2×2pt, NLA | 3.1×10⁻³ | 3.1×10⁻³ | 4.1×10⁻¹⁴ |
| 2×2pt, TATT | 3.1×10⁻³ | 3.1×10⁻³ | 4.1×10⁻¹⁴ |
| 3×2pt, NLA | 3.44 | 3.44 | 8.5×10⁻⁹ |
| 3×2pt, TATT | 4.46 | 4.46 | 8.5×10⁻⁹ |

[Focused scores](figures/focused_3x2pt_nla.txt) ·
[Both-reference stress-point scores](figures/native_reference_stability.tsv)

**Conclusion.** The focused points, which set the MCMC requirement,
reach at most Δχ² = 6.3×10⁻³ at the MCMC setting (Table 5); the
stress points are report-only there and reach 4.46
(Table 6). Eleven of the 20 candidates pass all six likelihoods at
all ten stress points. The postprocessing choice, the gray band of
Figure 1, is level 0 with local multipliers (4, 1, 1): the refinement
of the section
[Shear refinement for postprocessing](#native_integration_results).
Its largest
distance is Δχ² = 3.5×10⁻³ against both the level-7 (2, 2, 2) and the
finer (4, 4, 4) references, with CAMB and the other likelihood settings
fixed, and the sum of its six mean native times is 94% below that of
the level-7 (2, 2, 2) reference.
[Selection record](figures/native_integration_selection.txt).

The section
[Complete-model cost diagnostic](#accuracy_cost) tests these settings
together with the other numerical settings at one tested point, the
3×2pt broad point with $`A_1=-3.99`$ (seed 191). The focused tests support the faster
MCMC settings, so the tail result does not require raising the MCMC
settings.

## Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The stress-point timing comparison uses eight
OpenMP threads and one BLAS thread.

**Step :one:**: Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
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
costs for NLA and TATT, in `projects/des_y3/chains/native_integration/`.

**Step :four:**: Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `projects/des_y3/chains/native_integration`.

**Step :five:**: Redraw Figure 1 from a saved selection table.

```bash
python projects/des_y3/tests/data_vector/generate_native_integration_figure.py \
  projects/des_y3/chains/native_integration
```

Without an argument, the script redraws the published Figure 1 from
`tests/data_vector/figures`.

# Accuracy checks <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
section [Native integration accuracy](#native_integration_accuracy).
They read the frozen
configuration, report differences and do not change the project
settings.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC
settings and $`m_1`$ the prediction after a change of numerical
settings. Each check reports the prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$, with the same masked survey precision
and the same nuisance parameters in both evaluations. There are two
kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT.

The combined checks use the values of Table 7.
[Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

<a name="accuracy_raised_settings"></a>

**Table 7.** Raised settings of the combined accuracy checks (the high
controls).

| Setting | Raised value |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `lmax` (cosmolike) | 200000 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

At the frozen fiducial, the combined distances were:

- cosmic shear: Δχ² = 8.2×10⁻³ (NLA) and 8.3×10⁻³ (TATT);
- 2×2pt: Δχ² = 3.5×10⁻³ with both alignment models;
- 3×2pt: Δχ² = 7.1×10⁻³ (NLA) and 7.2×10⁻³ (TATT).

The combined distance includes the cross terms between the changes of
all settings.

Every likelihood YAML of this project and the notebook wrappers set
`internal_accuracyboost: 1.0`, which selects the exact single-grid
calculation. The default of the C library, 0.5 (in `structs.c`),
applies only when no caller sets the value. The scan of this project
measured $`\Delta^T C^{-1} \Delta \leq 10^{-9}`$ against the
single-grid calculation for values down to 0.27.

**Step :one:**: Use the activated environment and OpenMP settings from
[Running the tests](#run_tests).

**Step :two:**: Run the seven fiducial checks.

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

## Complete-model cost diagnostic <a name="accuracy_cost"></a>

**Diagnose a missed target.** The single-setting scan compares each
prediction with the MCMC baseline. To see whether a change moves the
prediction *toward* the reference, the cost diagnostic scores every
candidate against the same fully refined prediction. It uses the same
point, mask and covariance for every candidate.

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="DES Y3 3×2pt broad point with A_1 = −3.99: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 32 measured configurations">

**Figure 2.** Prediction distances of 32 measured configurations at the
3×2pt broad point with $`A_1=-3.99`$ of Table 3 (seed 191),
against the high-controls level-10 local ×4 reference and checked
against local ×8, with their full and CosmoLike costs relative to the
reference.

**Conclusion.** At the 3×2pt NLA broad point (seed 191), the MCMC
setting gives $`\Delta\chi^2=3.52`$. The postprocessing setting of the
native scan, level 0 with local multipliers (4, 1, 1), gives
$`\Delta\chi^2=0.12`$ against both references and takes 95% less run
time (99% less CosmoLike time) than the level-10 ×4 reference.

In Figure 2, a configuration passes only when it meets the 0.2 limit
against both references. Each timing is a mean over ten different
cosmology and nuisance points after a warm-up, with four OpenMP threads
and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Theory vectors and precision](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz)

**Step :one:**: In the activated Cocoa environment, set four OpenMP
threads and one BLAS thread for the timing comparison, with Step :two:
of the section [Running the tests](#run_tests).

**Step :two:**: Measure the 3×2pt broad point with
$`A_1=-3.99`$ of Table 3 (seed 191) against the high-controls vector
with local multipliers ×1. The high controls are the values of
Table 7. Choose a new output directory.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --seed 191 --output /tmp/des_accuracy_seed191_base
```

**Step :three:**: Score the saved vectors again against the
high-controls reference with local multipliers ×4. Check that reference
independently against ×8. Measure the setting selected by the native
scan with the other controls raised. The step reproduces the published
record without rerunning the first control grid.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --seed 191 --refine-from /tmp/des_accuracy_seed191_base \
  --native-selection projects/des_y3/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/des_accuracy_seed191_refined
```

**Step :four:**: Redraw the published panels of Figure 2 without
evaluating any models.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/des_y3/tests/data_vector/figures/accuracy_diagnostic
```

The accuracy of the MCMC settings for w0wa dark energy has its own
scripted test, in the section
[Accuracy requirement: ΛCDM vs w0wa](#lcdm_w0wa_accuracy)
(`test_w0wa_accuracy.py`, first `--preflight`, then `--run`).

The cost diagnostic itself also runs for another dark-energy model in
the code. Pass `--config` (a CAMB benchmark YAML of the model),
`--point` (a YAML file with the value of every sampled parameter) and
`--timing-points` (a header line and ten rows inside the model's
priors); start with `--dry-run`, then replace it with `--output <new
folder>`. Check that the refined reference of that model has converged:
the frozen ΛCDM scores and the emulator training range apply only to
the physics and parameters they were made for.

# The N-random-models check <a name="nmodels_check"></a>

The N-random-models check compares the MCMC prediction with a refined
prediction at many saved random points in parameter space, not only at
the fiducial. A setting chosen at one point can hide an error at
another, so this check measures the combined numerical error across
the region that the chains sample. The [focused points](#the_tests)
must keep $`\Delta\chi^2 < 0.2`$; the broad points that exceed 0.2
are reported with their distances. The CosmoLike core README explains
the shared mechanism in its section
[The N-random-models check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels).

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. Put the accepted MCMC settings in the baseline copy of the Evaluate
   YAML, [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml),
   which states every CosmoLike option and the CAMB settings. Only a
   reviewed developer commit changes it; applying a report after the
   run (the section [Cluster run details](#hpc_details)) changes the
   user's yamls. In this project, the native
   global and internal boosts are 1, integration is level 0 with unit
   multipliers, and CAMB uses `AccuracyBoost=1.05`, `k_per_logint=10`,
   `kmax=10`. A deliberate change of these settings also requires refreshing the
   affected fiducial snapshot (the appendix section
   [FAQ: How can maintainers refresh the snapshot?](#refreeze)).
2. The 75-point check reads that baseline copy (in a test run, the
   run's working copy). Its refined prediction uses the raised settings
   of Table 7, set by `HIGH_ACCURACY_LIKELIHOOD` in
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

The combined comparison measures the total numerical error at many
points. It cannot tell which setting caused a discrepancy.

The first 50 points are 25 broad draws and 25 held draws. A held draw
is a broad point with some parameters held at their fiducial values
(the evaluation point). The other 25 points, the focused points, vary
all 27 sampled cosmology and nuisance parameters together inside the
joint 95% Fisher region for ΛCDM. The integration and
emulator accuracy checks use their own sets of 25 broad and 25 focused
points.
[50 broad and held inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

## Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Compare predictions at the MCMC settings with the saved
vectors.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_accuracy.py -k nmodels
```

To update the references on purpose, use the same environment and
record the accepted settings. The commands below evaluate the saved
input points. They do not draw new points or change the saved input
files. If you replace the broad reference or the saved scores, the
focused input file must also record the hashes of the replacement
files.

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

## How the points are drawn <a name="nmodels_draw"></a>

The 50 broad and held points satisfy the priors. The table starts
from a draw with seeds 137–186: it keeps the 32 rows of that draw that
satisfy the priors in their positions and replaces the other 18 with
independent draws, seeds 187–204. For each row, the table records its
seed, its row and seed in the first draw, and the Git revision and
SHA-256 checksum of that first archive. The loader
checks the table checksum and all scalar and joint priors, including
$`0.89\leq n_s\leq1.04`$ and $`\Omega_m<0.475`$.

The 25 broad draws vary the cosmological parameters, the NLA amplitude
and redshift slope, and the five lens biases. Each lens bin satisfies
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2\leq8`$. The 25 held draws
keep $`\Omega_m`$, $`A_s`$ and the five biases fixed at the evaluation
point (the fiducial). They vary $`H_0`$, $`\Omega_b`$, $`n_s`$ and the
two NLA parameters. All 50 rows use the fiducial shear calibration and
photo-z shifts, with $`w_0=-1`$ and $`w_a=0`$. The three extra boundary
points of the non-Limber study belong to the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance).

The 25 focused rows are drawn from a Fisher matrix at the same ΛCDM
fiducial (the section
[Native integration accuracy](#native_integration_accuracy)), with the
two dark-energy parameters fixed and the remaining 27 cosmology, alignment,
lens bias, photo-z and shear calibration parameters drawn together.
[Focused coordinates, precision and proposal indices](../nmodels_focused_example2.npz)

## The N-random-models figure <a name="nmodels_figure"></a>

In Figure 3, the amplitude axis is the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens bins. The
overlaid contours are marginalized in $`\Omega_m`$ and $`10^9 A_s`$: a
point selected inside the 27-dimensional focused region can lie outside
a two-dimensional 95% contour. The intrinsic-alignment panel repeats
the points over the NLA amplitude $`A_1^1`$ (`DES_A1_1`) and its
redshift slope $`A_1^2`$ (`DES_A1_2`). The $`\Delta\chi^2`$ color
scale runs from $`10^{-3}`$ to 10, with arrows for values outside.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

![Distances for 50 prior and 25 focused DES Y3 3×2pt predictions](accuracy_nmodels75_example2_seed137.png)

**Figure 3.** Distances of the 3×2pt MCMC predictions from the refined
predictions at the 50 broad and held points and the 25 focused points,
in the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes.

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

## Measured N-random-models results <a name="nmodels_results"></a>

At the MCMC integration level 0, the focused predictions give a median $`\Delta\chi^2`$ of $`9.2\times10^{-3}`$ and a maximum of $`1.8\times10^{-2}`$. Among the first 50 points, eight broad draws and
two held draws exceed 0.2; the saved record keeps all their distances.

The largest broad distance is Δχ² = 5.81, at the broad point with
$`A_1=-4.26`$ (seed 175). The largest held distance is Δχ² = 0.44, at
the held point with $`A_1=+4.23`$ (seed 174). Table 3 lists both
points. These distances combine every numerical difference. The
focused native test (the section
[Cosmologies and nuisance parameters](#native_integration_points))
isolates the integration error at fixed CAMB.
[All 75 distances](accuracy_nmodels75_example2_seed137.txt) ·
[Focused vectors at MCMC settings](accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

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
model's expected posterior (the focused sets, drawn as in the section
[Native integration accuracy](#native_integration_accuracy)); every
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
prior. The [plotted coordinates](figures/lcdm_w0wa_space_focused_points.npz)
are the same rows.

![DES Y3 ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

**Figure 4.** The 25 ΛCDM and 25 w0wa focused points over each model's
Fisher ellipses.

**Redraw Figure 4 and the focused coordinates from saved inputs.** From the activated `Cocoa/`
directory, run:

```bash
python projects/des_y3/tests/data_vector/plot_lcdm_w0wa_space.py
```

The [full-setting comparison](test_w0wa_accuracy.py) evaluates two
point sets for each likelihood. The **25 focused points** of this check draw cosmology
and nuisance parameters together from the Fisher approximation to the
posterior, inside the example's actual priors. They set the MCMC
accuracy requirement: every $`\Delta\chi^2`$ must be below 0.2. The
**25 broad points** draw from the allowed prior and show where a
finished chain may need more accurate postprocessing.

Every point in the table is a **w0wa model**. “The ΛCDM numerical
setting” means the numerical controls from
the baseline copy of the ΛCDM example are applied to the same w0wa parameters; it does not
fix $`w_0`$ or $`w_a`$. For each point, $`\Delta\chi^2`$ measures the
covariance-weighted difference between that setting's prediction and a
high-resolution prediction at the identical parameters and survey
inputs. The script calls the high-resolution reference `finer`;
Table 8 lists its controls and those of every candidate. The `high`
candidate halves the local multipliers (1 instead of 2) and lowers
`kmax_boltzmann` (40 instead of 60) and the CAMB controls (2/50/50
instead of 3/70/70); it differs from `finer` by at most
$`3.3\times10^{-6}`$ (shear) and $`2.8\times10^{-5}`$ (3×2pt) at the
25 focused points, so `finer` is stable at the scale of the 0.2
limit.

**Table 8.** Controls of the w0wa scan: the ΛCDM numerical setting
(`base`), the stricter candidates in ladder order, the stability
reference `high` and the scoring reference `finer`. The last two
columns apply to 3×2pt only (cosmic shear has no non-Limber terms), and
shear skips the two 3×2pt-only rows.

| Setting | Integration level (local ×) | `accuracy`<br>`boost` | `internal_`<br>`accuracyboost` | `kmax_`<br>`boltzmann` | `lmax` | CAMB<br>`AccuracyBoost`<br>`k_per_logint`<br>`kmax` | Non-Limber cap | Early exits gg/gs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0 (×1) | 1 | 1 | 5 | 50,000 shear; 65,000 3×2pt | 1.05<br>10<br>10 | 225 | 0.001/0.0002 |
| `zero_early_exit` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 65,000 | 1.05<br>10<br>10 | 225 | off |
| `cap400` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 65,000 | 1.05<br>10<br>10 | 400 | off |
| `kmax10` | 0 (×1) | 1 | 1 | 10 | 50,000 shear; 65,000 3×2pt | 1.05<br>10<br>10 | 400 | off |
| `camb2` | 0 (×1) | 1 | 1 | 10 | 50,000 shear; 65,000 3×2pt | 2<br>50<br>50 | 400 | off |
| `high` | 10 (×1) | 3 | 2 | 40 | 200,000 | 2<br>50<br>50 | 400 | off |
| `finer` | 10 (×2) | 3 | 2 | 60 | 200,000 | 3<br>70<br>70 | 400 | off |

**Accuracy of the selected w0wa settings.** The scan walks the ladder
of stricter candidates, shortest run time first, starting at the ΛCDM
numerical setting (the rows of Table 8, in order). The broad column gives the largest $`\Delta\chi^2`$ and,
in parentheses, the number of the 25 broad points at or above
0.2. The broad tails are report-only; the focused points set
the requirement.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 0.0091 | 28.83 (8) |
| 3×2pt | the ΛCDM numerical setting | 0.016 | 1.04 (10) |

For both probes the ladder starts from a base that already passes the
0.2 requirement at the 25 focused points, so no stricter candidate
is required.

The scan allows an **affordable upgrade**: a slightly stricter, more
conservative MCMC setting is worth taking when it costs little run time
and clearly improves accuracy. A candidate is affordable when it adds
less than 10%, or less than 0.01 s, per evaluation in CosmoLike time
and in CAMB time, on ten paired changing points; it replaces the base
only when it also lowers the median $`\Delta\chi^2`$, over the
focused or the broad rows, by at least 0.1. The rule times
CosmoLike and CAMB, not the whole Cobaya step; the CosmoLike timer
includes the likelihood call after CAMB, receiving and interpolating
$`P(k)`$ included.

The scan found no such upgrade: for both probes, no affordable
candidate lowers the median $`\Delta\chi^2`$ by 0.1, so both examples
keep the ΛCDM numerical setting. The per-candidate costs and gains stay
in the linked records.

The postprocessing setting, `high` of Table 8, reduces the largest
broad $`\Delta\chi^2`$ to 0.0024 in shear and
$`3.3\times10^{-4}`$ in 3×2pt. The [shear scores](w0wa_accuracy/shear/results.json),
[shear ΛCDM-setting broad scores](w0wa_accuracy/shear/base_broad_results.json)
and [paired times](w0wa_accuracy/shear/timing.json), with the
[3×2pt scores](w0wa_accuracy/3x2pt/results.json),
[3×2pt ΛCDM-setting broad scores](w0wa_accuracy/3x2pt/base_broad_results.json)
and [paired times](w0wa_accuracy/3x2pt/timing.json), retain the
per-point values and numerical controls.

![DES Y3 ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

**Figure 5.** Distances of the ΛCDM and w0wa MCMC predictions from the
`finer` reference at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the postprocessing setting.

The focused points set the MCMC accuracy requirement and all sit below
0.2; the broad points diagnose the prior tails and are report-only.
$`A_1^1`$ is the NLA alignment amplitude (`DES_A1_1`) and $`A_1^2`$
its redshift slope (`DES_A1_2`); the $`\Delta\chi^2`$ color scale
runs from $`10^{-3}`$ to 10, with arrows for values outside.

The saved Fisher banks and paired timings are committed inputs. Use
the environment from [Running the tests](#run_tests), then reproduce the
numerical comparisons in this order. Each score command checks the
determinism record for its own probe before evaluating the 25 focused
and 25 broad points.

**Step 1: check shear settings and deterministic repeated evaluations.**

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe shear --preflight
```

**Step 2: score the shear candidate settings and broad prior.**

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe shear --run
```

**Step 3: score the ΛCDM shear setting on the same 25 broad w0wa points.**

```bash
python projects/des_y3/tests/data_vector/score_w0wa_broad_baseline.py --probe shear
```

**Step 4: check 3×2pt settings and deterministic repeated evaluations.**

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --preflight
```

**Step 5: score the 3×2pt candidate settings and broad prior.**

```bash
python projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --run
```

**Step 6: score the ΛCDM 3×2pt setting on the same 25 broad w0wa points.**

```bash
python projects/des_y3/tests/data_vector/score_w0wa_broad_baseline.py --probe 3x2pt
```

**Step 7: draw the ΛCDM and w0wa scores from the saved records.**

```bash
python projects/des_y3/tests/data_vector/plot_lcdm_w0wa_accuracy.py
```

To plot a run in another output directory, pass its `results.json` to
`--w0wa-record` and give `--output` for Figure 5. The baseline broad
scorer accepts the same `--output` directory. The separate `--retime`
mode refreshes the paired costs; it is not part of the
reproduction order because the scoring run requires the committed
timing record.

## CosmoLike integration for postprocessing <a name="cosmolike_postprocessing"></a>

The scan of Table 8 raises CosmoLike and CAMB controls together. The
scan here isolates CosmoLike: it scores the native integration grid of the section
[The 20-setting scan](#native_setting_scan) (the global
`integration_accuracy` level and the local `ss`, `gs` and `gg`
multipliers) at the same 25 broad w0wa points, with CAMB held
at the w0wa example's MCMC settings in every candidate and in the
reference. Every candidate asks CAMB for the same k range (the product
`kmax_boltzmann` × `accuracyboost` is kept equal), so a difference
comes from the CosmoLike integration alone. The reference raises every
CosmoLike control very high:

    integration level: 7, local multipliers (2, 2, 2)
    accuracyboost: 3
    internal_accuracyboost: 2
    lmax: 200000
    3×2pt only: non-Limber cap 400, both early exits off

A finer reference, level 7 with local multipliers (4, 4, 4), is
report-only and measures the stability of the reference. The scan
keeps the first grid setting with $`\Delta\chi^2 < 0.2`$ at every
broad point or, when none passes, the setting with the smallest
largest $`\Delta\chi^2`$ (ties: smaller median, then the earlier
setting), with a warning. The result shows how much of the broad-point $`\Delta\chi^2`$ excess
better CosmoLike integration removes in the regions where more accurate
CAMB settings do not help, such as the intrinsic-alignment tails.

No grid setting passes at every broad point, so the scan keeps
the setting with the smallest largest $`\Delta\chi^2`$ for both probes
(Table 9).

**Table 9.** The native integration grid at the 25 broad
points: the largest $`\Delta\chi^2`$, with the number of points at or
above 0.2 in parentheses, and the stability of the reference.

| Likelihood | MCMC setting:<br>largest $`\Delta\chi^2`$ | Kept grid setting | Kept setting:<br>largest $`\Delta\chi^2`$ | Reference vs finer:<br>largest $`\Delta\chi^2`$ |
| --- | ---: | --- | ---: | ---: |
| Cosmic shear | 26.90 (8) | level 0, local (8, 1, 1) | 6.00 (2) | $`1.4\times10^{-5}`$ |
| 3×2pt | 1.02 (10) | level 0, local (8, 1, 1) | 0.26 (2) | $`1.3\times10^{-7}`$ |

The [shear record](w0wa_accuracy/shear/cosmolike_postprocessing.txt)
and the [3×2pt record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)
keep every candidate's scores, times and controls, each with a JSON
copy next to it.

**Conclusion.** The integration grid recovers most of the broad
tail: the largest distance falls from $`\Delta\chi^2`$ = 26.90 to 6.00
in shear and from 1.02 to 0.26 in 3×2pt. The two points per probe that
stay at or above 0.2 need a control outside the integration grid.

Use the activated `Cocoa/` directory and the thread settings of
[Running the FoM checks](#fom_running). The commands below use the
macOS launcher; on Linux, use the `mpirun` options of that section.

**Step 1: score the native grid at the 25 broad points.**

- cosmic shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/data_vector/test_w0wa_accuracy.py \
        --probe shear --cosmolike-postprocessing --mpi

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_y3/tests/data_vector/test_w0wa_accuracy.py \
        --probe 3x2pt --cosmolike-postprocessing --mpi

In an end-to-end run, `--resume DIR --from-step w0wa_cosmolike_post_shear`
(or `w0wa_cosmolike_post_3x2pt`) makes
[run_end_to_end.sh](run_end_to_end.sh) run this scan again in the run
folder `DIR`.

# The non-Limber checks <a name="nonlimber_checks"></a>

CosmoLike projects the three-dimensional matter power onto the
measured angular correlations either exactly (the non-Limber
calculation) or with the faster Limber approximation, defined below.
These checks measure how much the projection choice changes the
prediction, and they show why this project keeps the exact calculation
at low multipoles: replacing it with Limber moves the prediction far above
the $`\Delta\chi^2 < 0.2`$ accuracy target. The CosmoLike core
README explains the shared mechanism in its section
[Non-Limber checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber).

The test keeps the cosmology, nuisance parameters and CAMB spectra
fixed. It changes one projection and measures $`\Delta\chi^2`$ on the
data rows that the mask keeps, with the full covariance. Only the
selected probe may change, and restoring the default must recover the
original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance. It is accurate at high multipoles $`\ell`$ and for broad
redshift kernels.

For either switch of Table 10, `1` uses Limber at every multipole. `0`
uses the non-Limber calculation below the multipole cap
`lmax_nonlimber`. There, CosmoLike projects the linear power with
spherical Bessel functions. It adds the remaining nonlinear correction
in Limber. This calculation is the FKEM method.

**Table 10.** Non-Limber settings and their DES Y3 defaults.

| Observable | Setting | DES Y3 default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `1` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.5` |

Both switches are `0` in this project, because the Limber errors
measured below are far above the $`\Delta\chi^2 < 0.2`$ target. At the
frozen 3×2pt fiducial, replacing FKEM with Limber at every multipole,
for one probe at a time, gives these prediction distances:

- Galaxy–galaxy lensing: $`\Delta\chi^2=1.89`$, which the test
  compares with its stored target of 1.888 within 5%. The largest single
  lens-source blocks are (0,0), (1,1), (3,3), (3,2) and (2,2), with
  distances 0.67, 0.66, 0.43, 0.39 and 0.38. In overlapping bins,
  intrinsic alignments couple the source shapes to the lens density.
- Galaxy clustering: $`\Delta\chi^2=1.4\times10^{2}`$, which the test
  compares with its stored target of 148.97 within 5%. Changed one at a
  time, lens bins 0 through 4 give distances of 4.1, 16, 27, 47 and
  54.

Read the total before inspecting the bin contributions, which omit the
cross terms between bins.
[Saved per-block measurements](figures/nonlimber_projection_contributions_example2.json)

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberGG::test_nonlimber_gg
    chi2 = 0.007090  (1.5 s, first evaluation of the model)
    chi2 = 144.112462  (1.5 s, first evaluation of the model)
    chi2 = 0.007090  (1.5 s, first evaluation of the model)
  delta chi2 report (example2, NLA):
    non-Limber (default): chi2 = 0.007090 (frozen reference 0.007090)
    Limber: chi2 = 144.112462
    delta^T C^-1 delta = 144.123595229 (pinned 148.9673372)
    ...
PASSED
...
============================== 2 passed in 15.95s ==============================
```

## Low-rank clustering <a name="nonlimber_lowrank"></a>

The low-rank SVD engine computes the non-Limber clustering projection
from a singular-value decomposition truncated at a chosen rank. The
test switches the frozen 3×2pt NLA point from FKEM (cap 225) to rank-5
SVD (clustering cap 200), then back to FKEM.

**Step :one:**: Run the engine switch.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
    chi2 = 0.007090  (steady-state evaluation 1.42 s)
    chi2 = 0.006532  (steady-state evaluation 1.42 s)
    chi2 = 0.007090  (steady-state evaluation 1.42 s)
  engine report (example2, NLA):
    FKEM (default): chi2 = 0.007090 (frozen reference 0.007090), 1.42 s
    low-rank SVD: chi2 = 0.006532, 1.42 s
    delta^T C^-1 delta = 0.00188420133668 (pinned 0.001881201)
PASSED
============================== 1 passed in 13.80s ==============================
```

The printed `delta^T C^-1 delta` line gives the difference between the
engines: $`1.9\times10^{-3}`$ at integration level 0. To pass, the
difference must agree with the project reference within 10%, only
clustering entries may change, and switching back must recover the
FKEM vector bit for bit.
[Measurements at level 0](figures/nonlimber_stencil_level0.json) ·
[Level-3 settings](figures/nonlimber_engine_fiducial.json) ·
[Level-3 vectors and precision](figures/nonlimber_engine_fiducial.npz)

**Does the clustering-engine difference persist with quadratic galaxy bias?**
The quadratic-bias study frees the quadratic bias $`b_2`$ independently
in the five lens bins, with $`-3<b_2<3`$, and keeps the linear-bias
priors and amplitude cuts. At integration level 0, it compares FKEM
with SVD ranks 5 and 16, all with cap 250 and both early exits off.
The MCMC setting is cap 225.

The fiducial $`b_2`$ of each bin comes from its linear bias $`b_1`$
through the fit of
[Lazeyras et al. 2016](https://arxiv.org/abs/1511.01096) (Eq. 5.2):

```math
b_2 = 0.412 - 2.143\,b_1 + 0.929\,b_1^2 + 0.008\,b_1^3 .
```

The flat prior $`-3<b_2<3`$ bounds the draws. The points are seeded
draws, saved in `bias_points.npz`; no person chooses them.

All 32 sampled ΛCDM cosmology and nuisance parameters vary together,
at 25 broad draws and at 25 focused draws inside a joint 95% Fisher
ellipsoid.
The Fisher matrix approximates the local curvature of the likelihood
around a fiducial with nonzero bias in every bin. Its derivatives use
native boost 2 and integration level 4. Only clustering changes, and
the distance uses the full survey precision.

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

**Figure 6.** Distances between the FKEM and rank-16 SVD clustering
engines, with five independent quadratic biases, at 25 broad and 25
focused points.

The contours in Figure 6 apply the priors and marginalize the other
parameters.

Both FKEM–SVD comparisons gave a largest focused distance of
$`2.4\times10^{-3}`$, and 24 of 25 broad points below 0.2 (maximum
0.26). The largest rank-5–rank-16 distance was
$`7.7\times10^{-4}`$. Doubling the radial sampling at the worst broad
point left the engine difference at Δχ² = 0.25. Agreement between the
engines measures their consistency, not their absolute accuracy.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias225/bias_comparison.json) ·
[Radial refinement](figures/nonlimber_bias225/radial_comparison.json)

**Does the agreement hold at the MCMC cap and at the reference caps?**
The quadratic-bias engine stage of the end-to-end run (stage 7 of
[run_end_to_end.sh](run_end_to_end.sh)) compares FKEM with SVD ranks 5 and 16 at
the same 50 points with free $`b_2`$ at three more matched caps:

- the MCMC cap: `lmax_nonlimber` of the baseline copy of
  `EXAMPLE_EVALUATE2.yaml` (`tests/baseline_yamls/`; in a test run, the
  run's working copy, where the focused non-Limber selection writes it);
- cap 600 and cap 800, the stability cap and the reference cap of the
  section
  [The non-Limber early-exit tolerance checks](#nonlimber_tolerance).

The pass rule is the one of cap 250: $`\Delta\chi^2<0.2`$ at all 25
focused points; the broad points are reported. The run also scores
each engine at each cap against the same engine at cap 250.
`bias_comparison.json` holds the maxima and the counts below 0.2 of
every pair, and `bias_comparison_cap<cap>.png` draws Figure 6 for each
cap. The stage's receipt ([Stored references and receipts](#reference_store))
records the caps, so a change of the MCMC cap makes the end-to-end run
repeat the study.

The largest FKEM–rank-16 focused distances were $`2.0\times10^{-3}`$
(cap 225), $`4.2\times10^{-3}`$ (cap 600) and $`4.5\times10^{-3}`$
(cap 800). At
every cap, one broad point reached 0.24–0.27 and the other 24 broad
points stayed below 0.2; these broad results are report-only. The
largest rank-5–rank-16 distance at the three added caps was
$`4.7\times10^{-4}`$. Against the same engine at cap 250, the largest
change at any cap was Δχ² = 0.09.

<details><summary>Reproduce the engine comparison</summary>

Use the activated Cocoa directory of the section
[Running the tests](#run_tests).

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
saved scores without model evaluations.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output /tmp/des_bias225
```

</details>

## Radial endpoint <a name="nonlimber_endpoint"></a>

The endpoint check tests that moving the maximum redshift of the
non-Limber radial grid changes the radial range and not the number of
nodes.

**Step :one:**: Run the endpoint check.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

The output (excerpt):

```text
test_nonlimber_endpoint.py::TestNonLimberEndpoint::test_default_and_accuracy_independence
...
========================= 9 passed in 91.84s (0:01:31) =========================
```

The project sets $`z_{\max}=4.5`$; a reset of the native state restores the library default, 4.0. The test
changes the endpoint in a running process. It compares each prediction
with one from a new process, for both alignment models and both
clustering engines. Endpoints must be finite and at least 4.0: each
invalid value must make the native code exit with an error and print
`must be finite and >= 4.0`. The notebook wrapper rejects invalid
values itself before applying the change.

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

- **Stencil check.** On the [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml)
  ($`w(a)=w_0+w_a(1-a)`$ around $`w_0=-0.9`$, $`w_a=0`$), the test
  evaluates a five-point stencil in $`w_0`$, $`w_a`$ and the bias of the
  highest lens bin, and takes the fourth difference of the predictions.
  An early-exit switch inside the stencil shows up there. Pass: the
  norm divided by $`\sqrt{70}`$ stays below 0.002, and rank-five SVD
  stays within 15% (plus $`10^{-6}`$) of FKEM at the same cap.
- **Settings scan** (`nonlimber_settings_scan.py`). Every cap and
  tolerance row is scored against cap 800 with both exits off. The MCMC
  setting is chosen on the 25 focused points, the postprocessing setting
  on the 50 broad points. The scan also reports the distance between
  cap 600 and the cap-800 reference at every point; this stability
  comparison is report-only.
- **Joint refinement.** Integration level and cap are refined together,
  against level 7 with cap 400 and both exits off, at the 50 broad
  points and three boundary points near $`\Omega_m=0.475`$.

**Table 11.** Stencil check: fourth-difference norm divided by
$`\sqrt{70}`$, level 0, both exits off (bound 0.002).
[Record](figures/nonlimber_stencil_level0.json)

| Engine, cap | $`w_0`$ | $`w_a`$ | $`b_5`$ |
| --- | ---: | ---: | ---: |
| FKEM, 225 | $`5.9\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.3\times10^{-13}`$ |
| FKEM, 200 | $`6.4\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.5\times10^{-13}`$ |
| SVD rank 5, 200 | $`6.9\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.4\times10^{-13}`$ |
| FKEM, 150 | $`6.4\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`7.0\times10^{-13}`$ |
| SVD rank 5, 150 | $`6.4\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.9\times10^{-13}`$ |

**Table 12.** Settings scan against cap 800 with both exits off.
[Focused selection](figures/nonlimber_settings_scan_focused.txt) ·
[Broad comparison](figures/nonlimber_settings_scan.txt)

| Setting | Points | Max $`\Delta\chi^2`$ |
| --- | --- | ---: |
| MCMC: cap 225, gg 0.001, gs 0.0002 | 25 focused | 0.014 |
| MCMC: cap 225, gg 0.001, gs 0.0002 | 50 broad | 0.29 (report-only) |
| Postprocessing: cap 225, gg 0.0002, gs 0.0002 | 50 broad | 0.11 |
| Cap 600, both exits off (stability) | 25 focused | 0.0006 |
| Cap 600, both exits off (stability) | 50 broad | 0.012 |

**Table 13.** Joint refinement: maximum $`\Delta\chi^2`$.
[Record](nonlimber_cap_reference.json) · [Vectors and precision](nonlimber_cap_reference.npz)

| Setting, against level 7 at cap 400 | 50 broad | 3 boundary |
| --- | ---: | ---: |
| Level 3, cap 225, exits 0.0001 | 0.10 | 0.17 |
| Level raised only (cap 225, exits 0.0001) | $`5.4\times10^{-4}`$ | $`3.2\times10^{-3}`$ |

**Conclusion.** The shipped MCMC setting (cap 225, gg 0.001, gs 0.0002)
passes the focused points (largest Δχ² = 0.014), and cap 800 is a
converged reference; its 50 broad points reach 0.29 at the MCMC
setting, report-only (Table 12). Almost
all of the joint-refinement difference comes from the cap, not the
integration level. The most sensitive boundary point ($`n_s=1.0399`$)
stays at 0.16–0.17 against caps 400, 500 and 600, and reaches 0.19 at
cap 600 with doubled radial sampling: close to the 0.2 limit, so a tail
inference there may need postprocessing.

## Running the tolerance checks <a name="nonlimber_tolerance_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step :one:**: Set five OpenMP threads per MPI process and one BLAS
thread.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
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
  chi2 = 236.073638; production tolerances (gg, gs) = (0.001, 0.0002), expected (0.001, 0.0002)
PASSED
...
================ 10 passed, 13 deselected in 180.25s (0:03:00) =================
```

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions. Every [focused point](#the_tests) keeps
that distance below 0.2 for both probes; the broad points are reported
with their distances.

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at 25 broad and 25 focused
points per probe. Each point sets the cosmology and the nuisance
parameters together. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. EMUL2 computes its own
distances, matter power, sound horizon and $`\sigma_8`$. The selected
likelihoods use the total matter power. Differences come from the
emulated physics, the wavenumber range and the extrapolation beyond
it.

<!-- hybrid-emulator figure -->
## Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits of Table 14 and the emulator support cuts (the
parameter range in which the emulators were trained). Saved points and
plots keep the ranges recorded when they were made.

**Table 14.** Analysis limits of the comparison points, with the EMUL2
caps on the dark-energy parameters.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2; EMUL2 cap w₀ ≥ −1.35 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4; EMUL2 cap w₀ + wₐ ≤ −0.7 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The two saved benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), also
include the support caps of the EMUL2 examples.
The test adds them to the same box of allowed values:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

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

Both benchmarks use one massive neutrino with total mass 0.06 eV and the
ΛCDM example CAMB settings (1.05/10/10). The native settings are level
0, unit local multipliers and cap 225, with the early-exit tolerances
of each example: 0.0001 for cosmic shear, and 0.001 (clustering) with
0.0002 (galaxy–galaxy lensing) for 3×2pt.
All 100 pairs of predictions at matched coordinates were finite and
inside the support cuts.

Each row of Table 15 contains 25 draws: broad from the whole prior,
focused from the bounded Fisher sample near the fiducial (the section
[Native integration accuracy](#native_integration_accuracy)).

**Table 15.** Distance between the EMUL2 and CAMB predictions at the
same MCMC settings.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.19 | 7.53 | 13 | 21 |
| Shear, focused | 0.02 | 0.09 | 25 | 25 |
| 3×2pt, broad | 0.61 | 3.78 | 3 | 15 |
| 3×2pt, focused | 0.08 | 0.15 | 25 | 25 |

For both probes, every focused distance is below 0.2. The distances are
differences between EMUL2 and CAMB at the same MCMC settings. The
native check, by contrast, changes only the integration settings.
[Prediction distances, table hashes and figure inputs](figures/emulator_precision.json)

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

The [shear](../fisher_reference/calibration_provenance.json) and
[3×2pt](../fisher_reference/3x2pt/calibration_provenance.json) records
identify the source YAML by its checksum and check its effective prior
bounds against the installed benchmark.

The shear calibration uses 705 data rows that pass the mask and 19
parameters with derivatives. The full 3×2pt calibration uses 959 rows
and 29 parameters. Each uses its own precision matrix and nuisance
priors. For clustering, the bounded Fisher samples also apply the five
joint amplitude–bias cuts of the 3×2pt example. The NLA model has no
response to the TATT-only parameters.

Each probe reads its own `prior_25_joint.txt` and `focused_25_joint.txt`.
The NLA calibration fixes the three TATT-only coefficients. The [shear
record](../fisher_reference/joint_points.json) and [3×2pt
record](../fisher_reference/3x2pt/joint_points.json) identify the broad
seeds and the rows of the bounded sample that each point came from. In
advisory mode, the comparison still needs CAMB predictions and at least
one valid pair. It saves both vectors and reports the points above the threshold
($`\Delta\chi^2 = 1`$ by default; `--limit` sets another value).

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

**Step :one:**: Before a comparison, run the YAML, provider and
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

## Running the comparison <a name="emulator_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated. By
default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

**Step :one:**: Set the four OpenMP threads and single BLAS thread of
[Running the tests](#run_tests).

**Step :two:**: Run one of these alternatives.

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

## Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:**: Redraw the serial run of
[Running the comparison](#emulator_running) from its saved points,
distances and contours.

```bash
python projects/des_y3/tests/compare_emulator_camb.py --plot-only projects/des_y3/chains/emulator_check/shear
```

## Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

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

Use the activated `Cocoa/` directory and the thread settings of
the section [Running the FoM checks](#fom_running). The commands below use the macOS
launcher. On Linux, use the `mpirun` options of that section.

**Step :one:**: Compute a candidate reference for one probe.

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
It does not change `tests/fisher_reference/`. The end-to-end run does not
run this calibration; with `RECOMPUTE_FISHER_SUMMARIES=1` it recomputes
the Fisher-focused region with `tests/fisher_region.py compute`.

**Step :two:**: Before installing the contour files, check the candidate
calibration against the physics, data selection and priors of the
probe. Keep the saved joint comparison points and their provenance
records as they are.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number
([What the FoM measures](#fom_definition)). A derivative subtracts
nearby predictions, so numerical steps that the likelihood tolerates
can still bias it; the Fisher settings are therefore selected
separately from the MCMC settings. A setting is accepted when the
remaining, more accurate rungs of the ladder change every estimated
FoM by less than 1%.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 17. The ladder of Table 17
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 16 compares the bold row
with the examples.

**Table 16.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0.0001, 0.0001 | off (0, 0) |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together (CAMB
`AccuracyBoost` from 1.05 to 2 and `k_per_logint` from 10 to 50). It
also turns the non-Limber early exit off for every derivative: a switch
multipole that moves with the parameters puts steps into the
finite-difference derivatives
(the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off and keeps the non-Limber cap at 225. All local multipliers
stay at 1. The native multipole tables extend to 50,000 for cosmic
shear and 65,000 for 3×2pt. CAMB requests a maximum transfer wavenumber of 10 Mpc⁻¹ in every row,
and the likelihood requests `accuracyboost` × `kmax_boltzmann`
(= 5 Mpc⁻¹; the appendix
section [CAMB settings of the checks](#camb_baseline)).
The larger request wins, so the effective limits are 10, 10, 15 and
20 Mpc⁻¹, in table order.
[FoM driver](../check_fom_convergence.py) · the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs separately, with a 1%
tolerance: $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy
free, and $`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The
ΛCDM case removes the dark-energy rows and columns before inverting the
Fisher matrix.

In Table 17, the CAMB column gives `AccuracyBoost` / `k_per_logint`.
The last two columns give the largest absolute estimated FoM change
relative to the previous row, over the three parameter pairs.

**Table 17.** The FoM ladder. The bold row is the Fisher setting.

| Native global boost | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **4** | **2/50** | **8.7×10⁻³%** | **0.045%** |
| 3 | 5 | 3/75 | 3.1×10⁻³% | 3.5×10⁻³% |
| 4 | 6 | 4/100 | 4.5×10⁻⁴% | 2.0×10⁻⁴% |

Both probes select **native boost 2, integration level 4** for
forecasts. The next two rows change every estimated FoM by less than
1%. A column here is the derivative of the data vector with respect to
one parameter. The shear check refines seven of its 14 numerical
columns and computes five extra shear-calibration columns analytically.
The 3×2pt check refines five of its 29 numerical columns. The check
does not constrain smooth shifts of the derivatives or the noise in the
columns it does not refine.

At the selected settings, a comparison evaluated the notebook and
likelihood predictions at five $`\Omega_{\rm m}`$ values spaced by
0.0075. The comparison subtracted the central prediction of each
implementation. The largest full-covariance distance was then 0 for
both probes: the two implementations returned the same stencils. Both
notebook wrappers restored the MCMC level-0 predictions bit for bit.
The bounded contours of the hybrid-emulator comparison use a separate
calibration.
[Forecast settings and per-target results](../fisher_reference/forecast_accuracy.json)

The forecast samples $`(w_0,w_0+w_a)`$, and the notebooks use
$`(w_0,w_a)`$. The change of coordinates keeps the ellipse area, but
the derivative stencils point in different directions in the two
coordinate systems.

## What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$. Here $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports the three targets of Table 18 from the same Fisher matrix.

**Table 18.** The three FoM targets.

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
contour calibration of the hybrid-emulator comparison uses its own
fiducial, $`w_0=-0.9`$, $`w_a=0`$, and reports only the first two
targets.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings, with a five-point stencil. To estimate the numerical noise, it
takes the fourth difference of the five predictions of each derivative.
By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. Both
benchmarks use an absolute step of $`2\times10^{-4}`$ for the photo-z
shift of source bin 5, `DES_DZ_S5`. All steps fit inside the priors.

## Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the
derivatives of the predicted data vector with respect to all
cosmological and nuisance parameters. With data covariance $`C`$ and
Gaussian-prior precision $`P`$, the baseline calculation gives
$`F_0=D^{\mathrm{T}}C^{-1}D+P`$, $`S=F_0^{-1}`$ and
$`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$ denotes the
dark-energy pair. Taking its 2×2 block from the **full inverse** $`S`$
includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair.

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

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. The numerator uses the noise estimates at the refined
settings; the denominator uses the same columns at the baseline
settings. Only the baseline needs all derivatives. A small change of
the ratio shows convergence within the noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

**Step :one:**: Check the Fisher arithmetic without CAMB, on synthetic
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

## Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost (`nonlimber_accuracyboost`) stays fixed. The three
targets use the same full baseline Fisher matrix. Standard forecasts
vary dark energy at the Evaluate fiducial $`(w_0,w_a)=(-1,0)`$. The
contour calibration of the hybrid-emulator comparison uses its own
fiducial $`(w_0,w_a)=(-0.9,0)`$ and reports the two targets with dark
energy varied.

## Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step :one:**: Set four OpenMP threads and one BLAS thread per rank.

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

**Step :two:**: Reproduce the shear forecast at the Evaluate fiducial.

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

**Step :three:**: Reproduce the 3×2pt forecast with the same short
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
its χ² with the value stored in `tests/frozen/`, so a change of the code,
data or settings that moves a prediction shows up as a χ² drift. The
likelihood check computes the 3×2pt χ² again with numpy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

Use the activated `Cocoa/` directory and the thread settings in the
section [Running the tests](#run_tests).

**Step :one:**: Run the twelve frozen regression tests for cosmic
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
  chi2 (this run)     = 0.006802
  frozen reference    = 0.006802
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
    ...
PASSED
...
======================== 12 passed in 147.37s (0:02:27) ========================
```

**Step :two:**: Check the mask and the likelihood calculation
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
[The sector-ladder cache check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder).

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

**Table 19.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the cache checks.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

As an alternative to Step :one:, run only the NLA case:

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
[Setting sequences](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences).

The test changes settings in an initialized likelihood, as a notebook
does between evaluations. It compares the prediction bit for bit with
a new process that saw only the final settings. Some changes would
break the loaded data layout. For those changes, the test checks that
the native code refuses the change with a message that names the
required reinitialization.

The sequences start from the cosmic-shear example (five source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the setting sequences.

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

Here the number of source bins goes back from six to five.

To list the exact pytest node IDs that can be selected, without
evaluating a model, run:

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
Step :one:.

**Native table ownership.** A loaded table belongs to the configuration
that installed it: after a switch, the prediction must stay valid or
the native code must stop with a message that names the fix. The
ownership check runs eight
transitions, each in its own worker process, for loaded survey data,
angular bins, baryon principal components and FAST-PT tables.

**Step :two:**: Run the eight transitions.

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
[Photo-z convention checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz).

The test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process. Table 20 lists the conventions.

**Table 20.** Redshift-distribution conventions: the default and the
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
each alternative and the default again (Table 21).

**Table 21.** Fit χ² of the default convention and distance of each
alternative from it, at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 6.8\times10^{-3}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 6.6\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 1.7\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 2.60`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Both interpolation changes are far below the statistical precision of
the survey. The half-bin shift of the z-column reading is the only
convention change that matters at this precision.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

The output (excerpt):

```text
test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
  chi2 report (example1, NLA):
    default: chi2 = 0.006802 (frozen reference 0.006802)
    linear  : chi2 = 0.006208, delta^T C^-1 delta vs default = 6.574515e-04
    steffen : chi2 = 0.006562, delta^T C^-1 delta vs default = 1.662390e-05
    Z_MID   : chi2 = 2.646327, delta^T C^-1 delta vs default = 2.599390e+00
PASSED
============================== 1 passed in 13.15s ==============================
```

**Step :two:**: (optional) Regenerate Figures 9 and 10 in a new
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

**Step :one:**: Run the synthetic histogram checks.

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

As an alternative to Step :one:, the next command runs only the
histogram-plus-Akima reconstruction on uniform and irregular redshift
bins:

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
[Baryonic feedback: accuracy and drift](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons).

The accuracy checks (BF) report the $`\Delta\chi^2`$ between the MCMC
and refined settings with each feedback model turned on. The drift
tests (BD) compare the prediction of each feedback model with its frozen
value.

**Step :one:**: Compare the accuracy settings for each feedback model.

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

**Step :two:**: Check the frozen feedback predictions and the external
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

An accuracy report measures the change under refinement. A drift
failure means that a feedback model gives a prediction different from
its frozen value. The suppression-table check applies an external
suppression table to the nonlinear power. It checks that the linear
power stays the same and that clearing the table restores the
nonlinear power of the default calculation.

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value.
The repeatability checks evaluate the same point on its own and again
after nine other evaluations, with the configured OpenMP threads, and
compare the two scores. The test script labels the drift checks E1
(shear) and E3 (3×2pt), and the repeatability checks E2 and E4.

**Step :one:**: Run the four checks from the activated environment
of the section [Running the tests](#run_tests).

```bash
python -m pytest -s -v \
  projects/des_y3/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The shear check printed:

```text
  chi2 (this run)     = 0.029684
  frozen reference    = 0.029684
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
  fresh-model chi2    = 0.02968368
  10th of 10 in a row = 0.02968368
  |delta chi2|        = 0.00000000   (consistent)
```

The two scores must agree within $`10^{-4}`$. If they do not, rerun the
reported pytest node (the `file::class::method` name of the test) with
the same thread settings. Then inspect the cached state that the
parameter changes in between leave behind.

The repeatability check compares scores at one thread setting.
The section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
answers a different question: it
compares the EMUL2 and CAMB prediction vectors at the same cosmology
and nuisance parameters, with the full survey precision.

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
response below a chosen wavenumber. These diagnostics describe the
sensitivity of a measurement and remove no survey bins.

**Step :one:**: Run the four shear checks.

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

The EE and $`\xi_+`$ arrays must stay between $`-10^{-6}`$ and 1.01;
the margins allow for integration error near the endpoints. For
nonempty EE entries, the result at the largest cutoff must be at least
that at the smallest, within $`10^{-6}`$. The Fourier grid includes
$`\ell=3`$ and 10 to test the low-multipole integration branch.

**Step :two:**: Evaluate the frozen shear model and save the
shear-response PNG, with an array file next to it.

```bash
python projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/scale_cut_responses.png
```

**Step :three:**: Redraw from the arrays of Step :two: without
evaluating a model.

```bash
python projects/des_y3/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/scale_cut_responses.png
```

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 11.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses; bottom: cumulative fraction of the
absolute response.

The default grid has 497 logarithmically spaced wavenumbers plus the
three wavenumbers of the pytest checks ($`k`$ = 0.05, 0.2 and
1 $`h/\mathrm{Mpc}`$). Refining from 252 to 500 total samples changed the
interpolated signed curves by at most 0.4% of each peak.

In the top panels of Figure 11, each curve is divided by its largest
absolute value over the plotted range; the cumulative fraction in the
lower panels runs from low to high wavenumber. For source bins 1 and 2 at 54 arcmin,
modes up to $`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give 77% of the absolute
$`\xi_+`$ response and 0.41% of $`\xi_-`$.
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The UV-fraction cut splits the power spectrum of each lens bin at
$`k_{\rm max}/D(z)`$ into a low-wavenumber (IR) and a high-wavenumber
(UV) part, where $`D(z)`$ is the linear growth factor normalized at
zero redshift. The cut projects both parts into angular bins and keeps
bins, from large angles down, until the UV fraction reaches 5%.

The test runs the cut with three projection methods:

- Limber: the power at a single wavenumber for each multipole and
  distance;
- FKEM: an exact (non-Limber) projection of the linear power below a
  multipole cap, with the nonlinear correction added in Limber;
- low-rank SVD: an approximate non-Limber projection for clustering,
  built from a singular-value decomposition (SVD) truncated at a chosen
  rank.

[The non-Limber checks](#nonlimber_checks) give the details.

**Step :one:**: Run the three projections together.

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

**Which modes contribute to clustering at a nonzero quadratic bias?**
The pytest command of Step :one: only runs assertions; Figure 12
evaluates FKEM and rank-16 SVD at the same fiducial with nonzero
quadratic bias, both multipole caps at 250 and both early exits off. The early exit switches a bin to Limber once the non-Limber result
agrees with Limber within a tolerance
(the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)).
The section [The non-Limber checks](#nonlimber_checks) gives the model
and the biases.

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber caps](figures/nonlimber_bias225/clustering_windows.png)

**Figure 12.** High-wavenumber (UV) fraction of the clustering power and
of the angular correlation in the third lens bin, for FKEM and rank-16
SVD with both multipole caps at 250.

For each cutoff $`k_{\rm cut}`$, the native code splits the signal
into the IR and UV terms, and Figure 12 plots the fraction
$`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$ at 513 logarithmically spaced
cutoffs. The survey mask stays fixed.
[Arrays for all five lens bins](figures/nonlimber_bias225/clustering_windows.npz)

**Step :two:**: Recompute the window curves and Figure 12 in a fresh
directory.

```bash
python projects/des_y3/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output /tmp/des_bias225
```

**Step :three:**: Redraw from the saved arrays without evaluating a
model.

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
cuts. Table 22 lists the three calculations.

**Table 22.** The three nonlinear prescriptions.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$, where EE2 has no boost, the EE2 prediction uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the survey
precision (the inverse covariance) for the selected mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

These are differences between physical models. The checks require
finite, nonnegative distances. They also check that turning feedback on
changes the predicted data vector. The medians and ranges of Table 23
run over the ten cosmologies, with the frozen survey mask.

**Table 23.** Distance of each HMCode2020 prediction from EE2 over ten
cosmologies.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 44 (1.04–77) | 1.6×10² (28–230) |
| 3×2pt | 46 (1.50–83) | 1.7×10² (29–250) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 13.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at ten cosmologies.

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

**Step :one:**: From the activated `Cocoa/` directory, run both probes
with the frozen survey mask.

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

The two files in `projects/des_y3/chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step :two:**: Redraw the prediction distances from the two saved
tables.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --redraw projects/des_y3/chains/nonlinear_comparison/frozen
```

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt)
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

`--mask` accepts these DES Y3 scale-cut masks. The masks M1 to M6 are
the files `data/des_y3_M1_GGLOLAP0.05.mask` to
`data/des_y3_M6_GGLOLAP0.05.mask`.

- `frozen` (default): the M1 mask of the frozen snapshot, which keeps
  959 of the 1,560 data points;
- `M2` to `M5`: masks that cut more points, keeping 854, 749, 659 and
  569 points in that order;
- `M6`: a mask that cuts fewer points, keeping 1,378;
- `ones`: keeps every point.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
entry of Table 24 is the largest prediction distance from CFASTPT over
those points, with the frozen mask. The refined calculation doubles
both FAST-PT grid boosts, the factors that multiply the sizes of the
FAST-PT FFT grids.

**Table 24.** Largest distance from CFASTPT over 30 TATT points, with the
default and the refined FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 1.9×10⁻⁴ | 1.5×10⁻⁴ |
| 3×2pt | 2.1×10⁻⁴ | 1.9×10⁻⁴ |
| 2×2pt | 4.7×10⁻⁵ | 4.7×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

**Figure 14.** CFASTPT against the default and the refined FAST-PT grids
at 30 TATT points, at the MCMC and at the raised numerical settings.

At both CAMB and CosmoLike settings, every recorded distance is below
the 0.2 accuracy threshold. Raising those settings and refining the
FAST-PT grid both reduce the largest cosmic-shear and 3×2pt distances.
Figure 14 draws values recorded as zero at $`5\times10^{-7}`$.

**Step :one:**: Compare the two implementations at the default CAMB and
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

**Step :two:**: Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/des_y3/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep or TestFastptTatt" --high=1
```

**Step :three:**: Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/des_y3/tests/data_vector/figures/fastpt_grid_comparison.png
```

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build, loading the emulator
once and interpolating in parallel. These tests compare that build
with the unmodified EE2 code in the final shear prediction: the
measured distance is $`\Delta\chi^2 = 1.1\times10^{-5}`$, against
the 0.2 limit, and the repeated-evaluation check requires the same
result after nine other cosmologies. The CosmoLike core README
explains the shared mechanism in its section
[The EE2 modification tests](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).

EE2 multiplies the linear matter power by a nonlinear boost. Cocoa
loads the emulator and its trained coefficients once and reuses them
for every cosmology. The Cocoa C++ implementation interpolates the
redshift, wavenumber and principal-component entries in parallel, and
the threads share no interpolation state that they modify.

Cocoa uses bilinear interpolation where the unmodified EE2 code uses
bicubic interpolation, so the test measures the agreement in the final
shear prediction.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

**Step :one:**: Run the two checks.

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
unmodified EE2 code and their maximum (measured
$`\Delta\chi^2 = 1.1\times10^{-5}`$, limit 0.2). Pytest skips the check
if the local checkout lacks commit `ff59f66` of the unmodified code. The
second check evaluates the fiducial on its own and again after nine
other evaluations. The two fit χ² values agree to eight printed
decimals.

The timing covers only the boost that the likelihood receives, on the
same grid of 111 redshifts by 1,500 wavenumbers. CAMB and the survey
projection are outside the timer. Each implementation runs one warm-up
evaluation and then ten different cosmologies, with one BLAS thread.
Table 25 gives the change in mean boost time relative to the serial
unmodified code; negative values mean faster execution.

**Table 25.** Change in mean EE2 boost time relative to the serial
unmodified code.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Unmodified | Serial | 0% |
| Cocoa | 1 | −86% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays at all these thread counts. On
this grid, the largest difference from the unmodified boost was 0.64%.
In Figure 15, the color gives the shear prediction distance Δχ²,
computed after the projection with the survey covariance.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 15.** Ten shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.

**Step :two:**: Repeat the matched comparison and timing in a new
directory.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/des_ee2
```

**Step :three:**: Redraw without evaluating cosmologies, from the saved
vectors and timing record of Step :two:.

```bash
python projects/des_y3/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/des_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendix <a name="appendix"></a>

## Running the tests on a cluster <a name="hpc_mpi_accuracy"></a>

From the main `Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`), submit one job:

```bash
sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
```

The job runs every stage of [run_end_to_end.sh](run_end_to_end.sh).
[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster. It runs every test on a single
node; we have not adapted it to run on several nodes. Pass your account
or partition as `sbatch` options if your cluster needs them.

The run writes only into its run folder: it never changes a file of the
project. It computes with working copies of the baseline yamls of the
tests (`tests/baseline_yamls/`) in `yamls/` of the run folder. Each
selection writes its choice into those copies, so later steps use it.
The run writes its records, figures and new stored references into
`tests/` of the run folder. At the end it lists, in
`recommended_settings.tsv`, the settings in which the working copies
differ from the baseline yamls.

Results go to `projects/des_y3/chains/mpi_accuracy/<job id>/`, where
`summary.txt` lists every step with status and time. Resume an
interrupted run with `--resume`. The apply and publish commands,
markers, project lock and redraw commands are in the appendix section
[Cluster run details](#hpc_details).

## Cluster run details <a name="hpc_details"></a>

This appendix collects the details of a cluster run: applying a report
after the run, publishing its records, the files that track the run,
redrawing its figures, and the computations the job leaves out. In every command, replace `JOB_ID`
with the ID that `sbatch` prints.

### Applying a report after the run

The run changes no yaml: its `recommended_settings.tsv` lists the
settings the run selected. The command below writes them into the
project's yamls: into an example yaml that states the setting, else
into the likelihood yaml (`likelihood/*.yaml`) that holds its default,
and into the w0wa MCMC examples. It never writes `tests/baseline_yamls/`.
Run it only if you decide to adopt the selection; the run also prints
it at its end.

```bash
python projects/des_y3/tests/data_vector/apply_selected_settings.py --from-report projects/des_y3/chains/mpi_accuracy/JOB_ID/recommended_settings.tsv --change-log projects/des_y3/chains/mpi_accuracy/JOB_ID/yaml_changes.tsv
```

**Review the yaml changes before you commit.**

If a yaml changed after the run, the command leaves that yaml as it is,
prints the key's value in the file, in the run and in the report, and
exits with status 1. Apply that line of `recommended_settings.tsv` by
hand.

### Publishing a run's records (developers)

The published records under `tests/` change only when a developer
publishes a run:

```bash
python projects/des_y3/tests/fisher_region.py publish --kind run --run projects/des_y3/chains/mpi_accuracy/JOB_ID
```

It copies the run's new reference-store entries. It copies the run's
records only when the run's working copies equal `tests/baseline_yamls/`
and its copies of the benchmark yamls
(`tests/fisher_reference/benchmark.yaml` and
`tests/fisher_reference/3x2pt/benchmark.yaml`) equal the committed ones;
edit those yamls in a reviewed commit first. Until then,
`test_w0wa_accuracy.py --validate-production` reports a mismatch for
the w0wa examples.

### Files that track the run

- Each completed step writes `markers/<step>` to the run folder, with
  its exit status.
- `cost_base/complete.rc` and `cost_refined/complete.rc` mark the two
  stages of the cost diagnosis.
- The SLURM log file name contains the job ID.

Only one run of a project can go at a time. The job takes the lock
folder `projects/des_y3/chains/.uofa_project_test.lock`, created with an
atomic `mkdir`; its `owner.txt` names the host, process and run. Pytest
can write to the project's files, so do not run it by hand while the
job runs.

### Redrawing the figures after the run

The native scan writes its figure into the run folder, and the step
`native_install` copies its records into `tests/data_vector/figures/`
of the run folder, where the refinement reads
`figures/native_integration_selection.txt`.
The step `cost_plot` draws the refined cost figure inside stage 5 of
[run_end_to_end.sh](run_end_to_end.sh), the accuracy checks.

**Step :one:**: Redraw the native integration figure.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py --redraw-native projects/des_y3/chains/mpi_accuracy/JOB_ID/native
```

**Step :two:**: Redraw the refined cost figure.

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py diagnose --replot projects/des_y3/chains/mpi_accuracy/JOB_ID/cost_refined
```

### What the job does not compute

- The bounded Fisher contour calibrations that define the
  Fisher-focused region of the hybrid-emulator test, unless
  `RECOMPUTE_FISHER_SUMMARIES=1` runs `tests/fisher_region.py compute`
  before the focused draws (see the section
  [Regenerating the saved reference](#fisher_reference_regeneration)).
- The bias study's Fisher-building, radial and window stages; stage 7 starts from the published points.
- The refreeze of the frozen snapshot (see the section
  [FAQ: How can maintainers refresh the snapshot?](#refreeze)).

## Stored references and receipts <a name="reference_store"></a>

The accuracy scans compare each candidate setting with a much stricter
reference calculation, and that reference takes most of their run time.
`tests/data_vector/references/` keeps the reference vectors in Git LFS,
with a plain-text `manifest.json` that lists each entry's setting,
points and checksums. A stored entry whose file is only a Git LFS
pointer is computed again.

A scan reuses a stored entry only when four parts of its key match: the
likelihood and step, the full numerical setting of the reference, the
parameter points, and the computation identity (the CosmoLike, Cobaya,
CAMB, likelihood and data source files, and the model physics).
Otherwise it computes and writes the entry. Each scan's record lists
the entries it used and whether it reused them.

To recompute the stored references, set `RECOMPUTE_REFERENCES=1` (for
`run_end_to_end.sh` and `run_uofa.sbatch`) or pass
`--recompute-references` to a scan or to `run_end_to_end.sh`. The
recompute is all or nothing: every stored reference, and every stage
behind a receipt, runs again. With `--resume` it acts only on the steps
that still run, so a full recompute needs a new run folder. A run
writes new entries into its own store (`tests/data_vector/references/`
of the run folder), and `publish --kind run` copies them into the
committed store.

**The store reuses a reference only when its key (code, data, settings,
sample) matches; any change the key cannot see is the user's
responsibility: run with `RECOMPUTE_REFERENCES=1` (or
`--recompute-references`).** Table 26 sorts the usual changes.

**Table 26.** What a change does to the stored references.

| Recomputed automatically (the key changes) | Needs `RECOMPUTE_REFERENCES=1` (the key cannot see it) | No recompute needed |
| --- | --- | --- |
| An edit of the CosmoLike C code or the project interface | A rebuild with another compiler or other library versions | An edit of a test or plot script |
| An update of CAMB or Cobaya | Any other change outside the key that can move the numbers | An edit of a README, comment or notebook |
| New data files, covariance, scale cuts or masks | | A comment in a yaml file |
| A physics setting: HMCode version, $`N_{\rm eff}`$, dark-energy model | | A selection rule or threshold (candidates are always computed again) |
| A reference setting of a scan | | A file of another project |
| A new sample (a focused or broad table) | | |

A reused vector is not always bit-identical to a new calculation; it agrees within the cross-process computation noise of the store
(about $`10^{-11}`$ in $`\Delta\chi^2`$ for a TATT vector), far below
every test limit.
This command re-evaluates the first point of one stored reference and
prints the difference as a Δχ²:

```bash
python projects/des_y3/tests/data_vector/test_accuracy.py --check-reference-store
```

Some steps also publish a receipt, `receipt.json`, next to their
records: the checksums of the code, settings, points and inputs they
were computed from. The end-to-end run repeats such a step only when
its receipt differs from the current state, or with
`--recompute-references`.

## What each test file does <a name="test_files"></a>

**Table 27.** What each test file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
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
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_cache_transitions.py](test_cache_transitions.py) | Switch the angular binning, the baryon PCs or a FAST-PT table in one process; require the same prediction or a refusal that names the fix. |
| [test_emul2.py](test_emul2.py) | Check that no EMUL2 yaml can call CAMB and that the hybrid-emulator point tables hold 25 broad and 25 focused points inside the emulator box; run the frozen and hybrid emulator comparisons. |
| [test_fisher_noise.py](test_fisher_noise.py) | Check the shared Fisher-noise functions on a toy Fisher matrix. |

## CAMB settings of the checks <a name="camb_baseline"></a>

The MCMC settings are the CAMB settings of the baseline copies of the
examples (`tests/baseline_yamls/EXAMPLE_EVALUATE1.yaml` for cosmic
shear, `tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml` for 3×2pt), equal
to the examples' pinned set and listed in Table 28. The checks use them unless a section
says otherwise.

The refined side of the accuracy and N-random-models checks raises
them to `AccuracyBoost: 2`, `k_per_logint: 50` and `kmax: 50` (Mpc⁻¹).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 28.** CAMB settings of the baseline copies of the examples (the MCMC settings).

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

[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a complete resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples. Table 29 lists the saved files.

**Table 29.** Saved files of the snapshot.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for the 50 broad and held points and the 25 focused points of the section [The N-random-models check](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the four example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_des_y3.dataset`,
a synthetic data vector generated when the snapshot was made
(the CosmoLike core README section
[Frozen references and the race check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
explains why).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The `_meta` block of
`frozen/reference_chi2.json` records when the references were
generated.

From the activated Cocoa directory of the section
[Running the tests](#run_tests):

**Step :one:**: Rebuild the snapshot.

    python ./projects/des_y3/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant (ten
values) and rewrites the manifest. It does not write the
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


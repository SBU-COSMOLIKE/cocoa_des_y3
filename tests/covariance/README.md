# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Reading a run and resuming it](#records)
6. [Appendix · Running on a cluster](#cluster)

## Overview of the tests <a name="the_tests"></a>

A predicted data vector tells us the mean signal in each bin. The covariance
tells us how much the measurements fluctuate together. A small error in a
correlation between two bins can matter if their difference is measured
precisely. The [data-vector tests](../data_vector/README.md) measure errors
in the mean. This suite asks how errors in the covariance affect the
constraints on cosmological parameters.


**Start with the [three profiles](#convergence).** The run compares MCMC,
Midpoint and Postprocessing, then repeats Postprocessing twice with finer
halo integrals. All five covariances use one set of derivatives and the
same simulated noise. The original Postprocessing covariance supplies the
noise and the 96-node baseline for the halo check.
The results are advisory. No accuracy threshold selects a setting, and
the runner leaves the covariance used for inference unchanged.

## Running the tests <a name="running"></a>

From the activated `Cocoa/` directory, first follow the
[build instructions](../../README.md#computing_covariances). The explicit runner
requires covariance support. Standalone pytest skips the optional sector
when the project was compiled without it.

**Check the installation and inputs without computing a full covariance.**

```bash
source projects/des_y3/tests/covariance/check_end_to_end.sh
```


**Budget for the full run.** The input check skips the full derivative
calculation and all five matrices. The full run computes the derivatives
once. MPI ranks then build complete matrices concurrently. Times in
this run describe the cost under that allocation. Measure production
performance separately on a quiet machine, one profile at a time.

**Run the component tests and the complete accuracy comparison.** Set the
MPI rank and OpenMP thread counts for the machine. For example, on ten cores
use the following settings.

```bash
export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE
```

```bash
source projects/des_y3/tests/covariance/run_end_to_end.sh
```

The runner uses one BLAS thread per process and enables the slower halo
checks. For a standalone run, add `COCOA_HALO_SLOW=1` to the pytest
command to include those checks.

**Run just the component tests and the small numerical checks.**

```bash
python -m pytest projects/des_y3/tests/covariance
```

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 3×2pt derivative
matrix once. Each column gives the change of the mean data vector for a
small change in one cosmological or nuisance parameter. The run keeps the
columns, parameter names, scale-cut indices, finite-difference steps and
Gaussian prior widths in `derivatives/fisher.npz`.

The 30 columns use the [data-vector Fisher ladder](../check_fom_convergence.py)
at **Highest**. CosmoLike uses `accuracyboost=3`, `integration_accuracy=5`
and `nonlimber_accuracyboost=1`. Both non-Limber early exits are off.
CAMB uses `AccuracyBoost=3` and `k_per_logint=75`. The [3×2pt benchmark](../fisher_reference/mcmc_w0wa/3x2pt/benchmark.yaml) has a neutrino mass of
0.06 eV and varies both dark-energy coordinates around ΛCDM. The run uses
the full five-point derivative calculation for all columns. It does not
substitute the subset used to estimate stability in the data-vector test.

The derivative and covariance calculations keep their respective fiducials fixed. The derivatives measure the
response of the survey observables at the data-vector benchmark. The
[production covariance](../../covariance/README.md) uses its own fiducial,
massless neutrinos and zero intrinsic alignment. The same derivative matrix
and the same covariance physics enter each row. Use the **relative FoM
changes** to judge numerical accuracy. The absolute FoMs combine two
fiducials and should not be quoted as a survey forecast.


### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the
[3×2pt MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC4.yaml)
and reads the [pinned postprocessing input](postprocessing_input.json),
verified against Table 1 of the data-vector guide and its selected-setting hash.
The source record is not needed at runtime. Midpoint is an
intermediate numerical experiment. It has no separate data-vector accuracy
measurement.
The reader requires `des_y3_real.dataset` and the DES Y3 3×2pt mask.
The DES Y1 examples inherit the project's data-vector numerical choices;
this covariance test evaluates the DES Y3 measurements only.

<!-- results: profile_settings -->
**Table 1.** The three inputs share the production survey, noise and
[base integration settings](../../covariance/default.yaml). Only the
Gaussian radial rule changes among the quadrature rules. The two boosts
in the first and last parts of the table act on different codes.

| Setting | MCMC | Midpoint | Postprocessing |
| --- | ---: | ---: | ---: |
| Shared core table factor `core_accuracyboost` | 1 | 2 | 3 |
| Gaussian radial level `integration_accuracy_limber` | 1 | 2 | 3 |
| Gaussian nodes per radial panel | 128 | 256 | 512 |
| Halo level `integration_accuracy_halo`, inherited | 0 | 0 | 0 |
| Signal cutoff `ell_max` | 50,000 | 125,000 | 200,000 |
| Data-vector exclusive non-Limber cap | 225 | 225 | 225 |
| Covariance last corrected multipole `nonlimber_lmax` | 224 | 224 | 224 |
| Native `nonlimber_accuracyboost` | 1 | 1 | 1 |
| Effective FFTLog distance factor | 1 | 2 | 4 |
| FFTLog distance samples | 4,097 | 8,193 | 16,385 |
| CAMB `AccuracyBoost` | 1.05 | 1.525 | 2 |
| CAMB `k_per_logint` | 10 | 30 | 50 |
| CAMB input `kmax` in inverse Mpc | 10 | 30 | 50 |
| Likelihood `kmax_boltzmann` in inverse Mpc | 5 | 22.5 | 40 |
| Effective CAMB range in inverse Mpc | 10 | 45 | 120 |

The covariance uses a **single radial rule for all galaxy and shear
pairs**. With common positive weights and nonnegative power, the baseline
Limber field matrix is a sum of weighted outer products. This keeps every
linear combination of fields at nonnegative variance. The three orders
cover the most demanding data-vector integral in each profile. The
covariance has no separate shear, galaxy–shear or clustering multiplier.

The global covariance `accuracy_boost` stays at 1. Increasing it would also
change the survey mask cutoff, power interpolation and response step. The
non-Gaussian grid keeps its production spacing in log multipole and gains
or loses complete cells as the signal cutoff changes. The covariance
uses its own FFTLog grid and distance limits. The non-Limber correction
runs to the stated cutoff without the likelihood's early exits.

The CAMB request uses the larger of the input `kmax` and the product of
`kmax_boltzmann` and the data-vector table boost. At Midpoint this gives
`max(30, 22.5 × 2) = 45`. Each run checks the transfer range, sampling,
lensing scale, neutrino content and nonlinear prescription read back from
CAMB. The effective range is applied once.

### How much does the halo quadrature matter?

The three profiles in Table 1 all use 96 halo nodes. Agreement between
them alone tells us little about the error from integrating over halo
mass. Two more calculations repeat Postprocessing with only
`integration_accuracy_halo` changed.

<!-- results: halo_settings -->
**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

This control refines the radial projections for SSC and cNG, the halo
mass integrals and the tree-level angular integral together. Gaussian
Limber integration stays at 512 nodes per panel. The observed angular
bins keep their 96-node rule. CAMB, the non-Limber grid and all survey
inputs stay fixed. The Gaussian matrices must agree entry by entry.

Read the 96-to-256 change for the effect of refining the production halo
rule, and the 128-to-256 change for whether further refinement still moves
the forecast. The 96-to-128 comparison helps identify nonmonotonic
changes. The test reports all three differences without choosing a level.

### Check the covariance before solving

The total is the sum of the Gaussian term (G), super-sample covariance
(SSC) and connected non-Gaussian term (cNG). G describes fluctuations from
pairwise field correlations and noise. SSC accounts for fluctuations of the
background density over the footprint. cNG accounts for correlations of
four fields that cannot be reduced to products of pairs.

The real-space matrix has 900 rows. Its 20 angular bins repeat for
ten source pairs in each of ξ₊ and ξ₋, 20 lens–source pairs in γₜ and five
lens bins in galaxy clustering. The [3×2pt mask](../frozen/data/3x2pt_baseline.mask)
retains 533 rows. The test checks the pair identities and angular bins
before using those indices on both axes of the covariance.

Each component must be finite and symmetric. Their sum must reproduce the
total. The full total and the submatrix retained after scale cuts must admit
a Cholesky factorization after scaling to unit diagonal. A negative mode in
cNG alone can be physical. A nonpositive mode in the total stops the test.
No mode is clipped and no diagonal term is added to make the solve succeed.

### Read the FoM comparison

For the retained covariance $`C`$, the fixed derivative matrix $`J`$ and
the Gaussian prior precision $`P`$, the calculation solves $`CX=J`$ and
forms

$$
F = J^\mathsf{T} X + P, \qquad
\mathrm{FoM}(a,b) = \frac{1}{\sqrt{\det[(F^{-1})_{a,b}]}} .
$$

The two-parameter submatrix is taken **after** marginalizing over the other
parameters. Inverting only the two target rows and columns would hold the
other parameters fixed. The calculation reports the dark-energy pair
$`(w_0,w_a)`$ and the amplitude–matter pair $`(10^9 A_s,\Omega_m)`$ with
dark energy free and fixed. For the fixed ΛCDM case, remove the two
dark-energy rows and columns from $`F`$ before solving for parameter errors.


For each pair of profiles A and B the signed percentage change is
$`100(\mathrm{FoM}_B/\mathrm{FoM}_A-1)`$. A positive change means a
smaller forecast ellipse with B. The same area can describe very
different ellipse shapes. The JSON record also gives each marginalized
error and the two variance ratios along the principal directions of
change. A ratio of one means unchanged variance in that direction.

<!-- results: profile_fom_changes -->
**Table 3.** Signed changes of the three FoMs from the first profile of
each row to the second, and the change of a marginalized parameter
error, $`100(\sigma_B/\sigma_A-1)`$, that is largest in magnitude, with
its sign and parameter. The
variance ratios of each pair are in `convergence.json`.

| Change | FoM $`(w_0,w_a)`$ | FoM $`(10^9A_s,\Omega_m)`$, dark energy free | FoM $`(10^9A_s,\Omega_m)`$, ΛCDM | Largest error change (parameter) |
| --- | ---: | ---: | ---: | ---: |
| MCMC → Midpoint | −5.8×10⁻³% | −7.6×10⁻³% | −7.3×10⁻³% | +7.7×10⁻³% (`omegab`) |
| MCMC → Postprocessing | −5.9×10⁻³% | −7.9×10⁻³% | −7.5×10⁻³% | +7.4×10⁻³% (`omegab`) |
| Midpoint → Postprocessing | −1.1×10⁻⁴% | −2.7×10⁻⁴% | −2.1×10⁻⁴% | −3.4×10⁻⁴% (`DES_A2_2`) |

<!-- results: halo_fom_changes -->
**Table 4.** The same changes for the halo refinements of Table 2, at
fixed Postprocessing settings.

| Change | FoM $`(w_0,w_a)`$ | FoM $`(10^9A_s,\Omega_m)`$, dark energy free | FoM $`(10^9A_s,\Omega_m)`$, ΛCDM | Largest error change (parameter) |
| --- | ---: | ---: | ---: | ---: |
| Postprocessing → `halo_128` | −4.2×10⁻⁵% | −4.7×10⁻⁵% | +2.7×10⁻⁶% | +4.0×10⁻⁵% (`omegam`) |
| `halo_128` → `halo_256` | +2.0×10⁻⁵% | +2.2×10⁻⁵% | −7.1×10⁻⁷% | −1.9×10⁻⁵% (`omegam`) |
| Postprocessing → `halo_256` | −2.2×10⁻⁵% | −2.5×10⁻⁵% | +2.0×10⁻⁶% | +2.2×10⁻⁵% (`omegam`) |

**How to read Tables 3 and 4.** Each row compares two covariances with
the same derivatives, fiducials and survey, so a change comes from the
numerical settings alone. The MCMC to Postprocessing row is the error of
the MCMC covariance against the most refined profile; the Midpoint to
Postprocessing row shows whether refining further still moves the
forecast. In Table 4, the Postprocessing to `halo_256` row is the error
of the production halo rule and the `halo_128` to `halo_256` row shows
whether a further refinement still moves the forecast. A positive FoM
change means a smaller forecast ellipse with the second covariance; a
positive error change means a larger error.

### Would the same data pass a goodness-of-fit check?

The run draws Gaussian residuals from the retained Postprocessing
covariance with a fixed seed (the count is in the header of Table 5,
the seed in `convergence.json`). Each profile scores exactly the same residuals.
For a residual $`r`$ and candidate covariance $`C`$, the statistic is

```math
\chi^2 = r^{\mathsf T} C^{-1} r .
```

The cosmology is known and held fixed. No parameter was fitted to the
residuals, so the reference chi-square distribution has one degree of
freedom per retained row. The probability to exceed (PTE) is the fraction of that reference
distribution above the observed statistic. Under the generating covariance
the PTE is uniform. A covariance that understates scatter tends to give
larger chi-square values and smaller PTEs.

The report counts how often the PTE falls below 0.05 or 0.01 and how
often the same observation changes sides between two profiles. These
fractions describe the mocks. They do not determine whether the code passes.

<!-- results: goodness_of_fit -->
**Table 5.** Goodness of fit of each covariance on the same mocks drawn
from Postprocessing: the mean $`\chi^2`$, the shares of mocks with PTE
below 0.05 and 0.01, and the largest share of mocks whose verdict at each
threshold changes between two compared covariances.

| Matrix (10,000 mocks, 533 degrees of freedom) | Mean $`\chi^2`$ | Share with PTE < 0.05 | Share with PTE < 0.01 |
| --- | ---: | ---: | ---: |
| MCMC | 533 | 0.050 | 8.8×10⁻³ |
| Midpoint | 533 | 0.050 | 8.8×10⁻³ |
| Postprocessing | 533 | 0.050 | 8.8×10⁻³ |
| `halo_128` | 533 | 0.050 | 8.8×10⁻³ |
| `halo_256` | 533 | 0.050 | 8.8×10⁻³ |
| Largest share of mocks that change verdict between a compared pair (the rows of Tables 3 and 4) | – | 1.0×10⁻⁴ | 0 |

**How to read Table 5.** Under the generating covariance the mean
$`\chi^2`$ equals the degrees of freedom and each share equals its
threshold, within the noise of the mocks. A covariance that understates
the scatter raises the mean $`\chi^2`$ and the shares; one that
overstates it lowers them. The last row counts the mocks that pass with
one covariance and fail with another.

To look for cancellation, replace just G, SSC or cNG in Postprocessing by
the corresponding term from MCMC or Midpoint. For each halo refinement,
replace SSC and cNG separately. The Gaussian term is already identical.
Each comparison reuses the saved arrays, derivatives and noise. If a
mixed total is indefinite, the record explains why that diagnostic is
unavailable. All five computed totals must still pass the matrix checks.

<!-- results: component_swaps -->
**Table 6.** Signed FoM changes when one component of Postprocessing is
replaced by the same component of another matrix.

| Postprocessing with one component replaced | FoM $`(w_0,w_a)`$ | FoM $`(10^9A_s,\Omega_m)`$, dark energy free | FoM $`(10^9A_s,\Omega_m)`$, ΛCDM |
| --- | ---: | ---: | ---: |
| G from MCMC | +3.4×10⁻³% | +5.9×10⁻³% | +7.1×10⁻³% |
| SSC from MCMC | +1.5×10⁻³% | +1.4×10⁻³% | +3.1×10⁻⁴% |
| cNG from MCMC | +9.6×10⁻⁴% | +6.4×10⁻⁴% | +8.7×10⁻⁵% |
| G from Midpoint | −3.6×10⁻⁵% | +8.8×10⁻⁵% | +1.5×10⁻⁴% |
| SSC from Midpoint | +8.3×10⁻⁵% | +1.0×10⁻⁴% | +5.0×10⁻⁵% |
| cNG from Midpoint | +6.3×10⁻⁵% | +8.4×10⁻⁵% | +7.5×10⁻⁶% |
| SSC from `halo_128` | −4.2×10⁻⁵% | −4.7×10⁻⁵% | +2.7×10⁻⁶% |
| cNG from `halo_128` | +6.3×10⁻⁷% | +8.0×10⁻⁷% | −3.6×10⁻⁸% |
| SSC from `halo_256` | −2.4×10⁻⁵% | −2.8×10⁻⁵% | +1.8×10⁻⁶% |
| cNG from `halo_256` | +2.4×10⁻⁶% | +2.8×10⁻⁶% | +1.4×10⁻⁷% |

**How to read Table 6.** Compare each replacement with the change of the
whole matrix in Table 3 or 4. A component change much larger than the
whole-matrix change shows that the changes of the components cancel in
the total.

## Which errors can the component tests catch? <a name="checks"></a>

**Table 7.** The smaller cases make it possible to check a physical
identity, change a single option or compute an independent answer.

| If the result looks wrong | What the test compares | Test file |
| --- | --- | --- |
| Changing a Gaussian setting shifts the halo terms | Separate Limber and halo refinements, including low multipoles and thread agreement | [Shared radial rules](test_gaussian_limber.py) |
| A factor of two or a noise term appears twice | Gaussian field pairings, shape and count noise, integer multipole weights and white-noise limits | [Primitives](test_covariance_primitives.py) |
| A broad angular bin changes at high multipoles | Full-sky bin averages against polynomial identities and an independent antiderivative | [Projection operators](test_covariance_operators.py) |
| Changing the mask changes the noise unexpectedly | Full-sky and circular footprints, pair area and mask resolution | [Mask](test_covariance_mask.py) |
| The lowest multipoles disagree | FFTLog transforms against analytic integrals, then all-pairs non-Limber spectra against direct spherical-Bessel sums | [FFTLog](test_covariance_fftlog.py), [non-Limber](test_covariance_nonlimber.py) |
| Switching the alignment model changes an unrelated term | The TATT limit at zero tidal torquing, B-mode signs, and invariance of SSC and cNG under Gaussian-only changes | [Intrinsic alignment](test_covariance_ia.py) |
| A low-mass cutoff moves the prediction | Independently summed halo integrals and the low-mass extrapolation of the mass-weighted bias integral against a deeper finite integral | [Halo model](test_covariance_halo.py), [Wynn extrapolation](test_wynn_cosmologies.py) |
| A connected term has the wrong sign or units | Perturbative diagrams, exchanges of the two pairs and high-precision angular integrals | [Perturbation theory](test_covariance_perturbation.py) |
| Off-diagonal correlations disappear | Footprint harmonics, background-density responses, mean subtraction and correlated redshift slices | [Super-sample covariance](test_covariance_ssc.py) |
| Moving between real and Fourier space changes the row order | Dense sums, band rebinning on both axes, packed input and scale cuts applied to the same rows of each component | [Survey assembly](test_covariance_survey.py) |
| Repeating a call changes the answer | Ownership of input and returned arrays, nested interpolation nodes and results across thread counts | [Compiled wrappers](test_covariance_wrappers.py) |
| A command-line setting seems to be ignored | Explicit YAML overrides, independent grid controls, rejection of unsupported inputs and production versus notebook calculations | [Command line](test_command_line.py), [notebook tools](test_notebook_tools.py) |
| An apparently stable FoM hides a bad calculation | Permuted labels, wrong totals, indefinite covariances, incorrect marginalization and a change visible only after joint refinement | [FoM checks](test_fom_accuracy.py) |

The production and notebook comparison uses a small subset of observables.
Several kernel tests use artificial two-bin surveys defined in
[survey_inputs.py](survey_inputs.py) and [halo_inputs.py](halo_inputs.py).
Those calculations isolate individual terms. Table 1 uses the full survey
and its likelihood mask.

## Reading a run and resuming it <a name="records"></a>

The runner prints the folder under `projects/des_y3/chains/covariance_tests/`.
It keeps the current calculation separate from the covariance installed in
the likelihood.

**Table 8.** Each run keeps its inputs, matrices and comparison reports together.

| Record inside the run | What to look for |
| --- | --- |
| `summary.txt` | Project and core commits, status and elapsed seconds of each step. Status 0 means success. |
| `logs/<step>.log` | Complete output, including the failing test and assertion. |
| `plan.json` | The derivative setting, input hashes and resolved grids for all five matrices. |
| `derivatives/inputs.json` | The parameter center, native controls, retained rows and derivative archive digest. |
| `matrices/` | G, SSC, cNG, total, coordinates and controls for each trial. |
| `convergence.tsv` and `convergence.md` | FoMs, mean chi-square, PTE fractions and separate setup and construction times. |
| `convergence.json` | Signed shifts and variance ratios for six pairs, paired noise tests and ten component replacements. |

Use the printed run folder in place of `RUN_FOLDER`. A completed derivative
step is reused after verifying the input hashes, including the dataset and
mask. A changed plan requires a fresh run. The runner checks the contents
of each saved matrix before reusing it.

```bash
source projects/des_y3/tests/covariance/run_end_to_end.sh --resume RUN_FOLDER
```

### Updating the tables of this README <a name="readme_update"></a>

No result number of this README is typed by hand. Each result table
follows a line `<!-- results: KEY -->` (invisible on GitHub) and is
written from a run's records by
[update_readme_results.py](update_readme_results.py). The text explains
how to read each table and repeats none of the values a run measures,
so it stays correct when a new run changes the tables.

**Step :one:**: Write every table of the run into one file.

```bash
python projects/des_y3/tests/covariance/update_readme_results.py --run des_y3_covariance_JOB_ID.tar.gz
```

A tar is extracted into `projects/des_y3/chains/covariance_tests/JOB_ID/`
(a folder there is used as it is). `README_results.md` in
`projects/des_y3/chains/readme_results/JOB_ID/` holds every table under
its key. A table that cannot be written is listed with the record it
misses, and the script exits with status 1.

**Step :two:**: Install the tables into this README.

```bash
python projects/des_y3/tests/covariance/update_readme_results.py --run projects/des_y3/chains/covariance_tests/JOB_ID --install
```

Review the change with `git diff` before you commit.

## Appendix · Running on a cluster <a name="cluster"></a>

The [UofA example](run_uofa.sbatch) uses one node. The 18 MPI ranks each
use five threads for derivatives. A second preflight checks the matrix
layout of one rank per socket with 45 threads each. Rank 0 builds
`halo_256`. Rank 1 builds `halo_128`, Postprocessing, Midpoint and MCMC.
Submit the job in two steps, starting with the quick checks of
[Running the tests](#running). They need the covariance build and
compute no covariance, so a long job never stops on a mistake that
they catch.

**Step :one:**: Start a short interactive job on a compute node. Use the
partition and account lines of the [UofA example](run_uofa.sbatch).

```bash
salloc --nodes=1 --ntasks=1 --cpus-per-task=4 --time=00:30:00
```

**Step :two:**: In that job, from the activated `Cocoa/` directory, run
the quick checks and submit. `&&` submits the job only when every check
passes.

```bash
source projects/des_y3/tests/covariance/check_end_to_end.sh &&
sbatch projects/des_y3/tests/covariance/run_uofa.sbatch
```

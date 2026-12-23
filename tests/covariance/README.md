# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Reading a run and resuming it](#records)

## Overview of the tests <a name="the_tests"></a>

These tests measure how numerical errors in the 3×2pt covariance change
the constraints on cosmological parameters; the results are advisory, and
no threshold selects a setting. The shared test units README of
Cosmolike Core, section "Covariance tests", explains the method; this
guide calls it the shared section and gives the DES Y3 survey facts and
results.

## Running the tests <a name="running"></a>

First compile the project with covariance support
([build instructions](../../README.md#computing_covariances)). Run the
commands of the shared test units README of Cosmolike Core, section
"Running the covariance tests", with `COCOA_PROJECT=des_y3`.

The runs write into the project's `projects/des_y3/chains/` folder; the
paths below start at `chains/`. On a cluster, follow the shared test
units README of Cosmolike Core, FAQ "How do I run the covariance tests
on a cluster?", with the same key.
This project's [UofA example](run_uofa.sbatch) asks for one node for
five hours: 18 MPI ranks with five threads each compute the derivatives,
and two ranks with 45 threads each build the matrices.

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 3×2pt
derivative matrix once, in 30 columns, at the **Highest** setting of the
[data-vector Fisher ladder](../check_fom_convergence.py): the row whose
CosmoLike `accuracyboost` is 3 in Table 19 of the
[data-vector guide](../data_vector/README.md#fom_ladder_results).
Both non-Limber early exits are off, and every other setting keeps its
MCMC value.

The [3×2pt benchmark](../fisher_reference/mcmc_w0wa/3x2pt/benchmark.yaml)
has a neutrino mass of 0.06 eV and varies both dark-energy coordinates
around ΛCDM. The [production covariance](../../covariance/README.md) uses
its own fiducial, with massless neutrinos and zero intrinsic alignment.
The shared section, "Holding the data-vector derivatives fixed", explains
why only the relative FoM changes below measure numerical accuracy.

### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the
[3×2pt MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC4.yaml)
and reads the [pinned postprocessing input](postprocessing_input.json):
the high candidate of the 3×2pt w0wa accuracy scan with pinned numerical
overrides, checked against the hash of that setting. The source record
is not needed at runtime. Midpoint has no data-vector
accuracy measurement of its own. The reader requires `des_y3_real.dataset`
and the DES Y3 3×2pt mask. The DES Y1 examples inherit the project's
data-vector numerical choices; this covariance test evaluates the DES Y3
measurements only.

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

**How to read Table 1.** Accuracy increases from left to right. The last
five rows set the CAMB calculation and the rows above them the CosmoLike
one; the shared section, "The three profiles and the halo refinements",
says what each control does. One Gaussian radial rule serves every galaxy
and shear pair, and its three orders cover the most demanding data-vector
integral in each profile. At Midpoint, CAMB computes the power spectrum
to `max(30, 22.5 × 2) = 45` inverse Mpc: the larger of the input `kmax`
and `kmax_boltzmann` times the table boost.

### How much does the halo quadrature matter?

Two more covariances repeat Postprocessing with only
`integration_accuracy_halo` raised (Table 2); the shared section, "The
three profiles and the halo refinements", says what this control refines.

<!-- results: halo_settings -->
**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

### Check the covariance before solving

The real-space matrix has 900 rows. Its 20 angular bins repeat for
ten source pairs in each of ξ₊ and ξ₋, 20 lens–source pairs in γₜ and five
lens bins in galaxy clustering. The [3×2pt mask](../frozen/data/3x2pt_baseline.mask)
retains 533 rows. Before any solve, the test checks these pair identities
and angular bins, the components and the positivity of the total, as the
shared section, "Checking the covariance before solving", lists. A
nonpositive mode in the total stops the test.

### Read the FoM comparison

Tables 3 and 4 give the signed changes of the three FoMs that the shared
section, "Reading the FoM comparison", defines: $`(w_0,w_a)`$, and
$`(10^9A_s,\Omega_m)`$ with dark energy free and in ΛCDM.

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
forecast.

In Table 4, the Postprocessing to `halo_256` row is the error
of the production halo rule and the `halo_128` to `halo_256` row shows
whether a further refinement still moves the forecast. A positive FoM
change means a smaller forecast ellipse with the second covariance; a
positive error change means a larger error.

### Would the same data pass a goodness-of-fit check?

Every covariance scores the same Gaussian mocks, drawn from
Postprocessing. The shared section, "The goodness-of-fit comparison",
defines the statistic and the probability to exceed (PTE).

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

Table 6 replaces one component of Postprocessing at a time, to find
changes of G, SSC and cNG that cancel in the total.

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

The component tests check single covariance terms on small test surveys.
The shared section, "Which errors can the component tests catch?", pairs
each test file of this folder with the error it catches. Here the
[mask test](test_fom_mask.py) checks the 3×2pt mask against the covariance
row identities, and the [forecast test](test_forecast.py) runs the
project forecast check of the Cosmolike Core README with the DES Y3
covariance adapter.

The mask test file also holds two amplitude checks. Each compares the
assembled covariance with an independent assembly of the same terms: the
Gaussian term (G), the super-sample covariance (SSC) and the connected
non-Gaussian term (cNG).

- `test_assembled_survey_amplitudes`: a synthetic two-bin survey through
  the compiled interface, in Fourier and real space. G, SSC, cNG, the
  total, the signal and, in real space, the pair area of each angular
  bin, which normalizes the noise term, must agree.
- `test_project_fourier_forecast_area_and_signal`: the DES Y3 adapter
  ([des_y3_covariance.py](../../covariance/des_y3_covariance.py)).
  Its forecast area must equal 4143 deg² to a relative $`10^{-12}`$, and
  the band-averaged signal and the Gaussian term of a cosmic-shear, a
  galaxy–shear and a galaxy-clustering row must match the closed
  formulas.

## Reading a run and resuming it <a name="records"></a>

Each run keeps its records in `chains/covariance_tests/<run>`. The tables
of this guide come from one such run; a new run writes the same
quantities to `convergence.md` and `convergence.json` in its folder. Run
the commands of the shared test units README of Cosmolike Core, section
"Reading a run and resuming it", with `COCOA_PROJECT=des_y3`.

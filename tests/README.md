# Tests

The DES Y3 tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, stored inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. They need the covariance build (the
  covariance guide, [Running from the command line](../covariance/README.md#command_line)).
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

```mermaid
flowchart TB
  A["tests/README.md: run both sectors"] --> B["data_vector/README.md"]
  A --> C["covariance/README.md"]
  B --> D["frozen/ + manifest_sha256.json: pinned inputs"]
  D --> E["Asserted checks: Δχ² drift, race conditions, caches"]
  D --> F["Advisory reports: accuracy, HMCode2020 vs EE2, emulators"]
  C --> G["Covariance build enabled"]
  G --> H["Covariance checks: algebra, quadrature, production"]
```

**Figure 1.** The two test sectors. The data-vector sector reads the stored
inputs in `frozen/` and runs asserted checks and advisory reports; the
covariance sector needs the covariance build.

The folder `frozen/` holds a stored snapshot of the configurations and data
that the regression tests read; `manifest_sha256.json` lists the SHA-256
checksum of every file in `frozen/`. Numerical scans also use saved
parameter tables, and the hybrid checks read the production YAMLs. The
[data-vector guide](data_vector/README.md#cache_ladder) shows how to
compare cached and fresh predictions. The covariance sector builds
independent inputs and requires the covariance build.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)

## Running the tests <a name="running_tests"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.
The project must be enabled in `set_installation_options.sh` before
activation.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: choose four OpenMP threads and one BLAS thread. The
race-condition checks need at least two threads.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close \
        OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=disabled \
        OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

**Step :three:**: run the data-vector sector.

```bash
python -m pytest ./projects/des_y3/tests/data_vector
```

**Step :four:**: build the covariance interface with the compile steps of
[Running from the command line](../covariance/README.md#command_line) in
the covariance guide.

**Step :five:**: run the covariance sector.

```bash
python -m pytest ./projects/des_y3/tests/covariance
```

> [!NOTE]
> A covariance skip in a deliberately disabled build is expected; it is not
> a successful covariance check.

Read the sector guide to distinguish asserted regressions from advisory
accuracy reports.

`manifest_sha256.json` protects the stored configurations and inputs. Do
not regenerate references to silence an unexplained failure. The
`frozen/` snapshot holds the configurations, data and reference values
the tests compare against; the data-vector guide's
[FAQ: What does this project's snapshot hold?](data_vector/README.md#frozen_copy)
lists its files.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

The hybrid examples (EMUL2, `use_emulator: 2`) compute distances, matter
power and $`\sigma_8`$ with emulators instead of CAMB. The `--check` option
of each minimization script evaluates the example's fiducial point and
prints the sampled parameter order without sampling.

We assume Cocoa is activated (`source start_cocoa.sh`) and the current
folder is `cocoa/Cocoa/`, as in [Running the tests](#running_tests).

**Step :one:**: check the cosmic-shear example (configuration 1).

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :two:**: check the 3×2pt example (configuration 2).

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

**Step :three:**: check the 3×2pt example with $`w_0`$ and $`w_a`$ sampled
(configuration 3).

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE3.py --check
```

## Slower numerical checks <a name="slower_checks"></a>

The data-vector guide gives three slower numerical checks their own
sections. In them, focused draws lie near the expected posterior (drawn
from a Fisher matrix), and broad draws are spread over the analysis priors.

- [Hybrid-emulator accuracy test](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares EMUL2 and CAMB at 25 broad and 25 focused draws per probe; each
  draw varies the cosmology and the nuisance parameters together. The guide
  gives the measurements, figures and procedure for
  [regenerating the Fisher references](data_vector/README.md#fisher_reference_regeneration).
- [FoM convergence](data_vector/README.md#fom-convergence)
  explains how the quick screen and a short global ladder of increasingly
  accurate settings test the finite-difference derivatives with both
  non-Limber early exits disabled. The standard forecast varies the CPL
  (Chevallier–Polarski–Linder) dark-energy parameters,
  $`w(a)=w_0+w_a(1-a)`$, at $`w_0=-1, w_a=0`$. One full baseline Fisher
  calculation serves three parameter pairs: $`(w_0,w_a)`$,
  $`(A_s,\Omega_{\rm m})`$ with dark energy free, and $`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM.
- [ΛCDM versus w0wa accuracy](data_vector/README.md#lcdm_w0wa_accuracy)
  tests the complete MCMC setting of the cosmic-shear and 3×2pt w0wa
  examples at focused points drawn from each probe's w0wa Fisher matrix.
  It compares the ΛCDM and the selected w0wa settings on the same 25 broad
  draws, then reports the postprocessing errors on those draws.

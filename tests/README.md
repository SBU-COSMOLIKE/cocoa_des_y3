# Tests

The DES Y3 tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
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

Frozen regressions read `frozen/`; numerical scans also use saved
parameter tables and hybrid checks read the production YAMLs. The
[data-vector guide](data_vector/README.md#cache_ladder) shows how to
compare cached and fresh predictions. The covariance sector builds
independent inputs and requires the covariance-enabled project.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)

## Running the tests <a name="running_tests"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

**Step 1:** activate Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** run the data-vector sector.

```bash
python -m pytest ./projects/des_y3/tests/data_vector
```

**Step 3:** enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_DES_Y3_COVARIANCE
```

**Step 4:** compile the project.

```bash
source ./projects/des_y3/scripts/compile_des_y3.sh
```

**Step 5:** run the covariance sector.

```bash
python -m pytest ./projects/des_y3/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The
[data-vector guide](data_vector/README.md#refreeze) documents the deliberate
reference-update procedure and its limits.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

Hybrid examples can be checked without sampling:

**Step 1:** check configuration 1.

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step 2:** check configuration 2.

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

The NLA twins, configurations 5 and 6, check the same way with
`EXAMPLE_EMUL2_MINIMIZE5.py` and `EXAMPLE_EMUL2_MINIMIZE6.py`.

## Slower numerical checks <a name="slower_checks"></a>

Two slower numerical checks have their own sections in the data-vector guide:

- [Hybrid-emulator accuracy test](data_vector/README.md#matter_emulator_prior)
  compares emulated predictions with CAMB at 25 broad and 25 focused joint
  points per probe. Both measured advisory comparisons completed with all
  rows scored; the [broad and focused results](data_vector/README.md#emulator_figures)
  report the distinct scientific verdicts.
- [FoM convergence](data_vector/README.md#fom-convergence)
  reports the measured four-setting screen for shear and 3×2pt, with
  non-Limber early exits disabled during derivatives.

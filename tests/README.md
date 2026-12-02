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
flowchart TD
  A["Compiled project"] --> B["data_vector/: predictions, frozen inputs, diagnostics"]
  E["frozen/ + manifest_sha256.json"] --> B
  A --> C["Covariance build: unset IGNORE_COSMOLIKE_DES_Y3_COVARIANCE, recompile"]
  C --> D["covariance/: forecast assembly checks"]
```

The data-vector sector includes the setting-sequence tests
(`data_vector/test_setting_sequences.py`): they change cosmolike
settings in one process, as a notebook does between evaluations, and
compare every result bit for bit with a separate process that saw only
the final settings. A change the loaded data layout cannot follow must
stop with a clear message instead of returning numbers computed from
the earlier settings.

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

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: run the data-vector sector.

```bash
python -m pytest ./projects/des_y3/tests/data_vector
```

**Step :three:**: enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_DES_Y3_COVARIANCE
```

**Step :four:**: compile the project.

```bash
source ./projects/des_y3/scripts/compile_des_y3.sh
```

**Step :five:**: run the covariance sector.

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

**Step :one:**: check configuration 1.

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :two:**: check configuration 2.

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

The NLA twins, configurations 5 and 6, check the same way with
`EXAMPLE_EMUL2_MINIMIZE5.py` and `EXAMPLE_EMUL2_MINIMIZE6.py`.

## Slower numerical checks <a name="slower_checks"></a>

Two slower numerical checks have their own sections in the data-vector guide:

- [Hybrid-emulator accuracy test](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares the emulated predictions with CAMB at 50 broad and 25 focused
  saved cosmologies, with its plots. It refuses the saved references
  until they are
  [regenerated](data_vector/README.md#fisher_reference_regeneration)
  at the examples' physics.
- [FoM convergence](data_vector/README.md#fom-convergence)
  gives the numerical setting every Fisher forecast uses, measured with
  `--ladder` runs, and a quick screen: the example settings as an MCMC
  runs them, then four settings, passing when each of the three
  estimated Fisher figures of merit changes by less than 1% between the
  last two.

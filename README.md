# Table of contents <a name="table_of_contents"></a>

1. [Running Cosmolike projects (Basic instructions)](#des_y3_running_cosmolike_projects)
    1. [Jupyter notebooks](#running_notebooks)
    2. [Running the examples](#running_examples)
2. [Numbered examples](#des_y3_numbered_examples)
3. [Plotting the example chains](#des_y3_plotting_chains)
4. [Baryonic feedback from the bfmt theory block](#des_y3_baryonic_feedback)
5. [Running Hybrid Cosmolike-ML emulators](#cobaya_base_code_examples_emul2)
    1. [Hybrid example files](#emul2_example_files)
    2. [Cobaya MCMC](#emul2_mcmc)
    3. [Minimization and profiles](#emul2_min_profiles)
    4. [Nautilus](#emul2_nautilus)
    5. [Emulator design and optional approximations](#emul2_design)
    6. [MPI across nodes](#mpi_across_nodes)
6. [Unit tests](#des_y3_unit_tests)
7. [Exploring notebooks](#notebooks)
8. [Computing covariances](#computing_covariances)
9. [Appendix: Which accuracy settings are available?](#accuracy)
10. [Appendix: Which prior cuts do the examples apply?](#accuracy_prior_cuts)
11. [Appendix: Which priors does EuclidEmulator2 need?](#ee2_priors)

## Running Cosmolike projects (Basic instructions) <a name="des_y3_running_cosmolike_projects"></a> 

From `Cocoa/Readme` instructions:

> [!Note]
> Cocoa provides several cosmolike projects that can be loaded and compiled using `setup_cocoa.sh` and `compile_cocoa.sh` scripts. To activate them, comment the following lines on `set_installation_options.sh` 
> 
>     [Adapted from Cocoa/set_installation_options.sh shell script]
>     #export IGNORE_COSMOLIKE_LSST_Y1_CODE=1
>     #export IGNORE_COSMOLIKE_DES_3PCF_CODE=1
>     export IGNORE_COSMOLIKE_DES_Y3_CODE=1
>     #export IGNORE_COSMOLIKE_DESXPLANCK_CODE=1
>     export IGNORE_COSMOLIKE_ROMAN_FOURIER_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_REAL_CODE=1
>     # WARNING: des_y6 is not production ready.
>     #export IGNORE_COSMOLIKE_DES_Y6_CODE=1
>     (...)
>     # Private CosmoLike projects
>     #export IGNORE_COSMOLIKE_LSSTY1XDESI_CODE=1
>     export IGNORE_COSMOLIKE_ROMAN_KL_CODE=1
>     # Generic project for testing CosmoLike cluster code.
>     # DES cluster data are maintained in the DES Y6 project.
>     export IGNORE_COSMOLIKE_DES_CLUSTER_CODE=1
>     (...)
>     export DES_Y3_URL="https://github.com/SBU-COSMOLIKE/cocoa_des_y3.git"
>     export DES_Y3_NAME="des_y3"
>     export DES_Y3_GIT_BRANCH="lowrank_fftlog"

> [!NOTE]
> In case users need to rerun `setup_cocoa.sh`, Cocoa will not download previously installed packages, cosmolike projects, or large datasets, unless the following keys are set on `set_installation_options.sh`
>
>     [Adapted from Cocoa/set_installation_options.sh shell script]
>     # ------------------------------------------------------------------------------
>     # OVERWRITE_EXISTING_XXX_CODE=1 -> setup_cocoa overwrites existing PACKAGES ----
>     # overwrite: delete the existing PACKAGE folder and install it again -----------
>     # redownload: delete the compressed file and download data again ---------------
>     # These keys are only relevant if you run setup_cocoa multiple times -----------
>     # ------------------------------------------------------------------------------
>     (...)
>     export OVERWRITE_EXISTING_ALL_PACKAGES=1    # except cosmolike projects
>     #export OVERWRITE_EXISTING_COSMOLIKE_CODE=1 # dangerous (possible loss of uncommitted work)
>                                                 # if unset, users must manually delete cosmolike projects
>     #export REDOWNLOAD_EXISTING_ALL_DATA=1      # warning: some data is many GB

> [!NOTE]
> If users want to recompile cosmolike, there is no need to rerun the Cocoa general scripts. Instead, run the following three commands:
>
>      source start_cocoa.sh
>
> and
> 
>      source ./installation_scripts/setup_cosmolike_projects.sh
>
> and
> 
>       source ./installation_scripts/compile_all_projects.sh
> 
> or (in case users just want to compile des_y3 project)
>
>       source ./projects/des_y3/scripts/compile_des_y3.sh

### Jupyter notebooks <a name="running_notebooks"></a>

> [!TIP]
> Assuming Cocoa is installed on a local (not remote!) machine, type the command below after Step :two: of [Running the examples](#running_examples) to run Jupyter Notebooks.
>
>     jupyter notebook --no-browser --port=8888
>
> The terminal will then show a message similar to the following template:
>
>     (...)
>     [... NotebookApp] Jupyter Notebook 6.1.1 is running at:
>     [... NotebookApp] http://f0a13949f6b5:8888/?token=XXX
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>     [... NotebookApp] Use Control-C to stop this server and shut down all kernels (twice to skip confirmation).
>
> Now go to the local internet browser and type `http://127.0.0.1:8888/?token=XXX`, where XXX is the previously saved token displayed on the line
> 
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>
> The project des_y3 contains jupyter notebook examples located at `projects/des_y3`.

> [!NOTE]
> The example notebooks load their shared support functions from
> `Cocoa/external_modules/code/cosmolike_core/cosmolike_notebook_utils/`:
> the CAMB run packaged for cosmolike, the data-vector plots, and the
> Fisher-forecast helpers, called through the `cnu` namespace. The
> notebooks keep only what is specific to this project: fiducial
> values, the compiled-interface calls, and thin wrappers binding
> them to the shared functions.


### Running the examples <a name="running_examples"></a>

To run the example

**Step :one:**: activate the Cocoa Conda environment,  and the private Python environment 

      conda activate cocoa

and

      source start_cocoa.sh

**Step :two:**: Select the number of OpenMP cores (8 below).

  - Linux
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1


**Step :three:**: The folder `projects/des_y3` contains examples. So, run the `cobaya-run` on the first example following the commands below. Example 1 is DES Y3 cosmic shear with TATT in ΛCDM; [Numbered examples](#des_y3_numbered_examples) lists every case.

> [!Warning] 
> (Linux only) In some HPC nodes, `numa` can cause you problems. If that is the case,
> replace `numa` with `slot`

- **One model evaluation**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/des_y3/EXAMPLE_EVALUATE1.yaml -f

  - macOS (arm)

        mpirun -n 1 --oversubscribe \
         cobaya-run ./projects/des_y3/EXAMPLE_EVALUATE1.yaml -f

- **MCMC (Metropolis-Hastings Algorithm)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/des_y3/mcmc/EXAMPLE_MCMC1.yaml -f

  - macOS (arm)

        mpirun -n 4 --oversubscribe \
          cobaya-run ./projects/des_y3/mcmc/EXAMPLE_MCMC1.yaml -f

The likelihoods of the examples, the parameter files they include, and the parameters each likelihood fixes or must not vary are described in [likelihood/README.md](likelihood/README.md).

## Numbered examples <a name="des_y3_numbered_examples"></a>

Each example number is a case: one probe, one data set and one
intrinsic-alignment model. Every file of a case carries the case number.

Intrinsic alignment (IA) is the correlated orientation of source galaxies
by the surrounding matter; it adds a signal that mimics lensing. The cases
use two IA models:

- NLA (nonlinear alignment): an amplitude $A_1$ (`DES_A1_1`) with a
  power-law redshift evolution $\eta_1$ (`DES_A1_2`).
- TATT (tidal alignment and tidal torquing): NLA plus a tidal-torquing
  amplitude $A_2$ (`DES_A2_1`) with its evolution $\eta_2$ (`DES_A2_2`),
  and the source-density weighting $b_{\rm TA}$ (`DES_BTA_1`). With
  $A_2=b_{\rm TA}=0$, TATT equals NLA.

3×2pt combines cosmic shear, galaxy–galaxy lensing and galaxy clustering.

| Case | Probe | Data | IA model | Dark energy |
|---:|---|---|---|---|
| 1 | Cosmic shear | DES Y3, `des_y3_real.dataset` | TATT | ΛCDM |
| 2 | 3×2pt | DES Y3, `des_y3_real.dataset` | TATT | ΛCDM |
| 3 | Cosmic shear | DES Y3, `des_y3_real.dataset` | TATT | $w_0w_a$ |
| 4 | 3×2pt | DES Y3, `des_y3_real.dataset` | TATT | $w_0w_a$ |
| 5 | Cosmic shear | DES Y3, `des_y3_real.dataset` | NLA, twin of case 3 | $w_0w_a$ |
| 6 | 3×2pt | DES Y3, `des_y3_real.dataset` | NLA, twin of case 4 | $w_0w_a$ |
| 7 | Cosmic shear | DES Y1, `des_y1_real.dataset` | NLA | $w_0w_a$ |
| 8 | 3×2pt | DES Y1, `des_y1_real.dataset` | NLA | $w_0w_a$ |

- Cases 1 to 4 use TATT, the IA model of the DES Y3 analysis. Cases 1
  and 2 fix $w_0=-1$ and $w_a=0$; cases 3 and 4 sample both.
- Cases 1 and 2 evaluate one shared TATT point ($A_2=0.01$,
  $\eta_2=-1.5448$, $b_{\rm TA}=0.8154$).
- The evaluate YAMLs of case 4 set $A_2=\eta_2=b_{\rm TA}=0$, so the
  evaluated model equals NLA; the case-4 samplers still sample these
  parameters within their priors.
- Cases 5 and 6 repeat cases 3 and 4 with NLA: they fix $A_2$, $\eta_2$
  and $b_{\rm TA}$ at zero and do not sample them. Running a case and its
  twin compares a chain run with TATT against one run with NLA.
- Cases 7 and 8 reproduce the DES Y1 setup, which uses NLA.

| File | Content | Cases |
|---|---|---|
| `EXAMPLE_EVALUATE<n>.yaml` | One evaluation with CAMB | 1–8 |
| `EXAMPLE_EVALUATE<n>.ipynb` | Notebook, see [Exploring notebooks](#notebooks) | 1, 2 |
| `EXAMPLE_EMUL2_EVALUATE<n>.yaml` | One evaluation with the [hybrid emulators](#cobaya_base_code_examples_emul2) | 1–6 |
| `mcmc/EXAMPLE_MCMC<n>.yaml` | Cobaya MCMC with CAMB | 1–6 |
| `mcmc/EXAMPLE_MCMC<n>.covmat` | Proposal covariance of the MCMC YAMLs of the case | 3–6 |
| `mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml` | Cobaya MCMC with the hybrid emulators | 1–6 |
| `mcmc/EXAMPLE_EMUL2_NAUTILUS<n>.py` | Nautilus nested sampling | 1–6 |
| `min/EXAMPLE_EMUL2_MINIMIZE<n>.py` | Annealed minimization | 1–6 |
| `prof/EXAMPLE_EMUL2_PROFILE<n>.py` | Profile of one parameter | 1–6 |

The MCMC YAMLs of cases 1 and 2 read the covariances of cases 3 and 4;
Cobaya uses the block of the parameters they sample. The NLA covariances
of cases 5 and 6 are those of cases 3 and 4 without the $A_2$, $\eta_2$
and $b_{\rm TA}$ rows and columns. Cases 7 and 8 have only the evaluate
YAML. The project has no `poly/` or `post/` examples.


## Plotting the example chains <a name="des_y3_plotting_chains"></a>

The scripts in `plots/` draw GetDist triangle plots, each comparing two chains.
They read the chains from `projects/des_y3/chains/`, discard the first half of
each chain as burn-in, add $S_8=\sigma_8(\Omega_m/0.3)^{0.5}$, and write
`plotN.pdf` into the folder they run in.

| Script | Chains compared | Parameters shown |
|---|---|---|
| `plot1.py` | `EXAMPLE_MCMC7` (DES-Y1 cosmic shear) and `EXAMPLE_MCMC3` (DES-Y3 cosmic shear) | Cosmological |
| `plot2.py` | `EXAMPLE_MCMC3` (DES-Y3 cosmic shear) and `EXAMPLE_MCMC4` (DES-Y3 3x2pt) | Cosmological |
| `plot3.py` | `EXAMPLE_MCMC3` and `EXAMPLE_MCMC4` | Intrinsic-alignment amplitudes with $\Omega_m$, $\sigma_8$, $w$, $w_a$ |
| `plot4.py` | `EXAMPLE_MCMC7` (DES-Y1 cosmic shear) and `EXAMPLE_MCMC8` (DES-Y1 3x2pt) | Cosmological |
| `plot5.py` | `EXAMPLE_MCMC7` and `EXAMPLE_MCMC8` | Intrinsic-alignment amplitudes with $\Omega_m$, $\sigma_8$, $w$, $w_a$ |

The shipped MCMC inputs of cases 1 to 6 use DES Y3 data and nuisance
priors. Supply the DES Y1 chains separately under
the prefixes `EXAMPLE_MCMC7` and `EXAMPLE_MCMC8`, using a complete DES Y1
likelihood and prior configuration. The fixed evaluations illustrate DES Y1
nuisance calibrations for [cosmic shear](EXAMPLE_EVALUATE7.yaml) and
[3×2pt](EXAMPLE_EVALUATE8.yaml).

```mermaid
flowchart TD
  A["mcmc/EXAMPLE_MCMC3.yaml: DES-Y3 cosmic shear"] --> C["plot2.py, plot3.py: Y3 shear vs Y3 3x2pt"]
  B["mcmc/EXAMPLE_MCMC4.yaml: DES-Y3 3x2pt"] --> C
  A --> D["plot1.py: Y1 shear vs Y3 shear"]
  E["EXAMPLE_MCMC7: supplied DES Y1 cosmic-shear chain"] --> D
  E --> F["plot4.py, plot5.py: Y1 shear vs Y1 3x2pt"]
  G["EXAMPLE_MCMC8: supplied DES Y1 3x2pt chain"] --> F
```

We assume users are in the Conda cocoa environment, that the shell is bash,
that the current folder is `cocoa/Cocoa`, and that the chains exist.

**Step :one:**: activate Cocoa.

      source start_cocoa.sh

**Step :two:**: enter the plots folder; the scripts read `../chains/` relative to it.

      cd ./projects/des_y3/plots

**Step :three:**: draw the DES-Y3 comparison.

      python plot2.py

With the DES Y1 shear chain in place, `plot_all.sh` runs `plot1.py`,
`plot2.py` and `plot3.py` with their printed output discarded.

# Baryonic feedback from the bfmt theory block <a name="des_y3_baryonic_feedback"></a>

`EXAMPLE_EVALUATE1.yaml` can apply an external baryonic feedback suppression to the
matter power spectrum via the `bfmt` theory block (SP(k), BCEmu, Flamingo, BACCOemu,
or BCemu2025). By default, the example runs without feedback. The 3×2pt notebook
compares the block's models in [its own section](#des_y3_bfmt_study); both need the
installation of Step :one:.

**Step :one:**: ensure the lines below are commented out in `set_installation_options.sh`
before running `setup_cocoa.sh` and `compile_cocoa.sh`. *By default, these lines should
be commented out, but it is worth checking*.

      [Adapted from Cocoa/set_installation_options.sh shell script]
      #export IGNORE_PYSPK_CODE=1     # SP(k)
      #export IGNORE_BCEMU_CODE=1     # BCEmu and BCemu2025
      #export IGNORE_FBRE_CODE=1      # FlamingoBaryonResponseEmulator
      #export IGNORE_BACCOEMU_CODE=1  # BACCOemu
      #export IGNORE_BFMT_CODE=1      # Baryon Feedback Theory Block

**Step :two:**: in `EXAMPLE_EVALUATE1.yaml`, uncomment the `bfmt` theory block and select
the model:

      theory:
        bfmt:
          baryon_model: 2 # 1 = SP(k), 2 = BCEmu, 3 = FlamingoEmulator, 4 = BACCOemu, 5 = BCemu2025

**Step :three:**: set `external_baryon_suppression: True` on the `des_y3.cosmic_shear`
likelihood block.

**Step :four:**: uncomment the selected model's parameters in the `params` block and in
the `sampler: evaluate: override` block (the example carries a commented block for each
model).

> [!TIP]
> For the sampled parameters of each model, their validity ranges, and the `bfmt`
> options, see `Cocoa/external_modules/code/baryon_suppression/README.md`.

## The bfmt study in EXAMPLE_EVALUATE2.ipynb <a name="des_y3_bfmt_study"></a>

The notebook section *Baryonic feedback from the `bfmt` theory block* evaluates
the block through a minimal Cobaya model (CAMB, `bfmt` and the `one` likelihood),
so it needs the installation of Step :one: but none of the YAML edits. It runs
six methods at fixed parameter points: the three SP(k) relations, BCEmu, Flamingo
and BCemu2025. BACCOemu stays commented out: its `omega_baryon` training range
starts at 0.04001, above the notebook's `omegab = 0.04`. Each suppression
$S(k,z)$ multiplies the nonlinear matter power, as `external_baryon_suppression: True`
does in the likelihood, and two figures draw $C_\ell^{gs}$ and $\gamma_t(\theta)$
relative to no feedback. The section runs CAMB 13 times.

Its table covers the 533 entries of the baseline 3×2pt mask:

| Column | Meaning |
|---|---|
| $\chi^2$ | Against the measured DES Y3 data vector. |
| $\Delta\chi^2$ | $\chi^2$ minus the no-feedback $\chi^2$, of either sign. |
| $\chi^2$ of the shift | $(t-t_{\rm none})^{\mathsf T}C^{-1}(t-t_{\rm none})$: the change of the prediction $t$ in units of the DES Y3 errors, independent of the data. |

In the executed notebook, the no-feedback $\chi^2 = 1369.0618$, and the $\chi^2$
of the shift stays below one for every method, from 0.0165 (BCemu2025) to 0.8075
(SP(k) power law): the baseline scale cuts keep these feedback strengths below
the DES Y3 errors. $\Delta\chi^2$ reaches $-12.3832$ (SP(k) power law) because the
fiducial point is not a fit to the measurements, so a small shift can still move
the prediction toward the data.

# Running Hybrid Cosmolike-ML emulators <a name="cobaya_base_code_examples_emul2"></a>

The examples that vary dark energy enforce $w_0+w_a < -0.4$, the
recommended upper limit of the training range of the linear matter-power
emulator. Fixed $\Lambda$CDM uses $w_0+w_a=-1$.

> [!NOTE]
> These hybrid examples remain experimental. The checks below verify the
> workflow; assess emulator accuracy and posterior convergence for your analysis.

The `EXAMPLE_EMUL2` examples emulate the background expansion and matter
power spectra. CosmoLike still computes the survey projections, bias and
intrinsic-alignment contributions. Changing n(z) or nuisance parameters does
not require retraining a survey data-vector network.

The shared theory networks live in `external_modules/data/emultrf`. Install
them through the [main Cocoa emulator recipe](https://github.com/CosmoLike/cocoa#cobaya_base_code_examples_emul2).
These networks assume **mnu = 0.06 eV**; do not sample neutrino mass. Their
cold-matter power approximation is not a calibrated massive-neutrino halo
model. Check their training range before widening cosmological priors.

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 4).

  - Linux

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :four:**: evaluate the first hybrid example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/des_y3/EXAMPLE_EMUL2_EVALUATE1.yaml --force

- macOS (arm)

      mpirun -n 1 --oversubscribe \
        cobaya-run ./projects/des_y3/EXAMPLE_EMUL2_EVALUATE1.yaml --force


The YAML selects the CPU for the distance emulator. Keep BLAS at one thread
per MPI rank (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`); on macOS also
use `VECLIB_MAXIMUM_THREADS=1`. The Python sampler entry points set these
BLAS limits before importing numerical libraries.

### Hybrid example files <a name="emul2_example_files"></a>

| Example | Configuration 1 | Configuration 2 |
|---|---|---|
| Fixed evaluation | [EXAMPLE_EMUL2_EVALUATE1.yaml](EXAMPLE_EMUL2_EVALUATE1.yaml) | [EXAMPLE_EMUL2_EVALUATE2.yaml](EXAMPLE_EMUL2_EVALUATE2.yaml) |
| Cobaya MCMC | [EXAMPLE_EMUL2_MCMC1.yaml](mcmc/EXAMPLE_EMUL2_MCMC1.yaml) | [EXAMPLE_EMUL2_MCMC2.yaml](mcmc/EXAMPLE_EMUL2_MCMC2.yaml) |
| Annealed minimization | [EXAMPLE_EMUL2_MINIMIZE1.py](min/EXAMPLE_EMUL2_MINIMIZE1.py) | [EXAMPLE_EMUL2_MINIMIZE2.py](min/EXAMPLE_EMUL2_MINIMIZE2.py) |
| Parameter profile | [EXAMPLE_EMUL2_PROFILE1.py](prof/EXAMPLE_EMUL2_PROFILE1.py) | [EXAMPLE_EMUL2_PROFILE2.py](prof/EXAMPLE_EMUL2_PROFILE2.py) |
| Nautilus sampling | [EXAMPLE_EMUL2_NAUTILUS1.py](mcmc/EXAMPLE_EMUL2_NAUTILUS1.py) | [EXAMPLE_EMUL2_NAUTILUS2.py](mcmc/EXAMPLE_EMUL2_NAUTILUS2.py) |

Configuration **1** uses `des_y3.cosmic_shear`, TATT, ΛCDM, and `des_y3_real.dataset`.
Configuration **2** uses `des_y3.combo_3x2pt`, TATT, ΛCDM, and `des_y3_real.dataset`.
They run the $w_0w_a$ networks of the emulators at $w_0=-1$, $w_a=0$.
Configurations **3** and **4** sample $w_0$ and $w_a$; **5** and **6** are
the NLA twins of 3 and 4. Their files carry the same numbers
([numbered examples](#des_y3_numbered_examples)).

The minimization (`min/`), profile (`prof/`) and Nautilus (`mcmc/`) scripts read
the root-level `EXAMPLE_EMUL2_EVALUATE<n>.yaml` with the same number;
`--input` selects another evaluate YAML. They require
`cocoa_hybrid_sampling.py` from the matching shared core revision. They do not maintain separate embedded cosmologies. `--check` evaluates
the specified fiducial and prints the sampled parameter order without sampling.
Use an unused `--outroot` for a new run. Nautilus can continue a matching
unfinished checkpoint at the same prefix with `--resume`.

### Cobaya MCMC <a name="emul2_mcmc"></a>

With Cocoa activated in Bash from `cocoa/Cocoa/`, run the first MCMC
example. Use configuration
2 for the second likelihood listed above. Check chain convergence before
interpreting posterior constraints.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start Cobaya's hybrid MCMC.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/des_y3/mcmc/EXAMPLE_EMUL2_MCMC1.yaml

- macOS (arm)

      mpirun -n 4 --oversubscribe \
        cobaya-run ./projects/des_y3/mcmc/EXAMPLE_EMUL2_MCMC1.yaml


### Minimization and profiles <a name="emul2_min_profiles"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: check the hybrid setup before a long run.

```bash
python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :four:**: search for a minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1


**Step :five:**: profile `ns` using that saved minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/des_y3/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/des_y3/chains/hybrid_min1.json --outroot hybrid_profile1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/des_y3/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/des_y3/chains/hybrid_min1.json --outroot hybrid_profile1


The annealed Emcee search follows the DES × Planck template. Its objective
is **−2 log posterior**, including nuisance and cosmological priors; the
profile is therefore a penalized profile, not a pure likelihood profile.
`--nstw` sets steps per walker per temperature. More steps and independent
starts are needed to assess whether a minimum is reliable.

Pass a sampled parameter name with `--profile`, such as `--profile ns`.
`--factor` gives the half-width in proposal standard deviations, clipped to
the prior bounds. `--cov` accepts a covariance whose header lists the sampled
parameters in order; without it, the prior covariance sets the proposal.
The minimum JSON must come from the same evaluate YAML and parameter order.
Older plain-text minimum files are not accepted. Set any additional priors
in the input YAML; these scripts do not insert hidden cosmological priors.

### Nautilus <a name="emul2_nautilus"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: run Nautilus as an independent sampling example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/des_y3/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/des_y3/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

> [!Warning]
> A Nautilus proposal is a candidate parameter point. Nautilus can reject
> proposals before evaluating the likelihood. These rejections can dominate
> runtime when sampling many parameters and leave the evaluation count flat.
>
> For roughly 50 or more sampled parameters (`N_dim`), the original paper
> cautions that “we do not expect the current version of nautilus to work well”.
> The paper tested version 0.7 and describes a practical limit that depends
> on the likelihood. [Original Nautilus paper, §5.3](https://arxiv.org/html/2306.16923v1#S5.SS3)
>
> - `--split-threshold 20` is an example below the default of `100`.
>   Nautilus tries more subdivisions of its proposal region, which can reduce
>   wasted draws. Tighter regions can miss parts of the posterior. Check
>   convergence and compare posterior estimates across independent runs.
> - `--parallel-sampler` lets MPI workers train proposal networks and draw
>   proposals between batches of likelihood evaluations.
>
> `--resume` inherits these options unless explicitly overridden, and
> restores saved bounds. The split threshold applies to newly built bounds.
> Both options control proposal generation. Nautilus checks that the
> likelihood and priors match the saved input on resume.

Nautilus writes weighted GetDist-compatible rows and a YAML convergence
record. Reaching `--maxfeval` is not convergence. If the budget ends before
any posterior samples are retained, only the checkpoint and a YAML record
with `converged: false` are saved. Its prior transform uses
Cobaya's one-dimensional prior distributions; external prior factors enter
once as additional log weight. Evidence with unnormalized external priors
has that normalization limitation. These examples do not certify emulator
accuracy or posterior convergence.

### Emulator design and optional approximations <a name="emul2_design"></a>

Details on the matter power spectrum emulator designs will be presented in the
[emulator_code](https://github.com/SBU-COSMOLIKE/emulators_code) repository.

The networks apply standard neural network techniques to generalize
the *syren-new* Eq. 6 of [arXiv:2410.14623](https://arxiv.org/abs/2410.14623)
formula for the linear power spectrum (w0waCDM with a fixed neutrino mass of $0.06$ eV)
to new models, extended ranges, or higher precision.
Similar networks generalize the *syren-Halofit* LCDM nonlinear
boost fit (Eq. 11 of [arXiv:2402.17492](https://arxiv.org/abs/2402.17492)).


### MPI across nodes <a name="mpi_across_nodes"></a>

> [!NOTE]
> **Running on more than one node.**
>
> 1. **Network interface.** TCP must use an interface routable between compute
>    nodes. The exclusion list tested on the University of Arizona (UofA) cluster is
>    `--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0`; adapt it to the cluster.
>    On the tested UofA nodes this leaves `enp1s0f1np1` available.
>    Before launching, run `unset OMPI_MCA_btl_tcp_if_include` so an
>    inherited inclusion list cannot conflict with the explicit exclusion.
>    Keep `ib0` if routable IP-over-InfiniBand is the intended network. These
>    examples exchange parameter vectors and scalar scores, so communication
>    volume is small; actual scaling still depends on the machine.
> 2. **Environment.** Remote ranks need the same Cocoa paths and libraries:
>    `ROOTDIR`, `PATH`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `CONDA_PREFIX`, OpenMP
>    and BLAS settings, and `CLIK_PATH`/`CLIK_DATA`/`CLIK_PLUGIN` when used.
>    Slurm normally exports the submitting environment (`--export=ALL`).
>    Explicit `-x` options also forward these variables with SSH launchers.
>    Activate Cocoa before launching; build/download flags do not replace
>    runtime paths. All nodes must see the same files at the same paths.
> 3. **Slurm geometry.** Keep `ntasks-per-node × cpus-per-task` within the
>    allocated physical cores per node. Set `OMP_NUM_THREADS` to
>    `SLURM_CPUS_PER_TASK` and use `--map-by numa:pe=${OMP_NUM_THREADS}`.
>    The minimization, profile and Nautilus pool reserves one MPI rank as
>    coordinator; the remaining ranks evaluate the model.

Within a Slurm allocation, first activate Cocoa in Bash on the launch node.
The following steps assume Open MPI 4 and shared installation/data paths.
Omit optional CLIK exports if those variables are not set.

**Step :one:**: match OpenMP threads to the scheduler allocation.

    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"; export OMP_PROC_BIND=close; \
    export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
    export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: launch the hybrid minimizer across the allocated ranks.

```bash
"${CONDA_PREFIX}"/bin/mpirun -n "${SLURM_NTASKS}" \
  --mca pml ob1 --mca btl vader,tcp,self \
  --mca btl_tcp_if_exclude lo,docker0,virbr0 \
  --map-by numa:pe=${OMP_NUM_THREADS} --bind-to core --report-bindings \
  -x ROOTDIR -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CUDA_VISIBLE_DEVICES \
  python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_multinode
```

For a Planck likelihood add `-x CLIK_PATH -x CLIK_DATA -x CLIK_PLUGIN` when
those variables are defined. Follow the cluster's MPI module and Slurm
launch policy; do not oversubscribe a production allocation. Outside Slurm,
supply the hosts and slots with the cluster's `--hostfile` or `--host` recipe.

# Unit tests <a name="des_y3_unit_tests"></a>

The `tests/` folder compares likelihood predictions against stored reference
values, checks for race conditions from OpenMP threading, and measures the
numerical error of the default accuracy settings.
[tests/README.md](tests/README.md) describes the checks, how to run them,
the input data snapshots, and how to refresh them.

# Exploring notebooks <a name="notebooks"></a>

**Armadillo** was chosen to make a convenient Python API for notebook
exploration. This C++ library provides vectors, matrices and three-dimensional
arrays called cubes. A small interface layer connects them to NumPy through
**pybind11**, with **CARMA** handling array conversion. The notebooks expose
intermediate quantities; production calculations use the CLI interfaces.

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Compile the project first; the covariance notebook also needs the optional
covariance build described [below](#computing_covariances).

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: start Jupyter.

```bash
jupyter notebook --no-browser --port=8888
```

**Step :four:**: open the printed URL and choose a notebook below.

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**.

| Notebook | Contents |
|---|---|
| [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb) | Cosmic shear, $C_\ell^{EE}$ and $\xi_\pm(\theta)$, through wrapper functions defined in the notebook: parameter and binning changes, tabulated-simulation feedback, `AccuracyBoost`, and $\chi^2$ against the DES Y3 cosmic-shear data (227 entries) with quadrature and interpolation checks. |
| [EXAMPLE_EVALUATE2.ipynb](EXAMPLE_EVALUATE2.ipynb) | 3×2pt: $C_\ell^{gs}$, $\gamma_t(\theta)$, $C_\ell^{gg}$ with and without the Limber approximation, and $w(\theta)$; tabulated-simulation feedback; the [bfmt feedback study](#des_y3_bfmt_study), which needs the `bfmt` installation; `AccuracyBoost`; and $\chi^2$ against the DES Y3 3×2pt data (533 entries) with quadrature and interpolation checks. |
| [EXAMPLE_EVALUATE_COVARIANCE.ipynb](EXAMPLE_EVALUATE_COVARIANCE.ipynb) | G, SSC, cNG, total, separate 1h–4h matter trispectra and matrix diagnostics, compared with the supplied DES Y3 covariance after the same mask. |

Read `EXAMPLE_EVALUATE1.ipynb` first: it defines the vocabulary, the five stages
of one evaluation and the wrappers that `EXAMPLE_EVALUATE2.ipynb` extends to the
lens galaxies.

```mermaid
flowchart TD
  A["EXAMPLE_EVALUATE1.ipynb: cosmic shear, stages and wrappers"] --> B["EXAMPLE_EVALUATE2.ipynb: 3x2pt, Limber choices, bfmt study"]
  C["data/des_y3_real.dataset: DES Y3 data, covariance and mask"] --> A
  C --> B
  C --> D["EXAMPLE_EVALUATE_COVARIANCE.ipynb: G, SSC and cNG forecast"]
  E["bfmt block and its emulators"] --> B
  F["Optional covariance build"] --> D
```

Choose the Python kernel from the activated Cocoa environment and restart it
after recompiling. The [covariance guide](covariance/README.md) explains the
forecast files, figures and refinement workflow.


# Computing covariances <a name="computing_covariances"></a>

The covariance tools compute Gaussian (G), super-sample (SSC), connected
non-Gaussian (cNG) and total matrices before scale cuts.
[covariance/README.md](covariance/README.md) explains compilation, the production
CLI, exploratory notebooks, accuracy settings and output files.

# Appendix <a name="appendix"></a>

## FAQ: Which accuracy settings are available? <a name="accuracy"></a>

Data-vector options belong to the selected `likelihood` block. Covariance
options belong to the evaluate YAML's `covariance` block. They use separate
names and settings; changing one does not refine the other.

| Data-vector setting | What it changes |
|---|---|
| `accuracyboost` | Overall interpolation-table resolution. |
| `integration_accuracy` | Quadrature resolution; levels 5/6/7 allow 2048/4096/8192 points per Limber panel. Refine independently of interpolation. |
| `internal_accuracyboost` | C-FAST-PT convolution grid. |
| `nonlimber_accuracyboost` | Non-Limber distance sampling. |
| `pk_z_refinement` | Nested redshift refinement of matter-power inputs. |
| `lmax` | Real-space angular-transform cutoff, where a real-space transform is used. |
| `kmax_boltzmann` | Requested Boltzmann power range; coordinate it with the theory settings. |

`adopt_limber_gg` and `adopt_limber_gs` choose a projection approximation.
`photoz_interpolation_type` chooses how n(z) is interpolated, while
`photoz_zmid_convention` describes the input coordinates. These are modeling
or input-convention choices, not interchangeable accuracy boosts.

`photoz_histogram_akima: 0` retains the original midpoint n(z) reconstruction; `1` selects histogram preparation followed by Akima for source and lens samples. `photoz_histogram_akima_factor` chooses 3 (default), 5 or 7 preparation cells per original uniform bin. See the [reconstruction comparisons and area plots](tests/README.md#optional_studies). The selected first factor never changes with an accuracy boost.


The default data-vector power grid has 1,500 wavenumbers at boost 1.
Covariance alone uses `power_accuracyboost: 8` to prepare 11,993 nodes by
natural cubic interpolation before C linear lookup. Its `accuracy_boost`
refines tables and cutoffs; its `integration_accuracy` independently selects
quadrature levels 0–4. See the complete [covariance accuracy table](covariance/README.md#accuracy-settings).

CAMB's `theory.camb.extra_args.AccuracyBoost` controls CAMB, not CosmoLike.
Check interpolation, quadrature, input-power sampling and transform cutoffs
separately at fixed cosmology and measurement bins. Narrow n(z) overlaps
particularly require a quadrature check; increasing `accuracyboost` alone
is not that check. The [data-vector test guide](tests/data_vector/README.md)
and [covariance test guide](tests/covariance/README.md) state what each suite
actually verifies. A passing regression or a larger boost is not a general
claim of survey or Fisher convergence.

## FAQ: Which prior cuts do the examples apply? <a name="accuracy_prior_cuts"></a>

Every example keeps its priors inside the box below, which the unit tests
also use for their parameter points. The EMUL2 examples (the hybrid
emulator) add tighter limits on $`w_0`$ and $`w_0+w_a`$. The neutrino mass
is fixed at $`\Sigma m_\nu = 0.06`$ eV.

| Parameter | CAMB examples | EMUL2 examples |
| --- | --- | --- |
| $`\Omega_m`$ | $`0.2 < \Omega_m < 0.475`$ | same |
| $`A_s`$ | $`1 < 10^9 A_s \le 3.5`$ | same |
| $`H_0`$ | $`H_0 < 85`$ km/s/Mpc | same |
| $`n_s`$ | $`0.89 \le n_s \le 1.04`$ | same |
| $`\Omega_b h^2`$ | $`\Omega_b h^2 < 0.035`$ | same |
| $`w_0`$ | $`-2 < w_0 \le -0.01`$ | $`-1.35 \le w_0 \le -0.01`$ |
| $`w_0+w_a`$ | $`-3 \le w_0+w_a < -0.4`$ | $`-3 \le w_0+w_a \le -0.7`$ |

The YAML `prior` block holds the cuts that a single parameter range cannot
express:

- `emulator_omegabh2_cap`: $`\Omega_b h^2 < 0.035`$;
- `emulator_w_cap` and `emulator_w0pwa_cap`, in the EMUL2 examples: the
  $`w_0`$ and $`w_0+w_a`$ limits;
- `amplitude_cut`: $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8`$ in
  every sampled lens bin, where $`A_s^{\rm fid}`$ and $`b_i^{\rm fid}`$ are
  the fiducial values written in the cut.

A case with a narrower prior keeps that restriction. The analysis cuts and
the trained emulator's support are listed separately in the
[emulator comparison guide](tests/data_vector/README.md#emulator_training_range).

## FAQ: Which priors does EuclidEmulator2 need? <a name="ee2_priors"></a>

The likelihood option `non_linear_emul` selects the nonlinear matter power
spectrum. The examples use `non_linear_emul: 2`, CAMB's HMCode2020. Option 1
multiplies the linear spectrum by the EuclidEmulator2 boost
([Euclid Collaboration: Knabenhans et al. 2021](https://arxiv.org/abs/2010.11288)).

EuclidEmulator2 accepts only the parameter box of its training simulations,
which is much narrower than the
[example priors](#accuracy_prior_cuts). Before you set
`non_linear_emul: 1`, put every sampled prior inside this box:

| Parameter | EuclidEmulator2 range |
| --- | --- |
| $`\Omega_m`$ | $`0.24 \le \Omega_m \le 0.40`$ |
| $`\Omega_b`$ | $`0.04 \le \Omega_b \le 0.06`$ |
| $`A_s`$ | $`1.7 \le 10^9 A_s \le 2.5`$ |
| $`n_s`$ | $`0.92 \le n_s \le 1.00`$ |
| $`h = H_0/100`$ | $`0.61 \le h \le 0.73`$ |
| $`w_0`$ | $`-1.3 \le w_0 \le -0.7`$ |
| $`w_a`$ | $`-0.7 \le w_a \le 0.5`$ |
| $`\Sigma m_\nu`$ | $`0 \le \Sigma m_\nu \le 0.15`$ eV |

> [!Warning]
> Outside this box, EuclidEmulator2 raises an error. With Cobaya's default
> `stop_at_error: False`, the point gets zero likelihood and no message
> appears at the default log level. The box then acts as a hidden prior that
> cuts the posterior at its edges. Keep the fiducial model well inside the
> box, so that Fisher derivatives and test draws around it stay inside too.

The paper validates percent-level accuracy for $`z \le 3`$ and
$`0.01 \le k \le 10\,h/{\rm Mpc}`$. The likelihood asks EuclidEmulator2 only
for $`z < 10`$ and $`8.73\times10^{-3} \le k \le 9.41\,h/{\rm Mpc}`$.

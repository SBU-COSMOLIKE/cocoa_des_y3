---
name: des-y3-dev
description: >-
  Use for any work in Cocoa/projects/des_y3: likelihoods, yamls, notebooks,
  tests, scripts, READMEs, emulators and FoM checks. DES Y3 3x2pt on the real
  published measurements.
---

# DES Y3 (des_y3)

DES Y3 3x2pt likelihoods in real space: cosmic shear $\xi_\pm$, galaxy-galaxy
lensing $\gamma_t$ and galaxy clustering $w(\theta)$ on real DES measurements
(4 source bins, 5 lens bins). The [README](../../../README.md) covers running
the project, plotting the example chains, baryonic feedback, the hybrid
emulators, tests, notebooks and covariances.

## Files an agent needs

- [likelihood/README.md](../../../likelihood/README.md) is the likelihood
  guide: the five combos (`cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`,
  `combo_xi_gg`, `combo_xi_ggl`), the per-sample parameter files
  (`params_source.yaml`, `params_lens.yaml`, `DES_` prefixes), the masks, and
  the `fixed_params` blocks through which a combination fixes parameters that
  the `!defaults` tag would otherwise force it to sample.
- EXAMPLE families: at the project root, `EXAMPLE_EVALUATE1-8` (1-2 with
  notebooks), `EXAMPLE_EVALUATE_COVARIANCE.*` and the hybrid
  `EXAMPLE_EMUL2_EVALUATE1-6`; in mcmc/, `EXAMPLE_MCMC1-6` (covmats for
  3-6; MCMC1/2 read MCMC3/4.covmat), `EXAMPLE_EMUL2_MCMC1-6` and the
  `EXAMPLE_EMUL2_NAUTILUS1-6` drivers; in min/, `EXAMPLE_EMUL2_MINIMIZE1-6`;
  in prof/, `EXAMPLE_EMUL2_PROFILE1-6`. Cases 1-2 are DES Y3 TATT LCDM
  (one shared TATT point), 3-4 DES Y3 TATT w0wa, 5-6 the NLA twins of 3-4,
  7-8 DES Y1 with NLA, evaluate only (README, Numbered examples).
  There is no `EXAMPLE_EMUL_*` data-vector-emulator family here.
- interface/: `interface.cpp`, the compiled stub
  `cosmolike_des_y3_interface.py` and one wrappers module
  `cosmolike_des_y3_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) routes the sectors: data_vector/
  (reads only the pinned `frozen/` snapshot plus `manifest_sha256.json`, and
  includes the setting-sequence tests), covariance/ (needs the covariance
  build) and the optional studies/. Run sectors in separate Python
  invocations, one project at a time.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the forecast covariance.

## Differences from lsst_y1, with their reasons

- Real data, not a synthetic forecast: the likelihood yamls name
  `data_file: DES_Y3.dataset`, which `data/` does not hold, so the run yaml
  must set `data_file`; the examples use `des_y3_real.dataset` (DES Y3) or
  `des_y1_real.dataset` (DES Y1) (likelihood/README.md).
- The `fixed_params` machinery (`get_modified_defaults`) exists here and not
  in lsst_y1: real-data combinations must fix sample parameters per
  combination (likelihood/README.md).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Prefer these samples to a sample of a check's own:
  points far from the fiducial usually belong to the N-models check.
  Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  both early exits disabled. Use a short global High/Higher/Highest ladder
  and the approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.

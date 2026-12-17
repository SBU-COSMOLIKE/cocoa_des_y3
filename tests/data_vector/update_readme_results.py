"""Redraw the README figures and write its result tables from one test run.

A finished run of run_end_to_end.sh (its folder, or the RUN.tar.xz a
cluster job returns) holds every record of the tests. This driver lists
the des_y3 README's figures (FIGURES) and result tables (TABLES); the
shared module external_modules/code/cosmolike_core/shared_test_units/
readme_results.py redraws the figures from the run's records and writes
every table into one file, README_results.md. Its docstring explains the
output folder and the table markers of the README.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python projects/des_y3/tests/data_vector/update_readme_results.py \\
        --run RUN.tar.xz

    # then, after reviewing chains/readme_results/<run>/README_results.md:
    python projects/des_y3/tests/data_vector/update_readme_results.py \\
        --run projects/des_y3/chains/data_vector_tests/<run> --install

--install copies the figures into tests/data_vector/ and replaces every
marked table of tests/data_vector/README.md; git diff shows the change.
The records themselves are published by publish_run.sh.
"""

import os

# OpenMP reads this when the compiled libraries load; the producers that
# import cosmolike start as separate processes and inherit it.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

# The tests folder is not a package; the harness puts cosmolike_core on
# the import path.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u  # noqa: F401  (sets the import path)

from shared_test_units.readme_results import Figure, Table, main
from shared_test_units import readme_tables_grids as grids
from shared_test_units import readme_tables_native as native
from shared_test_units import readme_tables_nonlimber as nonlimber
from shared_test_units import readme_tables_w0wa_fom as w0wa_fom
from shared_test_units import readme_tables_check_grids as check_grids

# The project's binding of the quadratic-bias study, in this folder (the
# first entry of the import path when the driver runs as a script); its
# study object and caps give the values of the check-values table.
import nonlimber_bias

PROJECT_DIR = os.path.dirname(TESTS_DIR)
# The producers, relative to the Cocoa folder.
DATA_VECTOR = "projects/des_y3/tests/data_vector"
CORE = "external_modules/code/cosmolike_core"

BIAS_FOLDER = "nonlimber_bias225"
LIKELIHOODS = {
    "shear": "des_y3.cosmic_shear",
    "3x2pt": "des_y3.combo_3x2pt",
}

# Every README figure: its path under tests/data_vector/ and the producer
# that redraws it from the run's records ({tests} = RUN/tests, {run} = the
# run folder, {figure} = the output image, {folder} = its folder). A figure
# without a command needs a model; the run's own drawing is copied.
FIGURES = (
    Figure("figures/native_integration_candidates.png",
           (f"{DATA_VECTOR}/test_accuracy.py", "--redraw-native", "{folder}"),
           inputs=("figures/native_integration_selection.txt",)),
    Figure("figures/accuracy_diagnostic/accuracy_cost.png",
           (f"{DATA_VECTOR}/test_accuracy.py", "diagnose", "--replot", "{folder}"),
           inputs=("figures/accuracy_diagnostic",)),
    Figure("accuracy_nmodels75_example2_seed137.png",
           ("projects/des_y3/tests/generate_frozen_reference.py",
            "--plot-nmodels", "example2", "--output", "{figure}")),
    Figure("figures/lcdm_w0wa_space.png",
           (f"{DATA_VECTOR}/plot_lcdm_w0wa_space.py", "--output", "{figure}",
            "--lcdm-points", "{tests}/nmodels_focused_example2.npz",
            "--lcdm-contours",
            "{tests}/fisher_reference/3x2pt/lcdm_accuracy_contours.json",
            "--fisher", "{tests}/fisher_reference/mcmc_w0wa/3x2pt")),
    Figure("w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png",
           (f"{DATA_VECTOR}/plot_lcdm_w0wa_accuracy.py",
            "--w0wa-record", "{tests}/data_vector/w0wa_accuracy/3x2pt/results.json",
            "--output", "{figure}")),
    Figure(f"figures/{BIAS_FOLDER}/bias_comparison.png",
           (f"{DATA_VECTOR}/test_nonlimber.py", "--bias-study", "redraw-comparison",
            "--output", "{folder}"),
           inputs=(f"figures/{BIAS_FOLDER}",)),
    # copies of the E5 runs' Fisher figures (fisher_region.py publish)
    Figure("figures/emulator_precision.png",
           source="e5_shear/fisher/emulator_fisher.png"),
    Figure("figures/emulator_precision_3x2pt.png",
           source="e5_3x2pt/fisher/emulator_fisher.png"),
    # drawn with a model by run_frozen_regression.sh into the run's figures/
    Figure("photoz_zmid_dxi.png",
           source="tests/data_vector/figures/photoz_zmid_dxi.png"),
    Figure("photoz_interp_dxi.png",
           source="tests/data_vector/figures/photoz_interp_dxi.png"),
    Figure("figures/scale_cut_responses.png",
           (f"{DATA_VECTOR}/test_scale_cut_diagnostics.py", "--redraw", "{figure}"),
           inputs=("figures/scale_cut_responses.npz",)),
    Figure(f"figures/{BIAS_FOLDER}/clustering_windows.png",
           (f"{DATA_VECTOR}/test_nonlimber.py", "--bias-study", "redraw-windows",
            "--output", "{folder}"),
           inputs=(f"figures/{BIAS_FOLDER}",)),
    Figure("figures/hmcode2020_vs_ee2.png",
           (f"{DATA_VECTOR}/test_matter_power.py", "--redraw", "{folder}"),
           inputs=("figures/nonlinear_example1.txt", "figures/nonlinear_example2.txt")),
    Figure("figures/fastpt_grid_comparison.png",
           (f"{CORE}/shared_test_units/plot_fastpt_sweep.py",
            "{tests}/data_vector/figures/fastpt_grid_comparison.json", "{figure}")),
    Figure("figures/ee2_modifications/ee2_modifications.png",
           (f"{DATA_VECTOR}/test_matter_power.py", "--redraw-ee2", "{folder}"),
           inputs=("figures/ee2_modifications",)),
)

# Every result table of the README, in README order, by the key of its
# marker line <!-- results: KEY -->. Table 14 (the joint refinement) has
# no marker: no formatter reads the record of the joint-refinement step.
TABLES = (
    Table("native_settings", native.table_native_settings),
    Table("native_focused", native.table_native_focused),
    Table("native_broad", native.table_native_broad),
    Table("raised_settings", native.table_raised_settings,
          {"nmodels_record": "data_vector/accuracy_nmodels75_example2_seed137.txt"}),
    Table("w0wa_controls", w0wa_fom.table_w0wa_controls),
    Table("w0wa_selected", w0wa_fom.table_w0wa_selected,
          {"candidate_table": 7, "candidate_labels": None}),
    Table("cosmolike_postprocessing", w0wa_fom.table_cosmolike_postprocessing),
    Table("nonlimber_defaults", nonlimber.table_nonlimber_defaults,
          {"likelihoods": LIKELIHOODS, "heading": "DES Y3 default"}),
    # The project's values of the settings that the shared tables of the
    # quadratic-bias study name by role (study cap, example's cap, ...).
    Table("nonlimber_check_values", check_grids.table_project_values,
          {"study": nonlimber_bias.study,
           "example_cap": nonlimber_bias.selected_cap(),
           "scan_caps": nonlimber_bias.SCAN_REFERENCE_CAPS}),
    Table("stencil_exits", w0wa_fom.table_stencil_exits),
    Table("nonlimber_settings_scan", nonlimber.table_settings_scan,
          {"focused_record": "data_vector/nonlimber_settings_scan_focused.txt"}),
    Table("emul2_caps", w0wa_fom.table_emul2_caps),
    Table("emul2_distances", w0wa_fom.table_emul2_distances),
    # The ladder-fixed rows list the settings every rung of the FoM ladder
    # keeps; the power column gives the wavenumber range of each rung.
    Table("fisher_controls", w0wa_fom.table_fisher_controls,
          {"likelihoods": LIKELIHOODS, "ladder_fixed": True}),
    Table("fom_ladder", w0wa_fom.table_fom_ladder, {"power_column": True}),
    Table("photoz_conventions", grids.table_photoz_conventions),
    Table("hmcode2020_vs_ee2", grids.table_hmcode2020_vs_ee2),
    Table("fastpt_grid_accuracy", grids.table_fastpt_grid_accuracy),
)


if "__main__" == __name__:
    sys.exit(main(project_dir=PROJECT_DIR, figures=FIGURES, tables=TABLES))

"""Write the result tables of the covariance README from one covariance run.

A finished run of tests/covariance/run_end_to_end.sh (its folder, or the
tar a cluster job returns) holds plan.json, the matrix records and
convergence.json. This driver lists the tables of tests/covariance/README.md;
the shared module external_modules/code/cosmolike_core/shared_test_units/
readme_results.py writes them from the run into README_results.md and,
with --install, replaces each table that follows its marker line
<!-- results: KEY --> in the README. The formatters are in
shared_test_units/readme_tables_covariance.py.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python projects/des_y3/tests/covariance/update_readme_results.py \\
        --run des_y3_covariance_JOB_ID.tar.gz

    # then, after reviewing chains/readme_results/JOB_ID/README_results.md:
    python projects/des_y3/tests/covariance/update_readme_results.py \\
        --run projects/des_y3/chains/covariance_tests/JOB_ID --install
"""

import os
import sys

# The tests folder is not a package; the harness puts cosmolike_core on
# the import path.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u  # noqa: F401  (sets the import path)

from shared_test_units.readme_results import Table, main
from shared_test_units import readme_tables_covariance as covariance

PROJECT_DIR = os.path.dirname(TESTS_DIR)

# The covariance README has no figures.
FIGURES = ()

# Every result table of the README, in README order, by the key of its
# marker line <!-- results: KEY -->.
TABLES = (
    Table("profile_settings", covariance.table_profile_settings),
    Table("halo_settings", covariance.table_halo_settings),
    Table("profile_fom_changes", covariance.table_profile_fom_changes),
    Table("halo_fom_changes", covariance.table_halo_fom_changes),
    Table("goodness_of_fit", covariance.table_goodness_of_fit),
    Table("component_swaps", covariance.table_component_swaps),
)


if "__main__" == __name__:
    sys.exit(main(project_dir=PROJECT_DIR, figures=FIGURES, tables=TABLES,
                  readme="tests/covariance/README.md", runs="covariance_tests"))

"""Print the table of the postprocessing search at the cost-diagnostic point.

The cost diagnostic saves every configuration in
figures/accuracy_diagnostic/diagnostic.json. This script prints its rows
as the Markdown table of the README section "Finding the postprocessing
CAMB, k-range, `lmax` and accuracy-boost settings", so the table is never
typed by hand.

To run (from the Cocoa/ folder, cocoa environment active):

    python projects/des_y3/tests/data_vector/cost_diagnostic_table.py

--record names another diagnostic.json, for example a run folder's copy.
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

import argparse
from shared_test_units.readme_tables_w0wa_native import (
    cost_diagnostic_label as label,
    print_cost_diagnostic as main,
)

RECORD = SCRIPT.parent / "figures" / "accuracy_diagnostic" / "diagnostic.json"


if "__main__" == __name__:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--record", default=RECORD,
                        help="diagnostic.json to read (default the published "
                             "figures/accuracy_diagnostic/diagnostic.json)")
    main(record=parser.parse_args().record)

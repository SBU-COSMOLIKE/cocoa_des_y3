"""Write the settings a selection chose into a yaml, keeping its comments.

A test run writes no yaml of the repository. It copies the baseline
yamls of the tests (tests/baseline_yamls/) into its run folder
(chains/data_vector_tests/<run>/yamls/, the working copies), and each
selection writes its choice into those working copies (apply_working),
so a later step of the run computes with it. At the end the run compares
the working copies with the baseline yamls (compare_yamls) and writes the
difference into recommended_settings.tsv. The user applies that report
to the project yamls with --from-report (apply_report, below). The
baseline yamls are never written here: they change only by reviewed
developer edits (apply_settings refuses them).

A selection step of the tests ends with a record of the chosen values:
test_w0wa_accuracy.py --run chooses the numerical settings of the w0wa
MCMC examples; test_accuracy.py --select-focused-native and
nonlimber_settings_scan.py --bank focused choose the MCMC native and
non-Limber settings of the Lambda-CDM examples. The chosen values are the
new defaults: apply_settings writes them into the yaml where the setting
lives, so no person edits a yaml by hand.

Where a Lambda-CDM default lives (apply_defaults). The class yaml of each
likelihood (likelihood/<class>.yaml) holds the defaults; the selected
values replace them there. An example or benchmark yaml that pins one of
the keys in its likelihood block overrides the class default, so that
pin gets the selected value too (pinned_blocks finds every such block).
Folders and files listed in PINNED_EXCLUDED are never written: run
outputs, resolved snapshots, published study configurations and the w0wa
examples, which keep the settings their own selection chose.

How a value is written. The yaml is edited as text, so every comment and
every other line stays as it is:
  - a key that the block already states gets its new value on its own
    line;
  - a key that the block does not state is added at the end of the block,
    with a one-line comment naming the selection: every setting is pinned
    explicitly, even at its default.
After the edit the text is read back with Cobaya's yaml reader, and every
value must equal the chosen one; otherwise nothing is written.

What is printed and logged. Each changed key prints one line (file, block,
key, old -> new) and the unified diff of the file. With change_log, the
same facts are appended as one tab-separated line per key:
file, block, key, old, new, selection. The file is written relative to
the current folder (the Cocoa/ folder of a run), so the log carries no
folder of the machine.

Report mode (write=False). The same changes are computed, checked and
printed, each line starting with "RECOMMENDED", but no yaml is written.
The log (the run's recommended_settings.tsv) gets the same columns, named
file, block, key, current, recommended, selection. A test that only
reports leaves every yaml as it was; the person who reads the report
decides whether to apply it.

Applying a report, from the Cocoa/ folder (no model, no scan):

    python projects/des_y3/tests/data_vector/apply_selected_settings.py \\
        --from-report RUN_FOLDER/recommended_settings.tsv \\
        [--change-log RUN_FOLDER/yaml_changes.tsv]

Each line of the report is written into its yaml (apply_report), with
the same text edit, read-back check, diff and log as a selection. A file
with a line whose current value is no longer the value in the yaml (the
file was edited after the run) is left unchanged, with a message naming
the key and the three values; the other files are written and the
command exits with status 1. Nothing is lost: the line stays in the
report, to apply by hand.
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[2]
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

from shared_test_units import survey_reporting as survey_settings
# Other survey scripts import these helpers from this file. Keeping the
# names here lets those scripts use the same settings as this command.
from shared_test_units.survey_reporting import (
    WORKING_EXCLUDED, WORKING_BENCHMARKS, WORKING_REPORT_COLUMNS, DELETED,
    apply_settings, apply_working, compare_yamls, format_value,
)

from shared_test_units.survey_reporting import PINNED_EXCLUDED, apply_defaults, pinned_blocks


def apply_report(report, change_log=None, project=None):
    """Keep the w0wa examples under their own selection when applying a report."""
    if project is None:
        project = PROJECT
    return survey_settings.apply_report(
        report=report, change_log=change_log, project=project,
        separate_examples=WORKING_EXCLUDED,
    )


def main():
    """Run the settings CLI for this project's working copies."""
    return survey_settings.main(script=SCRIPT, separate_examples=WORKING_EXCLUDED)


if __name__ == "__main__":
    raise SystemExit(main())

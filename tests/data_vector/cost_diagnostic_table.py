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

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "figures", "accuracy_diagnostic", "diagnostic.json")

# The non-integration settings, named as in the record.
OTHER_SETTINGS = ("likelihood.accuracyboost", "likelihood.internal_accuracyboost",
                  "likelihood.lmax", "likelihood.kmax_boltzmann", "camb.AccuracyBoost",
                  "camb.k_per_logint", "camb.kmax")


def label(name):
    """Return the README label of one record entry, or None to leave it out.

    The entry names of diagnostic.json:
      - "ordinary": the MCMC settings;
      - "reference": every setting raised, integration_accuracy level 10
        and the per-probe integration factors x4 (the finer reference
        uses x8);
      - "native L<level>(<ss>,<gs>,<gg>)": the postprocessing integration
        setting, its integration_accuracy level and its shear,
        galaxy-galaxy lensing and clustering factors;
      - "<base> + <group>.<key>=<value>": one setting raised on top of
        the postprocessing integration setting;
      - "<base> + raised other controls": every non-integration setting
        raised on top of it.

    Arguments:
      name = the entry name, a key of the record's "results".
    """
    if "ordinary" == name:
        return "MCMC settings"
    if "reference" == name:
        return "reference (all raised, level 10, ×4)"
    if name.endswith("+ raised other controls"):
        return "postprocessing integration setting + every other setting raised"
    # the postprocessing integration setting alone, named by its level and
    # factors ("native L<level>(<ss>,<gs>,<gg>)") or by its shear factor
    if name.startswith("native L") and "+" not in name:
        return "postprocessing integration setting"
    if "likelihood.integration_accuracy_ss=4" == name:
        return "postprocessing integration setting"
    # one non-integration setting raised: "<base> + <setting>" raises it on
    # top of the postprocessing integration setting; a name without " + "
    # raises it on top of the MCMC settings
    setting = name.split(" + ")[-1]
    if setting.split("=")[0] in OTHER_SETTINGS:
        start = "postprocessing integration setting" if " + " in name else "MCMC settings"
        return f"{start} + `{setting.split('.', 1)[1]}`"
    return None


def main(record):
    """Print the Markdown table of the record's search configurations.

    Arguments:
      record = path of the diagnostic.json to read.
    """
    with open(record) as stream:
        results = json.load(stream)["results"]
    # The two time columns divide by different reference times:
    #   - Full time: the mean wall time of one evaluation (CAMB + CosmoLike)
    #     over the reference's wall time;
    #   - CosmoLike time: the mean CosmoLike time over the reference's
    #     CosmoLike time.
    # The two percentages are not on one scale, so their difference is
    # not the share of CAMB.
    wall = results["reference"]["mean_wall_seconds"]
    native = results["reference"]["mean_likelihood_seconds"]
    print("| Configuration | Δχ² vs ×4 reference | Δχ² vs ×8 finer reference "
          "| Full time | CosmoLike time |")
    print("| --- | ---: | ---: | ---: | ---: |")
    # the rows in the record's order: MCMC settings, the postprocessing
    # integration setting alone, the single raises, all raised, reference
    for name, entry in results.items():
        text = label(name)
        if text is None:
            continue
        # each time as a percentage of the same time of the reference
        print(f"| {text} | {entry['delta_chi2']:.3g} | {entry['delta_chi2_finer']:.3g} "
              f"| {100 * entry['mean_wall_seconds'] / wall:.0f}% "
              f"| {100 * entry['mean_likelihood_seconds'] / native:.0f}% |")


if "__main__" == __name__:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--record", default=RECORD,
                        help="diagnostic.json to read (default the published "
                             "figures/accuracy_diagnostic/diagnostic.json)")
    main(record=parser.parse_args().record)

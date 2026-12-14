"""DES Y3 binding and its real-space clustering window diagnostic."""
from pathlib import Path

from cobaya.yaml import yaml_load_file

from shared_test_units.baseline_yamls import test_output, yaml_path
from shared_test_units.nonlimber_bias import (
    BiasStudy,
    check_focused_agreement,
    plot_windows,
)


# The study cap: the Fisher matrix of the point draw and the first
# FKEM-SVD comparison use it (its published Fisher inputs fix it).
STUDY_CAP = 225
# The reference caps of the non-Limber settings scan
# (nonlimber_settings_scan.py): STABILITY_CAP and REFERENCE_CAP. The
# engines are also compared there, with the quadratic biases free.
SCAN_REFERENCE_CAPS = (600, 800)


def selected_cap():
    """Return the MCMC cap of the example the study starts from.

    The cap is the lmax_nonlimber of the baseline copy of
    EXAMPLE_EVALUATE2.yaml the tests read (yaml_path; in a test run the
    working copy), where the focused
    non-Limber selection of the end-to-end run writes it
    (nonlimber_settings_scan.py --apply-selection); the class yaml
    likelihood/combo_3x2pt.yaml gives it only when the copy leaves it
    out. No person chooses it.

    Returns:
      the cap, an int.
    """
    project = Path(__file__).resolve().parents[2]
    cap = yaml_load_file(str(project / "likelihood" / "combo_3x2pt.yaml"))["lmax_nonlimber"]
    baseline = yaml_path(tests_dir=project / "tests", relative="EXAMPLE_EVALUATE2.yaml")
    example = yaml_load_file(str(baseline))
    block = example["likelihood"]["des_y3.combo_3x2pt"] or {}
    return int(block.get("lmax_nonlimber", cap))


def compare_caps():
    """Return the caps compared in addition to STUDY_CAP, in a fixed order.

    The MCMC cap, then the scan's reference caps; a cap equal to STUDY_CAP
    or to an earlier entry is left out (it is compared already).

    Returns:
      tuple of ints.
    """
    caps = []
    for cap in (selected_cap(), *SCAN_REFERENCE_CAPS):
        if cap != STUDY_CAP and cap not in caps:
            caps.append(cap)
    return tuple(caps)


# The quadratic biases b_2 of the five lens bins (DES_B2_1 ... DES_B2_5)
# are sampled, not fixed: the shared study (BiasStudy.configuration) sets
# each fiducial b_2 from the linear bias b_1 of the bin with the relation
# of Lazeyras et al. 2016 (arXiv:1511.01096, eq. 5.2),
#   b_2 = 0.412 - 2.143 b_1 + 0.929 b_1^2 + 0.008 b_1^3,
# and gives each a flat prior -3 < b_2 < 3. The 25 broad and 25 focused
# points (bias_points.npz) are seeded draws from that prior and from the
# local Fisher matrix around that fiducial. They join the 28 sampled
# coordinates of the Lambda-CDM example (dimension 33). The example runs
# TATT intrinsic alignments (IA_model 1), and the study checks that the
# example still does.
class DESBiasStudy(BiasStudy):
    def configuration(self, u, mode, gs_cap=None):
        # The published Fisher definition predates these unit refinements.
        # A non-unit value must still invalidate the saved calculation.
        info, center, cuts = super().configuration(u=u, mode=mode, gs_cap=gs_cap)
        like = info["likelihood"][self.likelihood]
        for key in ("pk_k_refinement", "fastpt_refinement", "lensing_efficiency_refinement"):
            if like.get(key) == 1:
                del like[key]
        return info, center, cuts


study = DESBiasStudy(
    likelihood="des_y3.combo_3x2pt",
    survey_name="DES Y3",
    linear_names=tuple(f"DES_B1_{i}" for i in range(1, 6)),
    bias_names=tuple(f"DES_B2_{i}" for i in range(1, 6)),
    dimension=33,
    amplitude=2.1,
    cap=STUDY_CAP,
    radial=1,
    fisher_integration=4,
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    ia_model=1,
    compare_caps=compare_caps(),
)
configuration = study.configuration
model_at_center = study.model_at_center
prediction = study.prediction


windows_stage = study.windows_stage
# The published study (README, the quadratic-bias engine study):
# --seed-published reads its inputs, --install refreshes its records.
# In a run of run_end_to_end.sh the run's copy of the folder (RUN/tests/,
# baseline_yamls.test_output), which --install then writes.
PUBLISHED = Path(test_output(
    tests_dir=Path(__file__).resolve().parents[1],
    relative="data_vector/figures/nonlimber_bias225",
))


def main(u, ci, argv):
    """Run the shared bias study or one of the DES angular-window stages."""
    study.main(
        u=u,
        ci=ci,
        argv=argv,
        windows_stage=windows_stage,
        plot_windows=plot_windows,
        published=PUBLISHED,
    )

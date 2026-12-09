"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) is 1/sqrt(det C_ww), where C_ww is the 2x2
forecast covariance of the dark-energy pair (w0, wa) after the other
parameters are marginalized. The Fisher matrix F = D^T C^-1 D + P
approximates the inverse of that covariance: D holds the derivatives
of the data vector with respect to every parameter, C is the data
covariance and P the precision of the Gaussian priors. The check
builds one full F at the ordinary MCMC accuracy, switching off the
non-Limber early exit for every derivative at the same cap of 225.
Five-point stencils use 2.5% of each nonzero coordinate or its
benchmark-specific absolute step. The check
then recomputes only the derivatives that matter most for the FoM at
three higher accuracy settings. The fourth difference of each stencil
estimates that derivative's numerical noise, and adding this noise to
the Fisher matrix gives the estimated FoM change between settings.

Read fisher/fom_accuracy.tsv for the three estimated FoM changes and
each stage's selected_noise_definition.txt for the derivatives measured
and omitted. The last two global settings must agree to within 1%
on every eligible FoM. A full derivative matrix is evaluated at the
baseline only.

Both probes use the same three refinements of CosmoLike and CAMB.
The local quadrature factors and non-Limber radial multiplier stay at
one. Global accuracyboost also increases the radial sampling. See the
FoM section of tests/data_vector/README.md for the MPI command.

The standard forecast keeps w and w0pwa free at the Evaluate fiducial
(w0 = -1, wa = 0). It reports three targets from the same Fisher matrix: (w0,
wa); (10^9 A_s, Omega_m) with w0 and wa marginalized; and (10^9 A_s,
Omega_m) with w0 = -1 and wa = 0 fixed, which needs a fiducial at
w0 = -1, wa = 0. The contour calibration uses the E5 fiducial, which in
this project is also w0 = -1, wa = 0, so it reports all three targets.
Each run checks every eligible target.
"""

from compare_emulator_camb import main

# Each pair sets the global native and CAMB controls for one stage.
# The baseline is level 0 with unit factors. Keep the radial multiplier
# at one so increasing the global boost refines the radial grid once.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 4,
            "nonlimber_accuracyboost": 1,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 5,
            "nonlimber_accuracyboost": 1,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 6,
            "nonlimber_accuracyboost": 1,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {"joint": JOINT_LADDER}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)

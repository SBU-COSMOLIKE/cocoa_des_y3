"""Nautilus nested sampling of the des_y3 hybrid example 6 (3x2pt, NLA, w0waCDM).

In a hybrid example (use_emulator: 2 in the likelihood block), trained
emulators replace the Boltzmann code for the background expansion and the
matter power spectra, while CosmoLike still computes the survey
projections, galaxy bias and intrinsic alignments. Example 6 reads
EXAMPLE_EMUL2_EVALUATE6.yaml: the des_y3.combo_3x2pt likelihood (cosmic
shear, galaxy-galaxy lensing and galaxy clustering) with the NLA
intrinsic-alignment model on des_y3_real.dataset.
The dark-energy parameters w0 and wa are sampled (w0waCDM).
Example 6 is the NLA twin of example 4 (TATT), for comparing chains
run with the two intrinsic-alignment models.

The nautilus mode runs nested sampling with the Nautilus package: a set of
live points shrinks from the prior toward high likelihood, which estimates
the Bayesian evidence and yields weighted posterior samples.

This file only chooses the mode and the example number. The work is done
by run() in cosmolike_core/cocoa_hybrid_sampling.py, whose module
docstring (printed by --help) explains the nautilus mode and every
command-line option.

Run from the Cocoa/ folder after `source start_cocoa.sh`:

    python ./projects/des_y3/mcmc/EXAMPLE_EMUL2_NAUTILUS6.py --check
    mpirun -n 2 --bind-to none python ./projects/des_y3/mcmc/EXAMPLE_EMUL2_NAUTILUS6.py

--check evaluates the fiducial point, prints the sampled-parameter order
and stops without sampling. Results go to projects/des_y3/chains/, named
by --outroot (default EXAMPLE_EMUL2_NAUTILUS6); an existing result is
never overwritten. The project README (Running Hybrid Cosmolike-ML
emulators) lists the MPI and multi-node commands.
"""

from pathlib import Path
import sys

# project = the des_y3 folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is mcmc/,
# parents[1] is des_y3/); project.parents[1], two levels up, is the
# Cocoa/ folder.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
# sys.path is the list of folders Python searches on import: putting
# cosmolike_core first lets the import below find the shared driver.
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ is "__main__" only when this file runs as a script, so an
# import of this file does not start a run.
if "__main__" == __name__:
    run(mode="nautilus", project=project, example=6)

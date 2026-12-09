"""Annealed minimization of the des_y3 hybrid example 2 (3x2pt, TATT, LCDM).

In a hybrid example (use_emulator: 2 in the likelihood block), trained
emulators replace the Boltzmann code for the background expansion and the
matter power spectra, while CosmoLike still computes the survey
projections, galaxy bias and intrinsic alignments. Example 2 reads
EXAMPLE_EMUL2_EVALUATE2.yaml: the des_y3.combo_3x2pt likelihood (cosmic
shear, galaxy-galaxy lensing and galaxy clustering) with the TATT
intrinsic-alignment model on des_y3_real.dataset.
The dark energy is a cosmological constant (w0 = -1 and wa = 0 fixed);
the hybrid emulators evaluate their w0wa networks at that point.

The minimize mode searches for the smallest -2 log posterior, the
chi2-like score -2 (log prior + log likelihood), with emcee, an ensemble
sampler, annealed through a ladder of decreasing temperatures. The search
starts from the fiducial point of the YAML's sampler.evaluate.override
block.

This file only chooses the mode and the example number. The work is done
by run() in cosmolike_core/cocoa_hybrid_sampling.py, whose module
docstring (printed by --help) explains the minimize mode and every
command-line option.

Run from the Cocoa/ folder after `source start_cocoa.sh`:

    python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
    mpirun -n 2 --bind-to none python ./projects/des_y3/min/EXAMPLE_EMUL2_MINIMIZE2.py

--check evaluates the fiducial point, prints the sampled-parameter order
and stops without sampling. Results go to projects/des_y3/chains/, named
by --outroot (default EXAMPLE_EMUL2_MINIMIZE2); an existing result is
never overwritten. The project README (Running Hybrid Cosmolike-ML
emulators) lists the MPI and multi-node commands.
"""

from pathlib import Path
import sys

# project = the des_y3 folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is min/,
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
    run(mode="minimize", project=project, example=2)

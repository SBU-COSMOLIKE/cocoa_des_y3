"""Check three DES Y3 figures of merit with a short global accuracy ladder.

The shared driver builds the full baseline Fisher matrix and re-evaluates
selected five-point derivatives at progressively finer integration and CAMB
settings. Native boosts are 1, 2, 3 and 4. The local radial multiplier
stays at 1. The shear integration levels are 1 through 4 and the joint
levels 0 through 3. All derivative stages use cap 225 and both exits off.

The final adjacent comparison checks the estimated change in each of the
three figures of merit against 1%. The CPL benchmark centered at w = -1
and w0pwa = -1 provides the marginalized dark-energy and amplitude-density
targets and the amplitude-density target at fixed dark energy.
"""

from compare_emulator_camb import main


if __name__ == "__main__":
    main(fisher=True)

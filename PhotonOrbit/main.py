"""
main.py — PhotonOrbit

Command-line entry point for PhotonOrbit.

Integrates a photon (null-geodesic) trajectory in the equatorial plane of
Schwarzschild spacetime and plots it together with the event horizon and
photon sphere.

Examples
--------
  # Default trajectory: GM_over_c2=1, r0=20, b=5 (captured)
  python main.py

  # A scattering trajectory that escapes
  python main.py --b 6.0

  # Its mirror image: clockwise rather than counterclockwise motion
  python main.py --b -6.0

  # Launch outward from between the horizon and photon sphere
  python main.py --r0 2.5 --b 3 --direction outward

  # Near-critical whirling close to the photon sphere
  python main.py --b 5.205

  # Also save a timestamped PNG (in addition to the on-screen display)
  python main.py --b 6.0 --outdir ./runs
"""

import argparse
import sys

import physics_photon
from driver_photon import driver_photon_orbit


def parse_args():
    p = argparse.ArgumentParser(
        prog="PhotonOrbit",
        description=(
            "Integrate a photon (null-geodesic) trajectory in the "
            "equatorial plane of Schwarzschild spacetime with a "
            "fourth-order Runge-Kutta scheme, and plot the resulting path "
            "together with the event horizon and photon sphere."
        ),
    )
    p.add_argument(
        "--version",
        action="version",
        version=(f"PhotonOrbit {physics_photon.MODEL_VERSION} "
                 f"(build {physics_photon.BUILD_ID})"),
    )

    g = p.add_argument_group("Physics parameters")
    g.add_argument("--GM_over_c2", type=float, default=1.0, metavar="LEN",
                   help="gravitational length GM/c^2 [length units]; must "
                        "be greater than zero (default 1.0)")
    g.add_argument("--r0", type=float, default=20.0, metavar="LEN",
                   help="starting Schwarzschild radius; must lie outside "
                        "the event horizon, r0 > 2*GM_over_c2 (default 20.0)")
    g.add_argument("--b", type=float, default=5.0, metavar="LEN",
                   help="signed impact parameter b=L/E: positive gives "
                        "counterclockwise motion, negative clockwise; "
                        "abs(b) must permit a real initial radial velocity "
                        "at r0 (default 5.0)")
    g.add_argument("--direction", choices=("inward", "outward"), default="inward",
                   help="initial radial direction; the ray may turn later "
                        "(default inward)")
    g.add_argument("--lambda_max", type=float, default=200.0, metavar="LAMBDA",
                   help="maximum affine parameter to integrate (default 200.0)")
    g.add_argument("--d_lambda", type=float, default=0.01, metavar="LAMBDA",
                   help="RK4 step size in the affine parameter; reduce for "
                        "convergence tests near the photon sphere (default 0.01)")

    g = p.add_argument_group("Plot style")
    g.add_argument("--lw", type=float, default=1.5, metavar="PT",
                   help="trajectory line width [points] (default 1.5)")
    g.add_argument("--dpi", type=int, default=150, metavar="N",
                   help="PNG resolution [dpi] (default 150)")

    g = p.add_argument_group("Output")
    g.add_argument("--outdir", type=str, default=None, metavar="PATH",
                   help="also save a timestamped PNG in PATH, in addition "
                        "to displaying it on screen (default: display only)")

    # argparse recognizes ordinary negative decimals as option values,
    # but can mistake negative scientific notation (e.g. -6e0) for a flag.
    # Attach numeric --b values with '=' before parsing so both spellings
    # work, including repr-formatted values in reproduction commands.
    argv = list(sys.argv[1:])
    index = 0
    while index + 1 < len(argv):
        if argv[index] == "--b" and argv[index + 1].startswith("-"):
            try:
                float(argv[index + 1])
            except ValueError:
                pass
            else:
                argv[index:index + 2] = ["--b=" + argv[index + 1]]
        index += 1
    return p.parse_args(argv)


def main():
    args = parse_args()
    try:
        driver_photon_orbit(
            GM_over_c2=args.GM_over_c2,
            r0=args.r0,
            b=args.b,
            direction=args.direction,
            lambda_max=args.lambda_max,
            d_lambda=args.d_lambda,
            outdir=args.outdir,
            dpi=args.dpi,
            lw=args.lw,
        )
    except (ValueError, RuntimeError, OSError, OverflowError, ZeroDivisionError) as exc:
        # OverflowError and ZeroDivisionError are caught here purely as
        # defense in depth: physics_photon.py rejects extreme-but-finite
        # inputs with a clean ValueError/RuntimeError before either of
        # these can normally occur, so this branch guards only against a
        # future extreme-input path being missed, rather than being the
        # primary error path.
        raise SystemExit(f"PhotonOrbit: {exc}") from exc


if __name__ == "__main__":
    main()

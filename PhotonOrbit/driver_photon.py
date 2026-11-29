"""
driver_photon.py — PhotonOrbit

Driver module for setting parameters and calling the physics and plot modules.
"""

import math

import physics_photon as phys
from plot_photon import plot_photon_orbit


def _validate_plot_inputs(dpi, lw):
    if not isinstance(dpi, (int, float)) or isinstance(dpi, bool) or not math.isfinite(dpi):
        raise ValueError("dpi must be a finite number.")
    if int(dpi) != dpi or dpi <= 0:
        raise ValueError("dpi must be a positive integer.")
    if not isinstance(lw, (int, float)) or isinstance(lw, bool) or not math.isfinite(lw):
        raise ValueError("lw must be a finite number.")
    if lw <= 0.0:
        raise ValueError("lw must be greater than zero.")
    return int(dpi), lw


def _print_summary(GM_over_c2, r0, b, lambda_max, d_lambda, dpi, lw, info):
    W = 62
    sep = "-" * W
    print(sep)
    print(
        f"  PhotonOrbit {phys.MODEL_VERSION} "
        f"(build {phys.BUILD_ID}) -- Run Summary"
    )
    print(sep)
    print(f"  GM_over_c2 (M)       : {GM_over_c2!r}")
    print(f"  Starting radius r0   : {r0!r}")
    print(f"  Impact parameter b   : {b!r}")
    print(f"  Initial direction    : {info.get('direction', 'inward')}")
    print(f"  Event horizon r_s    : {info['r_s']!r}")
    print(f"  Photon sphere r_ph   : {info['r_photon']!r}")
    print(f"  Critical b (b_crit)  : {info['critical_b_infinity']!r}")
    print(f"  Status               : {info['status']}")
    print(f"  Closest approach     : {info['closest_approach']!r}")
    print(f"  Delta phi            : {info['delta_phi']!r} rad")
    print(f"  Affine parameter     : {info['lambda_final']!r}  (of {lambda_max!r} requested)")
    print(f"  RK4 step size d_lambda: {d_lambda!r}")
    print(f"  RK4 steps taken      : {info['steps']:,}")
    print(sep)
    # Summary numbers and this command use repr precision, preserving the
    # exact float values for numerical comparisons and reproducible inputs.
    # The command also collects the rendering settings; Matplotlib's own
    # environment and defaults are not fixed, so pixels can vary by machine.
    # Add --outdir yourself to also save a new copy.
    print("  Reproduce this exact run with:")
    print(
        f"    python main.py --GM_over_c2 {GM_over_c2!r} --r0 {r0!r} "
        f"--b {b!r} --direction {info.get('direction', 'inward')} --lambda_max {lambda_max!r} --d_lambda {d_lambda!r} "
        f"--lw {lw!r} --dpi {dpi!r}"
    )
    print(sep)


def driver_photon_orbit(
    GM_over_c2=1.0,
    r0=20.0,
    b=5.0,
    lambda_max=200.0,
    d_lambda=0.01,
    outdir=None,
    dpi=150,
    lw=1.5,
    *,
    direction="inward",
):
    """
    Run one photon-orbit calculation, print a run summary, and display the
    result. If `outdir` is given, also save a timestamped PNG there, in
    addition to the on-screen display. direction selects initial radial
    motion ("inward" by default, or "outward"), not a permanent constraint.
    """
    dpi, lw = _validate_plot_inputs(dpi, lw)

    x_vals, y_vals, info = phys.integrate_photon_orbit(
        GM_over_c2=GM_over_c2,
        r0=r0,
        b=b,
        direction=direction,
        lambda_max=lambda_max,
        d_lambda=d_lambda,
    )
    _print_summary(GM_over_c2, r0, b, lambda_max, d_lambda, dpi, lw, info)
    plot_photon_orbit(x_vals, y_vals, b, info, outdir=outdir, dpi=dpi, lw=lw,
                       GM_over_c2=GM_over_c2, r0=r0, lambda_max=lambda_max,
                       d_lambda=d_lambda)
    return info

"""
driver_sev.py
=============
Orchestration layer for StellarEvolutionTracks.

The driver validates the presentation-level inputs, dispatches to the
requested physics calculation, prints a run summary, writes optional CSV
data files with that summary, and hands the result to the plotting layer.
"""

import csv
import math
import os
from datetime import datetime

import numpy as np

import physics_sev as phys
import plot_sev as viz

MODES = ("tracks", "hr", "wdcool", "nsmr")

W = 68
SEP = "-" * W


# ======================================================================
# Validation helpers
# ======================================================================
def _finite(name, value):
    # float(True) is 1.0; a bool is never a meaningful number for these
    # parameters, and the physics layer refuses it the same way.
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, not a bool.")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _boolean(name, value):
    """
    Require a literal True or False for a public on/off control.

    Without this a direct-Python caller passing a truthy non-bool (for
    example the string "False", or 1) had it silently read by Python's
    truthiness rules: run(no_plot="False") suppressed the figure, and
    run(newtonian="False") selected Newtonian gravity.  The command line
    always supplies a real bool, so only the reusable Python API was
    exposed.  Same contract as physics_sev._require_bool.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False; got {value!r}.")
    return value


def _validate_m_observed(value):
    """
    Validate the observational reference mass drawn on the neutron-star
    figure: None, or a finite number that is not negative.  0 and None both
    mean "draw no reference line".  Same contract as the command line's
    --m_observed, applied to a direct run() call in every mode, so an
    invalid value is never silently ignored in a mode that does not draw
    the line, nor written into a data file's provenance.
    """
    if value is None:
        return None
    value = _finite("m_observed", value)
    if value < 0.0:
        raise ValueError(
            f"m_observed must not be negative; got {value:g}.  Use 0 or "
            "None to omit the reference line."
        )
    return value


def _validate_output(outdir, csvdir, dpi, lw):
    dpi = _finite("dpi", dpi)
    lw = _finite("lw", lw)
    if int(dpi) != dpi or dpi <= 0:
        raise ValueError("dpi must be a positive integer.")
    if not (10 <= dpi <= 1200):
        raise ValueError("dpi must lie between 10 and 1200.")
    if lw <= 0:
        raise ValueError("lw must be greater than zero.")
    for name, path in (("outdir", outdir), ("csvdir", csvdir)):
        if path is None:
            continue
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{name} must be a non-empty directory path.")
        if os.path.exists(path) and not os.path.isdir(path):
            raise ValueError(f"{name} = {path!r} exists but is not a directory.")
    return int(dpi), lw


def _parse_float_list(name, text, lo=None, hi=None, max_items=None):
    """Parse a comma-separated list of numbers supplied on the command line."""
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        items = list(text)
    else:
        items = [piece for piece in str(text).replace(";", ",").split(",")
                 if piece.strip()]
    if not items:
        raise ValueError(f"{name} did not contain any numbers.")
    values = []
    for piece in items:
        try:
            v = float(piece)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} contains {piece!r}, which is not a number."
            ) from exc
        if not math.isfinite(v):
            raise ValueError(f"{name} contains a non-finite value.")
        if lo is not None and v < lo:
            raise ValueError(f"{name} contains {v:g}, which is below {lo:g}.")
        if hi is not None and v > hi:
            raise ValueError(f"{name} contains {v:g}, which is above {hi:g}.")
        values.append(v)
    if max_items is not None and len(values) > max_items:
        raise ValueError(f"{name} may contain at most {max_items} entries.")
    return values


# ======================================================================
# CSV output
# ======================================================================
PARAMS_BY_MODE = {
    "tracks": ("mass", "X", "Z", "qc", "burning", "opacity", "core_weight",
               "expansion", "core_efficiency", "homology", "postms",
               "n_ms", "n_post", "t_max", "x_end"),
    "hr":     ("masses", "isochrones", "X", "Z", "qc", "burning", "opacity",
               "core_weight", "expansion", "core_efficiency", "homology",
               "postms", "n_ms", "n_post", "t_max", "x_end"),
    "wdcool": ("wd_mass", "mu_e", "A_ion", "X_env", "Z_env", "Tc0", "Tc_end",
               "n_cool", "step_frac"),
    "nsmr":   ("eos", "gamma", "p_nuc", "newtonian", "n_mr", "rho_lo",
               "rho_hi", "m_observed", "step_frac"),
}


def _python_version():
    import sys
    return "{}.{}.{}".format(*sys.version_info[:3])


def _module_version(module):
    return getattr(module, "__version__", "unknown")


def _matplotlib_version():
    try:
        import matplotlib
        return matplotlib.__version__
    except ImportError:
        return "not installed"


def _provenance(mode, kw, run_at=None):
    """
    Comment lines recording exactly how a data file was produced.

    Only the parameters that the selected mode actually uses are listed,
    so a CSV file can never suggest that an irrelevant option had an
    effect on the numbers beside it.
    """
    if run_at is None:
        run_at = datetime.now()
    lines = [
        f"StellarEvolutionTracks version {phys.MODEL_VERSION} "
        f"(build {phys.BUILD_ID})",
        f"mode = {mode}",
        f"run at {run_at.isoformat(timespec='seconds')}",
        f"environment: Python {_python_version()}, NumPy {_module_version(np)}"
        f", Matplotlib {_matplotlib_version()}",
        "parameters actually used by this mode:",
    ]
    for name in PARAMS_BY_MODE[mode]:
        value = kw.get(name)
        if name == "qc" and value is None:
            value = "mass dependent (default)"
        if name == "burning" and value is None:
            value = "mass dependent (default)"
        if name in ("gamma", "p_nuc") and value is None:
            value = "default"
        lines.append(f"    {name} = {value}")
    lines.append("options belonging to the other modes were not used")
    return lines


def _write_csv(csvdir, prefix, header, rows, comments=(), *, run_at,
               console_summary=()):
    os.makedirs(csvdir, exist_ok=True)
    stamp = run_at.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(csvdir, f"{prefix}_{stamp}.csv")
    if os.path.exists(path):
        # Two runs within the same second (a scripted batch, or two modes
        # writing the same prefix back to back) would otherwise silently
        # overwrite each other's output with no warning.
        n = 2
        while os.path.exists(
                candidate := os.path.join(csvdir, f"{prefix}_{stamp}_{n}.csv")):
            n += 1
        path = candidate
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for line in comments:
            fh.write(f"# {line}\n")
        if console_summary:
            fh.write("#\n# Console output (run summary):\n")
            for line in console_summary:
                fh.write(f"# {line}\n")
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"[driver_sev] CSV saved -> {path}")
    return path


def _track_rows(result):
    s = result["summary"]
    names = {0: "MS", 1: "SGB", 2: "RGB"}
    rows = []
    for i in range(result["t"].size):
        rows.append([
            f"{s['m_msun']:.4f}",
            f"{result['t'][i] / phys.GYR:.8g}",
            names[int(result["phase"][i])],
            f"{result['Xc'][i]:.6f}",
            f"{result['Mcore'][i]:.6f}",
            f"{result['mu'][i]:.6f}",
            f"{result['L'][i]:.6g}",
            f"{result['R'][i]:.6g}",
            f"{result['Teff'][i]:.6g}",
            f"{np.log10(result['Teff'][i]):.6f}",
            f"{np.log10(result['L'][i]):.6f}",
        ])
    return rows


TRACK_HEADER = ["M_Msun", "age_Gyr", "phase", "X_c", "Mcore_Msun", "mu_eff",
                "L_Lsun", "R_Rsun", "Teff_K", "log10_Teff", "log10_L"]


# ======================================================================
# Summary printers
# ======================================================================
def _head(title, emit):
    emit(SEP)
    emit(
        f"  StellarEvolutionTracks {phys.MODEL_VERSION} "
        f"(build {phys.BUILD_ID}) — {title}"
    )
    emit(SEP)


def _print_wrapped(text, emit, indent="        "):
    line = indent
    for word in text.strip().split():
        if len(line) + len(word) + 1 > W:
            emit(line)
            line = indent + word
        else:
            line = f"{line} {word}" if line.strip() else line + word
    if line.strip():
        emit(line)


def _print_warnings(s, emit):
    """Print any model-validity warnings raised by the physics layer."""
    notes = s.get("warnings") or []
    details = s.get("warnings_detail") or []
    if not notes and not details:
        return
    if notes:
        emit("  NOTES ON THIS RUN")
        for note in notes:
            _print_wrapped(note, emit)
    if details:
        # warnings_detail records WHY each individual failed model was
        # dropped (a bisection bracket failure, an interior RK4 failure,
        # or an unexpected exception), one entry per non-converged
        # central density.  Collecting the reasons in the physics layer
        # is not useful to a student running main.py unless the driver
        # actually prints them -- the aggregate warning above only
        # summarizes how many failed and, in the neutron-star case,
        # roughly why.
        emit("  PER-MODEL FAILURE DETAIL"
             f" ({len(details)} of the requested points did not converge)")
        for entry in details:
            _print_wrapped(entry, emit)
    emit(SEP)


def _print_track_summary(s, emit):
    _head("single-star evolution", emit)
    emit(f"  Mass                : {s['m_msun']:.3f}  Msun")
    emit(f"  Composition         : X = {s['X']:.3f},  Y = {s['Y']:.3f},  Z = {s['Z']:.4f}")
    emit(f"  Envelope mu         : {s['mu_env']:.4f}")
    emit(f"  Burning / opacity   : {s['burning']} (nu = {s['nu']:.0f}) / {s['opacity']}"
         f"  (a = {s['kappa_a']:.1f}, b = {s['kappa_b']:.1f})")
    emit(f"  Homology exponents  : L ~ mu^{s['e_L_mu']:.3f} M^{s['e_L_M']:.3f},"
         f"   R ~ mu^{s['p_R_mu']:.3f} M^{s['q_R_M']:.3f}")
    emit(f"  Core fraction q_c   : {s['qc']:.4f}"
         f"   (core weight w = {s['core_weight']:.3f},"
         f" expansion = {s['expansion']:.2f})")
    emit(SEP)
    emit(f"  ZAMS                : L = {s['L_zams']:.4g} Lsun,"
         f"  R = {s['R_zams']:.4g} Rsun,  Teff = {s['T_zams']:.0f} K")
    if s["truncated"]:
        emit(f"  Integration stopped : t_max = {s['t_stop_gyr']:.4g} Gyr,"
             " still on the main sequence")
        emit(f"  MS lifetime         : not reached; t_MS > {s['t_stop_gyr']:.4g} Gyr")
        emit(f"  Central X_c at stop : {s['Xc_end']:.4f}"
             f"   (started at {s['X']:.3f})")
        emit(f"  Helium core at stop : {s['mc_end']:.4f}  Msun"
             f"   (core efficiency {s['core_efficiency']:.2f})")
    else:
        emit(f"  TAMS                : L = {s['L_tams']:.4g} Lsun,"
             f"  Teff = {s['T_tams']:.0f} K")
        emit(f"  MS lifetime         : {s['t_ms_gyr']:.4g}  Gyr")
        emit(f"  Helium core at TAMS : {s['mc_tams']:.4f}  Msun"
             f"   (core efficiency {s['core_efficiency']:.2f})")
    if s["post_ms"]:
        emit(f"  Post-MS regime      : {s['post_regime']}")
        emit(f"  Post-MS duration    : {s['t_post_gyr']:.4g}  Gyr")
        emit(f"  Ends at             : {s['phase_end']}")
        emit(f"  Core mass at end    : {s['mc_ign']:.4f}  Msun")
        emit(f"  Luminosity at end   : {s['L_tip']:.5g}  Lsun")
        emit(f"  Total age at end    : {s['t_total_gyr']:.4g}  Gyr")
    elif s["truncated"]:
        emit("  Post-MS             : not computed (no TAMS was reached)")
    else:
        emit("  Post-MS             : not computed")
    emit(SEP)
    emit(f"  Schematic remnant   : {s['remnant_kind']}"
         f",  about {s['remnant_msun']:.3f} Msun")
    emit(f"                        ({s['remnant_note']})")
    if s["remnant_basis"] == "this track's own post-main-sequence integration":
        emit("  This remnant comes from the track's OWN post-main-sequence")
        emit("  integration reaching this schematic model's core-mass cap, not")
        emit("  from the generic initial-mass-only classification below.")
    elif s["helium_ignition"]:
        emit("  The track above stops at helium ignition.  The remnant is a")
        emit("  classification from the initial mass, not an integrated result.")
    else:
        emit("  The remnant is a classification from the initial mass, not an")
        emit("  integrated result: this track did not reach helium ignition.")
    emit(f"  Track points        : {s['n_points']:,}")
    emit(SEP)
    _print_warnings(s, emit)


def _print_hr_summary(s, emit):
    _head("HR-diagram track grid", emit)
    emit(f"  Composition         : X = {s['X']:.3f},  Z = {s['Z']:.4f}")
    emit(f"  Tracks              : {s['n_tracks']}")
    emit(f"  Isochrones          : {s['n_isochrones']}"
         + (f"  at {', '.join(f'{a:g}' for a in s['isochrone_ages'])} Gyr"
            if s["n_isochrones"] else ""))
    emit(SEP)
    emit(f"  {'M [Msun]':>10}  {'t_MS [Gyr]':>13}  {'t_end [Gyr]':>12}")
    for m, tms, tot, reached, stop in zip(
            s["masses"], s["lifetimes_gyr"], s["totals_gyr"],
            s["reached_tams"], s["stop_gyr"]):
        label = f"{tms:13.4g}" if reached else f"{'> ' + format(stop, '.4g'):>13}"
        emit(f"  {m:10.3f}  {label}  {tot:12.4g}")
    if not all(s["reached_tams"]):
        emit(f"  '>' marks a track still on the main sequence at t_max = "
             f"{s['t_max_gyr']:g} Gyr:")
        emit("  its main-sequence lifetime is longer than the value shown.")
    if s["n_isochrones"]:
        emit(SEP)
        emit(f"  {'age [Gyr]':>10}  {'turn-off mass [Msun]':>22}")
        for age, mto in zip(s["isochrone_ages"], s["isochrone_turnoffs"]):
            text = (f"{mto:22.3f}" if mto is not None
                    else f"{'age outside t_MS(M) range':>22}")
            emit(f"  {age:10.4g}  {text}")
        emit("  Turn-off masses come from t_MS(M) over the tracks that")
        emit("  reached the TAMS.  A blank turn-off means this age falls")
        emit("  outside the span of main-sequence lifetimes those tracks")
        emit("  actually reached -- not necessarily outside the mass grid")
        emit("  itself: widen --masses, or raise --t_max so more of the")
        emit("  requested masses reach the TAMS, to cover an age.")
    emit(SEP)
    _print_warnings(s, emit)


def _print_wd_summary(s, emit):
    _head("white-dwarf structure and cooling", emit)
    emit(f"  Mass                : {s['m_msun']:.4f}  Msun"
         f"   (requested {s['m_requested']:.4f})")
    emit(f"  mu_e (core)         : {s['mu_e']:.3f}"
         f"   -> Chandrasekhar limit {s['M_ch']:.4f} Msun")
    emit(f"  Central density     : {s['rho_c']:.4e}  kg/m^3")
    emit(f"  Radius              : {s['R_km']:.1f} km"
         f"  = {s['R_rearth']:.3f} Earth radii = {s['R_rsun']:.5f} Rsun")
    emit(f"  Mean density        : {s['mean_density']:.4e}  kg/m^3")
    emit(f"  Surface gravity     : {s['surface_gravity']:.4e}  m/s^2")
    emit(SEP)
    emit(f"  Envelope            : X = {s['X_env']:.3f}, Z = {s['Z_env']:g},"
         f"  mu = {s['mu_env']:.4f},  mu_e = {s['mu_e_env']:.4f}")
    emit(f"  Kramers kappa_0     : {s['kappa0']:.4e}  SI")
    emit(f"  Ion mass number A   : {s['A_ion']:.1f}")
    emit(f"  Mestel coefficient  : {s['mestel_C']:.4e}  (L = C M T_c^7/2, SI)")
    emit(SEP)
    emit(f"  Core temperature    : {s['Tc0']:.3e} K  ->  {s['Tc_end']:.3e} K")
    emit(f"  Luminosity          : {s['L_start']:.4e}  ->  {s['L_end']:.4e}  Lsun")
    emit(f"  Effective temp.     : {s['Teff_start']:.0f} K  ->  {s['Teff_end']:.0f} K")
    emit(f"  Cooling age (RK4)   : {s['t_end_gyr']:.5g}  Gyr")
    emit(f"  Cooling age (exact) : {s['t_end_analytic_gyr']:.5g}  Gyr")
    rel = abs(s["t_end_gyr"] - s["t_end_analytic_gyr"]) / s["t_end_analytic_gyr"]
    emit(f"  Relative difference : {rel:.3e}")
    emit(f"  Cooling points      : {s['n_points']:,}")
    emit(SEP)
    emit("  Model: zero-temperature Chandrasekhar electron structure with")
    emit("  classical Mestel cooling.  The core mu_e sets the structure and")
    emit("  does not enter the cooling law.  The ENVELOPE X and Z set the")
    emit("  Mestel coefficient through the opacity and through the")
    emit("  envelope's own mu and mu_e, which describe the gas at the")
    emit("  degeneracy boundary at the base of the envelope.  A_ion sets")
    emit("  the ionic heat capacity, and the coefficient and the heat")
    emit("  capacity together set the cooling clock.")
    emit(SEP)
    _print_warnings(s, emit)


def _print_ns_summary(s, emit):
    _head("neutron-star mass-radius relation", emit)
    emit(f"  Equation of state   : {s['eos']}")
    if s["eos"] == "polytrope":
        emit(f"  Polytropic index    : Gamma = {s['gamma']:.3f}")
        emit(f"  Stiffness           : p_nuc = {s['p_nuc']:.5g}"
             f"   (K = {s['K']:.4e} SI)")
    emit(f"  Gravity             : "
         + ("Tolman-Oppenheimer-Volkoff (general relativistic)"
            if s["relativistic"] else "Newtonian"))
    emit(f"  Central densities   : {s['rho_lo']:.3e} .. {s['rho_hi']:.3e} kg/m^3"
         f"   ({s['n_models']} models)")
    emit(SEP)
    if s["turning_point"]:
        emit(f"  Maximum mass        : {s['M_max']:.4f}  Msun")
    else:
        emit(f"  Largest sampled mass: {s['M_max']:.4f}  Msun"
             "   (NOT a maximum: see below)")
    emit(f"  Radius there        : {s['R_at_Mmax']:.3f}  km")
    emit(f"  Central density     : {s['rho_at_Mmax']:.4e}  kg/m^3")
    if s["relativistic"]:
        emit(f"  Compactness GM/Rc^2 : {s['compact_at_Mmax']:.4f}"
             f"   (Buchdahl bound 0.4444)")
        emit(f"  Surface redshift z  : {s['z_at_Mmax']:.4f}")
    else:
        emit(f"  GM/Rc^2 there       : {s['compact_at_Mmax']:.4f}"
             "   (diagnostic only)")
        emit("                        A Newtonian star with GM/Rc^2 near or")
        emit("                        above 0.1 is not self-consistent; the")
        emit("                        redshift and the Buchdahl bound are")
        emit("                        results of general relativity and are")
        emit("                        therefore not reported here.")
    emit(f"  Sound speed c_s/c   : {s['cs_over_c_at_Mmax']:.4f} there,"
         f"  {s['cs_over_c_max_branch']:.4f} peak on the {s['causality_scope']}"
         + ("" if s["causal"] else "   *** ACAUSAL ***"))
    if s["eos"] == "polytrope":
        emit(f"  Surface cutoff     : {s['surface_floor']:.0e} of central density"
             f"; radius drift at M_peak = {s['surface_radius_drift_pct']:.3f}%"
             " on two-decade tightening")
    emit(f"  Radius range        : {s['R_min']:.2f} .. {s['R_max']:.2f}  km")
    if s["turning_point"] and s["relativistic"]:
        emit("  The turning point of M(rho_c) marks the onset of radial")
        emit("  instability for cold, non-rotating sequences of this kind.")
    emit(SEP)
    _print_warnings(s, emit)



def _show_summary(printer, summary, csvdir):
    """Print the run summary and retain the same lines when writing CSV."""
    if csvdir is None:
        printer(summary, print)
        return ()

    lines = []

    def emit(line):
        print(line)
        lines.append(line)

    printer(summary, emit)
    return lines


# ======================================================================
# Mode runners
# ======================================================================
def _run_tracks(kw, outdir, csvdir, dpi, lw, run_at):
    result = phys.integrate_track(
        m_msun=kw["mass"], X=kw["X"], Z=kw["Z"], qc=kw["qc"],
        burning=kw["burning"], opacity=kw["opacity"],
        core_weight=kw["core_weight"], expansion=kw["expansion"],
        core_efficiency=kw["core_efficiency"],
        n_ms=kw["n_ms"], n_post=kw["n_post"],
        t_max_gyr=kw["t_max"], x_end=kw["x_end"],
        include_postms=kw["postms"], homology_zams=kw["homology"],
    )
    summary_lines = _show_summary(_print_track_summary, result["summary"],
                                  csvdir)
    if csvdir is not None:
        s = result["summary"]
        life = (f"t_MS = {s['t_ms_gyr']:.6g} Gyr" if s["reached_tams"]
                else f"TAMS not reached; t_MS > {s['t_stop_gyr']:.6g} Gyr")
        _write_csv(csvdir, f"sev_track_{s['m_msun']:.2f}Msun",
                   TRACK_HEADER, _track_rows(result),
                   comments=["single-star evolution track"]
                   + _provenance("tracks", kw, run_at)
                   + [f"resolved qc = {s['qc']:.4f}, burning = {s['burning']}",
                      life,
                      f"schematic remnant: {s['remnant_kind']}, "
                      f"{s['remnant_msun']:.4f} Msun "
                      + ("(this track's own post-main-sequence integration, "
                         "not a mass-only classification)"
                         if s["remnant_basis"]
                         == "this track's own post-main-sequence integration"
                         else "(mass-only classification, not an integrated "
                              "result)")]
                   + [f"warning: {w}" for w in s["warnings"]],
                   run_at=run_at, console_summary=summary_lines)
    if not kw["no_plot"]:
        viz.plot_track(result, outdir=outdir, dpi=dpi, lw=lw,
                       provenance=_provenance("tracks", kw, run_at),
                       run_at=run_at)
    return result


#: Per-track step counts (n_ms, n_post) are validated individually up to
#: phys.MAX_TRACK_STEPS each, and the mass list up to phys.MAX_MASSES; the
#: product of the two can still be large enough that an hr run takes an
#: unreasonable time to finish even though every individual argument was
#: within its own allowed range.  This is an aggregate workload cap, not a
#: physics limit.
MAX_HR_WORKLOAD_STEPS = 20_000_000


def _run_hr(kw, outdir, csvdir, dpi, lw, run_at):
    masses = _parse_float_list("masses", kw["masses"], lo=0.08, hi=120.0,
                               max_items=phys.MAX_MASSES)
    ages = _parse_float_list("isochrones", kw["isochrones"], lo=1e-6, hi=1e3,
                             max_items=phys.MAX_ISOCHRONES)
    workload = len(masses) * (kw["n_ms"] + kw["n_post"])
    if workload > MAX_HR_WORKLOAD_STEPS:
        raise ValueError(
            f"{len(masses)} masses times (n_ms + n_post) = "
            f"{kw['n_ms'] + kw['n_post']:,} steps is {workload:,} "
            f"integration steps, above the {MAX_HR_WORKLOAD_STEPS:,}-step "
            "aggregate limit for one hr run.  Use fewer masses, or lower "
            "--n_ms/--n_post."
        )
    result = phys.build_hr_grid(
        masses, isochrone_gyr=ages,
        X=kw["X"], Z=kw["Z"], qc=kw["qc"],
        burning=kw["burning"], opacity=kw["opacity"],
        core_weight=kw["core_weight"], expansion=kw["expansion"],
        core_efficiency=kw["core_efficiency"],
        n_ms=kw["n_ms"], n_post=kw["n_post"],
        t_max_gyr=kw["t_max"], x_end=kw["x_end"],
        include_postms=kw["postms"], homology_zams=kw["homology"],
    )
    summary_lines = _show_summary(_print_hr_summary, result["summary"], csvdir)
    if csvdir is not None:
        rows = []
        for tr in result["tracks"]:
            rows.extend(_track_rows(tr))
        _write_csv(csvdir, "sev_hr_grid", TRACK_HEADER, rows,
                   comments=["HR-diagram track grid"]
                   + _provenance("hr", kw, run_at)
                   + [f"warning: {w}" for w in result["summary"]["warnings"]],
                   run_at=run_at, console_summary=summary_lines)
        if result["isochrones"]:
            iso_rows = []
            names = {0: "MS", 1: "SGB", 2: "RGB"}
            for iso in result["isochrones"]:
                mto = iso["turnoff_mass"]
                for m, lt, ll, phase, on_ms, tms in iso["points"]:
                    iso_rows.append([
                        f"{iso['age_gyr']:g}", f"{m:.4f}",
                        f"{lt:.6f}", f"{ll:.6f}",
                        names[phase], "yes" if on_ms else "no",
                        f"{tms:.6g}" if tms == tms else "not reached",
                        f"{mto:.4f}" if mto is not None else "",
                    ])
            _write_csv(csvdir, "sev_hr_isochrones",
                       ["age_Gyr", "M_Msun", "log10_Teff", "log10_L",
                        "phase", "still_on_MS", "t_MS_Gyr",
                        "turnoff_mass_Msun"], iso_rows,
                       comments=["isochrones interpolated along the tracks",
                                 "turnoff_mass_Msun is the mass whose t_MS "
                                 "equals the isochrone age; blank if that age "
                                 "falls outside the span of main-sequence "
                                 "lifetimes t_MS(M) actually reached by the "
                                 "tracks that reached the TAMS (not "
                                 "necessarily outside the mass grid itself)"]
                       + _provenance("hr", kw, run_at),
                       run_at=run_at, console_summary=summary_lines)
    if not kw["no_plot"]:
        viz.plot_hr_diagram(result, outdir=outdir, dpi=dpi, lw=lw,
                            provenance=_provenance("hr", kw, run_at),
                            run_at=run_at)
    return result


def _run_wdcool(kw, outdir, csvdir, dpi, lw, run_at):
    result = phys.integrate_wd_cooling(
        m_msun=kw["wd_mass"], mu_e=kw["mu_e"], A_ion=kw["A_ion"],
        X_env=kw["X_env"], Z_env=kw["Z_env"],
        Tc0=kw["Tc0"], Tc_end=kw["Tc_end"],
        n_steps=kw["n_cool"], step_frac=kw["step_frac"],
    )
    summary_lines = _show_summary(_print_wd_summary, result["summary"], csvdir)
    if csvdir is not None:
        s = result["summary"]
        rows = []
        for i in range(result["t"].size):
            rows.append([
                f"{result['t'][i] / phys.GYR:.8g}",
                f"{result['Tc'][i]:.6g}",
                f"{result['L'][i]:.6g}",
                f"{result['Teff'][i]:.6g}",
                f"{np.log10(result['Teff'][i]):.6f}",
                f"{np.log10(result['L'][i]):.6f}",
            ])
        _write_csv(csvdir, f"sev_wdcool_{s['m_msun']:.2f}Msun",
                   ["age_Gyr", "Tc_K", "L_Lsun", "Teff_K", "log10_Teff", "log10_L"],
                   rows,
                   comments=["white-dwarf structure and classical Mestel cooling"]
                   + _provenance("wdcool", kw, run_at)
                   + [f"R = {s['R_km']:.2f} km, rho_c = {s['rho_c']:.4e} kg/m^3",
                      f"Kramers kappa_0 = {s['kappa0']:.6e} SI "
                      "(bound-free plus free-free)",
                      f"Mestel coefficient C = {s['mestel_C']:.6e} SI"],
                   run_at=run_at, console_summary=summary_lines)
        mr_rows = [[f"{r:.6e}", f"{m:.6f}",
                    f"{rr * phys.R_sun / 1e3:.4f}"]
                   for r, m, rr in zip(result["mr_rho"], result["mr_M"],
                                       result["mr_R"])]
        _write_csv(csvdir, "sev_wd_mass_radius",
                   ["rho_c_kg_m3", "M_Msun", "R_km"], mr_rows,
                   comments=["cold white-dwarf mass-radius relation"]
                   + _provenance("wdcool", kw, run_at),
                   run_at=run_at, console_summary=summary_lines)
    if not kw["no_plot"]:
        viz.plot_wd_cooling(result, outdir=outdir, dpi=dpi, lw=lw,
                           provenance=_provenance("wdcool", kw, run_at),
                           run_at=run_at)
    return result


def _run_nsmr(kw, outdir, csvdir, dpi, lw, run_at):
    result = phys.ns_mass_radius_curve(
        eos_name=kw["eos"], n=kw["n_mr"],
        rho_lo=kw["rho_lo"], rho_hi=kw["rho_hi"],
        relativistic=not kw["newtonian"],
        p_nuc=kw["p_nuc"], gamma=kw["gamma"],
        step_frac=kw["step_frac"],
    )
    summary_lines = _show_summary(_print_ns_summary, result["summary"], csvdir)
    if csvdir is not None:
        s = result["summary"]
        classify = s["turning_point"] and s["relativistic"]
        rows = []
        for i in range(result["rho"].size):
            # A row whose model did not converge (nan mass/radius) is not
            # an unstable stellar model -- it is no model at all, and
            # must never be classified as though it were one just because
            # its raw index happens to fall above i_max.
            converged = (math.isfinite(result["M"][i])
                        and math.isfinite(result["R"][i]))
            if not converged:
                branch = "failed"
            elif classify:
                branch = "stable" if i <= result["i_max"] else "unstable"
            else:
                branch = "not classified"
            rows.append([
                f"{result['rho'][i]:.6e}",
                f"{result['M'][i]:.6f}",
                f"{result['R'][i]:.4f}",
                f"{result['compact'][i]:.6f}",
                f"{result['z'][i]:.6f}" if s["relativistic"] else "",
                branch,
            ])
        headline = (f"M_max = {s['M_max']:.4f} Msun at R = {s['R_at_Mmax']:.3f} km"
                    if s["turning_point"] else
                    f"largest sampled mass {s['M_max']:.4f} Msun at "
                    f"R = {s['R_at_Mmax']:.3f} km; no turning point was found")
        notes = ["neutron-star mass-radius sequence",
                 "gravity: " + ("TOV (general relativistic)"
                                if s["relativistic"] else "Newtonian")]
        if not s["relativistic"]:
            notes.append("surface_redshift_z is blank: it is a GR result")
            notes.append("compactness_GM_Rc2 is a self-consistency diagnostic "
                         "only, not a physical compactness")
        _write_csv(csvdir, f"sev_nsmr_{s['eos']}",
                   ["rho_c_kg_m3", "M_Msun", "R_km", "compactness_GM_Rc2",
                    "surface_redshift_z", "branch"], rows,
                   comments=notes + _provenance("nsmr", kw, run_at)
                   + [headline,
                      f"peak c_s/c on the {s['causality_scope']} = "
                      f"{s['cs_over_c_max_branch']:.4f}"]
                   + [f"warning: {w}" for w in s["warnings"]]
                   + [f"failure detail: {d}" for d in s["warnings_detail"]],
                   run_at=run_at, console_summary=summary_lines)
    if not kw["no_plot"]:
        viz.plot_ns_mass_radius(result, outdir=outdir, dpi=dpi, lw=lw,
                                m_observed=kw["m_observed"],
                                provenance=_provenance("nsmr", kw, run_at),
                                run_at=run_at)
    return result


# ======================================================================
# Public entry point
# ======================================================================
def run(mode="tracks",
        # --- track / HR parameters ---
        mass=1.0, masses="0.5,0.8,1.0,1.5,2.0,3.0,5.0,10.0",
        isochrones=None,
        X=0.70, Z=0.02, qc=None, burning=None, opacity="thomson",
        core_weight=0.36, expansion=1.70, core_efficiency=0.75,
        n_ms=3000, n_post=3000, t_max=15.0, x_end=1.0e-3,
        postms=True, homology=False,
        # --- white-dwarf parameters ---
        wd_mass=0.6, mu_e=2.0, A_ion=14.0, X_env=0.70, Z_env=0.0,
        Tc0=3.0e7, Tc_end=3.0e6, n_cool=4000,
        # --- neutron-star parameters ---
        eos="polytrope", n_mr=40, rho_lo=1.0e17, rho_hi=5.0e19,
        newtonian=False, p_nuc=None, gamma=None, m_observed=2.01,
        step_frac=0.01,
        # --- output ---
        outdir=None, csvdir=None, dpi=150, lw=1.6, no_plot=False):
    """
    Run one StellarEvolutionTracks calculation.

    mode selects the calculation:
        "tracks"  one evolutionary track
        "hr"      an HR diagram built from several tracks
        "wdcool"  white-dwarf structure and cooling
        "nsmr"    neutron-star mass-radius relation

    postms, homology, newtonian and no_plot must be literal True or False;
    anything else (including 0, 1 or a string) is refused.  m_observed must
    be None or a finite number that is not negative (0 or None draws no
    reference line); it is checked in every mode.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")

    # The four on/off controls are checked for every mode, including a mode
    # in which a given one has no effect, so a wrong type is never silently
    # ignored because of the mode it happened to be passed with.
    postms = _boolean("postms", postms)
    homology = _boolean("homology", homology)
    newtonian = _boolean("newtonian", newtonian)
    no_plot = _boolean("no_plot", no_plot)

    m_observed = _validate_m_observed(m_observed)

    dpi, lw = _validate_output(outdir, csvdir, dpi, lw)
    step_frac = _finite("step_frac", step_frac)
    if not (1.0e-5 < step_frac <= 0.1):
        raise ValueError(
            f"step_frac must lie in (1e-5, 0.1]; got {step_frac:g}.  Smaller "
            "values are more accurate and slower."
        )
    if no_plot and outdir is not None:
        raise ValueError("no_plot and outdir cannot both be requested.")
    if no_plot and csvdir is None:
        raise ValueError(
            "no_plot was requested but no csvdir was given, so the run would "
            "produce no output at all."
        )

    kw = dict(
        mass=mass, masses=masses, isochrones=isochrones,
        X=X, Z=Z, qc=qc, burning=burning, opacity=opacity,
        core_weight=core_weight, expansion=expansion,
        core_efficiency=core_efficiency,
        n_ms=n_ms, n_post=n_post, t_max=t_max, x_end=x_end,
        postms=postms, homology=homology,
        wd_mass=wd_mass, mu_e=mu_e, A_ion=A_ion,
        X_env=X_env, Z_env=Z_env, Tc0=Tc0, Tc_end=Tc_end, n_cool=n_cool,
        eos=eos, n_mr=n_mr, rho_lo=rho_lo, rho_hi=rho_hi,
        newtonian=newtonian, p_nuc=p_nuc, gamma=gamma,
        m_observed=m_observed, step_frac=step_frac,
        no_plot=no_plot,
    )

    print(f"[driver_sev] mode = {mode}")
    runner = {"tracks": _run_tracks, "hr": _run_hr,
              "wdcool": _run_wdcool, "nsmr": _run_nsmr}[mode]
    # Match the filenames and provenance even when integration or writing
    # the first output takes long enough to cross a wall-clock second.
    run_at = datetime.now()
    return runner(kw, outdir, csvdir, dpi, lw, run_at)

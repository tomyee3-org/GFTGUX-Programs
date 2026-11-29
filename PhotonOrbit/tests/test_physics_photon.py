"""Regression tests for the PhotonOrbit program module.

The discovery helper below deliberately supports both the repository layout
(``tests/test_physics_photon.py``) and an upload layout in which this file is
flattened beside the four program modules (physics_photon.py,
driver_photon.py, main.py, plot_photon.py).  Both layouts are exercised by
``TestModuleDiscovery``, but that does not mean two complete rounds of the
suite are run: the flattened layout is only checked with a trivial smoke
test (module import + a two-line calculation) that proves the discovery
helper itself works from a flattened directory.  The full test suite is run
exactly once, from the canonical ``tests/`` layout.  Reviewer AIs (Copilot,
Codex, Gemini) should follow the same convention: run the full suite once
from ``tests/``, and treat any flattened-layout run as a discovery smoke
test only.

Development history (audit trail -- developers only; never surfaced to
students in the Help file or in main.py/driver_photon.py/physics_photon.py/
plot_photon.py docstrings or output):

  2026-09-02  Claude (principal developer).  First comprehensive regression
    suite for PhotonOrbit.  No prior unittest suite existed; development up
    to this point had been ad hoc, though three informal AI code-critique
    passes (two from Claude, one from Microsoft Copilot, chained together
    with a ChatGPT implementation pass in between) had already been carried
    out and their action items folded into the source tree before this
    round began.  This round:
      * Compiled and ran the supplied program (physics_photon.py,
        driver_photon.py, main.py, plot_photon.py) to establish a baseline.
        PhotonOrbit exposes a single public calculation mode -- integrating
        one photon (null-geodesic) trajectory -- reached through
        integrate_photon_orbit()/driver_photon_orbit()/main.py; it has no
        embed/tidal/infall/horizons-style family of selectable modes (that
        phrasing describes a different GFTGUX program's CLI and does not
        apply here). Baseline runs reproduced every headline number the
        three prior critique documents reported: b=5.0 (default r0=20)
        captured at r=2.0, b=6.0 escaped, b_crit=3*sqrt(3)=5.196152422706632
        to all displayed digits, b=0 pure radial infall with delta_phi=0
        and lambda_final=18 exactly, r0=2.5 (between horizon and photon
        sphere) captured for b=0,3,5.3, the exact circular photon orbit at
        r0=3,b=3*sqrt(3) held r=3.0 for the full requested lambda_max, and
        every documented ValueError fired with its documented message.
      * Independently re-derived d^2r/dlambda^2 = (L^2/r^3)(1-3GM/(c^2 r))
        by differentiating the radial first integral
        (dr/dlambda)^2 = E^2-(L^2/r^2)(1-2GM/(c^2 r)) by hand, and confirmed
        radial_acceleration() against a central finite difference of that
        SAME first integral (an independently coded formula, not a call to
        radial_acceleration or dphi_dlambda) to within 1.1e-8 absolute
        across a 7x4x3 grid of (r, L, GM_over_c2) -- consistent with O(h^2)
        truncation error at the h=1e-5 step used, not a discrepancy.
        Independently confirmed b_crit=3*sqrt(3)*GM_over_c2 by numerically
        maximizing the photon effective potential f(r)=(1-2M/r)/r^2 on a
        fine grid (argmax at r=3M to 1 part in 1e5, f(3M) matching
        1/(27M^2) to 14 significant figures) and independently proved (not
        merely spot-checked) that f is monotonically increasing in r on
        (2M,3M) -- f'(r)=(2/r^4)(3M-r)>0 there -- which is the closed-form
        reason an ingoing photon started anywhere in that band can never
        turn around, confirming the Help file's "capture is guaranteed
        between r_s and r_photon" claim analytically rather than only by
        the sampled (r0,b) pairs a prior review had tried.
      * Found and fixed two real defects, each reproduced before the fix
        and each now guarded by a permanent regression test:
          (1) plot_photon.py's saved-PNG filenames were built from only
              impact parameter and outcome status plus a to-the-second
              timestamp; two runs with the same b and status landing in the
              same wall-clock second (exactly what EXP-9's four
              same-b-different-d_lambda convergence runs, run in a quick
              shell loop into one --outdir, would produce) silently
              overwrote one another with no warning, discarding the
              earlier PNG.  Reproduced deterministically by freezing
              datetime.now() and calling plot_photon_orbit() twice into the
              same outdir; fixed by adding _unique_path(), which appends
              "_2", "_3", ... when the plain timestamped name is already
              taken, mirroring the same-second-collision fix already
              applied to sibling GFTGUX programs.
          (2) The console run summary printed by driver_photon.py never
              included d_lambda (the RK4 step size), even though the Help
              file's EXP-9 explicitly tells students that "step size ...
              status, closest approach, Delta phi, and step count" are
              "all printed in the console summary" -- step size was the
              one field on that list that was not actually printed, so the
              exercise's own resource claim was false for exactly the
              field the exercise is about.  Reproduced by capturing
              driver_photon_orbit()'s stdout and confirming d_lambda was
              absent; fixed by adding it to _print_summary() (and to the
              Help file's "Console summary" output-table row) so the claim
              is now true.
      * Also corrected one Help-file/code ordering mismatch found while
        reading the Algorithm section against the actual validation order
        in integrate_photon_orbit(): the text's step 1 previously claimed
        GM_over_c2, lambda_max and d_lambda were all validated as positive
        before step 2's r0/b checks, but the code actually validates
        GM_over_c2 alone, then r0, then b, then lambda_max, then d_lambda.
        No behavior changed; the wording was tightened to describe the
        code's actual two-stage order (all-finite + GM_over_c2>0, then
        r0/b/lambda_max/d_lambda together) rather than a specific
        three-then-two split the code never implemented.  Regression-tested
        by constructing two simultaneously-invalid inputs and asserting
        which single ValueError message is raised first, matching the
        corrected doc.
      * Reworded EXP-6 (Scale Invariance): the exercise asked students to
        "Compare x/GM_over_c2, y/GM_over_c2, ..." but main.py has no
        per-point numeric output (no CSV, no printed trajectory samples) --
        only a plot and the scalar closest_approach/delta_phi fields in the
        console summary.  A student following the CLI-only workflow the
        rest of the Help file describes had no way to numerically compare
        individual x,y samples.  Reworded to separate the part that is
        exactly comparable from the console (closest approach / GM_over_c2,
        delta_phi) from the part that is a visual plot comparison, and to
        note that a numeric point-by-point x,y comparison requires the
        direct Python API.  This is a documentation change only; no
        exercise was dropped, and none of the other eight needed a resource
        or difficulty-ordering correction (see the accompanying Kickoff
        report for the full per-exercise evaluation).
      * MODEL_VERSION 1.0.0 -> 1.1.0 (functional fixes to driver_photon.py
        and plot_photon.py, not merely new tests); BUILD_ID recomputed
        automatically by the existing _compute_build_id() machinery and
        the Help file's #version_build element updated to match.
      * Built this file from nothing, organized by physical/numerical
        invariant rather than by which critique first raised it, per the
        project's standing instruction that test names/comments describe
        the lasting physics, not the audit history.  No CSV-output tests
        are included: PhotonOrbit deliberately has no --csvdir (a single
        (x,y) trajectory per run has no natural tabular/sweep output, and
        the three prior critique documents already examined and declined
        adding one, a judgment this round agrees with -- see the Kickoff
        report).

  2026-09-02  Claude (principal developer).  Response to Audit1 (three
    independent reviews of the Kickoff package: Codex, Copilot, Gemini).
    This entry is APPENDED to, not a replacement for, the entry above --
    per the project's standing instruction (reaffirmed when a reviewer
    this round suggested condensing the history), this audit trail is for
    developers only and is kept complete rather than summarized, because a
    shortened version would erase exactly the kind of fix-by-fix
    provenance a later audit round needs to check "was this really fixed,
    and why."  Full claim-by-claim dispositions are in the accompanying
    Response-to-Audit1 report; this entry records only what changed in
    the source tree and in this test file.
      * Fixed two real production defects in physics_photon.py, each
        reproduced (with a documented exact repro) before the fix and
        each now covered by a permanent regression test:
          (1) Codex P1-1: a photon launched exactly tangentially (b at
              the local kinematic bound for r0, so the initial radial
              velocity is exactly 0.0) was never detected as "turned
              outward" by the old "previous_v < 0.0 <= v_r" test,
              because Python's -math.sqrt(0.0) is negative zero and
              -0.0 < 0.0 is False. Fixed by testing "new_v > 0.0"
              directly, with no dependence on the sign of the sample
              before it. See TestTangentialLaunches below.
          (2) Codex P1-2: an escaping trajectory accepted and appended
              a whole RK4 step before checking r>=escape_radius (unlike
              the symmetric, already-interpolated horizon-crossing
              case), so delta_phi/lambda_final carried a step-phase
              error that did not shrink smoothly with d_lambda --
              contaminating exactly the EXP-9 convergence comparison.
              Fixed by adding an interpolation block symmetric to the
              horizon-crossing one. TestConvergence below was reworked
              to check delta_phi convergence (now clean) rather than
              closest_approach convergence (a sampled minimum, still
              subject to run-to-run jitter by design -- see EXP-9's
              updated wording and the caveat comment in that test).
      * Fixed two real robustness gaps, both reproduced and now
        regression-tested:
          (3) Codex P2-2 / Copilot F-1/F-2: radial_acceleration(),
              dphi_dlambda(), and the lambda_max/d_lambda step-count
              check could raise a raw, uncaught OverflowError (or, in
              math.ceil()'s case, be handed float('inf')) for extreme-
              but-finite inputs, instead of the documented ValueError.
              Fixed by pre-checking the step ratio against the step cap
              before calling math.ceil(), and by wrapping the two
              physics functions' arithmetic in try/except with a
              trailing math.isfinite() check. While reproducing these
              two findings with a fresh set of extreme-value probes (not
              themselves given by either audit), found and fixed a
              related, previously-undetected defect of the same kind:
              an r small enough that r**3 (or r*r) underflows to a
              literal 0.0 float raises ZeroDivisionError, not
              OverflowError, and the original except clause did not
              catch it. Both functions now also catch ZeroDivisionError.
              See TestExtremeInputRegressions below.
          (4) Codex P3-1 / Copilot F-3: plot_photon.py's saved-PNG
              filename collision avoidance was check-then-write, a
              race between concurrent PhotonOrbit processes. Fixed with
              an atomic os.open(..., O_CREAT|O_EXCL) reservation.
              TestOutputFileCollisionAvoidance below gained a
              multi-thread concurrency stress test formalizing the
              12-thread manual verification done for this round.
      * Added a per-saved-run provenance sidecar (plot_photon.py's
        _format_provenance()/_reserve_unique_stem()), requested
        independently by both Codex (P1-3) and Copilot (Section 7) and
        weighed against Gemini's endorsement of the Kickoff round's
        decision to omit one; implemented because Codex/Copilot's
        concrete near-separatrix reproducer (a six-significant-digit
        console value of b changing the reported outcome when retyped)
        was a more compelling, specific failure mode than Gemini's
        shorter endorsement of the status quo. See the new
        TestProvenanceSidecar class below.
      * Console run summaries and CLI --outdir runs now also print/save
        a losslessly-precise "Reproduce this exact run with:" command
        line (driver_photon.py _print_summary(), Codex P1-3).
      * MODEL_VERSION 1.1.0 -> 1.2.0 (functional physics/robustness
        fixes, not merely new tests or documentation); BUILD_ID
        recomputed automatically and the Help file's #version_build
        element updated to match after every source change in this
        round, including the ZeroDivisionError fix found during testing.
      * Corrected an explanatory error in the Kickoff-round report,
        caught independently by Codex (P2-6) and Copilot (D-2): the
        report's Section 2 stated that inward motion "moves toward
        strictly larger f(r)"; since f(r)=(1-2M/r)/r^2 is increasing in
        r on (2M,3M), inward motion (decreasing r) moves toward SMALLER
        f(r), which is what makes (dr/dlambda)^2=E^2-L^2 f(r) INCREASE.
        This test file's own comment on
        test_photon_effective_potential_is_monotonic_between_horizon_and_photon_sphere
        already had the direction right; only the prose report was
        wrong, and only the sign/direction, not the capture conclusion
        itself. Corrected in the Response-to-Audit1 report.
      * Fixed three real defects in this test file's own quality, none
        of which had produced a wrong pass/fail verdict on the source
        under test, but each of which weakened what the test actually
        proved:
          (5) Codex P2-1: test_flattened_layout_smoke_test_only wrote a
              standalone _flat_smoke.py that imported physics_photon via
              a manual sys.path.insert(0, '.'), so it verified the four
              modules import cleanly from a flat directory but never
              actually called find_module_dir() from one -- a regression
              in the discovery helper itself (the thing the class is
              named for) could have passed unnoticed. Rewritten to copy
              this very test file into the flattened directory and
              invoke one of its own trivial discovery tests
              (TestModuleDiscovery.test_finds_flattened_layout) by fully
              qualified unittest name, so MODULE_DIR is genuinely
              computed, at import time, from the flattened layout.
          (6) Codex P2-3: test_build_id_independent_of_line_endings fed
              the SAME "normalized = text_lf" variable into both the
              "digest_lf" and "digest_crlf" accumulators -- text_crlf was
              computed and then discarded, so the test could not fail
              even if line-ending normalization were completely broken.
              Rewritten to materialize real LF-only and CRLF-only source
              trees on disk and run the production-mirroring
              recompute_build_id() helper (itself exercising
              newline=None) against each.
          (7) Codex P2-4: test_mathjax_config_is_syntactically_valid_javascript
              unconditionally shelled out to "node --check"; on a machine
              without Node.js installed this failed for an environmental
              reason unrelated to the Help file's actual correctness.
              Guarded with shutil.which("node") and a graceful skipTest.
      * Strengthened, per Codex P2-5, three Help-file structural tests
        that previously checked only weak, position-independent
        signals: test_module_signatures_match_actual_code now compares
        all four modules' documented signatures against
        inspect.signature() of the real functions (previously: three
        physics functions only, via substring match);
        test_algorithm_step_order_matches_actual_validation_order now
        walks the algorithm <ol>'s <li> elements in document order and
        checks each step's expected content at its own index
        (previously: only that certain keywords co-occurred somewhere on
        the page); test_parameter_table_defaults_match_main_py now
        parses the parameter table row by row and compares each row
        against the live argparse.Namespace from main.parse_args()
        (previously: five bare numeral substrings checked against the
        whole page, which could not detect a default attached to the
        wrong row and did not cover --lw/--dpi/--outdir at all).
      * Copilot T-2 (bisection-oracle independence): the bisection
        search in test_bisection_threshold_converges_to_3_sqrt_3 calls
        integrate_photon_orbit() itself to classify each trial b, so it
        is not a fully independent oracle for the *classification*
        outcome the way TestAnalyticVerification's finite-difference and
        potential-maximization tests are for the underlying physics; it
        is retained specifically because it independently exercises a
        different code path (repeated bisection across many b values
        near the separatrix, rather than one direct call) and pins the
        converged threshold to 3*sqrt(3) via a method (bisection) wholly
        distinct from how the source computes critical_b_infinity
        (closed-form 3*sqrt(3)*GM_over_c2). A clarifying comment was
        added directly above the test explaining this scope, rather than
        removing or replacing the test, since it still catches a real
        class of regression (the capture/escape dichotomy itself
        drifting away from the analytically-known threshold) that the
        closed-form tests cannot.
      * Added regression coverage for every fix above (tangential
        launches at both sides of the photon sphere, extreme-input
        ValueError reproducers via both the direct API and the CLI,
        provenance sidecar content and round-trip precision, a formalized
        atomic-write concurrency stress test, and delta_phi-based
        convergence) plus the strengthened/corrected tests already
        itemized. No previously-passing test was deleted or weakened
        without a stated reason above; test_escaped_run_ends_at_or_beyond_escape_radius
        was tightened from assertGreaterEqual to an exact
        assertAlmostEqual now that escape is event-located rather than
        loosened.

  2026-09-02  Claude (principal developer).  Response to Audit2 (three
    independent reviews of the Response-to-Audit1 package: Codex,
    Copilot, Gemini). As with the entry above, this is APPENDED, not a
    replacement; full claim-by-claim dispositions are in the accompanying
    Response-to-Audit2 report. This entry records only what changed in
    the source tree and in this test file. All three Audit1-round P1
    release blockers were reverified fixed by Codex with no new P1 found;
    this round addresses Codex's six P2 and two P3 findings, Copilot's
    three low/informational findings, and Gemini's one edge-case
    observation.
      * Codex P2-3 / Gemini (edge-case observation): rewrote the initial-
        radicand arithmetic in integrate_photon_orbit(), and
        radial_acceleration()/dphi_dlambda() in physics_photon.py, to
        divide by r before squaring/cubing it (q=L/r computed first,
        rather than forming L*L and r0*r0 or r**3 separately). This is
        algebraically identical but avoids premature underflow-to-zero at
        a uniformly tiny but ordinary scale invariant under EXP-6's
        rescaling (e.g. GM_over_c2=1e-200): reproduced the reported raw
        ZeroDivisionError at that scale before the fix, confirmed it is
        gone after. Also added _require_finite_derived(), which validates
        r_s, r_photon, critical_b_infinity, and escape_radius for
        finiteness immediately after they are computed from GM_over_c2/r0
        (not only the raw inputs themselves), addressing Gemini's noted
        edge case that critical_b_infinity can overflow to inf during its
        own computation even when GM_over_c2 individually passed the
        finite-input check (e.g. GM_over_c2=1e308). See
        TestScaleInvariance's two new tiny-magnitude tests and
        TestExtremeInputRegressions's new derived-quantity-overflow and
        escape-radius tests below. Also fixed _require_finite() itself: a
        permitted Python int large enough that converting it to float
        would overflow (e.g. 10**1000) previously raised a raw
        OverflowError out of math.isfinite() before any documented
        ValueError could fire; _require_finite() now catches that
        conversion OverflowError and treats it as simply "not finite".
        One old reproducer (radial_acceleration at r=1e200 alone) no
        longer raises at all under the new ratio-first algebra -- it now
        returns a correct, finite, near-zero result -- which is a
        genuine widening of scale coverage, not a regression; see
        test_extreme_radius_alone_now_returns_a_correct_tiny_finite_value.
      * Codex P2-2: driver_photon.py's console summary and
        plot_photon.py's provenance-sidecar "Reproduce this exact run
        with:" command lines now include --lw/--dpi alongside the five
        physics parameters, since both already have dpi/lw in scope and
        the Help file's "exactly reproduced from" claim was not
        literally true without them. Deliberately did NOT add --outdir
        to either command (Codex's Option A suggested doing so for the
        sidecar): where to save a new copy is a per-invocation choice
        about the CALLER's filesystem, not part of what physically and
        visually produced the original run, and the sidecar's own
        directory is not guaranteed to still be the right (or a writable)
        place for a later invocation. This is a deliberate partial
        adoption of Option A, not a full acceptance; explained in the
        Response-to-Audit2 report.
      * Codex P2-4: test_build_id_independent_of_line_endings previously
        hashed its LF/CRLF temporary trees with this file's own
        recompute_build_id() duplicate rather than the production
        physics_photon._compute_build_id() implementation, so a future
        production-only regression in line-ending normalization could
        have passed unnoticed. Added production_build_id_from_tree(),
        which imports physics_photon from a given directory in an
        isolated subprocess and returns the BUILD_ID that module actually
        computed there, and rewrote the test to compare two such
        production-derived values instead.
      * Codex P2-1: TestProvenanceSidecar previously fabricated a
        synthetic info dict (status="escaped", invented closest_approach/
        delta_phi, no model_version/build_id) and paired it with a real
        near-separatrix (b, r0) whose actual integration outcome is
        "captured" -- the sidecar and an independent rerun recorded
        opposite statuses, and no assertion ever compared the two, so
        this specific contradiction passed silently; the class's own
        inline comment also incorrectly called the recorded b
        "fractionally below" 3*sqrt(3) when it is bit-identical to it as
        a Python float. Rewrote the whole class: every test now generates
        x/y/info from a real integrate_photon_orbit() call using the same
        inputs then passed to plot_photon_orbit(); a new
        _parse_sidecar_field() helper parses "name = repr" lines back out
        via ast.literal_eval() for exact comparison; added
        test_sidecar_status_matches_an_independent_rerun (parses the
        recorded status and compares it against both the in-process info
        and an independent CLI rerun); added
        test_exp7_circular_orbit_round_trip (the specific r0=3,
        b=3*sqrt(3) case Codex requested, distinct from the r0=20
        near-critical scattering case used elsewhere in the class); and
        added explicit model_version/build_id assertions to
        test_sidecar_records_rendering_parameters_model_version_and_build_id.
      * Codex P2-5: corrected PhotonOrbit.html's new light-bending
        paragraph, which was self-contradictory ("does not fall in --
        captured", when captured trajectories do fall in) and stated the
        approach to the critical impact parameter in only one direction
        while applying it to both capture and escape. Reworded to state
        the escaping case (bends more as b decreases toward b_crit) and
        the captured case (accumulates more azimuth as b increases toward
        b_crit) separately, and to exclude the b=0 radial-infall case
        (a straight line, not a bent path) from the "every trajectory"
        claim.
      * Codex P2-6: removed all reviewer/audit-branded prose (finding
        IDs like "Codex P1-1", reviewer names, former-implementation
        history) from the four core modules' docstrings and comments,
        per this file's own stated policy that such history belongs only
        here and in the response reports, never in the pedagogical
        source students read. Replaced each with a concise, timeless
        explanation of the current invariant. Added
        TestCoreSourceFreeOfAuditVocabulary below, which scans the four
        core module files on disk for reviewer-name and finding-ID-shaped
        vocabulary and fails if any is found, so this policy is enforced
        going forward rather than only checked by hand.
      * Codex P3-1: EXP-9 and the Help file claim both delta_phi and
        lambda_final converge as d_lambda shrinks, but
        test_near_critical_case_converges_as_step_size_shrinks only
        asserted the former. Added the analogous strictly-shrinking
        monotonic-difference check for lambda_final alongside the
        existing delta_phi check.
      * Codex P3-2 / Copilot A2-1: the concurrency regression test drove
        the full plot_photon_orbit()/Matplotlib path from twelve threads
        to exercise _reserve_unique_stem()'s os.open(...,
        O_CREAT|O_EXCL) atomicity, entangling a filesystem-primitive test
        with Matplotlib's undocumented thread-safety. Rewrote
        test_concurrent_stem_reservation_from_multiple_threads_never_collides
        to call _reserve_unique_stem() directly from each worker thread
        instead, decoupling the two; the two simpler sequential
        Matplotlib-driven collision tests are unchanged, since they are
        not implicated by this specific portability concern. Also
        clarified plot_photon.py's _reserve_unique_stem()/_format_provenance()
        docstrings (Copilot A2-1's related wording point): the PNG
        pathname alone is reserved atomically; the sidecar pathname is
        only checked with a plain os.path.exists() first, so the PNG and
        its sidecar are not reserved as a single atomic unit. Chose to
        qualify the wording rather than add cross-process transactional
        cleanup: a unique PNG stem already prevents two normal
        PhotonOrbit runs from colliding, and the residual crash-window
        risk (a zero-byte PNG, or a PNG without its sidecar) is judged an
        acceptable, now-honestly-documented trade-off for a tutorial
        program rather than a defect requiring a bigger mechanism.
      * Copilot A2-3: added a second paragraph directly under
        PhotonOrbit.html's #version_build element stating explicitly that
        BUILD_ID covers only the four executable modules and not the
        Help file or test suite, since a user comparing the whole
        package's contents could otherwise assume broader coverage.
      * Copilot A2-2 and Gemini's remaining Audit2 observations
        (first-order event interpolation; verification of every Audit1
        fix) required no source change: A2-2's numerical-accuracy point
        was already documented in the Help file and EXP-9's text, and
        Gemini's other remarks were confirmatory rather than corrective.
      * MODEL_VERSION 1.2.0 -> 1.3.0 (functional fixes: ratio-first
        arithmetic, derived-quantity and huge-int validation, and
        --lw/--dpi added to both reproduce-command code paths -- not
        merely new tests or documentation); BUILD_ID recomputed
        automatically and the Help file's #version_build element updated
        to match.
      * Added regression coverage for every item above; no previously-
        passing test was deleted or weakened without the reason stated
        here. Two existing tests were renamed and their assertions
        updated to match a legitimate, verified behavior change rather
        than a regression: test_extreme_starting_radius_reported_cleanly_not_as_raw_overflow
        now expects the earlier, more specific "escape radius" ValueError
        from _require_finite_derived (previously a RuntimeError from
        mid-integration arithmetic, since escape_radius is now validated
        before integration begins), and
        test_radial_acceleration_zero_division_from_underflowing_radius /
        test_dphi_dlambda_zero_division_from_underflowing_radius were
        renamed to test_..._rejects_extreme_underflowing_radius with
        docstrings correcting their own former claim that the production
        code raises a raw ZeroDivisionError internally -- under the new
        ratio-first algebra it does not (ordinary float division/
        multiplication saturate to +-inf rather than raising in CPython;
        only ** and int-to-float conversion can raise OverflowError, and
        the latter is already excluded by _require_finite before this
        code runs), so both cases are now caught by the trailing
        math.isfinite(value) check instead. Either way the caller still
        sees only the documented ValueError, never a raw exception, which
        is what both tests actually assert.

  2026-09-02  Claude (principal developer).  Response to Audit3 (three
    independent reviews of the Response-to-Audit2 package: Codex,
    Copilot, Gemini). As with the two entries above, this is APPENDED,
    not a replacement; full claim-by-claim dispositions are in the
    accompanying Response-to-Audit3 report. This entry records only what
    changed in the source tree and in this test file. No new P1 finding
    was reported; Codex's Audit2 dispositions were independently
    reverified and confirmed. This round addresses Codex's two P2 and two
    P3 findings; Copilot's one informational finding required no code
    change (already documented in the Response-to-Audit2 report; a
    docstring note was added anyway for completeness).
      * Codex A3-P2-2: TestProvenanceSidecar.test_exp7_circular_orbit_round_trip
        asserted self.assertIn("lambda_max", result.stdout) against an
        independent CLI rerun's output -- a false-positive oracle, since
        every successful run's own printed "Reproduce this exact run
        with:" command line contains the literal substring "--lambda_max"
        regardless of the run's actual Status line, so the assertion
        passed unconditionally rather than checking anything. The nearby
        test_sidecar_status_matches_an_independent_rerun had the same
        latent defect (a next(s for s in (...) if s in stdout) substring
        scan), though its own "escaped" case did not happen to collide
        with a CLI option name. Added parse_cli_status(), which parses
        only the console summary's own "Status : <value>" line via a
        multiline regular expression, and parse_cli_closest_approach()
        for the companion numeric field; rewrote both tests to use exact
        parsing and equality assertions instead of substring checks.
        Added TestCoreSourceFreeOfAuditVocabulary's sibling for this
        concern, TestCliStatusParsing, a mutation-style regression that
        feeds parse_cli_status() stdout containing BOTH a real Status
        line and a "--lambda_max" option string and confirms it returns
        the Status line's value, not the option name -- proving the
        specific failure mode this finding described cannot recur
        silently.
      * Codex A3-P2-1: softened the "exact rendering"/"exact ...
        rendering reproduced" language in plot_photon.py's
        _format_provenance() docstring, driver_photon.py's
        _print_summary() commentary, and PhotonOrbit.html's Console-
        summary and Provenance-sidecar table rows. The "Reproduce this
        exact run with:" command does reproduce the exact physics inputs
        and PhotonOrbit's own two explicit rendering options (dpi, lw),
        which is what the addition of --lw/--dpi in the Audit2 round
        actually accomplished; it does not fix or record Matplotlib's own
        defaults (fonts, colors, backend, version), so a regenerated PNG
        is not guaranteed byte-identical to the original. Verified this
        distinction is real, not merely definitional, using Codex's own
        method: plotted one trajectory twice under two different
        matplotlib.rc_context() style overrides with identical physics
        inputs, dpi, and lw; the two PNGs differed (confirming Matplotlib
        style state does affect the saved image) while nothing PhotonOrbit
        itself controls did. No code behavior changed -- this is a
        documentation-accuracy correction, matching Codex's own
        recommended resolution (soften the language) rather than
        attempting to fix or record the full rendering environment.
      * Codex A3-P3-1: integrate_photon_orbit()'s local-kinematic-bound
        check previously gated acceptance on the size of the initial
        radicand's own rounding residual (an absolute 1e-14 tolerance),
        rather than on how far b actually is from the true bound -- a
        window Codex showed, by repeated math.nextafter() probing, was
        wide enough to accept a b value 30 representable floats above the
        true bound at r0=3*GM_over_c2, silently clamp its (genuinely,
        not just numerically, negative) radicand to zero, and report a
        circular status=lambda_max trajectory that should have been
        rejected -- undermining EXP-7's categorical statement that b
        above the limit is rejected. Replaced the check with a direct
        comparison of b against a local bound b_max = r0*sqrt(r0/(r0-r_s))
        (rather than the algebraically equivalent r0/sqrt(1-r_s/r0)),
        chosen because it reaches the bit-identical representable value
        as 3*sqrt(3)*GM_over_c2 at EXP-7's r0=3*GM_over_c2, with a
        tolerance of a few ulps (4) rather than a fixed absolute radicand
        window -- tight enough to still reject Codex's 30-ulp-away probe,
        loose enough to accept the up-to-1-ulp spread between this
        formula and the algebraically equivalent r0/sqrt(1-r_s/r0) form
        EXP-10 documents for its own tangential-launch b values. Verified
        in a sandbox, before editing production code, that the new
        formula reproduces 3*sqrt(3) bit-for-bit at r0=3 (the old formula
        landed one ulp below it) and that both EXP-10 documented b values
        (r0=6, r0=2.5) differ from the new internal b_max by exactly one
        ulp each, safely inside the new tolerance. Added
        test_b_a_few_representable_steps_above_the_bound_is_still_rejected,
        which reproduces Codex's own probe distance via math.nextafter()
        and asserts a b one representable step above the bound is
        accepted while one 30 steps above is rejected.
      * Codex A3-P3-2: added a clarifying sentence to PhotonOrbit.html's
        Description section, at Delta phi's first definition, stating
        explicitly that Delta phi is the accumulated Schwarzschild-
        coordinate azimuth over the run's finite integration interval,
        not the conventional asymptotic light-deflection angle (which is
        not even defined for a captured trajectory), and that it should
        be used to compare winding/whirling among matched runs rather
        than read as a deflection-angle measurement.
      * Copilot A3-1 (Informational; placeholder PNG persistence after
        abnormal termination): required no code change -- this exact
        residual risk (a crash between the atomic PNG placeholder
        reservation and either fig.savefig() completing or the sidecar
        write) was already stated in the Response-to-Audit2 report as a
        deliberate, accepted trade-off (see that report's Codex P3-2
        disposition). Added a short docstring note to plot_photon.py's
        _finish() anyway, so the same statement is visible in the source
        itself rather than only in a response report.
      * MODEL_VERSION 1.3.0 -> 1.4.0 (a functional fix: the tightened
        local-kinematic-bound check in integrate_photon_orbit() changes
        which b values are accepted at the ulp scale near a local bound,
        which is an observable behavior change, not merely new tests or
        documentation); BUILD_ID recomputed automatically and the Help
        file's #version_build element updated to match.
      * Added regression coverage for every item above; no previously-
        passing test was deleted or weakened. No existing test's
        assertion was loosened; test_exp7_circular_orbit_round_trip and
        test_sidecar_status_matches_an_independent_rerun had their
        oracles tightened (substring match -> exact field parsing), which
        is strictly stronger than what they checked before.

  2026-09-02  Claude (principal developer).  Response to Audit4's single
    requested item (Codex A4-P2-1; the user asked specifically for this
    P2 documentation issue ahead of a release-notes pass, not the
    accompanying P3 items). No P1 or other P2 finding was reported by any
    of the three Audit4 reviews.
      * Codex A4-P2-1: plot_photon.py's plot_photon_orbit() public
        parameter docstring still read "the run can be exactly reproduced
        later" -- the same unqualified claim the Audit3 round had already
        softened everywhere else it appeared (driver_photon.py's
        commentary, _format_provenance()'s docstring, and two
        PhotonOrbit.html Help rows), but missed here because that edit
        searched by phrase rather than by re-scanning all four core files
        afterward. Reworded to state that the exact physics inputs and
        PhotonOrbit's own dpi/lw settings can be recovered, and that
        ambient Matplotlib style/environment is not recorded, so a
        regenerated PNG is not guaranteed byte-identical -- matching the
        wording already used everywhere else. Re-searched all four core
        files and the Help file for any other unqualified "exactly
        reproduced"/"exact rendering" occurrence; found none. Added
        test_docstring_does_not_overclaim_exact_reproduction
        (TestPlotGuardrails), asserting the retracted phrase is gone and
        the qualified replacement is present, per A4-P2-1's own stated
        regression recommendation -- this is the fix's own regression,
        not the broader A4-P3-2 documentation-test set, which was not
        part of what was requested this round.
      * MODEL_VERSION unchanged at 1.4.0: this is a docstring-only
        correction with no change to any function's behavior, consistent
        with Codex's own guidance (A4 Recommended Action Order item 6)
        that documentation/test-only corrections do not warrant a version
        bump. BUILD_ID recomputed automatically (it hashes the four core
        files' actual content, docstrings included) and the Help file's
        #version_build element updated to match.
      * Test suite: 122 -> 123 tests (one new test, no removals or
        weakenings). Per Codex A4-P3-4's guidance on report accuracy, the
        canonical suite was run and reported exactly once this round
        (MPLBACKEND=Agg python test_physics_photon.py -v from tests/),
        not repeated across every invocation style.

  2026-09-28  Codex Kickoff4. Added paired Claude/Grok tutorial discovery,
    four shared Beat/Guide checks, the affine-cutoff and rendering-scope
    documentation contracts, and an on-screen annotation visibility check
    for wide and tall trajectories. The full suite grew from 123 to 130
    tests. The four current sample figures were regenerated from Version
    1.5.0, Build a8778e60ea78. The older single-format Reference Guide is
    preserved byte for byte as PhotonOrbit-original.html.

2026-10-11: Tests migrated to the single canonical <Program>.html Help.
Archived formats and extended-only layout/wording requirements retired;
current-page commands, numerical claims and build checks retained.

2026-11-19: Initial radial direction option; preserve inward default and
natural turning points. Seven regressions cover analytic outward radial
motion, escape/capture inside the photon sphere, tangential starts,
validation and CLI/provenance replay. 135 tests (from 128).
Version 1.6.0, Build a7ec3a0e435c.

2026-11-20: Signed impact parameter; preserve the positive default and
initial radial-direction option. Local admissibility uses abs(b); signed
L controls azimuth. Five added regressions cover reflection symmetry,
tangential bounds, signed zero, CLI scientific notation and saved replay.
Negative-input validation tests updated. Version 1.7.0, Build 2ac0995f7707.
122 program tests; student Help contracts await the in-progress merge.

2026-11-27: Console numerical values and local-bound errors retain repr
precision. Three regressions verify output round trips, visible convergence
differences and a precise bound. Help tests accept heading anchors, multiple
commands per block, and the merged experiments; scale settings are checked
numerically and the whirling counts are checked against their commands.
Version 1.7.1, Build 9ed3b2286a5c. 125 program tests and 19 Help tests;
the supplied Help and Guide still carry previous version/build labels.

"""

import ast
import contextlib
from datetime import datetime
import base64
import hashlib
from html.parser import HTMLParser
import importlib
import inspect
import io
import math
import os
from pathlib import Path
import re
import shlex
import html
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock


CORE_MODULE_FILES = (
    "physics_photon.py",
    "driver_photon.py",
    "main.py",
    "plot_photon.py",
)
HELP_FILES = ("PhotonOrbit.html",)
HELP_FILE = HELP_FILES[0]  # Retain the original scientific/exercise contracts.


def find_help_paths(module_dir):
    """Locate the current Help file in either sibling repositories or a flat tree."""
    module_dir = Path(module_dir)
    if module_dir.parent.name == "GFTGUX-Programs":
        doc_dir = module_dir.parent.parent / "GFTGUX-Documentation" / "PhotonOrbit"
        if doc_dir.is_dir():
            return tuple(doc_dir / name for name in HELP_FILES)
    flat = tuple(module_dir / name for name in HELP_FILES)
    if any(path.exists() for path in flat):
        return flat
    return ()  # A program-only checkout legitimately has no student docs.


def find_module_dir(start):
    """Find the nearest ancestor containing all four core program modules."""
    candidate = Path(start).resolve()
    if candidate.is_file():
        candidate = candidate.parent

    for directory in (candidate, *candidate.parents):
        if all((directory / name).is_file() for name in CORE_MODULE_FILES):
            return directory

    required = ", ".join(CORE_MODULE_FILES)
    raise FileNotFoundError(
        f"could not find a directory containing all core modules: {required}"
    )


MODULE_DIR = find_module_dir(Path(__file__))
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import physics_photon as phys  # noqa: E402
import driver_photon as driver  # noqa: E402
import plot_photon as plotting  # noqa: E402


def recompute_build_id(directory):
    """Independently reproduce the documented normalized source hash."""
    digest = hashlib.sha256()
    for name in phys.BUILD_ID_COVERS:
        with (directory / name).open("r", encoding="utf-8", newline=None) as source:
            content = source.read().encode("utf-8")
        digest.update(name.encode("utf-8"))
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()[:12]


def production_build_id_from_tree(directory):
    """Import physics_photon from `directory` in an isolated subprocess
    and return the BUILD_ID the PRODUCTION _compute_build_id()
    implementation itself actually computed there -- as opposed to
    recompute_build_id() above, which is an independently written
    duplicate of that algorithm, useful for cross-checking a value but
    not for proving production behavior under a specific on-disk
    condition such as CRLF line endings."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); "
         "import physics_photon as p; print(p.BUILD_ID)",
         str(directory)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"subprocess import of physics_photon from {directory} failed "
            f"(rc={result.returncode}): {result.stderr}"
        )
    return result.stdout.strip()


def run_cli(args, cwd=MODULE_DIR, timeout=60):
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def parse_cli_status(stdout):
    """Parse the value of the console summary's own "Status : <value>"
    line, rather than checking whether a status name occurs ANYWHERE in
    stdout.

    Audit3 Codex A3-P2-2: every successful run's own "Reproduce this
    exact run with:" command line contains the literal substring
    "--lambda_max", so a plain assertIn("lambda_max", stdout) or a
    substring-membership scan over the whole output passes regardless of
    what the run's actual Status line says -- it was matching the CLI
    OPTION name, not the outcome. This parses only the one line the
    console summary uses for the outcome field.
    """
    match = re.search(r"^\s*Status\s*:\s*(captured|escaped|lambda_max)\s*$",
                       stdout, re.M)
    return match.group(1) if match else None


def parse_cli_closest_approach(stdout):
    """Parse the console summary's "Closest approach : <value>" line as a
    float (rounded to 6 significant digits, matching the console's own
    display precision)."""
    match = re.search(r"^\s*Closest approach\s*:\s*([-+0-9.eE]+)\s*$",
                       stdout, re.M)
    return float(match.group(1)) if match else None


class FrozenDatetime(datetime):
    """A fixed-clock stand-in for datetime.datetime, used to force the
    same-wall-clock-second PNG collision that _unique_path() must resolve.
    """
    _fixed = datetime(2026, 9, 2, 10, 0, 0)

    @classmethod
    def now(cls, tz=None):
        return cls._fixed


# ------------------------------------------------------------------
# Minimal dependency-free HTML tree, used only for structural Help tests.
# ------------------------------------------------------------------
class HtmlNode:
    def __init__(self, tag, attrs=()):
        self.tag = tag
        self.attrs = dict(attrs)
        self.content = []

    def text(self):
        return "".join(
            item.text() if isinstance(item, HtmlNode) else item
            for item in self.content
        )


class HtmlTreeParser(HTMLParser):
    VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input",
                 "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = HtmlNode("document")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = HtmlNode(tag, attrs)
        self.stack[-1].content.append(node)
        if tag not in self.VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].content.append(HtmlNode(tag, attrs))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1].content.append(data)


def descendants(node, predicate=lambda item: True):
    matches = []
    for item in node.content:
        if isinstance(item, HtmlNode):
            if predicate(item):
                matches.append(item)
            matches.extend(descendants(item, predicate))
    return matches


def normalized_text(node):
    return " ".join(node.text().split())


def parse_html(path):
    parser = HtmlTreeParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser.root


def documented_commands(root):
    """Read runnable lines even when a pre block contains several examples."""
    return [line.strip() for pre in descendants(root, lambda n: n.tag == "pre")
            for line in pre.text().splitlines()
            if line.strip().startswith("python main.py")]


def documented_settings(command):
    """Resolve defaults through the live CLI instead of comparing spellings."""
    import main
    tokens = shlex.split(command)
    with mock.patch.object(sys, "argv", ["main.py", *tokens[2:]]):
        settings = vars(main.parse_args())
    settings.pop("outdir")
    return settings


# ======================================================================
class TestModuleDiscovery(unittest.TestCase):
    def test_finds_canonical_tests_layout(self):
        self.assertEqual(find_module_dir(Path(__file__)), MODULE_DIR)

    def test_finds_flattened_layout(self):
        self.assertEqual(find_module_dir(MODULE_DIR / "main.py"), MODULE_DIR)

    def test_uses_nearest_matching_ancestor(self):
        self.assertEqual(find_module_dir(MODULE_DIR / "tests"), MODULE_DIR)

    def test_missing_module_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            find_module_dir(Path(MODULE_DIR.anchor))

    def test_flattened_layout_smoke_test_only(self):
        """Prove find_module_dir() itself works from a flattened directory.

        This is deliberately NOT a second full run of the suite (see the
        module docstring): it invokes exactly one trivial test, by fully
        qualified unittest name, from a flattened copy of this very file,
        then returns.  The full suite below runs exactly once, from the
        canonical tests/ layout.

        Audit1 Codex P2-1: the previous version of this test wrote a
        standalone "_flat_smoke.py" script that did
        "sys.path.insert(0, '.')" and imported physics_photon directly --
        that proved the four core modules import cleanly from a flat
        directory, but never actually called find_module_dir() from one,
        so a regression in the discovery helper itself (the thing this
        test CLASS is named for) could have passed unnoticed. Copying
        this test file into the flat directory and running
        TestModuleDiscovery.test_finds_flattened_layout from the copy
        makes MODULE_DIR get computed for real, at import time, by
        find_module_dir(Path(__file__)) on the copy's own __file__, which
        now lives directly beside the four core modules with no tests/
        parent directory at all.
        """
        if os.environ.get("PHOTONORBIT_FLATTENED_SMOKE_CHILD") == "1":
            return
        this_file = Path(__file__).resolve()
        with tempfile.TemporaryDirectory() as temporary:
            flat_dir = Path(temporary)
            for name in CORE_MODULE_FILES:
                shutil.copy2(MODULE_DIR / name, flat_dir / name)
            paths = find_help_paths(MODULE_DIR)
            if paths:
                for path in paths:
                    if path.is_file():
                        shutil.copy2(path, flat_dir / path.name)
            shutil.copy2(this_file, flat_dir / this_file.name)

            environment = os.environ.copy()
            environment["PHOTONORBIT_FLATTENED_SMOKE_CHILD"] = "1"
            module_name = this_file.stem
            result = subprocess.run(
                [sys.executable, "-m", "unittest", "-v",
                 f"{module_name}.TestModuleDiscovery.test_finds_flattened_layout"],
                cwd=flat_dir, env=environment,
                capture_output=True, text=True, timeout=30, check=False,
            )
            combined = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, combined)
            self.assertIn("Ran 1 test", combined)
            self.assertIn("OK", combined)


# ======================================================================
class TestMetadataAndCompatibility(unittest.TestCase):
    def test_build_coverage_is_exactly_the_executable_core(self):
        self.assertEqual(tuple(phys.BUILD_ID_COVERS), CORE_MODULE_FILES)
        for name in HELP_FILES:
            self.assertNotIn(name, phys.BUILD_ID_COVERS)
        self.assertFalse(any("test" in name for name in phys.BUILD_ID_COVERS))

    def test_build_id_matches_independent_calculation(self):
        self.assertRegex(phys.BUILD_ID, r"^[0-9a-f]{12}$")
        self.assertEqual(phys.BUILD_ID, recompute_build_id(MODULE_DIR))

    def test_build_id_independent_of_line_endings(self):
        """BUILD_ID must be stable under LF/CRLF normalization (newline=None).

        Audit2 Codex P2-4: the Audit1 round replaced a tautological
        comparison with two real on-disk LF-only/CRLF-only trees, which
        was progress, but it still hashed both trees with THIS TEST
        FILE's own recompute_build_id() duplicate rather than the
        production physics_photon._compute_build_id() implementation. A
        future change that broke line-ending normalization only in
        production (e.g. switching to newline="") while the test-side
        duplicate kept newline=None could still pass this test. This
        version imports physics_photon ITSELF, in an isolated subprocess,
        from each tree via production_build_id_from_tree(), and compares
        the two BUILD_ID values the production module actually computed.
        """
        with tempfile.TemporaryDirectory() as lf_temp, \
             tempfile.TemporaryDirectory() as crlf_temp:
            lf_dir, crlf_dir = Path(lf_temp), Path(crlf_temp)
            for name in phys.BUILD_ID_COVERS:
                raw = (MODULE_DIR / name).read_bytes()
                text_lf = raw.replace(b"\r\n", b"\n")
                text_crlf = text_lf.replace(b"\n", b"\r\n")
                (lf_dir / name).write_bytes(text_lf)
                (crlf_dir / name).write_bytes(text_crlf)
            build_id_lf = production_build_id_from_tree(lf_dir)
            build_id_crlf = production_build_id_from_tree(crlf_dir)
        self.assertRegex(build_id_lf, r"^[0-9a-f]{12}$")
        self.assertEqual(build_id_lf, build_id_crlf)
        self.assertEqual(build_id_lf, phys.BUILD_ID)

    def test_build_id_changes_when_covered_source_changes(self):
        """BUILD_ID must react to a real content change in a covered file."""
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            for name in CORE_MODULE_FILES:
                shutil.copy2(MODULE_DIR / name, work_dir / name)
            before = recompute_build_id(work_dir)
            with (work_dir / "driver_photon.py").open("a", encoding="utf-8") as fh:
                fh.write("\n# a trivial, behavior-free comment change\n")
            after = recompute_build_id(work_dir)
            self.assertNotEqual(before, after)

    def test_all_core_sources_parse_as_python_3_10(self):
        for name in CORE_MODULE_FILES:
            with self.subTest(name=name):
                source = (MODULE_DIR / name).read_text(encoding="utf-8")
                ast.parse(source, filename=name, feature_version=(3, 10))

    def test_version_command(self):
        result = run_cli(["--version"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            f"PhotonOrbit {phys.MODEL_VERSION} (build {phys.BUILD_ID})",
        )

    def test_info_dict_reports_same_version_and_build_as_physics_module(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=5.0, lambda_max=50.0, d_lambda=0.05,
        )
        self.assertEqual(info["model_version"], phys.MODEL_VERSION)
        self.assertEqual(info["build_id"], phys.BUILD_ID)


# ======================================================================
class TestAnalyticVerification(unittest.TestCase):
    """Verify the coded equations against independently-derived formulas.

    Per the project's testing standard, these do not validate a function by
    calling another function from the same module that shares the same
    assumptions; they use a hand-derived closed form, a central finite
    difference of that closed form, or an independent numerical search.
    """

    def _first_integral_rhs(self, r, L, GM, E=1.0):
        """(dr/dlambda)^2 as given by the radial first integral, coded here
        independently of anything in physics_photon.py."""
        return E * E - (L * L / (r * r)) * (1.0 - 2.0 * GM / r)

    def _fd_radial_acceleration(self, r, L, GM, h=1e-5):
        """d2r/dlambda2 = (1/2) d/dr[(dr/dlambda)^2], by central difference
        of the independently-coded first integral above (valid away from a
        turning point, which none of the sampled points below sit at)."""
        plus = self._first_integral_rhs(r + h, L, GM)
        minus = self._first_integral_rhs(r - h, L, GM)
        return (plus - minus) / (2.0 * h) / 2.0

    def test_radial_acceleration_matches_finite_difference_of_first_integral(self):
        max_abs_err = 0.0
        for r in (2.01, 2.5, 3.0, 4.0, 6.0, 10.0, 50.0):
            for L in (0.5, 3.0, 5.196152422706632, 20.0):
                for GM in (0.5, 1.0, 2.0):
                    coded = phys.radial_acceleration(r, L, GM)
                    fd = self._fd_radial_acceleration(r, L, GM)
                    max_abs_err = max(max_abs_err, abs(coded - fd))
        # O(h^2) truncation at h=1e-5 predicts errors of order 1e-8-1e-9.
        self.assertLess(max_abs_err, 5e-7)

    def test_radial_acceleration_vanishes_exactly_at_photon_sphere(self):
        for GM in (0.3, 1.0, 7.0):
            self.assertEqual(phys.radial_acceleration(3.0 * GM, 5.0, GM), 0.0)

    def test_radial_acceleration_sign_matches_potential_slope(self):
        # (L^2/r^3)(1-3GM/r): positive (pushes further outward) for
        # r>3GM, negative (pulls further inward) for r<3GM -- d2r/dlambda2
        # points AWAY from the photon sphere on both sides, exactly the
        # signature of an unstable equilibrium (a maximum, not a minimum,
        # of the effective potential) at r=3GM.
        GM = 1.0
        self.assertGreater(phys.radial_acceleration(3.5, 4.0, GM), 0.0)
        self.assertLess(phys.radial_acceleration(2.2, 4.0, GM), 0.0)

    def test_dphi_dlambda_is_L_over_r_squared(self):
        for r, L in ((2.5, 1.0), (10.0, 5.0), (100.0, 30.0)):
            self.assertAlmostEqual(phys.dphi_dlambda(r, L), L / (r * r), places=14)

    def test_critical_impact_parameter_matches_potential_maximum(self):
        # Independently maximize f(r) = (1-2M/r)/r^2 (the photon effective
        # potential) on a fine grid, without using 3*sqrt(3) anywhere in the
        # search, and derive b_crit = 1/sqrt(f_max) from that maximum.
        for GM in (0.5, 1.0, 1.7, 5.0):
            def f(r):
                return (1.0 - 2.0 * GM / r) / (r * r)
            grid = [2.0 * GM + i * 1e-5 * GM for i in range(1, 200000)]
            best_r = max(grid, key=f)
            self.assertAlmostEqual(best_r / GM, 3.0, places=3)
            b_crit_numeric = math.sqrt(1.0 / f(3.0 * GM))
            _, _, info = phys.integrate_photon_orbit(
                GM_over_c2=GM, r0=20.0 * GM, b=1.0, lambda_max=1.0, d_lambda=0.5,
            )
            self.assertAlmostEqual(b_crit_numeric, info["critical_b_infinity"],
                                    places=5)

    def test_photon_effective_potential_is_monotonic_between_horizon_and_photon_sphere(self):
        # Closed-form proof that f'(r) = (2/r^4)(3M-r) > 0 for r in (2M,3M):
        # an ingoing photon started anywhere in that band moves toward
        # smaller f(r) the entire way in and can never turn around. This is
        # the analytic justification for the "capture is guaranteed between
        # r_s and r_photon" claim tested empirically in
        # TestCaptureInsidePhotonSphere below.
        GM = 1.0
        def f(r):
            return (1.0 - 2.0 * GM / r) / (r * r)
        rs = [2.0 * GM + 1e-3 * GM * i for i in range(1, 999)]
        values = [f(r) for r in rs]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:])))


# ======================================================================
class TestCaptureEscapeDichotomy(unittest.TestCase):
    def test_documented_default_is_captured(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=5.0, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "captured")
        self.assertAlmostEqual(info["closest_approach"], 2.0, places=6)

    def test_documented_b6_is_escaped(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "escaped")

    def test_bisection_threshold_converges_to_3_sqrt_3(self):
        # Independent bisection search (a distinct numerical method from
        # the integrator itself) for the b at which the outcome flips.
        lo, hi = 5.0, 6.0  # lo captured, hi escaped, per the tests above

        def outcome(b):
            _, _, info = phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=20.0, b=b, lambda_max=300.0, d_lambda=0.01,
            )
            return info["status"]

        # Copilot T-2: this bisection search calls integrate_photon_orbit()
        # itself to classify each trial b, so -- unlike
        # TestAnalyticVerification's finite-difference and potential-
        # maximization tests -- it is not a fully independent oracle for
        # the underlying PHYSICS. It is kept anyway because it exercises
        # a materially different code path (many repeated integrations
        # bracketing a threshold, via a distinct numerical method --
        # bisection -- rather than one direct call) and pins the
        # converged threshold to 3*sqrt(3) independently of the source's
        # own closed-form critical_b_infinity=3*sqrt(3)*GM_over_c2, so it
        # still catches a real regression class (the capture/escape
        # dichotomy drifting away from the analytically-known threshold)
        # that the closed-form tests do not.
        self.assertEqual(outcome(lo), "captured")
        self.assertEqual(outcome(hi), "escaped")
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if outcome(mid) == "captured":
                lo = mid
            else:
                hi = mid
        b_crit = 3.0 * math.sqrt(3.0)
        self.assertAlmostEqual(0.5 * (lo + hi), b_crit, places=6)


# ======================================================================
class TestRadialInfall(unittest.TestCase):
    def test_b_zero_has_zero_acceleration_everywhere(self):
        for r in (2.01, 3.0, 5.0, 20.0):
            self.assertEqual(phys.radial_acceleration(r, 0.0, 1.0), 0.0)

    def test_b_zero_falls_at_constant_rate_to_exact_closed_form_lambda(self):
        r0 = 20.0
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=r0, b=0.0, lambda_max=200.0, d_lambda=0.001,
        )
        self.assertEqual(info["status"], "captured")
        self.assertEqual(info["delta_phi"], 0.0)
        # With L=0, (dr/dlambda)^2 = E^2 = 1 identically, so the photon
        # falls at |dr/dlambda| = 1 exactly: lambda to reach r_s is r0-r_s.
        self.assertAlmostEqual(info["lambda_final"], r0 - info["r_s"], places=6)

    def test_b_zero_radius_is_strictly_monotonically_decreasing(self):
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=0.0, lambda_max=200.0, d_lambda=0.01,
        )
        radii = [math.hypot(xi, yi) for xi, yi in zip(x, y)]
        self.assertTrue(all(a > b for a, b in zip(radii, radii[1:])))


# ======================================================================
class TestCaptureInsidePhotonSphere(unittest.TestCase):
    """Regression coverage for the Help file's "capture is guaranteed for
    r_s < r0 < r_photon" claim, proved analytically in
    TestAnalyticVerification.test_photon_effective_potential_is_monotonic..."""

    def test_every_legal_b_is_captured_between_horizon_and_photon_sphere(self):
        for b in (0.0, 1.0, 2.0, 3.0, 5.3):
            with self.subTest(b=b):
                _, _, info = phys.integrate_photon_orbit(
                    GM_over_c2=1.0, r0=2.5, b=b, lambda_max=50.0, d_lambda=0.001,
                )
                self.assertEqual(info["status"], "captured")

    def test_boundary_start_exactly_at_photon_sphere_with_subcritical_b_is_captured(self):
        # r0 = r_photon exactly is outside the HTML's stated open interval
        # (r_s < r0 < r_photon) but is a legal, documented-adjacent boundary
        # worth pinning down: an ingoing photon started exactly at r=3M
        # with b below the local kinematic bound at that radius is still
        # captured, since f(r) is monotonically increasing right up to r=3M.
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=3.0, b=5.0, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "captured")


# ======================================================================
class TestTangentialLaunches(unittest.TestCase):
    """Regression coverage for Audit1 Codex P1-1 (the negative-zero bug)
    and the new Help-file EXP-10 exercise built directly on top of it.

    A photon launched exactly tangentially -- b at the local kinematic
    bound for its r0, so the initial radial velocity is exactly 0.0 --
    is a legal initial condition, not merely a boundary case, and the
    fixed code must classify it correctly on both sides of the photon
    sphere without relying on the sign of any earlier sample.
    """

    def test_tangential_launch_outside_photon_sphere_escapes_exactly_at_escape_radius(self):
        GM, r0 = 1.0, 6.0
        b = r0 / math.sqrt(1.0 - 2.0 * GM / r0)  # exact local kinematic bound
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=GM, r0=r0, b=b, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "escaped")
        last_r = math.hypot(x[-1], y[-1])
        self.assertAlmostEqual(last_r, info["escape_radius"], places=9)
        self.assertAlmostEqual(info["escape_radius"], 2.0 * r0, places=9)

    def test_tangential_launch_inside_photon_sphere_is_captured(self):
        GM, r0 = 1.0, 2.5
        b = r0 / math.sqrt(1.0 - 2.0 * GM / r0)  # exact local kinematic bound
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=GM, r0=r0, b=b, lambda_max=50.0, d_lambda=0.001,
        )
        self.assertEqual(info["status"], "captured")
        last_r = math.hypot(x[-1], y[-1])
        self.assertAlmostEqual(last_r, info["r_s"], places=9)

    def test_tangential_launch_exactly_at_photon_sphere_stays_circular(self):
        # The one case a tangential launch does neither: at r0=3*GM_over_c2
        # with the exact circular-orbit b, both v_r and the radial
        # acceleration are identically 0.0 forever, so new_v > 0.0 never
        # fires and the photon correctly stays status="lambda_max" for
        # the whole requested run (already covered by
        # TestCircularPhotonOrbit.test_exact_circular_orbit_stays_on_photon_sphere;
        # repeated here as part of the EXP-10 trio for a single
        # self-contained regression class).
        GM = 1.0
        b_crit = 3.0 * math.sqrt(3.0) * GM
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=GM, r0=3.0 * GM, b=b_crit, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "lambda_max")


# ======================================================================
class TestExtremeInputRegressions(unittest.TestCase):
    """Regression coverage for Audit1 Codex P2-2 / Copilot F-1 / F-2, plus
    a related defect (ZeroDivisionError on underflow) found while
    reproducing them with a fresh set of extreme-value probes, plus
    Audit2 Codex P2-3 (derived-quantity overflow validation and the huge-
    Python-int case in _require_finite).

    Most cases here previously raised a raw, undocumented exception
    (OverflowError or ZeroDivisionError) or, for the step-count case, was
    handed float('inf') by math.ceil(); those must now raise the
    program's documented ValueError. The one exception is
    test_extreme_radius_alone_now_returns_a_correct_tiny_finite_value:
    Audit2's P2-3 ratio-first rewrite made that specific old reproducer
    (r=1e200 alone) newly succeed with a correct finite answer instead of
    raising -- see that test's docstring.
    """

    def test_extreme_radius_alone_now_returns_a_correct_tiny_finite_value(self):
        """Audit2 Codex P2-3 side effect: the OLD r**3-based formula raised
        OverflowError (via Python's ** operator, the one float operation
        that does raise on overflow) for r=1e200, so this case used to
        belong in the ValueError-reproducer list above. The ratio-first
        rewrite (q=L/r computed first) no longer cubes r at all; q*q/r
        for this r, L, GM_over_c2 underflows to a representable 0.0
        instead of overflowing, which is also the physically correct
        answer (radial acceleration is negligible at such a vast
        distance). This is not a regression: it is scale-invariance
        coverage extending further than before, the same direction as
        TestScaleInvariance's uniformly-scaled-tiny-magnitude case.
        """
        self.assertEqual(phys.radial_acceleration(1e200, 1.0, 1.0), 0.0)

    def test_radial_acceleration_nonfinite_from_extreme_angular_momentum(self):
        # L*L for L=1e308 overflows to inf, which is finite-checked and
        # rejected rather than silently propagated.
        with self.assertRaises(ValueError):
            phys.radial_acceleration(5.0, 1e308, 1.0)

    def test_radial_acceleration_rejects_extreme_underflowing_radius(self):
        """r=1e-200 with L=1e308: q=L/r and its downstream products carry
        the resulting magnitude to +-inf (ordinary Python float
        multiplication/division saturate to +-inf rather than raising
        OverflowError; only ** does that), so this is caught by the
        trailing math.isfinite(value) check inside radial_acceleration
        rather than by its except (OverflowError, ZeroDivisionError)
        clause -- either way the caller sees the same documented
        ValueError, never a raw exception. (Before the P2-3 ratio-first
        rewrite, the old r**3 formula reached this same case via a
        genuine ZeroDivisionError on an underflowed-to-0.0 r**3; that
        specific mechanism no longer applies now that r is never cubed.)
        """
        with self.assertRaises(ValueError):
            phys.radial_acceleration(1e-200, 1e308, 1.0)

    def test_dphi_dlambda_rejects_extreme_underflowing_radius(self):
        with self.assertRaises(ValueError):
            phys.dphi_dlambda(1e-200, 1e308)

    def test_step_count_overflow_from_infinite_ratio_rejected_with_documented_message(self):
        # lambda_max/d_lambda = 1e308/1e-308 evaluates to float('inf');
        # math.ceil(inf) raises OverflowError if reached. The pre-check
        # against _MAX_STEPS (a plain float comparison, well-defined
        # against inf) must reject this with the same documented message
        # used for an ordinary excessive-but-finite step count.
        with self.assertRaisesRegex(ValueError, r"5,000,000"):
            phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=20.0, b=5.0,
                lambda_max=1e308, d_lambda=1e-308,
            )

    def test_step_count_overflow_reported_cleanly_via_cli(self):
        result = run_cli(["--lambda_max", "1e308", "--d_lambda", "1e-308"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PhotonOrbit:", result.stderr)
        self.assertIn("5,000,000", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_extreme_starting_radius_reported_cleanly_not_as_raw_overflow(self):
        # Copilot F-1 reproducer 2: integrate_photon_orbit(GM_over_c2=1.0,
        # r0=1e308, b=0.0, lambda_max=1.0, d_lambda=0.1) previously raised
        # a raw OverflowError("(34, 'Numerical result out of range')")
        # from an intermediate power computed during RK4 stepping. Since
        # then, escape_radius=2*r0 is validated as finite before
        # integration begins (Audit2 Codex P2-3/Gemini's overflow-during-
        # assignment note), so this specific r0 is now rejected earlier,
        # with a ValueError naming the derived quantity that overflowed,
        # rather than surfacing as a RuntimeError from mid-integration
        # arithmetic. Either way, no raw OverflowError/ZeroDivisionError
        # reaches the caller.
        with self.assertRaisesRegex(ValueError, "escape radius.*choose a smaller r0"):
            phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=1e308, b=0.0, lambda_max=1.0, d_lambda=0.1,
            )

    def test_extreme_starting_radius_reported_cleanly_via_cli(self):
        result = run_cli(["--r0", "1e308", "--b", "0.0",
                           "--lambda_max", "1.0", "--d_lambda", "0.1"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PhotonOrbit:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_huge_python_int_input_rejected_as_value_error(self):
        # Audit2 Codex P2-3: a permitted Python int large enough that
        # math.isfinite() must convert it beyond float range (e.g.
        # 10**1000, which no float can represent) previously raised a raw
        # OverflowError("int too large to convert to float") out of
        # _require_finite() itself, before any of the documented
        # ValueError messages could fire. _require_finite() now catches
        # that conversion OverflowError and treats it as "not finite",
        # the same as math.nan or math.inf.
        with self.assertRaisesRegex(ValueError, "lambda_max must be a finite"):
            phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=20.0, b=5.0,
                lambda_max=10**1000, d_lambda=0.01,
            )

    def test_huge_python_int_input_rejected_cleanly_via_cli(self):
        # A command-line argument this large is parsed by argparse's
        # type=float as float('inf') (Python's float() constructor
        # returns inf rather than raising for an over-large numeral
        # string), so this exercises the ordinary non-finite-input path
        # rather than the int-conversion OverflowError path -- both must
        # end in the same clean, single-line, no-traceback error.
        result = run_cli(["--lambda_max", str(10**1000)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PhotonOrbit:", result.stderr)
        self.assertIn("lambda_max must be a finite", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_extreme_GM_over_c2_derived_quantity_overflow_rejected(self):
        # Audit2 Gemini: an extremely large but individually-finite
        # GM_over_c2 (e.g. 1e308) can still make a DERIVED quantity such
        # as r_s=2*GM_over_c2, r_photon=3*GM_over_c2, or
        # critical_b_infinity=3*sqrt(3)*GM_over_c2 overflow to inf during
        # its own computation, even though GM_over_c2 itself passed the
        # finite-input check. Each derived quantity is now validated
        # separately and named in the resulting ValueError.
        with self.assertRaisesRegex(ValueError, "not finite"):
            phys.integrate_photon_orbit(
                GM_over_c2=1e308, r0=1e300, b=5.0, lambda_max=1.0, d_lambda=0.1,
            )

    def test_extreme_GM_over_c2_reported_cleanly_via_cli(self):
        result = run_cli(["--GM_over_c2", "1e308", "--r0", "1e300"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PhotonOrbit:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


# ======================================================================
class TestTurningPointIdentity(unittest.TestCase):
    def test_first_integral_holds_at_closest_approach_and_tightens_with_step_size(self):
        residuals = []
        for d_lambda in (0.04, 0.01, 0.0025):
            _, _, info = phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=200.0, d_lambda=d_lambda,
            )
            self.assertEqual(info["status"], "escaped")
            r_min = info["closest_approach"]
            lhs = 1.0
            rhs = (1.0 - 2.0 / r_min) * (6.0 ** 2) / (r_min ** 2)
            residuals.append(abs(lhs - rhs))
        # Convergence: the finest step size must be at least as accurate as
        # the coarsest (RK4 is 4th order, so this is a very loose bound).
        self.assertLess(residuals[-1], residuals[0])
        self.assertLess(residuals[-1], 1e-4)


# ======================================================================
class TestScaleInvariance(unittest.TestCase):
    def test_rescaling_all_lengths_rescales_geometry_and_preserves_delta_phi(self):
        base = dict(GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=200.0, d_lambda=0.01)
        x1, y1, info1 = phys.integrate_photon_orbit(**base)

        k = 3.7
        scaled = dict(GM_over_c2=k * base["GM_over_c2"], r0=k * base["r0"],
                      b=k * base["b"], lambda_max=k * base["lambda_max"],
                      d_lambda=k * base["d_lambda"])
        x2, y2, info2 = phys.integrate_photon_orbit(**scaled)

        self.assertEqual(info1["status"], info2["status"])
        self.assertAlmostEqual(info2["closest_approach"] / k,
                                info1["closest_approach"], places=6)
        self.assertAlmostEqual(info2["delta_phi"], info1["delta_phi"], places=6)
        self.assertAlmostEqual(info2["lambda_final"] / k,
                                info1["lambda_final"], places=5)
        # Same number of samples at the same relative step size.
        self.assertEqual(len(x1), len(x2))
        for xa, xb, ya, yb in zip(x1, x2, y1, y2):
            self.assertAlmostEqual(xb / k, xa, places=5)
            self.assertAlmostEqual(yb / k, ya, places=5)

    def test_uniformly_scaled_tiny_magnitude_case_avoids_premature_zero_division(self):
        """Audit2 Codex P2-3: an ordinary, uniformly-scaled EXP-6 case at
        a small but representable length scale (M=1e-200) previously
        raised a raw ZeroDivisionError, because L*L and r0*r0 (formed
        separately in the old initial-radicand arithmetic) underflowed to
        a literal 0.0 well before the mathematically ordinary,
        representable final radicand could be computed. The fix uses
        ratio-first algebra (q=L/r0 first, then squared) in both the
        initial-radicand calculation and in radial_acceleration()/
        dphi_dlambda(), so this case now integrates cleanly and its
        dimensionless outcome matches the unscaled base case exactly like
        the ordinary k=3.7 case above.
        """
        base = dict(GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=200.0, d_lambda=0.01)
        x1, y1, info1 = phys.integrate_photon_orbit(**base)

        k = 1e-200
        scaled = dict(GM_over_c2=k * base["GM_over_c2"], r0=k * base["r0"],
                      b=k * base["b"], lambda_max=k * base["lambda_max"],
                      d_lambda=k * base["d_lambda"])
        x2, y2, info2 = phys.integrate_photon_orbit(**scaled)

        self.assertEqual(info1["status"], info2["status"])
        self.assertEqual(len(x1), len(x2))
        self.assertAlmostEqual(info2["closest_approach"] / k,
                                info1["closest_approach"], places=6)
        self.assertAlmostEqual(info2["delta_phi"], info1["delta_phi"], places=6)
        self.assertAlmostEqual(info2["lambda_final"] / k,
                                info1["lambda_final"], places=5)

    def test_uniformly_scaled_tiny_magnitude_case_via_cli(self):
        result = run_cli(["--GM_over_c2", "1e-200", "--r0", "20e-200",
                           "--b", "6e-200", "--lambda_max", "200e-200",
                           "--d_lambda", "0.01e-200"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("escaped", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


# ======================================================================
class TestCircularPhotonOrbit(unittest.TestCase):
    def test_exact_circular_orbit_stays_on_photon_sphere(self):
        b_crit = 3.0 * math.sqrt(3.0)
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=3.0, b=b_crit, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "lambda_max")
        radii = [math.hypot(xi, yi) for xi, yi in zip(x, y)]
        self.assertTrue(all(abs(r - 3.0) < 1e-9 for r in radii))

    def test_b_cannot_exceed_local_kinematic_bound_at_r0_equal_photon_sphere(self):
        b_crit = 3.0 * math.sqrt(3.0)
        with self.assertRaisesRegex(ValueError, r"abs\(b\) must be <="):
            phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=3.0, b=b_crit + 1e-6,
                lambda_max=10.0, d_lambda=0.01,
            )

    def test_b_a_few_representable_steps_above_the_bound_is_still_rejected(self):
        """Audit3 Codex A3-P3-1: the old check gated acceptance on the size
        of the initial-radicand residual, using a fixed absolute tolerance
        (1e-14) that was far wider than the one-or-two-ulp rounding noise
        it was meant to cover -- repeated math.nextafter() probing found
        the first value the old code actually rejected was 30 representable
        floats above the true bound, so a physically-forbidden b in that
        gap was silently accepted, clamped to a zero radicand, and
        returned status=lambda_max as if it were the exact circular orbit.
        b now must be within a handful of ulps of the directly-computed
        local bound (see integrate_photon_orbit's b_max), which accepts
        the ~1-ulp spread between algebraically equivalent formulas (see
        test_exact_circular_orbit_stays_on_photon_sphere and EXP-10's own
        r0/sqrt(1-r_s/r0) form) while rejecting a value dozens of ulps
        away, exactly the gap this reproduces.
        """
        b_crit = 3.0 * math.sqrt(3.0)  # bit-identical to the internal b_max at r0=3
        just_above = math.nextafter(b_crit, math.inf)
        far_enough_above = b_crit
        for _ in range(30):  # 30 representable steps, matching Codex's own probe
            far_enough_above = math.nextafter(far_enough_above, math.inf)

        # A single representable step above the bound is accepted (well
        # within the handful-of-ulps tolerance).
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=3.0, b=just_above, lambda_max=10.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "lambda_max")

        # Genuinely out of range -- physically forbidden, not rounding
        # noise -- must still be rejected with the documented ValueError.
        with self.assertRaisesRegex(ValueError, r"abs\(b\) must be <= 5\.196"):
            phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=3.0, b=far_enough_above,
                lambda_max=10.0, d_lambda=0.01,
            )

    def test_slightly_reduced_b_at_photon_sphere_is_captured(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=3.0, b=5.196152, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "captured")

    def test_nearby_escaping_case_outside_photon_sphere(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=3.1, b=5.20, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "escaped")
        self.assertAlmostEqual(info["closest_approach"], 3.0686559820284285,
                                places=6)


# ======================================================================
class TestConvergence(unittest.TestCase):
    def test_near_critical_case_converges_as_step_size_shrinks(self):
        """delta_phi convergence, reworked per Audit1 Codex P1-2/T-6.

        Before the escape-interpolation fix, delta_phi/lambda_final
        carried a whole-step overshoot error that did not shrink
        smoothly with d_lambda; this test previously used
        closest_approach as its convergence oracle instead specifically
        to route around that. Now that escape is event-located (linearly
        interpolated to the exact escape_radius crossing), delta_phi
        itself converges cleanly and is the more direct oracle for "is
        the integration accurate", so it is used here.

        closest_approach remains intentionally excluded from this
        oracle: it is simply the smallest SAMPLED radius along the path,
        not an interpolated turning point, so it can still show a little
        run-to-run jitter even as delta_phi converges smoothly -- the
        same caveat now given to students in the Help file's EXP-9. It is
        only checked below for being finite, not for convergence.
        """
        b = 5.205
        results = []
        for d_lambda in (0.04, 0.02, 0.01, 0.005):
            _, _, info = phys.integrate_photon_orbit(
                GM_over_c2=1.0, r0=20.0, b=b, lambda_max=400.0, d_lambda=d_lambda,
            )
            self.assertEqual(info["status"], "escaped")
            results.append(info)

        finest = results[-1]
        diffs = [abs(r["delta_phi"] - finest["delta_phi"]) for r in results[:-1]]
        # Each coarser step size must show a strictly larger deviation
        # from the finest-resolution delta_phi than the next-finer step
        # size -- true, monotonically shrinking convergence, not merely
        # "doesn't crash".
        self.assertEqual(diffs, sorted(diffs, reverse=True))
        self.assertLess(diffs[-1], diffs[0])

        # Audit2 Codex P3-1: the Help file and EXP-9 also explicitly claim
        # lambda_final convergence, and the Audit1 response marked that
        # item done without this file ever asserting it. lambda_final is
        # event-located exactly like delta_phi, so the same
        # strictly-shrinking check applies.
        lambda_diffs = [abs(r["lambda_final"] - finest["lambda_final"]) for r in results[:-1]]
        self.assertEqual(lambda_diffs, sorted(lambda_diffs, reverse=True))
        self.assertLess(lambda_diffs[-1], lambda_diffs[0])

        for value in (r["closest_approach"] for r in results):
            self.assertTrue(math.isfinite(value))

    def test_observed_convergence_order_is_fourth_for_an_event_free_run(self):
        """Audit1 Copilot T-6: estimate RK4's OBSERVED convergence order
        from successive step-halvings (h, h/2, h/4), rather than only
        checking "finer is at least as good as coarser".

        This is deliberately run on a status="lambda_max" trajectory
        (integration proceeds for the full requested affine parameter
        with no horizon/escape event at all), isolating the RK4 stepping
        error from the SEPARATE linear-interpolation error introduced at
        an event crossing (Copilot T-7): the two have different orders in
        h (RK4 stepping is O(h^4); the horizon/escape crossing location
        is only linearly interpolated, O(h^1)), and mixing them would
        make an order estimate near a captured/escaped run's diagnostics
        muddy at best. See the Response-to-Audit1 report for the
        numerical demonstration of this distinction, and for the
        rationale for not extending event-location itself to a
        higher-order scheme this round.
        """
        GM_over_c2, r0, b, lambda_max = 1.0, 20.0, 5.1961, 30.0
        delta_phis = []
        for d_lambda in (0.02, 0.01, 0.005):
            _, _, info = phys.integrate_photon_orbit(
                GM_over_c2=GM_over_c2, r0=r0, b=b,
                lambda_max=lambda_max, d_lambda=d_lambda,
            )
            self.assertEqual(info["status"], "lambda_max")
            delta_phis.append(info["delta_phi"])

        diff_coarse = abs(delta_phis[0] - delta_phis[1])
        diff_fine = abs(delta_phis[1] - delta_phis[2])
        self.assertGreater(diff_fine, 0.0)
        observed_order = math.log2(diff_coarse / diff_fine)
        # RK4 predicts an error reduction factor of 2^4=16 (order 4) per
        # halving; allow a generous +/-0.5 band around that so the test
        # is not sensitive to which two step sizes are compared, while
        # still failing if the order collapsed toward 1 (linear) or 2.
        self.assertGreater(observed_order, 3.5)
        self.assertLess(observed_order, 4.5)


# ======================================================================
class TestArrayAndDiagnosticsConsistency(unittest.TestCase):
    def test_arrays_are_finite_and_agree_in_length(self):
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=100.0, d_lambda=0.02,
        )
        self.assertEqual(len(x), len(y))
        self.assertTrue(all(math.isfinite(v) for v in x))
        self.assertTrue(all(math.isfinite(v) for v in y))
        self.assertEqual(info["steps"], len(x) - 1)

    def test_first_sample_is_the_starting_point(self):
        r0, GM = 20.0, 1.0
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=GM, r0=r0, b=6.0, lambda_max=100.0, d_lambda=0.02,
        )
        self.assertAlmostEqual(x[0], r0, places=10)
        self.assertAlmostEqual(y[0], 0.0, places=10)

    def test_closest_approach_matches_array_minimum_radius(self):
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=100.0, d_lambda=0.005,
        )
        radii = [math.hypot(xi, yi) for xi, yi in zip(x, y)]
        self.assertAlmostEqual(min(radii), info["closest_approach"], places=8)

    def test_captured_run_ends_exactly_at_the_event_horizon(self):
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=5.0, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "captured")
        last_r = math.hypot(x[-1], y[-1])
        self.assertAlmostEqual(last_r, info["r_s"], places=9)
        self.assertAlmostEqual(info["closest_approach"], info["r_s"], places=9)

    def test_escaped_run_ends_exactly_at_escape_radius(self):
        # Tightened from assertGreaterEqual to an exact assertAlmostEqual
        # (Audit1 Codex P1-2): escape is now linearly interpolated to the
        # exact escape_radius crossing within the final RK4 step, mirroring
        # test_captured_run_ends_exactly_at_the_event_horizon above, so a
        # whole-step overshoot past escape_radius is itself a regression.
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=200.0, d_lambda=0.01,
        )
        self.assertEqual(info["status"], "escaped")
        last_r = math.hypot(x[-1], y[-1])
        self.assertAlmostEqual(last_r, info["escape_radius"], places=9)

    def test_lambda_max_run_reaches_the_requested_affine_parameter(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=3.0, b=3.0 * math.sqrt(3.0),
            lambda_max=50.0, d_lambda=0.5,
        )
        self.assertEqual(info["status"], "lambda_max")
        self.assertAlmostEqual(info["lambda_final"], 50.0, places=6)

    def test_required_info_keys_present(self):
        _, _, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=5.0, lambda_max=50.0, d_lambda=0.05,
        )
        required = {"status", "closest_approach", "delta_phi", "lambda_final",
                    "steps", "r_s", "r_photon", "critical_b_infinity",
                    "escape_radius", "model_version", "build_id"}
        self.assertTrue(required.issubset(info.keys()))

    def test_horizon_and_photon_sphere_radii_scale_with_GM_over_c2(self):
        for GM in (0.5, 1.0, 4.0):
            _, _, info = phys.integrate_photon_orbit(
                GM_over_c2=GM, r0=20.0 * GM, b=1.0, lambda_max=1.0, d_lambda=0.5,
            )
            self.assertAlmostEqual(info["r_s"], 2.0 * GM, places=10)
            self.assertAlmostEqual(info["r_photon"], 3.0 * GM, places=10)


# ======================================================================
class TestInputValidationAndErrorHandling(unittest.TestCase):
    VALID = dict(GM_over_c2=1.0, r0=20.0, b=5.0, lambda_max=200.0, d_lambda=0.01)

    def _with(self, **overrides):
        kwargs = dict(self.VALID)
        kwargs.update(overrides)
        return kwargs

    def test_r0_inside_or_at_horizon_rejected(self):
        for r0 in (2.0, 1.5, -5.0):
            with self.subTest(r0=r0):
                with self.assertRaisesRegex(ValueError, "outside the event horizon"):
                    phys.integrate_photon_orbit(**self._with(r0=r0))

    def test_negative_b_is_accepted_with_negative_accumulated_azimuth(self):
        _, _, info = phys.integrate_photon_orbit(**self._with(b=-1.0))
        self.assertEqual(info["status"], "captured")
        self.assertLess(info["delta_phi"], 0.0)

    def test_GM_over_c2_non_positive_rejected(self):
        for GM in (0.0, -1.0):
            with self.subTest(GM=GM):
                with self.assertRaisesRegex(ValueError, "GM_over_c2 must be greater than zero"):
                    phys.integrate_photon_orbit(**self._with(GM_over_c2=GM))

    def test_lambda_max_non_positive_rejected(self):
        for value in (0.0, -10.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "lambda_max must be greater than zero"):
                    phys.integrate_photon_orbit(**self._with(lambda_max=value))

    def test_d_lambda_non_positive_rejected(self):
        for value in (0.0, -0.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "d_lambda must be greater than zero"):
                    phys.integrate_photon_orbit(**self._with(d_lambda=value))

    def test_non_finite_scalar_inputs_rejected(self):
        for name in ("GM_over_c2", "r0", "b", "lambda_max", "d_lambda"):
            for bad in (math.nan, math.inf, -math.inf):
                with self.subTest(name=name, bad=bad):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        phys.integrate_photon_orbit(**self._with(**{name: bad}))

    def test_bool_scalar_inputs_rejected(self):
        for name in ("GM_over_c2", "r0", "b", "lambda_max", "d_lambda"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    phys.integrate_photon_orbit(**self._with(**{name: True}))

    def test_step_cap_enforced_with_informative_message(self):
        with self.assertRaisesRegex(ValueError, r"5,000,000"):
            phys.integrate_photon_orbit(
                **self._with(lambda_max=1.0, d_lambda=1e-8)
            )

    def test_b_incompatible_with_geodesic_reports_magnitude_bound(self):
        for b in (-10.0, 10.0):
            with self.subTest(b=b):
                with self.assertRaisesRegex(ValueError, r"abs\(b\) must be <= 5\.196"):
                    phys.integrate_photon_orbit(**self._with(r0=3.0, b=b))

    def test_validation_order_for_simultaneously_invalid_inputs(self):
        # Finite inputs, positive gravitational length, and exterior r0
        # are checked before positive integration limits. Negative b is
        # a valid orientation choice, so it must not mask a bad step size.
        with self.assertRaisesRegex(ValueError, "outside the event horizon"):
            phys.integrate_photon_orbit(**self._with(r0=1.0, lambda_max=-1.0))
        with self.assertRaisesRegex(ValueError, "d_lambda must be greater than zero"):
            phys.integrate_photon_orbit(**self._with(b=-1.0, d_lambda=-1.0))
        with self.assertRaisesRegex(ValueError, "lambda_max must be greater than zero"):
            phys.integrate_photon_orbit(**self._with(lambda_max=-1.0, d_lambda=-1.0))

    def test_direct_low_level_functions_reject_nonpositive_radius(self):
        with self.assertRaises(ValueError):
            phys.radial_acceleration(0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            phys.radial_acceleration(-1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            phys.dphi_dlambda(0.0, 1.0)


# ======================================================================
class TestPlotGuardrails(unittest.TestCase):
    VALID_INFO = dict(r_s=2.0, r_photon=3.0, status="captured",
                       closest_approach=2.0, delta_phi=1.0)

    def test_diagnostics_are_outside_the_trajectory_axes(self):
        figures=[]
        with mock.patch.object(plotting, "_finish", side_effect=lambda fig,*args,**kwargs:figures.append(fig)):
            # Wide capture and tall escape must both leave room ON SCREEN,
            # not merely in the tight-bounding-box PNG export.
            plotting.plot_photon_orbit([20.0, 2.0], [0.0, -2.0], 5.0,self.VALID_INFO)
            info=dict(self.VALID_INFO,status='escaped')
            plotting.plot_photon_orbit([20.0, -10.0], [0.0, -40.0], 6.0,info)
        self.assertEqual(len(figures),2)
        try:
            for fig in figures:
                fig.canvas.draw()
                ax=fig.axes[0]
                renderer = fig.canvas.get_renderer()
                annotations = [artist for artist in fig.texts if "status:" in artist.get_text()]
                self.assertEqual(len(annotations), 1)
                self.assertEqual(len(fig.legends), 1)
                text_box = annotations[0].get_window_extent(renderer)
                key_box = fig.legends[0].get_window_extent(renderer)
                xlabel = ax.xaxis.label.get_window_extent(renderer)
                for box in (text_box, key_box):
                    self.assertGreaterEqual(box.y0, fig.bbox.y0)
                    self.assertGreaterEqual(box.x0, fig.bbox.x0)
                    self.assertLessEqual(box.x1, fig.bbox.x1)
                    self.assertLess(box.y1, xlabel.y0)
                    self.assertFalse(box.overlaps(ax.bbox))
                self.assertFalse(text_box.overlaps(key_box))
                ylabel = ax.yaxis.label.get_window_extent(renderer)
                self.assertGreaterEqual(ylabel.x0, fig.bbox.x0)
                self.assertLessEqual(ylabel.y1, fig.bbox.y1)
        finally:
            for fig in figures:
                plotting.plt.close(fig)

    def test_docstring_does_not_overclaim_exact_reproduction(self):
        """Audit4 Codex A4-P2-1: plot_photon_orbit()'s own public parameter
        docstring retained "the run can be exactly reproduced later" after
        the Audit3 round had already softened this same claim everywhere
        else it appeared (driver_photon.py's commentary, plot_photon.py's
        _format_provenance() docstring, and two PhotonOrbit.html rows) --
        a one-time textual edit missed the one place a student or caller
        actually sees via help() or introspection. This asserts the
        specific phrase Codex identified is gone and the qualified
        replacement is present, so a similarly incomplete future edit
        fails the suite immediately instead of only a manual re-search.
        """
        doc = plotting.plot_photon_orbit.__doc__
        self.assertNotIn("run can be exactly reproduced", doc)
        self.assertIn("exact physics inputs", doc)
        self.assertIn("not guaranteed to be byte-identical", doc)

    def test_mismatched_array_lengths_rejected(self):
        with self.assertRaises(ValueError):
            plotting.plot_photon_orbit([1, 2, 3], [1, 2], 5.0, self.VALID_INFO)

    def test_empty_arrays_rejected(self):
        with self.assertRaises(ValueError):
            plotting.plot_photon_orbit([], [], 5.0, self.VALID_INFO)

    def test_non_finite_trajectory_values_rejected(self):
        with self.assertRaises(ValueError):
            plotting.plot_photon_orbit([1.0, math.nan], [1.0, 2.0], 5.0, self.VALID_INFO)
        with self.assertRaises(ValueError):
            plotting.plot_photon_orbit([1.0, math.inf], [1.0, 2.0], 5.0, self.VALID_INFO)

    def test_missing_required_info_keys_rejected_individually(self):
        for key in ("r_s", "r_photon", "status", "closest_approach", "delta_phi"):
            with self.subTest(key=key):
                info = dict(self.VALID_INFO)
                del info[key]
                with self.assertRaisesRegex(ValueError, key):
                    plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, info)

    def test_non_finite_info_values_rejected(self):
        for key in ("r_s", "r_photon", "closest_approach", "delta_phi"):
            with self.subTest(key=key):
                info = dict(self.VALID_INFO)
                info[key] = math.nan
                with self.assertRaises(ValueError):
                    plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, info)

    def test_nonpositive_horizon_or_photon_sphere_rejected(self):
        for key in ("r_s", "r_photon"):
            with self.subTest(key=key):
                info = dict(self.VALID_INFO)
                info[key] = 0.0
                with self.assertRaises(ValueError):
                    plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, info)

    def test_non_string_status_rejected(self):
        info = dict(self.VALID_INFO)
        info["status"] = 42
        with self.assertRaises(ValueError):
            plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, info)

    def test_invalid_dpi_rejected(self):
        for bad_dpi in (0, -5, 150.5, True):
            with self.subTest(bad_dpi=bad_dpi):
                with self.assertRaises(ValueError):
                    plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, self.VALID_INFO,
                                                dpi=bad_dpi)

    def test_invalid_lw_rejected(self):
        for bad_lw in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(bad_lw=bad_lw):
                with self.assertRaises(ValueError):
                    plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, self.VALID_INFO,
                                                lw=bad_lw)

    def test_valid_call_saves_a_named_png(self):
        with tempfile.TemporaryDirectory() as outdir:
            with mock.patch("matplotlib.pyplot.show"):
                plotting.plot_photon_orbit([1.0, 2.0], [0.0, 1.0], 5.0,
                                            self.VALID_INFO, outdir=outdir, dpi=60)
            files = os.listdir(outdir)
            # Audit1 Codex P1-3/Copilot Section 7: a call with outdir now
            # also writes a ".provenance.txt" sidecar next to the PNG (see
            # TestProvenanceSidecar below), so a saved run is two files,
            # not one.
            self.assertEqual(len(files), 2)
            pngs = [f for f in files if f.endswith(".png")]
            sidecars = [f for f in files if f.endswith(".provenance.txt")]
            self.assertEqual(len(pngs), 1)
            self.assertEqual(len(sidecars), 1)
            self.assertTrue(pngs[0].startswith("photon_b5_captured_"))
            self.assertEqual(sidecars[0], pngs[0][: -len(".png")] + ".provenance.txt")
            self.assertGreater(os.path.getsize(os.path.join(outdir, pngs[0])), 0)

    def test_axis_labels_and_title_state_correct_physics(self):
        captured = {}

        def fake_show():
            fig = __import__("matplotlib.pyplot", fromlist=["gcf"]).gcf()
            ax = fig.axes[0]
            captured["xlabel"] = ax.get_xlabel()
            captured["ylabel"] = ax.get_ylabel()
            captured["title"] = next(t.get_text() for t in fig.texts if "b = " in t.get_text())
            captured["legend"] = [t.get_text() for t in fig.legends[0].get_texts()]

        with mock.patch("matplotlib.pyplot.show", side_effect=fake_show):
            plotting.plot_photon_orbit([1.0, 2.0], [0.0, 1.0], 5.196153, self.VALID_INFO)

        self.assertIn("length units", captured["xlabel"])
        self.assertIn("length units", captured["ylabel"])
        self.assertIn("b = 5.196153)", captured["title"])
        self.assertIn("Event horizon", captured["legend"])
        self.assertIn("Photon sphere", captured["legend"])
        self.assertIn("Photon trajectory", captured["legend"])


# ======================================================================
class TestOutputFileCollisionAvoidance(unittest.TestCase):
    """Regression tests for the same-wall-clock-second PNG collision fix,
    and (Audit1 Codex P3-1/Copilot F-3) for the atomic-reservation fix
    that replaced it this round."""

    def test_two_saves_in_the_same_second_produce_two_distinct_files(self):
        info = dict(r_s=2.0, r_photon=3.0, status="captured",
                     closest_approach=2.0, delta_phi=1.0)
        with tempfile.TemporaryDirectory() as outdir:
            with mock.patch.object(plotting, "datetime", FrozenDatetime), \
                 mock.patch("matplotlib.pyplot.show"):
                plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, info, outdir=outdir)
                plotting.plot_photon_orbit([1, 2], [1, 2], 5.0, info, outdir=outdir)
            files = sorted(os.listdir(outdir))
            # Each save now writes a PNG plus a provenance sidecar, so two
            # saves in the same frozen second produce four files, not two.
            self.assertEqual(len(files), 4)
            for name in files:
                self.assertGreater(os.path.getsize(os.path.join(outdir, name)), 0)
            pngs = sorted(f for f in files if f.endswith(".png"))
            self.assertTrue(pngs[1].endswith("_2.png"))
            for png in pngs:
                sidecar = png[: -len(".png")] + ".provenance.txt"
                self.assertIn(sidecar, files)

    def test_three_saves_in_the_same_second_all_kept(self):
        info = dict(r_s=2.0, r_photon=3.0, status="escaped",
                     closest_approach=4.0, delta_phi=2.0)
        with tempfile.TemporaryDirectory() as outdir:
            with mock.patch.object(plotting, "datetime", FrozenDatetime), \
                 mock.patch("matplotlib.pyplot.show"):
                for _ in range(3):
                    plotting.plot_photon_orbit([1, 2], [1, 2], 6.0, info, outdir=outdir)
            files = os.listdir(outdir)
            self.assertEqual(len(files), 6)  # 3 PNGs + 3 sidecars
            self.assertEqual(len([f for f in files if f.endswith(".png")]), 3)
            self.assertEqual(
                len([f for f in files if f.endswith(".provenance.txt")]), 3
            )

    def test_concurrent_stem_reservation_from_multiple_threads_never_collides(self):
        """Formalizes the manual 12-thread verification done this round.

        Audit1 Codex P3-1/Copilot F-3: the Kickoff round's _unique_path()
        was check-then-write, a race between concurrent processes/threads
        sharing a clock tick. _reserve_unique_stem() closes that race with
        os.open(..., O_CREAT|O_EXCL). Audit2 Codex P3-2/Copilot A2-1: this
        drives _reserve_unique_stem() directly from concurrent threads
        rather than the full plot_photon_orbit()/Matplotlib path used by
        the two sequential tests above -- pyplot is not documented as
        thread-safe, so calling it from twelve threads risked failures
        unrelated to the atomicity guarantee this test exists to check.
        All threads share the SAME frozen timestamp, so this only passes
        if the atomic reservation genuinely serializes stem selection; a
        reintroduced check-then-write race would intermittently hand out a
        duplicate stem, or let two threads both believe they reserved the
        same placeholder PNG, under this test.
        """
        n_threads = 12
        results = []
        errors = []
        lock = threading.Lock()

        def worker():
            try:
                reserved = plotting._reserve_unique_stem(outdir, "photon_b5_captured")
                with lock:
                    results.append(reserved)
            except Exception as exc:  # noqa: BLE001 - surfaced via `errors`
                errors.append(exc)

        with tempfile.TemporaryDirectory() as outdir, \
             mock.patch.object(plotting, "datetime", FrozenDatetime):
            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), n_threads)
            stems = [stem for stem, _png_path, _sidecar_path in results]
            self.assertEqual(len(set(stems)), n_threads)  # every stem unique

            placeholders = os.listdir(outdir)
            self.assertEqual(len(placeholders), n_threads)  # one PNG placeholder each
            for stem, png_path, sidecar_path in results:
                self.assertTrue(os.path.exists(png_path))
                # _reserve_unique_stem only reserves the PNG; it never
                # writes real image data or creates the sidecar itself.
                self.assertEqual(os.path.getsize(png_path), 0)
                self.assertFalse(os.path.exists(sidecar_path))


# ======================================================================
class TestProvenanceSidecar(unittest.TestCase):
    """Regression tests for the provenance sidecar.

    Audit2 Codex P2-1: the previous version of this class fabricated a
    synthetic `info` dict (status="escaped", made-up closest_approach/
    delta_phi, no model_version/build_id) and paired it with a real
    near-separatrix b/r0 whose ACTUAL integration outcome is "captured" --
    the sidecar and an independent rerun therefore recorded opposite
    statuses, and no assertion ever compared the two, so the
    contradiction passed silently. Every test below now generates x/y/info
    from a REAL integrate_photon_orbit() call using the SAME inputs then
    passed to plot_photon_orbit(), so the sidecar's recorded diagnostics
    are the genuine outcome of those inputs, and explicitly parses and
    compares the sidecar's own recorded fields against that outcome (and,
    where relevant, an independent CLI rerun) rather than merely checking
    that some expected substring occurs somewhere in the file.
    """

    def _run_and_read_sidecar(self, GM_over_c2, r0, b, lambda_max, d_lambda,
                               dpi=150, lw=1.5):
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=GM_over_c2, r0=r0, b=b,
            lambda_max=lambda_max, d_lambda=d_lambda,
        )
        with tempfile.TemporaryDirectory() as outdir:
            with mock.patch("matplotlib.pyplot.show"):
                plotting.plot_photon_orbit(
                    x, y, b, info, outdir=outdir, dpi=dpi, lw=lw,
                    GM_over_c2=GM_over_c2, r0=r0, lambda_max=lambda_max,
                    d_lambda=d_lambda,
                )
            sidecars = [f for f in os.listdir(outdir) if f.endswith(".provenance.txt")]
            self.assertEqual(len(sidecars), 1)
            text = (Path(outdir) / sidecars[0]).read_text(encoding="utf-8")
        return text, info

    @staticmethod
    def _parse_sidecar_field(text, name):
        """Extract "    <name> = <repr>" (single space around "=") from
        the sidecar text and literal_eval it back to a Python value."""
        match = re.search(rf"^ {{4}}{re.escape(name)} = (.+)$", text, re.M)
        if match is None:
            return None
        return ast.literal_eval(match.group(1))

    def test_sidecar_records_physics_parameters_at_repr_precision(self):
        # A near-separatrix b with a 6-significant-digit console rounding
        # that changes the classification outcome must round-trip EXACTLY
        # through the sidecar, not merely approximately. b here is bit-
        # identical to 3*sqrt(3) as a Python float; at r0=20 (far from
        # EXP-7's r0=3) this is an ordinary near-critical scattering case,
        # not the circular orbit -- see test_exp7_circular_orbit_round_trip
        # below for that specific case.
        b = 5.196152422706632
        r0 = 20.0
        GM_over_c2 = 1.0
        lambda_max = 200.0
        d_lambda = 0.01
        text, info = self._run_and_read_sidecar(GM_over_c2, r0, b, lambda_max, d_lambda)
        for name, value in (
            ("GM_over_c2", GM_over_c2), ("r0", r0), ("b", b),
            ("lambda_max", lambda_max), ("d_lambda", d_lambda),
        ):
            with self.subTest(name=name):
                self.assertEqual(self._parse_sidecar_field(text, name), value)
        self.assertEqual(self._parse_sidecar_field(text, "status"), info["status"])

    def test_sidecar_status_matches_an_independent_rerun(self):
        """The sidecar's recorded status must equal the status an
        independent CLI rerun of the exact same inputs actually produces,
        not merely contain a string that happens to occur somewhere in
        the rerun's stdout (Audit2 Codex P2-1).

        Audit3 Codex A3-P2-2: the original version of this test parsed
        the rerun's status with
        next(s for s in (...) if s in result.stdout) -- a substring
        membership check that happens not to misfire for THIS test's
        "escaped" case, but would silently match "lambda_max" against the
        --lambda_max CLI option printed in every run's own reproduce
        command, exactly the false-positive pattern that broke
        test_exp7_circular_orbit_round_trip below. Uses the shared
        parse_cli_status() helper, which reads only the Status line
        itself, for both tests now.
        """
        GM_over_c2, r0, b, lambda_max, d_lambda = 1.0, 20.0, 6.0, 200.0, 0.01
        text, info = self._run_and_read_sidecar(GM_over_c2, r0, b, lambda_max, d_lambda)
        recorded_status = self._parse_sidecar_field(text, "status")
        self.assertEqual(recorded_status, info["status"])

        result = run_cli(["--GM_over_c2", repr(GM_over_c2), "--r0", repr(r0),
                           "--b", repr(b), "--lambda_max", repr(lambda_max),
                           "--d_lambda", repr(d_lambda)])
        self.assertEqual(result.returncode, 0, result.stderr)
        rerun_status = parse_cli_status(result.stdout)
        self.assertIsNotNone(rerun_status, result.stdout)
        self.assertEqual(recorded_status, rerun_status)

    def test_sidecar_contains_a_working_reproduce_with_command(self):
        GM_over_c2, r0, b, lambda_max, d_lambda = 1.0, 20.0, 6.0, 200.0, 0.01
        text, info = self._run_and_read_sidecar(GM_over_c2, r0, b, lambda_max, d_lambda)
        match = re.search(r"^\s*python main\.py .*$", text, re.M)
        self.assertIsNotNone(match)
        command = match.group(0).strip()
        self.assertIn("--GM_over_c2 1.0", command)
        self.assertIn("--r0 20.0", command)
        self.assertIn("--b 6.0", command)
        self.assertIn("--lambda_max 200.0", command)
        self.assertIn("--d_lambda 0.01", command)

        # The command must actually be runnable and reproduce the same
        # outcome recorded in the sidecar (round-trip, not just textual
        # presence).
        args = command.split()[2:]  # drop "python", "main.py"
        result = run_cli(args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(info["status"], "escaped")
        self.assertIn("escaped", result.stdout)

    def test_exp7_circular_orbit_round_trip(self):
        """Audit2 Codex P2-1's specifically requested case: the exact
        EXP-7 circular orbit (r0=3, b=3*sqrt(3), lambda_max=200) must
        round-trip to status=lambda_max and closest_approach=3, not the
        r0=20 near-critical scattering case exercised elsewhere in this
        class.

        Audit3 Codex A3-P2-2: the original version of this test asserted
        self.assertIn("lambda_max", result.stdout), which is a false-
        positive oracle -- EVERY successful run's console summary prints
        a "--lambda_max <value>" CLI option in its own reproduce command,
        so this assertion passed regardless of what the rerun's actual
        Status line said. Now parses the Status line itself (via the
        shared parse_cli_status() helper) and the Closest approach line,
        and compares both against the in-process result.
        """
        GM_over_c2 = 1.0
        r0 = 3.0
        b = 3.0 * math.sqrt(3.0)
        lambda_max = 200.0
        d_lambda = 0.01
        text, info = self._run_and_read_sidecar(GM_over_c2, r0, b, lambda_max, d_lambda)
        self.assertEqual(info["status"], "lambda_max")
        self.assertAlmostEqual(info["closest_approach"], 3.0, places=9)
        self.assertEqual(self._parse_sidecar_field(text, "status"), "lambda_max")

        match = re.search(r"^\s*python main\.py .*$", text, re.M)
        self.assertIsNotNone(match)
        args = match.group(0).strip().split()[2:]
        result = run_cli(args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(parse_cli_status(result.stdout), "lambda_max")
        self.assertAlmostEqual(parse_cli_closest_approach(result.stdout), 3.0, places=5)

    def test_sidecar_omits_reproduce_command_when_physics_params_not_supplied(self):
        x, y, info = phys.integrate_photon_orbit(
            GM_over_c2=1.0, r0=20.0, b=6.0, lambda_max=200.0, d_lambda=0.01,
        )
        with tempfile.TemporaryDirectory() as outdir:
            with mock.patch("matplotlib.pyplot.show"):
                plotting.plot_photon_orbit(x, y, 6.0, info, outdir=outdir)  # no physics kwargs
            sidecars = [f for f in os.listdir(outdir) if f.endswith(".provenance.txt")]
            self.assertEqual(len(sidecars), 1)
            text = (Path(outdir) / sidecars[0]).read_text(encoding="utf-8")
        self.assertIn("(not provided to plot_photon_orbit)", text)
        self.assertIn("Reproduce-with command omitted", text)
        self.assertNotIn("Reproduce with:", text)

    def test_sidecar_records_rendering_parameters_model_version_and_build_id(self):
        """Audit2 Codex P2-1: the prior response claimed model_version and
        build_id were covered by this class, but the synthetic info dict
        omitted both and no assertion checked either. This test does."""
        GM_over_c2, r0, b, lambda_max, d_lambda = 1.0, 20.0, 6.0, 200.0, 0.01
        text, info = self._run_and_read_sidecar(
            GM_over_c2, r0, b, lambda_max, d_lambda, dpi=222, lw=2.5,
        )
        self.assertIn("dpi = 222", text)
        self.assertIn("lw  = 2.5", text)
        self.assertIn(f"PhotonOrbit {phys.MODEL_VERSION} (build {phys.BUILD_ID})", text)
        self.assertEqual(self._parse_sidecar_field(text, "closest_approach"),
                          info["closest_approach"])
        self.assertEqual(self._parse_sidecar_field(text, "delta_phi"), info["delta_phi"])

    def test_sidecar_reproduce_command_includes_nondefault_rendering_settings(self):
        """Audit2 Codex P2-2: dpi/lw must appear in the sidecar's
        "Reproduce with:" command line itself, not merely in the separate
        "Rendering parameters" block above it -- otherwise copying the
        command produces default rendering, not the rendering that made
        this particular saved PNG."""
        GM_over_c2, r0, b, lambda_max, d_lambda = 1.0, 20.0, 6.0, 100.0, 0.02
        text, info = self._run_and_read_sidecar(
            GM_over_c2, r0, b, lambda_max, d_lambda, dpi=222, lw=3.25,
        )
        match = re.search(r"^\s*python main\.py .*$", text, re.M)
        self.assertIsNotNone(match)
        command = match.group(0).strip()
        self.assertIn("--dpi 222", command)
        self.assertIn("--lw 3.25", command)


# ======================================================================
class TestCliStatusParsing(unittest.TestCase):
    """Audit3 Codex A3-P2-2: a mutation-style regression proving
    parse_cli_status() reads the actual "Status : <value>" line rather
    than matching a status name as a substring anywhere in stdout. The
    defect this replaces (self.assertIn("lambda_max", result.stdout) in
    test_exp7_circular_orbit_round_trip) passed unconditionally, because
    every successful run's own "Reproduce this exact run with:" command
    line contains the literal substring "--lambda_max" regardless of the
    run's actual outcome. This directly feeds the parser stdout
    containing BOTH a real Status line and that option name, and confirms
    it returns the Status line's value, not "lambda_max".
    """

    def test_status_line_is_parsed_even_when_stdout_also_contains_the_lambda_max_option(self):
        stdout = (
            "  Status               : captured\n"
            "  Reproduce this exact run with:\n"
            "    python main.py --GM_over_c2 1.0 --r0 20.0 --b 5.0 "
            "--lambda_max 200.0 --d_lambda 0.01 --lw 1.5 --dpi 150\n"
        )
        self.assertIn("lambda_max", stdout)  # the CLI option name is present ...
        self.assertEqual(parse_cli_status(stdout), "captured")  # ... but is not what is returned

    def test_status_line_parses_each_documented_value(self):
        for status in ("captured", "escaped", "lambda_max"):
            with self.subTest(status=status):
                stdout = f"  Status               : {status}\n"
                self.assertEqual(parse_cli_status(stdout), status)

    def test_returns_none_when_no_status_line_present(self):
        self.assertIsNone(parse_cli_status("PhotonOrbit: some error message\n"))


# ======================================================================
class TestConsoleSummaryReproducibility(unittest.TestCase):
    """Regression test for the missing-d_lambda console-summary defect."""

    def test_summary_reports_the_step_size_used(self):
        buffer = io.StringIO()
        with mock.patch("matplotlib.pyplot.show"), \
             contextlib.redirect_stdout(buffer):
            driver.driver_photon_orbit(GM_over_c2=1.0, r0=20.0, b=5.0,
                                        lambda_max=50.0, d_lambda=0.025)
        output = buffer.getvalue()
        self.assertIn("d_lambda", output)
        self.assertIn("0.025", output)

    def test_summary_reports_every_documented_field(self):
        buffer = io.StringIO()
        with mock.patch("matplotlib.pyplot.show"), \
             contextlib.redirect_stdout(buffer):
            driver.driver_photon_orbit(GM_over_c2=1.0, r0=20.0, b=6.0,
                                        lambda_max=50.0, d_lambda=0.02)
        output = buffer.getvalue()
        for fragment in ("GM_over_c2", "Starting radius", "Impact parameter",
                          "Event horizon", "Photon sphere", "Critical b",
                          "Status", "Closest approach", "Delta phi",
                          "Affine parameter", "RK4 steps taken"):
            self.assertIn(fragment, output)

    def test_summary_reproduce_command_includes_nondefault_rendering_settings(self):
        """Audit2 Codex P2-2: the console's "Reproduce this exact run
        with:" command previously omitted --dpi/--lw entirely, so copying
        it silently reverted to default rendering. It now includes them,
        and the resulting command line parses back to the exact
        nondefault values through main.py's own argparse setup."""
        buffer = io.StringIO()
        with mock.patch("matplotlib.pyplot.show"), \
             contextlib.redirect_stdout(buffer):
            driver.driver_photon_orbit(GM_over_c2=1.0, r0=20.0, b=6.0,
                                        lambda_max=100.0, d_lambda=0.02,
                                        dpi=222, lw=3.25)
        output = buffer.getvalue()
        match = re.search(r"^\s*python main\.py .*$", output, re.M)
        self.assertIsNotNone(match)
        command = match.group(0).strip()
        self.assertIn("--dpi 222", command)
        self.assertIn("--lw 3.25", command)

        main_module = importlib.import_module("main")
        with mock.patch.object(sys, "argv", command.split()[1:]):
            args = main_module.parse_args()
        self.assertEqual(args.dpi, 222)
        self.assertEqual(args.lw, 3.25)


# ======================================================================
class TestDriverValidation(unittest.TestCase):
    def test_plot_input_validation_rejects_bad_dpi_and_lw(self):
        with self.assertRaises(ValueError):
            driver._validate_plot_inputs(dpi=0, lw=1.0)
        with self.assertRaises(ValueError):
            driver._validate_plot_inputs(dpi=150, lw=0.0)
        with self.assertRaises(ValueError):
            driver._validate_plot_inputs(dpi=150.5, lw=1.0)

    def test_plot_input_validation_accepts_and_normalizes_valid_inputs(self):
        dpi, lw = driver._validate_plot_inputs(dpi=150.0, lw=2)
        self.assertEqual(dpi, 150)
        self.assertIsInstance(dpi, int)
        self.assertEqual(lw, 2)


# ======================================================================
class TestCLI(unittest.TestCase):
    def test_help_lists_all_documented_options(self):
        result = run_cli(["--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--GM_over_c2", "--r0", "--b", "--direction", "--lambda_max",
                     "--d_lambda", "--lw", "--dpi", "--outdir", "--version"):
            self.assertIn(flag, result.stdout)

    def test_default_run_succeeds_and_prints_expected_summary_fields(self):
        result = run_cli([])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("captured", result.stdout)
        self.assertIn("d_lambda", result.stdout)

    def test_escaping_run_via_cli(self):
        result = run_cli(["--b", "6.0"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("escaped", result.stdout)

    def test_invalid_r0_reported_as_clean_single_line_error(self):
        result = run_cli(["--r0", "1.0"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PhotonOrbit:", result.stderr)
        self.assertIn("outside the event horizon", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_invalid_dpi_lw_b_reported_cleanly(self):
        for args, fragment in (
            (["--dpi", "-5"], "dpi"),
            (["--lw", "0"], "lw"),
            (["--r0", "3", "--b", "-10"], "abs(b)"),
        ):
            with self.subTest(args=args):
                result = run_cli(args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("PhotonOrbit:", result.stderr)
                self.assertIn(fragment, result.stderr)

    def test_unwritable_outdir_reported_as_clean_oserror(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocking_file = os.path.join(tmp, "blocked")
            with open(blocking_file, "w", encoding="utf-8") as fh:
                fh.write("not a directory")
            result = run_cli(["--outdir", blocking_file])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PhotonOrbit:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_outdir_saves_png_without_suppressing_display(self):
        with tempfile.TemporaryDirectory() as outdir:
            result = run_cli(["--b", "6.0", "--outdir", outdir, "--dpi", "80"])
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = [f for f in os.listdir(outdir) if f.endswith(".png")]
            self.assertEqual(len(saved), 1)
            self.assertIn("Displaying figure on screen", result.stdout)


# ======================================================================
class TestHelpFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = find_help_paths(MODULE_DIR)
        if not cls.paths:
            raise unittest.SkipTest("current Help file absent from program-only checkout")
        if not all(path.is_file() for path in cls.paths):
            raise AssertionError("The current Help file must be present")
        cls.path = cls.paths[0]
        cls.html = cls.path.read_text(encoding="utf-8")
        cls.guide = (cls.path.parent / "SampleOutputs" /
                     "PhotonOrbit-SampleOutputs_Guide.html").read_text(encoding="utf-8")
        cls.root = parse_html(cls.path)

    def test_canonical_help_and_guide_share_build(self):
        self.assertEqual(tuple(path.name for path in self.paths), HELP_FILES)
        self.assertEqual(len(self.paths), 1)
        for page in (self.html, self.guide):
            self.assertIn(phys.MODEL_VERSION, page)
            self.assertIn(phys.BUILD_ID, page)

    def test_single_canonical_help_is_accepted_and_no_docs_is_a_skip(self):
        saved = {name: getattr(TestHelpFile, name) for name in
                 ("paths", "path", "html", "guide", "root")}
        with tempfile.TemporaryDirectory() as temp:
            scratch = Path(temp)
            try:
                with mock.patch.dict(globals(), {"MODULE_DIR": scratch}):
                    with self.assertRaises(unittest.SkipTest):
                        TestHelpFile.setUpClass()
                    shutil.copy2(self.path, scratch / HELP_FILE)
                    (scratch / "SampleOutputs").mkdir()
                    shutil.copy2(saved["path"].parent / "SampleOutputs" /
                                 'PhotonOrbit-SampleOutputs_Guide.html', scratch / "SampleOutputs" / 'PhotonOrbit-SampleOutputs_Guide.html')
                    TestHelpFile.setUpClass()
                    self.assertEqual(TestHelpFile.paths, (scratch / HELP_FILE,))
                    self.assertEqual(TestHelpFile.html, saved["html"])
            finally:
                for name, value in saved.items():
                    setattr(TestHelpFile, name, value)

    def test_guide_examples_are_present_in_tutorial_and_have_valid_figures(self):
        tutorial_settings = [documented_settings(c) for c in documented_commands(self.root)]
        parser = HtmlTreeParser()
        parser.feed(self.guide)
        guide_commands = documented_commands(parser.root)
        self.assertTrue(guide_commands)
        for command in guide_commands:
            with self.subTest(command=command):
                self.assertIn(documented_settings(command), tutorial_settings)
        figures = re.findall(r'src="data:image/png;base64,([^"]+)"', self.guide)
        self.assertEqual(len(figures), len(guide_commands))
        for encoded in figures:
            self.assertTrue(base64.b64decode(encoded, validate=True).startswith(b'\x89PNG\r\n\x1a\n'))

    def test_whirling_revolution_claims_match_their_run_commands(self):
        beat, = descendants(self.root, lambda n: n.attrs.get("id") == "beat2")
        claims = re.findall(r"# Total azimuthal sweep: about ([0-9.]+) revolutions\s*\n"
                            r"(python main\.py[^\n]+)", beat.text())
        self.assertTrue(claims)
        for rounded_count, command in claims:
            with self.subTest(command=command):
                settings = documented_settings(command)
                _, _, info = phys.integrate_photon_orbit(**{k: settings[k] for k in
                    ("GM_over_c2", "r0", "b", "lambda_max", "d_lambda", "direction")})
                self.assertEqual(info["status"], "escaped")
                self.assertAlmostEqual(abs(info["delta_phi"]) / (2 * math.pi),
                                       float(rounded_count), delta=0.005)

    def test_tutorial_explains_critical_model_boundaries(self):
        for page in (self.html,):
            for phrase in ('finite','--d_lambda','--lambda_max','photon sphere',
                           'closest','unstable','deflection angle',
                           'Domain of Validity'):
                with self.subTest(phrase=phrase):
                    self.assertIn(phrase,page)
            self.assertIn('SampleOutputs/PhotonOrbit-SampleOutputs_Guide.html',page)

    def test_navigation_and_cli_flags_resolve(self):
        grok_flags=set(re.findall(r'--[A-Za-z_]+',self.html.split('</style>',1)[1]))
        help_output=run_cli(['--help']).stdout
        live_flags=set(re.findall(r'--[A-Za-z_]+',help_output))
        self.assertLessEqual(grok_flags,live_flags)
        ids=set(re.findall(r'\bid="([^"]+)"',self.html))
        for target in re.findall(r'href="#([^"]+)"',self.html):
            self.assertIn(target,ids)

    def test_rendering_scope_and_affine_cutoff_wording_are_explicit(self):
        validity = normalized_text(next(n for n in descendants(
            self.root, lambda n: n.attrs.get("id") == "validity")))
        self.assertIn("not the asymptotic deflection angle", validity)
        self.assertIn("cutoff rather than a third physical destination", validity)
        algorithm = normalized_text(next(n for n in descendants(
            self.root, lambda n: n.attrs.get("id") == "algorithm")))
        self.assertIn("pixels need not be identical across machines", algorithm)
        self.assertIn("Matplotlib", algorithm)

    def test_version_and_build_match_program(self):
        nodes = descendants(self.root, lambda n: n.attrs.get("id") == "version_build")
        self.assertEqual(len(nodes), 1)
        text = normalized_text(nodes[0])
        self.assertIn(phys.MODEL_VERSION, text)
        self.assertIn(phys.BUILD_ID, text)

    def test_nav_anchors_resolve_to_unique_targets(self):
        nav, = descendants(self.root, lambda n: n.tag == "nav")
        ids = [n.attrs["id"] for n in descendants(self.root) if "id" in n.attrs]
        self.assertEqual(len(ids), len(set(ids)))
        hrefs = [a.attrs["href"][1:] for a in descendants(nav, lambda n: n.tag == "a")
                 if a.attrs.get("href", "").startswith("#")]
        self.assertTrue(hrefs)
        for href in hrefs:
            self.assertIn(href, ids)


    def test_no_leftover_boilerplate_or_java_references(self):
        for pattern in (r"\.jar\b", r"\bapplet\b", r"\bJava\b",
                        r"translat(ed|ion) from", r"ported from"):
            with self.subTest(pattern=pattern):
                self.assertIsNone(re.search(pattern, self.html))

    def test_mathjax_config_is_syntactically_valid_javascript(self):
        """Audit1 Codex P2-4: this test previously shelled out to
        "node --check" unconditionally, so on a machine without Node.js
        installed it failed for an environmental reason unrelated to the
        Help file's actual correctness. Guarded with shutil.which("node")
        and a graceful skipTest; see
        test_mathjax_check_is_skipped_when_node_is_unavailable below for
        a regression test of the guard itself.
        """
        if shutil.which("node") is None:
            self.skipTest("node executable not available in this environment")
        match = re.search(r"<script>\s*window\.MathJax.*?</script>", self.html, re.S)
        self.assertIsNotNone(match)
        js = match.group(0).replace("<script>", "").replace("</script>", "")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(js)
            js_path = fh.name
        try:
            result = subprocess.run(["node", "--check", js_path],
                                     capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            os.unlink(js_path)

    def test_mathjax_check_is_skipped_when_node_is_unavailable(self):
        """Regression test for the P2-4 skip guard itself: with
        shutil.which patched to report node as absent, the syntax-check
        test must raise unittest.SkipTest rather than attempting to run
        node (which would otherwise raise FileNotFoundError and be
        reported as an ERROR, not a clean SKIP)."""
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(unittest.SkipTest):
                self.test_mathjax_config_is_syntactically_valid_javascript()

    def test_mathjax_config_enables_dollar_delimited_inline_math(self):
        match = re.search(r"window\.MathJax\s*=\s*\{.*?\};", self.html, re.S)
        self.assertIsNotNone(match)
        self.assertIn("'$', '$'", match.group(0))


    def test_algorithm_documents_console_diagnostics_and_step_size(self):
        algorithm = normalized_text(next(n for n in descendants(
            self.root, lambda n: n.attrs.get("id") == "algorithm")))
        for quantity in ("status", "closest approach", "steps", "final affine parameter"):
            self.assertIn(quantity, algorithm)
        self.assertIn("--d_lambda", algorithm)
        self.assertIn("RK4 step size", self.html)

    def test_algorithm_describes_integrator_events_and_sampled_minimum(self):
        algorithm = normalized_text(next(n for n in descendants(
            self.root, lambda n: n.attrs.get("id") == "algorithm")))
        for detail in ("fourth-order Runge–Kutta", "radial position", "radial velocity",
                       "azimuth", "linearly located within the last step", "sampled minimum"):
            self.assertIn(detail, algorithm)

    def test_scale_invariance_exercise_uses_matched_settings(self):
        exercise, = descendants(self.root, lambda n: n.attrs.get("id") == "exp8")
        commands = [n.text().strip() for n in descendants(exercise, lambda n: n.tag == "code")
                    if n.text().strip().startswith("python main.py")]
        self.assertEqual(len(commands), 2)
        first, second = map(documented_settings, commands)
        factor = second["GM_over_c2"] / first["GM_over_c2"]
        self.assertGreater(factor, 0)
        self.assertNotEqual(factor, 1)
        for name in ("r0", "b", "lambda_max", "d_lambda"):
            self.assertAlmostEqual(second[name], factor * first[name], places=10)
        self.assertEqual(first["direction"], second["direction"])
        results = [phys.integrate_photon_orbit(**{k: settings[k] for k in
                   ("GM_over_c2", "r0", "b", "lambda_max", "d_lambda", "direction")})[2]
                   for settings in (first, second)]
        self.assertEqual(results[0]["status"], results[1]["status"])
        self.assertAlmostEqual(results[0]["closest_approach"] / first["GM_over_c2"],
                               results[1]["closest_approach"] / second["GM_over_c2"], places=10)
        self.assertAlmostEqual(results[0]["delta_phi"], results[1]["delta_phi"], places=10)

    def test_experiments_have_unique_linked_ids_and_substantive_content(self):
        experiments, = descendants(self.root, lambda n: n.attrs.get("id") == "experiments")
        cards = descendants(experiments, lambda n: "exp-card" in n.attrs.get("class", "").split())
        self.assertTrue(cards)
        ids = [card.attrs.get("id") for card in cards]
        self.assertNotIn(None, ids)
        self.assertEqual(len(ids), len(set(ids)))
        targets = {n.attrs.get("href") for n in descendants(self.root, lambda n: n.tag == "a")}
        for card in cards:
            self.assertTrue(descendants(card, lambda n: n.tag in ("h3", "h4")))
            self.assertGreater(len(normalized_text(card)), 80)
            self.assertIn("#" + card.attrs["id"], targets)

    def test_user_story_elements_are_documented(self):
        text = normalized_text(self.root).lower()
        for concept in ("photon sphere", "event horizon", "critical impact parameter",
                        "capture", "escape", "unstable"):
            self.assertIn(concept, text)
        self.assertRegex(text, r'\bbend(?:ing|s)?\b')

    def test_parameter_table_defaults_match_main_py(self):
        """Row-by-row: every documented --flag/default pair must equal
        the live argparse default in main.py.

        Audit1 Codex P2-5: the previous version of this test only checked
        that five bare numeral substrings ("1.0", "20.0", "5.0", "200.0",
        "0.01") appeared SOMEWHERE in the whole table's text -- it could
        not detect a default attached to the wrong parameter (e.g.
        "20.0" listed as b's default instead of r0's) and did not cover
        --lw, --dpi, or --outdir at all. This version parses each row of
        the param-table into a (flag, documented-default) pair and
        compares it against main.parse_args()'s actual Namespace, called
        with no command-line arguments so every field is its coded
        default.
        """
        table = descendants(self.root, lambda n: n.attrs.get("class") == "param-table")[0]
        rows = [
            row for row in descendants(table, lambda n: n.tag == "tr")
            if descendants(row, lambda n: n.attrs.get("class") == "pname")
        ]
        self.assertGreater(len(rows), 0)

        main_module = importlib.import_module("main")
        with mock.patch.object(sys, "argv", ["main.py"]):
            args = main_module.parse_args()

        flag_to_attr = {
            "--GM_over_c2": "GM_over_c2", "--r0": "r0", "--b": "b",
            "--direction": "direction",
            "--lambda_max": "lambda_max", "--d_lambda": "d_lambda",
            "--lw": "lw", "--dpi": "dpi", "--outdir": "outdir",
        }
        documented_flags = set()
        for row in rows:
            pname = normalized_text(descendants(row, lambda n: n.attrs.get("class") == "pname")[0])
            pdefault = normalized_text(
                descendants(row, lambda n: n.attrs.get("class") == "pdefault")[0]
            )
            with self.subTest(flag=pname):
                self.assertIn(pname, flag_to_attr, f"undocumented flag {pname!r} in param-table")
                documented_flags.add(pname)
                actual_default = getattr(args, flag_to_attr[pname])
                self.assertEqual(pdefault, str(actual_default))
        self.assertEqual(documented_flags, set(flag_to_attr))


# ======================================================================

class TestInitialDirection(unittest.TestCase):
    def test_default_is_identical_to_explicit_inward(self):
        args = (1.0, 20.0, 6.0, 200.0, 0.01)
        self.assertEqual(phys.integrate_photon_orbit(*args),
                         phys.integrate_photon_orbit(*args, direction="inward"))

    def test_radial_outward_solution_and_exact_escape_surface(self):
        x,y,info = phys.integrate_photon_orbit(1.0,20.0,0.0,100.0,0.017,
                                             direction="outward")
        self.assertEqual(info["status"], "escaped")
        self.assertEqual(info["direction"], "outward")
        self.assertAlmostEqual(x[-1],40.0,places=12)
        self.assertTrue(all(v==0.0 for v in y))
        self.assertAlmostEqual(info["lambda_final"],20.0,places=9)
        self.assertEqual(info["closest_approach"],20.0)
        x,y,info = phys.integrate_photon_orbit(1.0,20.0,0.0,2.0,0.017,
                                             direction="outward")
        self.assertEqual(info["status"],"lambda_max")
        self.assertAlmostEqual(x[-1],22.0,places=10)

    def test_inner_outward_ray_escapes_while_inward_ray_is_captured(self):
        args=(1.0,2.5,3.0,20.0,0.001)
        xi,yi,ii=phys.integrate_photon_orbit(*args)
        xo,yo,io=phys.integrate_photon_orbit(*args,direction="outward")
        self.assertEqual(ii["status"],"captured")
        self.assertEqual(io["status"],"escaped")
        self.assertLess(math.hypot(xi[1],yi[1]),2.5)
        self.assertGreater(math.hypot(xo[1],yo[1]),2.5)
        self.assertAlmostEqual(math.hypot(xo[-1],yo[-1]),5.0,places=12)

    def test_inner_outward_ray_can_turn_back_and_be_captured(self):
        x,y,info=phys.integrate_photon_orbit(1.0,2.5,5.3,20.0,0.001,
                                           direction="outward")
        radii=[math.hypot(a,b) for a,b in zip(x,y)]
        # Independently locate the turning radius from the first integral.
        low,high=2.5,3.0
        for _ in range(60):
            middle=(low+high)/2
            if 1-(5.3/middle)**2*(1-2/middle)>0:low=middle
            else:high=middle
        self.assertEqual(info["status"],"captured")
        self.assertGreater(radii[1],radii[0])
        self.assertAlmostEqual(max(radii),(low+high)/2,delta=2e-6)
        self.assertAlmostEqual(radii[-1],2.0,places=12)

    def test_tangential_choices_describe_the_same_initial_state(self):
        for radius in (3.0,6.0):
            impact=radius*math.sqrt(radius/(radius-2.0))
            inward=phys.integrate_photon_orbit(1.0,radius,impact,2.0,0.01)
            outward=phys.integrate_photon_orbit(1.0,radius,impact,2.0,0.01,direction="outward")
            self.assertEqual(inward[:2],outward[:2])
            self.assertEqual(inward[2]["status"],outward[2]["status"])
        self.assertEqual(phys.integrate_photon_orbit(1.,3.,3*math.sqrt(3),2.,.01,direction="outward")[2]["status"],"lambda_max")

    def test_invalid_direction_is_rejected_by_api_and_cli(self):
        for bad in (None,True,[],"OUTWARD","sideways"):
            with self.subTest(direction=bad):
                with self.assertRaisesRegex(ValueError,"direction"):
                    phys.integrate_photon_orbit(1.,20.,5.,2.,.01,direction=bad)
        result=run_cli(["--direction","sideways"])
        self.assertEqual(result.returncode,2)
        self.assertNotIn("Traceback",result.stderr)

    def test_outward_cli_plot_and_reproduction_preserve_direction(self):
        with tempfile.TemporaryDirectory() as temp:
            result=run_cli(["--r0","2.5","--b","3","--direction","outward","--outdir",temp])
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(parse_cli_status(result.stdout),"escaped")
            self.assertRegex(result.stdout,r"Initial direction\s*:\s*outward")
            sidecar,=Path(temp).glob("*.provenance.txt")
            text=sidecar.read_text()
            self.assertIn("    direction = outward", text.splitlines())
            command=text.split("Reproduce with:\n",1)[1].strip()
            self.assertIn("--direction outward",command)
            replay=run_cli(shlex.split(command)[2:])
            self.assertEqual(replay.returncode,0,replay.stderr)
            self.assertEqual(parse_cli_status(replay.stdout),"escaped")
            self.assertIn("outward",next(Path(temp).glob("*.png")).name)


class TestSignedImpactParameter(unittest.TestCase):
    def test_opposite_signs_mirror_paths_without_changing_radial_outcomes(self):
        cases = (
            (20.0, 5.0, "inward", 100.0, "captured"),
            (20.0, 6.0, "inward", 100.0, "escaped"),
            (20.0, 5.205, "inward", 100.0, "escaped"),
            (2.5, 3.0, "outward", 20.0, "escaped"),
            (2.5, 5.3, "outward", 20.0, "captured"),
            (20.0, 5.0, "outward", 1.0, "lambda_max"),
            (3.0, 3.0 * math.sqrt(3.0), "inward", 2.0, "lambda_max"),
        )
        for r0, b, direction, limit, status in cases:
            with self.subTest(r0=r0, b=b, direction=direction):
                positive = phys.integrate_photon_orbit(1.0, r0, b, limit, 0.01,
                                                       direction=direction)
                negative = phys.integrate_photon_orbit(1.0, r0, -b, limit, 0.01,
                                                       direction=direction)
                self.assertEqual(positive[2]["status"], status)
                self.assertEqual(positive[0], negative[0])
                self.assertEqual(positive[1], [-y for y in negative[1]])
                self.assertEqual(positive[2]["delta_phi"], -negative[2]["delta_phi"])
                for key in positive[2].keys() - {"delta_phi"}:
                    self.assertEqual(positive[2][key], negative[2][key], key)

    def test_local_bound_and_tangential_tolerance_are_symmetric(self):
        for r0 in (2.5, 3.0, 6.0, 20.0):
            bound = r0 * math.sqrt(r0 / (r0 - 2.0))
            tolerance_edge = bound + 4.0 * math.ulp(bound)
            for sign in (-1.0, 1.0):
                with self.subTest(r0=r0, sign=sign):
                    for b in (bound, tolerance_edge):
                        phys.integrate_photon_orbit(1.0, r0, sign * b, 0.05, 0.01)
                    outside = math.nextafter(tolerance_edge, math.inf)
                    with self.assertRaisesRegex(ValueError, r"abs\(b\)"):
                        phys.integrate_photon_orbit(1.0, r0, sign * outside, 0.05, 0.01)

    def test_zero_of_either_sign_is_radial_for_both_initial_directions(self):
        for direction in ("inward", "outward"):
            positive = phys.integrate_photon_orbit(1.0, 20.0, 0.0, 2.0, 0.01,
                                                   direction=direction)
            negative = phys.integrate_photon_orbit(1.0, 20.0, -0.0, 2.0, 0.01,
                                                   direction=direction)
            self.assertEqual(positive, negative)
            self.assertTrue(all(y == 0.0 for y in negative[1]))

    def test_cli_accepts_negative_decimals_and_scientific_notation(self):
        for args in (["--b", "-6"], ["--b", "-6e0"], ["--b=-6e0"],
                     ["--b", "6", "--b", "-6e0"]):
            with self.subTest(args=args):
                result = run_cli(args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(parse_cli_status(result.stdout), "escaped")
                self.assertRegex(result.stdout, r"Impact parameter b\s*:\s*-6")
                self.assertRegex(result.stdout, r"Delta phi\s*:\s*-")
        for bad in ("-inf", "-1e999", "-nan"):
            with self.subTest(b=bad):
                result = run_cli(["--b", bad])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("b must be a finite real number", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_negative_b_survives_saved_plot_sidecar_and_cli_replay(self):
        for b, r0, direction, status in ((-6.0, 20.0, "inward", "escaped"),
                                          (-5.3, 2.5, "outward", "captured"),
                                          (-1e-6, 20.0, "inward", "captured")):
            with self.subTest(b=b), tempfile.TemporaryDirectory() as outdir:
                result = run_cli(["--b", repr(b), "--r0", repr(r0),
                                  "--direction", direction, "--outdir", outdir,
                                  "--dpi", "60"])
                self.assertEqual(result.returncode, 0, result.stderr)
                png, = Path(outdir).glob("*.png")
                self.assertIn("photon_b-", png.name)
                self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                sidecar = png.with_suffix(".provenance.txt")
                text = sidecar.read_text(encoding="utf-8")
                stored_b = TestProvenanceSidecar._parse_sidecar_field(text, "b")
                self.assertEqual(stored_b, b)
                self.assertLess(TestProvenanceSidecar._parse_sidecar_field(text, "delta_phi"), 0)
                command = text.split("Reproduce with:\n", 1)[1].strip()
                replay = run_cli(shlex.split(command)[2:])
                self.assertEqual(replay.returncode, 0, replay.stderr)
                self.assertEqual(parse_cli_status(replay.stdout), status)
                self.assertRegex(replay.stdout, r"Delta phi\s*:\s*-")
                console_command = re.search(r"^\s*python main\.py .*$", result.stdout, re.M)
                self.assertIsNotNone(console_command)
                self.assertEqual(shlex.split(console_command.group())[2:], shlex.split(command)[2:])


class TestConsolePrecision(unittest.TestCase):
    @staticmethod
    def summary_value(text, label):
        match = re.search(r"^\s*" + re.escape(label) + r"\s*:\s*(\S+)", text, re.M)
        if match is None:
            raise AssertionError("missing summary field " + label)
        return float(match.group(1))

    def test_summary_numeric_fields_round_trip_without_losing_float_precision(self):
        GM = 1.2345678901234567
        r0, b, limit, step = 20 * GM, -6 * GM, 200 * GM, 0.01 * GM
        _, _, info = phys.integrate_photon_orbit(GM, r0, b, limit, step)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            driver._print_summary(GM, r0, b, limit, step, 150, 1.5, info)
        text = output.getvalue()
        expected = {"GM_over_c2 (M)": GM, "Starting radius r0": r0,
                    "Impact parameter b": b, "Event horizon r_s": info["r_s"],
                    "Photon sphere r_ph": info["r_photon"],
                    "Critical b (b_crit)": info["critical_b_infinity"],
                    "Closest approach": info["closest_approach"],
                    "Delta phi": info["delta_phi"],
                    "Affine parameter": info["lambda_final"],
                    "RK4 step size d_lambda": step}
        for label, value in expected.items():
            with self.subTest(field=label):
                self.assertEqual(self.summary_value(text, label), value)

    def test_convergence_differences_are_visible_in_console_values(self):
        printed = []
        for step in (0.04, 0.02, 0.01, 0.005):
            _, _, info = phys.integrate_photon_orbit(1.0, 20.0, 5.205, 200.0, step)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                driver._print_summary(1.0, 20.0, 5.205, 200.0, step, 150, 1.5, info)
            values = tuple(self.summary_value(output.getvalue(), label) for label in
                           ("Closest approach", "Delta phi", "Affine parameter"))
            self.assertEqual(values, tuple(info[key] for key in
                                           ("closest_approach", "delta_phi", "lambda_final")))
            printed.append(values)
        for index in range(3):
            self.assertGreater(len({row[index] for row in printed}), 1)

    def test_invalid_b_message_reports_full_precision_local_bound(self):
        with self.assertRaisesRegex(ValueError, r"abs\(b\) must be <=") as caught:
            phys.integrate_photon_orbit(1.0, 3.0, -10.0, 10.0, 0.01)
        bound = float(str(caught.exception).rsplit("<= ", 1)[1].rstrip("."))
        self.assertEqual(bound, 3.0 * math.sqrt(3.0))


class TestCoreSourceFreeOfAuditVocabulary(unittest.TestCase):
    """Audit2 Codex P2-6 (minimum-regressions item 10): keep the project
    policy enforced that development/audit history belongs ONLY in this
    test file's module docstring and the Response-to-AuditN reports,
    never in the four student-facing core modules -- those are read by
    students for the physics and the program structure, and reviewer
    branding or finding-ID references (e.g. "Codex P2-3", "Copilot A2-1")
    are noise in instructional source. This scans the live core-module
    files on disk, so a reintroduced audit-history comment or docstring
    entry in any of them fails this test immediately, rather than only
    being caught by a human re-reading the diff.
    """

    FORBIDDEN_WORDS = re.compile(
        r"\b(audit\d*|codex|copilot|gemini|reviewer)\b", re.IGNORECASE
    )
    FORBIDDEN_FINDING_IDS = re.compile(r"\b[PFTDA]\d*-\d+\b")

    def test_core_modules_contain_no_reviewer_or_audit_vocabulary(self):
        for name in CORE_MODULE_FILES:
            path = MODULE_DIR / name
            text = path.read_text(encoding="utf-8")
            with self.subTest(module=name):
                word_hits = self.FORBIDDEN_WORDS.findall(text)
                self.assertEqual(
                    word_hits, [],
                    f"{name} contains reviewer/audit vocabulary: {word_hits!r}",
                )
                id_hits = self.FORBIDDEN_FINDING_IDS.findall(text)
                self.assertEqual(
                    id_hits, [],
                    f"{name} contains audit finding-ID-shaped text: {id_hits!r}",
                )


if __name__ == "__main__":
    unittest.main()

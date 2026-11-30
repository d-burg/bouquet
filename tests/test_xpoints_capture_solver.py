"""``capture_xpoints`` against the REAL solver: the upstream contract it guards.

``tests/test_xpoints_capture.py`` proves the capture owns its buffer against a
fake ``gs``.  This file pins the two facts about OpenFUSIONToolkit that make
that ownership necessary, on a solved equilibrium, so an upstream change in
either direction is noticed:

  * ``TokaMaker.get_xpoints()`` returns a VIEW onto the live
    ``TokaMaker_equilibrium._x_points`` buffer (Fortran ``gs_equil%x_points``),
    and ``np.asarray(view, dtype=float)`` -- what bouquet used to store --
    still aliases it;
  * the equilibrium swap every snapshot/restore wrapper performs
    (``safe_trace_surf`` here, as ``capture_equilibrium_fsa`` does once per
    traced surface between the per-draw capture and the archive write)
    DESTROYS the struct that view points into -- the old python object is
    collected and its ``__del__`` deallocates the Fortran side.

and then that the captured array survives that: it owns its data
(``base is None``), it is bitwise unchanged after the struct it was read from
is gone, and a fresh capture after the restore reproduces it bitwise.

The dangling view itself is never read after the swap (that would be a
use-after-free in the test).  Runs on the synthetic D3D-like example (no
proprietary data), in a subprocess because ``OFT_env`` is a per-process
singleton.
"""
import json
import os
import subprocess
import sys

# Must precede the `bouquet` import below: puts the repo root on sys.path so a
# probe invoked directly still exercises THIS tree.  See tests/_harness.py.
import _harness

_harness.ensure_repo_on_syspath()

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXAMPLE = os.path.abspath(os.path.join(_HERE, "..", "examples", "D3D-like"))
_GEQ = os.path.join(_EXAMPLE, "D3Dlike_Hmode_baseline.geqdsk")
_PF = os.path.join(_EXAMPLE, "D3Dlike_Hmode_baseline.peqdsk")
_MESH = os.path.join(_EXAMPLE, "DIIID_mesh.h5")
_files_ok = all(os.path.isfile(p) for p in (_GEQ, _PF, _MESH))

#: Equilibrium swaps forced between capture and comparison: one per traced
#: surface, as ``capture_equilibrium_fsa`` does.  Several, so the allocator
#: has a chance to reuse the freed block.
_N_SWAPS = 5


def _oft_importable():
    for cand in (os.environ.get("OFT_PYTHONPATH"),
                 os.path.join(_HERE, "..", "..", "OpenFUSIONToolkit",
                              "build_release", "python")):
        if cand and os.path.isdir(cand):
            ap = os.path.abspath(cand)
            if ap not in (os.path.abspath(p) for p in sys.path):
                sys.path.append(ap)
    try:
        import OpenFUSIONToolkit  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(
        not (_files_ok and _oft_importable()),
        reason="needs OFT + the D3D-like mesh/baseline; skipped when "
               "unavailable"),
]


def _probe(outdir):
    """Subprocess entry point; results land in ``<outdir>/xpts.json``."""
    import gc
    import weakref

    import numpy as np
    import bouquet as bq
    from bouquet.utils import capture_xpoints, safe_trace_surf

    b = bq.Bouquet.from_geqdsk(_GEQ, profiles=_PF, mesh=_MESH, nthreads=1,
                               header=os.path.join(outdir, "xpts"), n_draws=1,
                               reconstruction_engine="legacy")
    b.setup_solver()
    b.prepare_baseline()
    mygs = b.mygs

    out = {}
    raw, _ = mygs.get_xpoints()
    if raw is None:
        out["no_xpoints"] = True
        with open(os.path.join(outdir, "xpts.json"), "w") as fh:
            json.dump(out, fh)
        return

    eq0 = mygs._tMaker_equil
    out["raw_aliases_struct"] = bool(np.shares_memory(raw, eq0._x_points))
    out["asarray_aliases_struct"] = bool(np.shares_memory(
        np.asarray(raw, dtype=float), eq0._x_points))
    eq0_ref = weakref.ref(eq0)
    # Drop every strong reference to the struct the capture was read from,
    # so the swaps below are free to destroy it (as they are in a real run).
    del eq0, raw

    xp, div = capture_xpoints(mygs)
    out["captured"] = xp.tolist()
    out["captured_bits"] = xp.tobytes().hex()
    out["diverted"] = div

    for _ in range(_N_SWAPS):
        safe_trace_surf(mygs, 0.95)
    gc.collect()
    out["struct_destroyed"] = eq0_ref() is None

    out["base_is_none"] = xp.base is None
    out["owndata"] = bool(xp.flags["OWNDATA"])
    out["captured_bits_after"] = xp.tobytes().hex()
    xp2, _ = capture_xpoints(mygs)
    out["recapture_bits"] = (xp2.tobytes().hex() if xp2 is not None
                             else None)
    with open(os.path.join(outdir, "xpts.json"), "w") as fh:
        json.dump(out, fh)


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    work = tmp_path_factory.mktemp("xpts")
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), str(work)],
        env=_harness.subprocess_env(OMP_NUM_THREADS="1", MPLBACKEND="Agg"),
        capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.fail(f"X-point probe failed (rc={proc.returncode}):\n"
                    f"{proc.stderr[-4000:]}")
    with open(str(work / "xpts.json")) as fh:
        m = json.load(fh)
    if m.get("no_xpoints"):
        pytest.fail("the D3D-like baseline is diverted but get_xpoints() "
                    "returned none -- the probe cannot exercise the capture")
    return m


def test_get_xpoints_is_a_view_onto_the_live_struct(measured):
    """If this starts failing, OFT now copies -- the capture's .copy() is then
    redundant but harmless; update this file's docstring, don't drop it."""
    assert measured["raw_aliases_struct"]
    assert measured["asarray_aliases_struct"], (
        "np.asarray(view, dtype=float) no longer aliases -- the original "
        "bug's mechanism has changed upstream")


def test_the_eq_swap_destroys_the_struct_the_view_points_into(measured):
    assert measured["struct_destroyed"], (
        "the pre-swap TokaMaker_equilibrium survived the snapshot/restore "
        "swaps -- something now holds a reference to it")


def test_captured_xpoints_own_their_data(measured):
    assert measured["base_is_none"]
    assert measured["owndata"]


def test_captured_xpoints_survive_the_struct_being_freed(measured):
    assert measured["captured_bits_after"] == measured["captured_bits"], (
        f"captured X-points changed after the struct they were read from was "
        f"freed: {measured['captured']}")


def test_recapture_after_restore_is_bitwise_identical(measured):
    assert measured["recapture_bits"] == measured["captured_bits"]


def test_captured_xpoints_are_physical(measured):
    xp = measured["captured"]
    assert measured["diverted"] is True
    assert len(xp) >= 1
    for r, z in xp:
        # plausible D3D-like vessel coordinates; a denormal (5e-310) or a
        # heap-pointer bit pattern fails the lower bound on R
        assert 0.5 < r < 3.0 and -2.0 < z < 2.0, (r, z)


if __name__ == "__main__":
    _harness.ensure_repo_on_syspath()
    _harness.assert_bouquet_is_repo_local()
    _oft_importable()
    _probe(sys.argv[1])

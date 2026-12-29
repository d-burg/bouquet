"""``GenerationConfig.engine_gfile_inductive``: the g-file adapter's inductive
choice, passed through the unified engine -- fast half (no GS solver).

* the default is ``"smoothed"`` and reproduces the smoothed inductive exactly
  (the only behavior before the setting existed); it reaches the engine
  settings and the record;
* ``"residual"`` is the parallel residual itself on every node: no smoothing,
  no floor at zero, no zero anchor at psi_N = 1;
* validated by name (``adapters.GFILE_INDUCTIVE_CHOICES``); a non-default
  value is refused with ``reconstruction_engine="legacy"`` and with an IDS
  source (no effect there);
* the contract's provenance says which was used and how far it is from the
  residual; one warning when the smoothing error is large.

Synthetic inputs only (the D3D-like example fixtures); no solver, no device data.
"""
import contextlib
import io
import os
import types
import warnings

import numpy as np
import pytest

import _engine_toy as T
import bouquet.adapters as A
from bouquet.adapters import (GFILE_INDUCTIVE_CHOICES,
                              GFILE_INDUCTIVE_DEFAULT, GFileAdapter,
                              gfile_parallel_current, inductive_basis,
                              validate_contract)
from bouquet.config import BouquetConfig, GenerationConfig
from bouquet.engine import (ENGINE_FIELD_DEFAULTS, conversion_factor,
                            engine_settings, reconstruct,
                            validate_engine_settings)

_HERE = os.path.dirname(os.path.abspath(__file__))
_EX = os.path.join(_HERE, os.pardir, "examples", "D3D-like")
_GEQ = os.path.join(_EX, "D3Dlike_Hmode_baseline.geqdsk")
_PF = os.path.join(_EX, "D3Dlike_Hmode_baseline.peqdsk")
_OMAS = os.path.join(_EX, "D3Dlike_baseline_omas.json")
_MESH = os.path.join(_EX, "DIIID_mesh.h5")
_TIME = 2.3043

needs_example = pytest.mark.skipif(
    not all(os.path.exists(p) for p in (_OMAS, _GEQ, _PF, _MESH)),
    reason="synthetic example missing")


def _gcfg(**gen):
    from bouquet.config import ReconstructionSource, SolverConfig
    return BouquetConfig(
        source=ReconstructionSource(geqdsk_path=_GEQ, profiles_path=_PF),
        solver=SolverConfig(mesh_path=_MESH), output_header="t",
        generation=GenerationConfig(reconstruction_engine="unified", **gen))


def _icfg(**gen):
    from bouquet.config import ImasSource, SolverConfig
    return BouquetConfig(
        source=ImasSource(ids_path=_OMAS, time=_TIME),
        solver=SolverConfig(mesh_path=_MESH), output_header="t",
        generation=GenerationConfig(reconstruction_engine="unified", **gen))


# ---------------------------------------------------------------------------
#  default, settings, record, validation
# ---------------------------------------------------------------------------
def test_the_default_is_smoothed_and_reaches_the_settings_and_the_record():
    assert GFILE_INDUCTIVE_DEFAULT == "smoothed"
    assert GenerationConfig().engine_gfile_inductive == "smoothed"
    assert ENGINE_FIELD_DEFAULTS["engine_gfile_inductive"] == "smoothed"
    assert T.settings()["gfile_inductive"] == "smoothed"
    for v in GFILE_INDUCTIVE_CHOICES:
        s = engine_settings(GenerationConfig(reconstruction_engine="unified",
                                             engine_gfile_inductive=v))
        assert s["gfile_inductive"] == v
        ad = T.ToyAdapter()
        b = T.ToyGS()
        ad.read()
        with contextlib.redirect_stdout(io.StringIO()):
            _eng, _res, rec = reconstruct(
                ad, b, T.settings(engine_gfile_inductive=v,
                                  engine_rows=("Ip",)), label="toy")
        assert rec["settings"]["gfile_inductive"] == v


@pytest.mark.parametrize("bad", ["raw", "", None, 1, True, "RESIDUAL",
                                 "auto"])
def test_unknown_values_are_refused_by_name(bad):
    with pytest.raises(ValueError, match="engine_gfile_inductive"):
        validate_engine_settings(GenerationConfig(
            reconstruction_engine="unified", engine_gfile_inductive=bad))
    with pytest.raises(ValueError, match="inductive"):
        GFileAdapter(None, None, inductive=bad)


def test_a_set_value_is_refused_with_the_legacy_engine():
    with pytest.raises(ValueError, match="engine_gfile_inductive"):
        validate_engine_settings(GenerationConfig(
            reconstruction_engine="legacy",
            engine_gfile_inductive="residual"))
    # the default passes with legacy
    validate_engine_settings(GenerationConfig(reconstruction_engine="legacy"))


@needs_example
def test_a_set_value_is_refused_with_an_ids_source():
    from bouquet.engine import prepare_engine_baseline
    bq = types.SimpleNamespace(
        config=_icfg(engine_gfile_inductive="residual"), mygs=object())
    with pytest.raises(ValueError, match="engine_gfile_inductive"):
        prepare_engine_baseline(bq)


@needs_example
def test_the_setting_survives_a_stored_config_and_its_absence_is_smoothed():
    d = _gcfg(engine_gfile_inductive="residual").to_dict()
    assert BouquetConfig.from_dict(d).generation.engine_gfile_inductive == \
        "residual"
    # a config stored before the field existed ran smoothed
    del d["generation"]["engine_gfile_inductive"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = BouquetConfig.from_dict(d).generation
    assert g.engine_gfile_inductive == "smoothed"


# ---------------------------------------------------------------------------
#  the choice reaches the g-file adapter
# ---------------------------------------------------------------------------
class _Stop(Exception):
    pass


@needs_example
@pytest.mark.parametrize("v", GFILE_INDUCTIVE_CHOICES)
def test_prepare_hands_the_adapter_the_configured_choice(monkeypatch, v):
    from bouquet.engine import prepare_engine_baseline
    seen = {}

    class Spy(GFileAdapter):
        def __init__(self, *a, **k):
            seen.update(k)
            super().__init__(*a, **k)

        def read(self):
            seen["contract"] = super().read()
            raise _Stop()

    monkeypatch.setattr(A, "GFileAdapter", Spy)
    bq = types.SimpleNamespace(config=_gcfg(engine_gfile_inductive=v),
                               mygs=object())
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(_Stop):
            prepare_engine_baseline(bq)
    assert seen["inductive"] == v
    p = seen["contract"].provenance
    assert p["inductive_choice"] == v
    assert p["inductive"].startswith("residual") is (v == "residual")


# ---------------------------------------------------------------------------
#  the inductive itself
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def case():
    """The example g-file's contract inputs: ``(config, <j.B>, geometry,
    psi_N, Redl stand-in)``; the stand-in is a pedestal peak large enough for
    the residual to go negative on a few nodes."""
    if not os.path.exists(_GEQ):
        pytest.skip("synthetic example missing")
    cfg = _gcfg()
    ad = GFileAdapter(cfg.source, cfg)
    psi = ad.read().psi_N
    jB, parts = gfile_parallel_current(ad.eqdsk)
    geom = {k: parts[k] for k in ("F", "R_avg", "inv_R", "B2", "pprime")}
    redl = 0.2 * float(np.max(jB)) * np.exp(-0.5 * ((psi - 0.95) / 0.03) ** 2)
    return cfg, jB, geom, psi, redl


def _final(cfg, redl, geom, **kw):
    """``(contract, warnings)`` of a fresh adapter."""
    ad = GFileAdapter(cfg.source, cfg, **kw)
    ad.read()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        c = ad.finalize(redl, geom)
    return c, [str(x.message) for x in w if "g-file adapter" in str(x.message)]


def _smoothed(cfg, psi, resid):
    return inductive_basis(psi, resid, k=int(cfg.source.n_k),
                           psi_bridge=float(cfg.source.psi_bridge))


@pytest.mark.parametrize("kw", [{}, {"inductive": "smoothed"}])
def test_the_default_is_the_smoothed_basis_exactly(case, kw):
    cfg, jB, geom, psi, redl = case
    c, _ = _final(cfg, redl, geom, **kw)
    resid = jB - redl
    np.testing.assert_array_equal(c.jB_ind, _smoothed(cfg, psi, resid))
    p = c.provenance
    assert p["inductive_choice"] == "smoothed"
    assert p["smoothing"] == dict(k=int(cfg.source.n_k),
                                  psi_bridge=float(cfg.source.psi_bridge),
                                  core_exact_psi=0.30)
    d = c.jB_ind - resid
    assert p["inductive_vs_residual_rms_rel"] == \
        float(np.sqrt(np.mean(d ** 2)) / np.max(np.abs(jB)))
    assert p["inductive_vs_residual_max_rel"] == \
        float(np.max(np.abs(d) / np.max(np.abs(jB))))
    assert p["inductive_vs_residual_max_psi_N"] == \
        float(psi[np.argmax(np.abs(d))])


def test_residual_is_the_residual_on_every_node(case):
    cfg, jB, geom, psi, redl = case
    c, warned = _final(cfg, redl, geom, inductive="residual")
    resid = jB - redl
    validate_contract(c)
    np.testing.assert_array_equal(c.jB_ind, resid)
    # as the IDS residual: no floor at zero, no zero anchor at psi_N = 1
    assert np.any(resid < 0.0) and np.any(c.jB_ind < 0.0)
    assert c.jB_ind[-1] == resid[-1] != 0.0
    p = c.provenance
    assert p["residual_negative_nodes"] == int(np.sum(resid < 0.0)) > 0
    assert p["inductive_choice"] == "residual" and p["smoothing"] is None
    assert p["inductive_vs_residual_rms_rel"] == 0.0
    assert p["inductive_vs_residual_max_rel"] == 0.0
    assert not warned
    # the record is JSON-safe
    import json
    json.dumps(c.record())


def test_the_fixed_parts_are_subtracted_once_under_either_choice(case):
    cfg, jB, geom, psi, redl = case
    cfg = _gcfg()
    cfg.fixed_components.j_NBI = 5.0e4 * np.exp(-(psi / 0.3) ** 2)
    cfg.fixed_components.psi_N = psi
    fix = cfg.fixed_components.j_NBI / conversion_factor(geom)
    c, _ = _final(cfg, redl, geom, inductive="residual")
    np.testing.assert_allclose(c.jB_fix, fix, rtol=1e-12)
    # inductive + bootstrap + fixed is the g-file's own <j.B>
    np.testing.assert_allclose(c.jB_ind + redl + c.jB_fix, jB,
                               rtol=0.0, atol=1e-12 * np.max(np.abs(jB)))
    s, _ = _final(cfg, redl, geom)
    np.testing.assert_array_equal(
        s.jB_ind, _smoothed(cfg, psi, jB - redl - c.jB_fix))


# ---------------------------------------------------------------------------
#  the warning
# ---------------------------------------------------------------------------
def test_one_warning_when_the_smoothing_error_is_large(case):
    cfg, _jB, geom, _psi, redl = case
    c, warned = _final(cfg, redl, geom)
    assert c.provenance["inductive_vs_residual_max_rel"] > \
        A.GFILE_SMOOTHING_WARN_MAX_REL
    assert len(warned) == 1
    assert "engine_gfile_inductive='residual'" in warned[0]


def test_the_warning_is_a_report_at_its_threshold_only(case, monkeypatch):
    """Silent below the threshold; the inductive is the same either way."""
    cfg, _jB, geom, _psi, redl = case
    c, _ = _final(cfg, redl, geom)
    m = c.provenance["inductive_vs_residual_max_rel"]
    monkeypatch.setattr(A, "GFILE_SMOOTHING_WARN_MAX_REL", m)
    c2, warned = _final(cfg, redl, geom)
    assert not warned
    np.testing.assert_array_equal(c.jB_ind, c2.jB_ind)


def test_the_warning_is_deferred_past_the_captured_solver_output(case):
    """The engine finalizes inside its captured output: the warning goes to
    the run's collector, once, not to the captured stream."""
    from bouquet.utils import deferred_warnings
    cfg, _jB, geom, _psi, redl = case
    with deferred_warnings() as got:
        _c, warned = _final(cfg, redl, geom)
        _final(cfg, redl, geom)
    assert not warned
    assert len([m for m, _cat in got if "g-file adapter" in m]) == 1

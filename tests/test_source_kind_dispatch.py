"""``Bouquet.generate()`` archives the baseline's ``source_kind`` ("imas" /
"geqdsk") with ``isinstance`` dispatch, like the rest of ``run.py``.

It used to compare ``type(source).__name__ == "ImasSource"``, so a subclass of
:class:`~bouquet.config.ImasSource` -- handled as IMAS everywhere else -- was
archived as "geqdsk" and the plotting path detection then read it as a g-file
run.  The neighbouring orientation stamp had the same defect and was fixed the
same way (see ``test_generate_stamps_an_imas_source_subclass``).

Solver-free: ``generate_bouquet`` is replaced by a recorder.  The
``source_kind`` keyword it receives is the value the real loop archives
verbatim (``store_baseline_profiles`` writes it to the ``_baseline`` group's
``source_kind`` attribute).
"""
import pytest

import _mirror_dd as mdd
from bouquet.config import ImasSource, ReconstructionSource
from test_until_n_inspec import _solverless_bouquet


class SubclassedImasSource(ImasSource):
    """A trivial subclass: still an IMAS source."""


def _imas():
    return ImasSource(ids_path=mdd.EXAMPLE_DD, time=mdd.EXAMPLE_TIME)


def _imas_subclass():
    return SubclassedImasSource(ids_path=mdd.EXAMPLE_DD, time=mdd.EXAMPLE_TIME)


def _recon():
    return ReconstructionSource(geqdsk_path="g.geqdsk",
                                profiles_path="p.peqdsk")


@pytest.mark.parametrize("make_source, expected", [
    (_imas_subclass, "imas"),
    (_imas, "imas"),
    (_recon, "geqdsk"),
], ids=["imas-subclass", "imas", "reconstruction"])
def test_generate_archives_source_kind_by_isinstance(tmp_path, monkeypatch,
                                                     make_source, expected):
    seen = {}

    def recorder(*a, **kw):
        seen.update(kw)
        return []

    b = _solverless_bouquet(str(tmp_path / "sk"), monkeypatch, recorder,
                            coil_sets={}, n_equils=3, scan_key=1)
    b.config.source = make_source()
    b.generate()
    assert seen["source_kind"] == expected

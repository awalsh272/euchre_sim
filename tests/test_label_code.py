"""Guard: the code that computes labels cannot change without a label-version bump.

Labels are cached and published under a ``LABEL_VERSION`` (the generator's, and the
grader's ``review-n``, which also names the grade-cache files). If PIMC, the
double-dummy solvers, ``evaluate_bid`` or the review change, labels computed under the
same version would differ. When this test fails:

* if labels can change, bump the ``LABEL_VERSION`` named in the message (graded hands
  are then regraded; a new dataset version gets the new value), and update the entry;
* if they cannot (a docstring, a refactor shown to give the same labels), update the
  hash only, and say why in the PR.
"""

from __future__ import annotations

import pytest

from cardsim.data import generate, human
from cardsim.data.provenance import LABEL_CODE, label_code_sha256

RECORDED = {
    "generate": ("1", "b9ce14b5593ec23919ecff4bc7ddee643faecc4e057e598b70c6a0e9409852ee"),
    "human": ("review-2", "faa944d58f506e16cb57b877cc3daa2430da8de2e7bb5cbc813473c69e595e3d"),
}
"""dict: Labeller -> (its LABEL_VERSION, label_code_sha256) when last reviewed."""

VERSION = {"generate": generate.LABEL_VERSION, "human": human.LABEL_VERSION}


@pytest.mark.parametrize("which", sorted(LABEL_CODE))
def test_label_code_unchanged_or_version_bumped(which: str) -> None:
    version, digest = RECORDED[which]
    now = label_code_sha256(which)
    if VERSION[which] == version:
        assert now == digest, (
            f"the {which} label code changed ({', '.join(LABEL_CODE[which])}) but "
            f"cardsim.data.{which}.LABEL_VERSION is still {version!r}: bump it if labels "
            f"can change, then set RECORDED[{which!r}] in tests/test_label_code.py to "
            f"({VERSION[which]!r}, {now!r})"
        )
    else:
        assert (VERSION[which], now) == RECORDED[which], (
            f"cardsim.data.{which}.LABEL_VERSION was bumped: set RECORDED[{which!r}] to "
            f"({VERSION[which]!r}, {now!r})"
        )

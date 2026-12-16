"""What a campaign freezes for its results: the stopping rule and the hypotheses file
(``control.campaign.lab``), and the stored results that follow them."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

from control.campaign.lab import FrozenResults, FrozenResultsReader
from control.campaign.store import CampaignStore
from control.results.conclusions import HypothesisError, HypothesisSet
from control.results.precision import StoppingRule
from tests.campaign.fixture import HYPOTHESES, CampaignTree, campaign_doc, loop_doc, service

HYPOTHESES_REF = "experiments/hypotheses.yaml"


def _frozen(tmp_path: Path) -> tuple[FrozenResults, Path]:
    tree = CampaignTree(tmp_path / "tree")
    tree.hypotheses()
    path = tmp_path / "tree" / HYPOTHESES_REF
    return FrozenResults(StoppingRule(3, 9, 0.2), path, HypothesisSet.load(path).sha256), path


# ---------------------------------------------------------------- the hypotheses file


def test_the_frozen_file_is_loaded_by_default_and_the_same_bytes_are_accepted(
    tmp_path: Path,
) -> None:
    frozen, path = _frozen(tmp_path)
    assert frozen.hypotheses() is not None
    copy_of_it = tmp_path / "copy.yaml"
    copy_of_it.write_bytes(path.read_bytes())
    found = frozen.hypotheses(copy_of_it)
    assert found is not None and found.sha256 == frozen.hypotheses_sha256


def test_another_hypotheses_file_is_refused(tmp_path: Path) -> None:
    frozen, path = _frozen(tmp_path)
    edited = copy.deepcopy(HYPOTHESES)
    edited["hypotheses"][0]["delta"] = 0.2
    other = CampaignTree(tmp_path / "other")
    other.hypotheses(edited)
    with pytest.raises(HypothesisError, match="not the campaign's frozen hypotheses"):
        frozen.hypotheses(tmp_path / "other" / HYPOTHESES_REF)
    path.write_text(path.read_text() + "\n# edited after the freeze\n")
    with pytest.raises(HypothesisError, match="not the campaign's frozen hypotheses"):
        frozen.hypotheses()  # the frozen path itself changed


@pytest.mark.parametrize("content", [b"", b"\xff\xfe not utf8", b"version: 9\n", b"[1, 2"])
def test_a_broken_or_hostile_file_is_refused_not_trusted(tmp_path: Path, content: bytes) -> None:
    frozen, _ = _frozen(tmp_path)
    bad = tmp_path / "bad.yaml"
    bad.write_bytes(content)
    with pytest.raises(HypothesisError):
        frozen.hypotheses(bad)


def test_a_missing_frozen_file_and_a_symlink_are_refused(tmp_path: Path) -> None:
    frozen, path = _frozen(tmp_path)
    link = tmp_path / "link.yaml"
    link.symlink_to(path)
    with pytest.raises(HypothesisError, match="not a regular file"):
        frozen.hypotheses(link)
    path.unlink()
    with pytest.raises(HypothesisError):
        frozen.hypotheses()


def test_a_campaign_that_froze_no_file_has_none_and_takes_a_given_one(tmp_path: Path) -> None:
    none = FrozenResults()
    assert none.rule == StoppingRule() and none.hypotheses() is None
    tree = CampaignTree(tmp_path / "t")
    tree.hypotheses()
    assert none.hypotheses(tmp_path / "t" / HYPOTHESES_REF) is not None


# ---------------------------------------------------------------- read from the database


def _start(engine: Engine, tmp_path: Path, doc: dict[str, Any]) -> tuple[CampaignTree, str]:
    tree = CampaignTree(tmp_path / "tree")
    tree.hypotheses()
    tree.prices()
    tree.write(doc)
    svc = service(engine, tree, tmp_path)
    return tree, svc.start(tree.FILE, launch=False).campaign_id


def test_the_reader_gives_the_stopping_rule_and_hypotheses_the_campaign_froze(
    engine: Engine, tmp_path: Path
) -> None:
    doc = loop_doc(min_repetitions=5, max_repetitions=11, target_half_width=0.25)
    doc["campaign"]["hypotheses"] = HYPOTHESES_REF
    tree, cid = _start(engine, tmp_path, doc)
    reader = FrozenResultsReader(CampaignStore(engine), tree.planner())
    frozen = reader.read(cid)
    assert frozen.rule == StoppingRule(5, 11, 0.25)
    assert frozen.hypotheses_path == tree.root / HYPOTHESES_REF
    assert frozen.hypotheses() is not None
    # the file is edited after the freeze: the frozen hash refuses it
    edited = copy.deepcopy(HYPOTHESES)
    edited["hypotheses"][0]["delta"] = 0.3
    tree.hypotheses(edited)
    with pytest.raises(HypothesisError):
        frozen.hypotheses()


def test_a_fixed_campaign_has_the_default_rule_and_an_unknown_one_too(
    engine: Engine, tmp_path: Path
) -> None:
    tree, cid = _start(engine, tmp_path, campaign_doc())
    reader = FrozenResultsReader(CampaignStore(engine), tree.planner())
    assert reader.read(cid) == FrozenResults()
    assert reader.read("exp_nope") == FrozenResults()  # not a campaign: nothing frozen

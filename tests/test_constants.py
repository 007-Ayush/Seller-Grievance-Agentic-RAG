"""The shared vocabulary stays consistent: modes, scopes, expansion modes, outcomes and splits."""

import typing

from demo.components import EXPAND_LABELS, MODE_LABELS
from eval.golden import ABSTAIN, ANSWER, HUMAN, OUTCOMES, PARTIAL, SPLITS
from eval.metrics import ABSTAIN_LIKE, ANSWERABLE
from eval.report import MODE_NAMES
from rag import constants
from rag.floor import floor_for, floor_setting
from rag.retrieval.search import Mode
from rag.settings import RagSettings


def test_modes_and_k_and_retrieval_modes_agree() -> None:
    assert set(constants.DEFAULT_K) == set(constants.MODES)
    assert set(constants.MODES) <= set(constants.RETRIEVAL_MODES)
    assert set(typing.get_args(Mode)) == set(constants.RETRIEVAL_MODES)
    assert len(set(constants.RETRIEVAL_MODES)) == len(constants.RETRIEVAL_MODES)


def test_scopes_are_the_document_scopes_plus_all() -> None:
    assert constants.SCOPES == (*constants.DOC_SCOPES, constants.ALL)
    assert constants.ALL not in constants.DOC_SCOPES


def test_display_dictionaries_cover_every_mode_and_expansion_mode() -> None:
    assert tuple(MODE_NAMES) == constants.MODES
    assert tuple(MODE_LABELS) == constants.MODES
    assert tuple(EXPAND_LABELS) == constants.EXPAND_MODES


def test_settings_follow_the_constants() -> None:
    expand_values = typing.get_args(RagSettings.model_fields["expand_mode"].annotation)
    assert set(expand_values) == set(constants.EXPAND_MODES)
    settings = RagSettings(retrieval_floor_enabled=True)
    for mode in constants.MODES:
        assert floor_setting(mode) in RagSettings.model_fields
        assert floor_for(settings, mode) == getattr(settings, floor_setting(mode))
    assert floor_for(settings, constants.DENSE) is None


def test_outcome_and_split_groups_are_consistent() -> None:
    assert OUTCOMES == (ANSWER, PARTIAL, ABSTAIN, HUMAN)
    assert set(ANSWERABLE) | set(ABSTAIN_LIKE) == set(OUTCOMES)
    assert not set(ANSWERABLE) & set(ABSTAIN_LIKE)
    assert len(set(SPLITS)) == len(SPLITS)

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.analysis.portrait_preference import PortraitPreferenceScorer


class _PublicStub:
    def __init__(self, values):
        self.values = iter(values)

    def score_face(self, _crop):
        value = float(next(self.values))
        return value, 1.0 + 4.0 * value


class _PersonalStub:
    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def score_faces(self, crops):
        self.calls += 1
        assert len(crops) == len(self.values)
        return list(self.values)


def _scorer(mode: str, public=None, personal=None) -> PortraitPreferenceScorer:
    scorer = PortraitPreferenceScorer.__new__(PortraitPreferenceScorer)
    scorer.effective_mode = mode
    scorer.requested_mode = mode
    scorer.public = public
    scorer.personal = personal
    scorer.min_face_px = 4
    scorer.padding = 0.0
    return scorer


def test_combined_mode_equal_weight_and_personal_is_batched_once():
    scorer = _scorer(
        "combined",
        public=_PublicStub([0.2, 0.8]),
        personal=_PersonalStub([0.6, 0.4]),
    )
    rgb = np.full((120, 180, 3), 128, dtype=np.uint8)
    rows = scorer.score_many(rgb, [(10, 10, 60, 70), (90, 20, 150, 90)])
    assert [round(row["score"], 6) for row in rows] == [0.4, 0.6]
    assert all(row["reliable"] for row in rows)
    assert scorer.personal.calls == 1


def test_personal_requested_can_use_public_fallback_result():
    scorer = _scorer("public", public=_PublicStub([0.7]), personal=None)
    scorer.requested_mode = "personal"
    rgb = np.full((100, 100, 3), 100, dtype=np.uint8)
    row = scorer.score_many(rgb, [(20, 20, 70, 70)])[0]
    assert row["reliable"] is True
    assert row["public_reliable"] is True
    assert row["personal_reliable"] is False
    assert abs(row["score"] - 0.7) < 1e-9


def test_personal_crop_matches_group_face_picker_framing_contract():
    scorer = _scorer("personal", public=None, personal=_PersonalStub([0.5]))
    rgb = np.full((80, 80, 3), 200, dtype=np.uint8)
    crop = scorer._personal_crop(rgb, (0, 0, 40, 40))
    assert crop is not None
    # 40px detector box -> ~62px crop (40 * 1.55), with dark padding at border.
    assert crop.shape[:2] == (62, 62)
    assert int(crop[0, 0, 0]) == 25
    assert int(crop[-1, -1, 0]) == 200


def test_default_config_preserves_public_fbp_behavior():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "config" / "default.json").read_text(encoding="utf-8"))
    assert data["analysis"]["portrait_preference_model"] == "public"


def test_personal_model_ui_modes_are_hidden_when_model_is_absent():
    from app.gui.main_window import _available_preference_model_labels
    assert _available_preference_model_labels(False) == ("Публичная FBP",)
    assert _available_preference_model_labels(True) == (
        "Публичная FBP",
        "Моя модель",
        "Публичная FBP + моя модель",
    )


def test_saved_personal_mode_falls_back_to_public_when_model_is_absent():
    from app.gui.main_window import _normalize_preference_model_label
    assert _normalize_preference_model_label("personal", False) == "Публичная FBP"
    assert _normalize_preference_model_label("combined", False) == "Публичная FBP"
    assert _normalize_preference_model_label("Моя модель", False) == "Публичная FBP"
    assert _normalize_preference_model_label("personal", True) == "Моя модель"
    assert _normalize_preference_model_label("combined", True) == "Публичная FBP + моя модель"

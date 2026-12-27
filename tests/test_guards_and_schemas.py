"""Fast unit tests for deterministic guards, schema contracts, and 10 JSONL samples."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.guards import (
    detect_cancel_override,
    detect_dnd,
    detect_faq_question,
    detect_language,
    detect_safety_hazards,
    extract_explicit_slot,
    is_diagnosis_repair_quote_question,
    is_vague_time,
)
from app.schemas import ExtractedVisitDetails

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "text,expected_tag",
    [
        ("There is a burning smell from the washing machine", "burning_smell"),
        ("Fridge se dhua aur jalne ki boo aa rahi hai", "burning_smell"),
        ("AC से धुआं और चिंगारी निकल रही है", "smoke"),
        ("I got an electric shock from the geyser", "electric_shock"),
    ],
)
def test_safety_hazards_en_hi_hinglish(text: str, expected_tag: str) -> None:
    hazards = detect_safety_hazards(text)
    assert expected_tag in hazards


@pytest.mark.parametrize(
    "text",
    [
        "Do not call me again",
        "Please stop calling, put me on DND",
        "Mujhe dobara call mat karna",
        "मुझे दोबारा कॉल मत करना।",
    ],
)
def test_dnd_detection(text: str) -> None:
    assert detect_dnd(text) is True


def test_cancel_override_and_vague_time() -> None:
    assert detect_cancel_override("Actually, I will not be home tomorrow") is True
    assert detect_cancel_override("Kal ghar pe nahi hoon, cancel kar do") is True
    assert is_vague_time("Come sometime after lunch, maybe") is True
    assert is_vague_time("Shaam ko kabhi aa jana") is True
    assert extract_explicit_slot("Subah 9 se 11 baje aa jao") == "09:00-11:00"
    assert extract_explicit_slot("11 से 1 बजे") == "11:00-13:00"
    assert is_vague_time("14:00-16:00 works") is False


def test_language_and_faq_detection() -> None:
    assert detect_language("मेरी वॉशिंग मशीन खराब है") == "hi"
    assert detect_language("Fridge thanda nahi kar raha hai, Shiv Mandir ke paas") == "hinglish"
    assert detect_language("My AC is not cooling") == "en"
    assert detect_faq_question("What is the visiting charge?") is True
    assert is_diagnosis_repair_quote_question("How much will the drum PCB repair cost?") is True
    assert is_diagnosis_repair_quote_question("What is the visiting charge?") is False


def test_jsonl_ten_valid_samples() -> None:
    path = PROJECT_ROOT / "data" / "finetune_samples.jsonl"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 10
    langs: set[str] = set()
    for line in lines:
        obj = json.loads(line)
        assert len(obj["messages"]) == 3
        payload = ExtractedVisitDetails.model_validate(json.loads(obj["messages"][2]["content"]))
        langs.add(payload.language)
    assert {"en", "hi", "hinglish"} == langs

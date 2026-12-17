"""Automated tests for speech grammar/sensibility correction and transcript storage."""

import json
from pathlib import Path

from analytics import SessionAnalytics
from config import SpeechConfig
from detector import DetectionResult
from speech_assistant import SpeechRecognizerWorker, SpeechStorage, correct_speech_text


def test_correct_speech_removes_fillers_and_duplicates() -> None:
    res = correct_speech_text("uh um i i am testing the the camera")
    assert res.raw_text == "uh um i i am testing the the camera"
    assert res.corrected_text == "I am testing the camera."
    assert "Removed filler words" in res.corrections
    assert "Removed repeated words" in res.corrections


def test_correct_speech_fixes_grammar_articles_and_questions() -> None:
    stmt = correct_speech_text("he don't has a apple and she are more better")
    assert stmt.corrected_text == "He doesn't have an apple and she is better."

    tense = correct_speech_text("im gonna discuss about it because i didn't went there")
    assert tense.corrected_text == "I'm going to discuss it because I didn't go there."

    question = correct_speech_text("what is your name")
    assert question.corrected_text == "What is your name?"

    extra = correct_speech_text("we was there and i should of brought alot of notes")
    assert extra.corrected_text == "We were there and I should have brought a lot of notes."


def test_speech_storage_and_worker_pipeline(tmp_path: Path) -> None:
    json_p = tmp_path / "speech_transcript.json"
    txt_p = tmp_path / "speech_transcript.txt"
    storage = SpeechStorage(json_path=json_p, txt_path=txt_p)
    worker = SpeechRecognizerWorker(
        config=SpeechConfig(transcript_json=json_p, transcript_txt=txt_p),
        storage=storage,
    )

    entry = worker.process_text("uh hello i is ready")
    assert entry is not None
    assert entry.corrected_text == "Hello I am ready."

    status = worker.get_status()
    assert status.total_utterances == 1
    assert status.latest_corrected == "Hello I am ready."

    saved_json = json.loads(json_p.read_text(encoding="utf-8"))
    assert len(saved_json) == 1
    assert saved_json[0]["corrected_text"] == "Hello I am ready."
    assert "Hello I am ready." in txt_p.read_text(encoding="utf-8")

    # Verify analytics includes speech transcript entries
    analytics = SessionAnalytics()
    analytics.record(DetectionResult(), fps=20.0)
    analytics.set_speech_entries(storage.get_all())
    exported = analytics.export(tmp_path)
    summary = json.loads(exported["json"].read_text(encoding="utf-8"))
    assert summary["speech_count"] == 1
    assert "Hello I am ready." in exported["html"].read_text(encoding="utf-8")

    worker.reset()
    assert worker.get_status().total_utterances == 0

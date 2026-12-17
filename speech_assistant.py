"""Real-time speech recognition, grammar/sensibility correction, and transcript storage."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from config import SpeechConfig

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional runtime audio dependency
    sd = None  # type: ignore[assignment]

try:
    import speech_recognition as sr
except Exception:  # pragma: no cover
    sr = None  # type: ignore[assignment]


@dataclass
class SpeechCorrectionResult:
    """Raw spoken text alongside its grammatically corrected sensible sentence."""

    raw_text: str
    corrected_text: str
    corrections: list[str]


@dataclass
class SpeechEntry:
    """Persisted speech utterance record."""

    timestamp: str
    raw_text: str
    corrected_text: str
    corrections: list[str]


@dataclass
class SpeechStatus:
    """Current speech listener state exposed to the HUD and analytics."""

    enabled: bool = True
    listening: bool = False
    status_label: str = "Ready"
    latest_raw: str = ""
    latest_corrected: str = ""
    latest_corrections: list[str] = None  # type: ignore[assignment]
    total_utterances: int = 0

    def __post_init__(self) -> None:
        if self.latest_corrections is None:
            self.latest_corrections = []


_FILLER_RE = re.compile(r"\b(?:uh+|um+|er+|erm+|hmm+|ah+)\b,?", re.IGNORECASE)
_REPEATED_WORD_RE = re.compile(r"\b([a-zA-Z]+)(?:\s+\1\b)+", re.IGNORECASE)

_SLANG_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bgonna\b", re.IGNORECASE), "going to"),
    (re.compile(r"\bwanna\b", re.IGNORECASE), "want to"),
    (re.compile(r"\bgotta\b", re.IGNORECASE), "got to"),
    (re.compile(r"\bkinda\b", re.IGNORECASE), "kind of"),
    (re.compile(r"\bsorta\b", re.IGNORECASE), "sort of"),
    (re.compile(r"\blemme\b", re.IGNORECASE), "let me"),
    (re.compile(r"\bgimme\b", re.IGNORECASE), "give me"),
    (re.compile(r"\bim\b", re.IGNORECASE), "I'm"),
    (re.compile(r"\bive\b", re.IGNORECASE), "I've"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "don't"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "can't"),
    (re.compile(r"\bwont\b", re.IGNORECASE), "won't"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "didn't"),
    (re.compile(r"\bisnt\b", re.IGNORECASE), "isn't"),
    (re.compile(r"\barent\b", re.IGNORECASE), "aren't"),
    (re.compile(r"\bwasnt\b", re.IGNORECASE), "wasn't"),
    (re.compile(r"\bwerent\b", re.IGNORECASE), "weren't"),
    (re.compile(r"\bhavent\b", re.IGNORECASE), "haven't"),
    (re.compile(r"\bhasnt\b", re.IGNORECASE), "hasn't"),
    (re.compile(r"\bcouldnt\b", re.IGNORECASE), "couldn't"),
    (re.compile(r"\bwouldnt\b", re.IGNORECASE), "wouldn't"),
    (re.compile(r"\bshouldnt\b", re.IGNORECASE), "shouldn't"),
    (re.compile(r"\bthats\b", re.IGNORECASE), "that's"),
    (re.compile(r"\bwhats\b", re.IGNORECASE), "what's"),
    (re.compile(r"\bheres\b", re.IGNORECASE), "here's"),
    (re.compile(r"\btheres\b", re.IGNORECASE), "there's"),
]

_GRAMMAR_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bi\s+(?:is|are)\b", re.IGNORECASE), "I am"),
    (re.compile(r"\b(you|we|they)\s+is\b", re.IGNORECASE), r"\1 are"),
    (re.compile(r"\b(he|she|it)\s+are\b", re.IGNORECASE), r"\1 is"),
    (re.compile(r"\b(he|she|it)\s+don't\b", re.IGNORECASE), r"\1 doesn't"),
    (re.compile(r"\b(don't|do not|doesn't|does not|didn't|did not)\s+has\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(don't|do not|doesn't|does not|didn't|did not)\s+(knows|goes|wants|needs|likes|works|makes)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {m.group(2)[:-1]}"),
    (re.compile(r"\b(i|you|we|they)\s+has\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(he|she|it)\s+have\b", re.IGNORECASE), r"\1 has"),
    (re.compile(r"\b(you|we|they)\s+was\b", re.IGNORECASE), r"\1 were"),
    (re.compile(r"\bi\s+ain't\b", re.IGNORECASE), "I am not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "isn't"),
    (re.compile(r"\b(should|could|would)\s+of\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\bi\s+seen\b", re.IGNORECASE), "I saw"),
    (re.compile(r"\balot\b", re.IGNORECASE), "a lot"),
    (re.compile(r"\byour\s+welcome\b", re.IGNORECASE), "you're welcome"),
    (re.compile(r"\bthere\s+is\s+(many|several|multiple|two|three|four|five)\b", re.IGNORECASE), r"there are \1"),
    (re.compile(r"\b(didn't|did not)\s+went\b", re.IGNORECASE), r"\1 go"),
    (re.compile(r"\b(didn't|did not)\s+saw\b", re.IGNORECASE), r"\1 see"),
    (re.compile(r"\b(didn't|did not)\s+came\b", re.IGNORECASE), r"\1 come"),
    (re.compile(r"\b(didn't|did not)\s+took\b", re.IGNORECASE), r"\1 take"),
    (re.compile(r"\bdid\s+went\b", re.IGNORECASE), "went"),
    (re.compile(r"\bmore\s+better\b", re.IGNORECASE), "better"),
    (re.compile(r"\bmost\s+best\b", re.IGNORECASE), "best"),
    (re.compile(r"\bcan\s+able\s+to\b", re.IGNORECASE), "can"),
    (re.compile(r"\breturn\s+back\b", re.IGNORECASE), "return"),
    (re.compile(r"\bdiscuss\s+about\b", re.IGNORECASE), "discuss"),
    (re.compile(r"\bits\s+(a|an|the|very|really|so|good|bad|working|not|fine|okay)\b", re.IGNORECASE), r"it's \1"),
]

_VOWEL_SOUND_EXCEPTIONS = ("university", "user", "unit", "unique", "european", "one", "once", "useful")
_SILENT_H_WORDS = ("hour", "hours", "honest", "honor", "honour", "heir")

_QUESTION_STARTERS = {
    "what", "where", "when", "why", "who", "whom", "whose", "which", "how",
    "is", "are", "am", "was", "were", "do", "does", "did",
    "can", "could", "will", "would", "should", "have", "has",
}


def _fix_articles(text: str) -> tuple[str, bool]:
    changed = False

    def replace_article(match: re.Match[str]) -> str:
        nonlocal changed
        article = match.group(1)
        word = match.group(2)
        lower_w = word.lower()

        starts_vowel_sound = (
            lower_w[0] in "aeiou" and not lower_w.startswith(_VOWEL_SOUND_EXCEPTIONS)
        ) or lower_w.startswith(_SILENT_H_WORDS)

        desired = "an" if starts_vowel_sound else "a"
        if article.isupper():
            desired = desired.upper()
        elif article[0].isupper():
            desired = desired.capitalize()

        if desired.lower() != article.lower():
            changed = True
            return f"{desired} {word}"
        return match.group(0)

    updated = re.sub(r"\b(a|an)\s+([a-zA-Z]+)\b", replace_article, text, flags=re.IGNORECASE)
    return updated, changed


def correct_speech_text(raw_text: str) -> SpeechCorrectionResult:
    """Clean filler words, fix grammar/agreement/articles, and format into a sensible sentence."""
    cleaned_raw = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not cleaned_raw:
        return SpeechCorrectionResult(raw_text="", corrected_text="", corrections=[])

    corrections: list[str] = []
    text = cleaned_raw

    # 1. Remove spoken fillers (uh, um, er, hmm)
    no_fillers = _FILLER_RE.sub("", text)
    no_fillers = re.sub(r"\s+([,?.!])", r"\1", no_fillers)
    no_fillers = re.sub(r"\s+", " ", no_fillers).strip(" ,")
    if no_fillers and no_fillers != text:
        corrections.append("Removed filler words")
        text = no_fillers

    # 2. Collapse consecutive duplicate words (e.g. "I I am")
    deduped = _REPEATED_WORD_RE.sub(r"\1", text)
    if deduped != text:
        corrections.append("Removed repeated words")
        text = deduped

    # 3. Expand/fix spoken contractions & shorthand
    before_slang = text
    for pattern, repl in _SLANG_REPLACEMENTS:
        text = pattern.sub(repl, text)
    if text != before_slang:
        corrections.append("Normalized contractions")

    # 4. Subject-verb agreement, tense, and redundant wording
    before_grammar = text
    for pattern, repl in _GRAMMAR_RULES:
        text = pattern.sub(repl, text)
    if text != before_grammar:
        corrections.append("Fixed grammar/agreement")

    # 5. Fix a/an article agreement
    text, article_changed = _fix_articles(text)
    if article_changed:
        corrections.append("Fixed a/an article")

    # 6. Capitalize standalone 'i' and sentence starts
    before_caps = text
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\bi'(m|ve|ll|d)\b", lambda m: f"I'{m.group(1)}", text)
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    if text != before_caps:
        corrections.append("Fixed capitalization")

    # 7. Sensible sentence ending punctuation
    if text and text[-1] not in ".!?":
        first_word = re.split(r"[\s,']+", text.lower())[0]
        punct = "?" if first_word in _QUESTION_STARTERS else "."
        text = f"{text}{punct}"
        corrections.append("Added punctuation")

    return SpeechCorrectionResult(
        raw_text=cleaned_raw,
        corrected_text=text,
        corrections=corrections,
    )


class SpeechStorage:
    """Thread-safe in-memory and file-backed storage for spoken & corrected transcripts."""

    def __init__(
        self,
        json_path: str | Path | None = None,
        txt_path: str | Path | None = None,
    ) -> None:
        self.json_path = Path(json_path) if json_path is not None else None
        self.txt_path = Path(txt_path) if txt_path is not None else None
        self._lock = threading.Lock()
        self._entries: list[SpeechEntry] = []

    def add(self, result: SpeechCorrectionResult) -> SpeechEntry:
        entry = SpeechEntry(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            raw_text=result.raw_text,
            corrected_text=result.corrected_text,
            corrections=list(result.corrections),
        )
        with self._lock:
            self._entries.append(entry)
            self._persist_locked()
        return entry

    def get_all(self) -> list[SpeechEntry]:
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._persist_locked()

    def _persist_locked(self) -> None:
        if self.json_path is not None:
            self.json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [asdict(e) for e in self._entries]
            self.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if self.txt_path is not None:
            self.txt_path.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for e in self._entries:
                lines.append(f"[{e.timestamp}]")
                lines.append(f"  Raw:       {e.raw_text}")
                lines.append(f"  Corrected: {e.corrected_text}")
                if e.corrections:
                    lines.append(f"  Fixes:     {', '.join(e.corrections)}")
                lines.append("")
            self.txt_path.write_text("\n".join(lines), encoding="utf-8")


class SpeechRecognizerWorker:
    """Non-blocking background speech listener using sounddevice + SpeechRecognition."""

    def __init__(
        self,
        config: SpeechConfig | None = None,
        storage: SpeechStorage | None = None,
        transcribe_fn: Callable[[np.ndarray, int], str | None] | None = None,
    ) -> None:
        self.config = config or SpeechConfig()
        self.storage = storage or SpeechStorage(
            json_path=self.config.transcript_json,
            txt_path=self.config.transcript_txt,
        )
        self._transcribe_fn = transcribe_fn
        self._enabled = self.config.enabled_by_default
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._status = SpeechStatus(enabled=self._enabled, status_label="Idle" if not self._enabled else "Starting")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not self._can_capture_audio() and self._transcribe_fn is None:
            with self._lock:
                self._status.listening = False
                self._status.status_label = "Mic Unavailable"
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="SpeechWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def toggle(self) -> bool:
        with self._lock:
            self._enabled = not self._enabled
            self._status.enabled = self._enabled
            if not self._enabled:
                self._status.listening = False
                self._status.status_label = "Paused (Press V)"
            else:
                self._status.status_label = "Listening"
        return self._enabled

    def reset(self) -> None:
        self.storage.clear()
        with self._lock:
            self._status.latest_raw = ""
            self._status.latest_corrected = ""
            self._status.latest_corrections = []
            self._status.total_utterances = 0

    def process_text(self, raw_text: str) -> SpeechEntry | None:
        """Correct and store a recognized spoken phrase immediately."""
        corrected = correct_speech_text(raw_text)
        if not corrected.corrected_text:
            return None
        entry = self.storage.add(corrected)
        with self._lock:
            self._status.latest_raw = entry.raw_text
            self._status.latest_corrected = entry.corrected_text
            self._status.latest_corrections = list(entry.corrections)
            self._status.total_utterances = len(self.storage.get_all())
        return entry

    def get_status(self) -> SpeechStatus:
        with self._lock:
            return SpeechStatus(
                enabled=self._status.enabled,
                listening=self._status.listening,
                status_label=self._status.status_label,
                latest_raw=self._status.latest_raw,
                latest_corrected=self._status.latest_corrected,
                latest_corrections=list(self._status.latest_corrections),
                total_utterances=self._status.total_utterances,
            )

    def _can_capture_audio(self) -> bool:
        if sd is None or sr is None:
            return False
        try:
            devices = sd.query_devices()
            return any(d.get("max_input_channels", 0) > 0 for d in devices)
        except Exception:
            return False

    def _default_transcribe(self, pcm_int16: np.ndarray, sample_rate: int) -> str | None:
        if sr is None:
            return None
        # Peak-normalize quiet microphone recordings before recognition for higher accuracy.
        arr = pcm_int16.astype(np.float32)
        peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if peak > 50.0:
            scale = min(6.0, 26000.0 / peak)
            arr = np.clip(arr * scale, -32767.0, 32767.0)
        normalized_pcm = arr.astype(np.int16)

        recognizer = sr.Recognizer()
        audio_data = sr.AudioData(normalized_pcm.tobytes(), sample_rate, 2)
        try:
            return recognizer.recognize_google(audio_data, language=self.config.language)
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            with self._lock:
                self._status.status_label = "Speech API Offline"
            return None

    def _run_loop(self) -> None:  # pragma: no cover - hardware microphone loop
        # Continuous VAD-endpointed capture: 100ms blocks with 0.5s pre-roll buffer
        # so full sentences are transcribed without mid-word truncation.
        block_size = max(800, int(self.config.sample_rate * 0.1))
        pre_roll: deque[np.ndarray] = deque(maxlen=5)
        utterance_blocks: list[np.ndarray] = []
        speaking = False
        last_voice_time = 0.0
        noise_floor = self.config.energy_threshold
        transcribe = self._transcribe_fn or self._default_transcribe

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=block_size,
            ) as stream:
                while not self._stop_event.is_set():
                    with self._lock:
                        active = self._enabled
                    if not active:
                        speaking = False
                        utterance_blocks.clear()
                        pre_roll.clear()
                        time.sleep(0.15)
                        continue

                    data, _ = stream.read(block_size)
                    block = data.copy().reshape(-1)
                    rms = float(np.sqrt(np.mean((block.astype(np.float32) / 32768.0) ** 2)))
                    now = time.perf_counter()

                    threshold = max(self.config.energy_threshold, noise_floor * 2.2)

                    if rms >= threshold:
                        if not speaking:
                            speaking = True
                            utterance_blocks.extend(pre_roll)
                            with self._lock:
                                self._status.status_label = "Speaking..."
                        utterance_blocks.append(block)
                        last_voice_time = now
                    elif speaking:
                        utterance_blocks.append(block)
                        elapsed_silence = now - last_voice_time
                        total_samples = sum(len(b) for b in utterance_blocks)
                        if elapsed_silence >= 0.75 or total_samples >= self.config.sample_rate * 10:
                            speaking = False
                            pcm = np.concatenate(utterance_blocks)
                            utterance_blocks.clear()
                            if len(pcm) >= int(self.config.sample_rate * 0.35):
                                with self._lock:
                                    self._status.status_label = "Recognizing..."
                                text = transcribe(pcm, self.config.sample_rate)
                                if text:
                                    self.process_text(text)
                            with self._lock:
                                self._status.listening = True
                                self._status.status_label = "Listening..."
                    else:
                        noise_floor = 0.92 * noise_floor + 0.08 * rms
                        pre_roll.append(block)
                        with self._lock:
                            self._status.listening = True
                            self._status.status_label = "Listening..."
        except Exception:
            with self._lock:
                self._status.listening = False
                self._status.status_label = "Mic Error"
            time.sleep(0.5)

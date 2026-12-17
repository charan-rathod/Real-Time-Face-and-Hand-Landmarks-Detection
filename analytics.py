"""Session analytics collector and HTML/JSON/CSV dashboard exporter."""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class FrameMetric:
    """One sampled telemetry point for session analytics."""

    elapsed_sec: float
    fps: float
    ear: float
    mar: float
    emotion: str
    drowsiness_status: str
    left_gesture: str
    right_gesture: str
    left_sign: str
    right_sign: str
    posture: str
    squat_count: int
    mouse_action: str


class SessionAnalytics:
    """Aggregates real-time session telemetry and exports reports + HTML dashboard."""

    def __init__(self, max_samples: int = 1800) -> None:
        self.max_samples = max_samples
        self._start_time = time.perf_counter()
        self.total_frames = 0
        self.fps_sum = 0.0
        self.blink_count = 0
        self.blink_rate_per_min = 0.0
        self.yawn_count = 0
        self.drowsiness_alerts = 0
        self._was_drowsy = False
        self.squat_count = 0
        self.mouse_clicks = 0

        self.emotion_counts: Counter[str] = Counter()
        self.gesture_counts: Counter[str] = Counter()
        self.sign_counts: Counter[str] = Counter()
        self.posture_counts: Counter[str] = Counter()
        self.samples: list[FrameMetric] = []
        self.speech_entries: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.__init__(max_samples=self.max_samples)

    def record(self, result: Any, fps: float) -> None:
        """Record metrics from a DetectionResult frame."""
        self.total_frames += 1
        self.fps_sum += float(fps)

        fa = result.face_analysis
        dr = result.drowsiness
        pr = result.posture
        ma = result.mouse_action

        self.blink_count = fa.blink_count
        self.blink_rate_per_min = fa.blink_rate_per_min
        self.yawn_count = dr.yawn_count
        self.squat_count = pr.squat_count

        if dr.is_drowsy and not self._was_drowsy:
            self.drowsiness_alerts += 1
        self._was_drowsy = dr.is_drowsy

        if ma.action in ("Left Click", "Right Click"):
            self.mouse_clicks += 1

        emotion = result.expression.label if getattr(result, "expression", None) and result.expression.label != "Unknown" else fa.emotion
        if fa.detected and emotion != "Unknown":
            self.emotion_counts[emotion] += 1

        for g in (result.left_gesture, result.right_gesture):
            if g not in ("None", "Unknown"):
                self.gesture_counts[g] += 1

        for s in (result.left_sign.sign, result.right_sign.sign):
            if s not in ("None", "Unknown"):
                self.sign_counts[s] += 1

        if pr.detected and pr.posture not in ("Not Detected",):
            self.posture_counts[pr.posture] += 1

        sample = FrameMetric(
            elapsed_sec=round(time.perf_counter() - self._start_time, 2),
            fps=round(float(fps), 2),
            ear=round(fa.avg_ear, 3),
            mar=round(fa.mouth_aspect_ratio, 3),
            emotion=emotion,
            drowsiness_status=dr.status,
            left_gesture=result.left_gesture,
            right_gesture=result.right_gesture,
            left_sign=result.left_sign.sign,
            right_sign=result.right_sign.sign,
            posture=pr.posture,
            squat_count=pr.squat_count,
            mouse_action=ma.action,
        )
        if len(self.samples) < self.max_samples:
            self.samples.append(sample)
        else:
            self.samples.pop(0)
            self.samples.append(sample)

    def set_speech_entries(self, entries: list[Any]) -> None:
        """Attach stored speech utterances for inclusion in exported reports."""
        self.speech_entries = [asdict(e) if hasattr(e, "__dataclass_fields__") else dict(e) for e in entries]

    def summary(self) -> dict[str, Any]:
        duration = round(time.perf_counter() - self._start_time, 2)
        avg_fps = round(self.fps_sum / self.total_frames, 2) if self.total_frames > 0 else 0.0
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "duration_seconds": duration,
            "total_frames": self.total_frames,
            "average_fps": avg_fps,
            "blink_count": self.blink_count,
            "blink_rate_per_min": round(self.blink_rate_per_min, 2),
            "yawn_count": self.yawn_count,
            "drowsiness_alerts": self.drowsiness_alerts,
            "squat_count": self.squat_count,
            "mouse_clicks": self.mouse_clicks,
            "speech_count": len(self.speech_entries),
            "emotion_counts": dict(self.emotion_counts),
            "gesture_counts": dict(self.gesture_counts),
            "sign_counts": dict(self.sign_counts),
            "posture_counts": dict(self.posture_counts),
            "speech_entries": self.speech_entries,
        }

    def export(self, output_dir: str | Path) -> dict[str, Path]:
        """Export summary JSON, timeline CSV, and an interactive HTML analytics dashboard."""
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)

        summary_data = self.summary()
        json_path = directory / "session_summary.json"
        csv_path = directory / "session_timeline.csv"
        html_path = directory / "analytics_dashboard.html"

        json_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            fieldnames = list(FrameMetric.__dataclass_fields__.keys())
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.samples:
                writer.writerow(asdict(row))

        html_path.write_text(self._build_dashboard_html(summary_data), encoding="utf-8")
        return {"json": json_path, "csv": csv_path, "html": html_path}

    def _build_dashboard_html(self, summary_data: dict[str, Any]) -> str:
        payload = json.dumps(summary_data)
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Human Interaction System — Session Analytics</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; background: #0b0e14; color: #eef2f7; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 1.4rem; }}
    .sub {{ color: #93a1b8; font-size: 0.9rem; margin-bottom: 20px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #131823; border: 1px solid #252f42; border-radius: 10px; padding: 14px; }}
    .label {{ color: #93a1b8; font-size: 0.78rem; text-transform: uppercase; }}
    .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: #38bdf8; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
    .bar-row {{ display: flex; justify-content: space-between; font-size: 0.85rem; margin: 8px 0 4px; }}
    .bar-bg {{ height: 8px; background: #1e2638; border-radius: 99px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: #34d399; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>AI Human Interaction System — Session Analytics Report</h1>
    <div class="sub">Generated: {summary_data["generated_at"]} &bull; Duration: {summary_data["duration_seconds"]}s</div>
    <div class="kpis" id="kpis"></div>
    <div class="grid" id="charts"></div>
    <div class="card" style="margin-top:14px;">
      <div class="label">Speech Recognition &amp; Corrected Transcripts</div>
      <div id="speechList" style="margin-top:8px;font-size:0.86rem;"></div>
    </div>
  </div>
  <script>
    const data = {payload};
    const kpiList = [
      ['Total Frames', data.total_frames],
      ['Average FPS', data.average_fps],
      ['Total Blinks', data.blink_count],
      ['Blink Rate (/min)', data.blink_rate_per_min],
      ['Yawns', data.yawn_count],
      ['Drowsy Alerts', data.drowsiness_alerts],
      ['Squats Counted', data.squat_count],
      ['Mouse Clicks', data.mouse_clicks],
      ['Speech Utterances', data.speech_count || 0],
    ];
    document.getElementById('kpis').innerHTML = kpiList.map(([k, v]) =>
      `<div class="card"><div class="label">${{k}}</div><div class="val">${{v}}</div></div>`
    ).join('');

    const sections = [
      ['Facial Expressions (ML)', data.emotion_counts],
      ['Hand Gestures', data.gesture_counts],
      ['Sign Language (Limited Vocab)', data.sign_counts],
      ['Body Posture', data.posture_counts],
    ];
    document.getElementById('charts').innerHTML = sections.map(([title, obj]) => {{
      const entries = Object.entries(obj).sort((a, b) => b[1] - a[1]);
      const max = Math.max(1, ...entries.map(e => e[1]));
      const rows = entries.length ? entries.map(([k, v]) =>
        `<div class="bar-row"><span>${{k}}</span><strong>${{v}}</strong></div>` +
        `<div class="bar-bg"><div class="bar-fill" style="width:${{(v / max * 100).toFixed(1)}}%"></div></div>`
      ).join('') : '<div style="color:#93a1b8;font-size:0.85rem;margin-top:8px;">No events recorded</div>';
      return `<div class="card"><div class="label">${{title}}</div>${{rows}}</div>`;
    }}).join('');

    const speech = data.speech_entries || [];
    document.getElementById('speechList').innerHTML = speech.length ? speech.map(s =>
      `<div style="padding:8px 0;border-bottom:1px solid #252f42;">
        <div style="color:#93a1b8;font-size:0.76rem;">${{s.timestamp}} &bull; Raw: ${{s.raw_text}}</div>
        <div style="color:#34d399;font-weight:600;margin-top:2px;">Corrected: ${{s.corrected_text}}</div>
      </div>`
    ).join('') : '<div style="color:#93a1b8;">No speech transcripts recorded</div>';
  </script>
</body>
</html>"""

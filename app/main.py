from __future__ import annotations

import math
import tempfile
import threading
from pathlib import Path
from typing import Optional

import demucs.api
import librosa
import numpy as np
from scipy.ndimage import median_filter
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

app = FastAPI(
    title="Pitch Server",
    description="Extract a vocal pitch track from an uploaded MP3 file.",
    version="0.1.0",
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_separator = None
_separator_lock = threading.Lock()


def midi_to_note(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def get_separator() -> demucs.api.Separator:
    global _separator
    if _separator is None:
        _separator = demucs.api.Separator(model="htdemucs", device="cpu", shifts=1)
    return _separator


@app.post("/analyze")
def analyze_audio(
    file: UploadFile = File(...),
    include_frames: bool = Query(False, description="附加每 0.1 秒取樣的音高資料"),
) -> dict:
    """Separate vocals from an MP3 upload, then estimate the vocal pitch track."""
    if not file.filename or not file.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=415, detail="目前只接受 MP3 音檔")

    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="音檔大小上限為 25 MB")
    if not raw:
        raise HTTPException(status_code=400, detail="上傳的音檔是空的")

    try:
        # Demucs/torchaudio decodes MP3 and extracts the vocal stem. Keep the
        # model cached, and serialize access because one model serves requests.
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_audio = Path(temp_dir) / "upload.mp3"
            temp_audio.write_bytes(raw)
            with _separator_lock:
                separator = get_separator()
                _, separated = separator.separate_audio_file(str(temp_audio))
        vocals = separated["vocals"].detach().cpu().numpy()
        sample_rate = int(separator.samplerate)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="MP3 解碼或人聲分離失敗。首次執行會下載模型，請稍後重試。",
        ) from exc

    mono = np.mean(vocals, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(mono).all():
        raise HTTPException(status_code=400, detail="分離後的人聲包含無效音訊數值")
    if len(mono) < sample_rate * 0.05:
        raise HTTPException(status_code=400, detail="音檔至少需要 0.05 秒")

    # pYIN estimates one fundamental pitch at a time, which suits a solo voice
    # or instrument. The hop size sets the output spacing to about 5.8 ms.
    hop_length = 256
    try:
        f0, voiced_flag, voiced_probability = librosa.pyin(
            mono,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sample_rate,
            frame_length=2048,
            hop_length=hop_length,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail="人聲音高分析失敗") from exc

    frame_times = np.arange(len(f0), dtype=np.float64) * hop_length / sample_rate
    frame_midi = np.full(len(f0), -1, dtype=np.int32)
    voiced = voiced_flag & np.isfinite(f0)
    frame_midi[voiced] = np.rint(librosa.hz_to_midi(f0[voiced])).astype(np.int32)

    # Reduce frame-to-frame octave/semitone flicker from the vocal separator.
    # Nine frames are about 52 ms at the current hop size.
    if len(frame_midi) >= 9:
        frame_midi = median_filter(frame_midi, size=9, mode="nearest")

    # Bridge short unvoiced gaps only when the same note is present on both sides.
    max_gap = max(1, round(0.12 * sample_rate / hop_length))
    index = 0
    while index < len(frame_midi):
        if frame_midi[index] >= 0:
            index += 1
            continue
        gap_start = index
        while index < len(frame_midi) and frame_midi[index] < 0:
            index += 1
        gap_size = index - gap_start
        if (
            gap_size <= max_gap
            and gap_start > 0
            and index < len(frame_midi)
            and frame_midi[gap_start - 1] == frame_midi[index]
        ):
            frame_midi[gap_start:index] = frame_midi[gap_start - 1]

    # Collapse adjacent frames with the same estimated note into readable events.
    note_events = []
    start = None
    current_midi = None
    for index in range(len(frame_midi) + 1):
        midi = int(frame_midi[index]) if index < len(frame_midi) and frame_midi[index] >= 0 else None
        if midi != current_midi:
            if current_midi is not None and start is not None:
                end = index * hop_length / sample_rate
                valid_slice = slice(start, index)
                if end - frame_times[start] >= 0.06:
                    pitch_values = f0[valid_slice]
                    pitch_values = pitch_values[np.isfinite(pitch_values)]
                    if len(pitch_values) == 0:
                        pitch_values = np.asarray([librosa.midi_to_hz(current_midi)])
                    note_events.append(
                        {
                            "start_seconds": round(float(frame_times[start]), 3),
                            "end_seconds": round(min(end, len(mono) / sample_rate), 3),
                            "note": midi_to_note(current_midi),
                            "midi": current_midi,
                            "pitch_hz": round(float(np.median(pitch_values)), 2),
                            "confidence": round(float(np.mean(voiced_probability[valid_slice])), 3),
                        }
                    )
            start = index if midi is not None else None
            current_midi = midi

    result = {
        "filename": file.filename,
        "source": "vocals",
        "sample_rate": int(sample_rate),
        "duration_seconds": round(len(mono) / sample_rate, 3),
        "note_events": note_events,
    }

    if include_frames:
        stride = max(1, round(0.1 * sample_rate / hop_length))
        frames = []
        for index in range(0, len(f0), stride):
            midi = int(frame_midi[index]) if frame_midi[index] >= 0 else None
            pitch_hz = float(f0[index]) if midi is not None and voiced[index] else (
                float(librosa.midi_to_hz(midi)) if midi is not None else None
            )
            frames.append(
                {
                    "time_seconds": round(float(frame_times[index]), 3),
                    "pitch_hz": round(pitch_hz, 2) if pitch_hz is not None else None,
                    "note": midi_to_note(midi) if midi is not None else None,
                    "confidence": round(float(voiced_probability[index]), 3),
                }
            )
        result["frames"] = frames

    return result


def find_similar_sections(events_a: list[dict], events_b: list[dict]) -> list[dict]:
    """Find matching vocal melody contours while allowing small note changes."""
    notes_a = [event for event in events_a if "midi" in event]
    notes_b = [event for event in events_b if "midi" in event]
    intervals_a = [notes_a[i + 1]["midi"] - notes_a[i]["midi"] for i in range(len(notes_a) - 1)]
    intervals_b = [notes_b[i + 1]["midi"] - notes_b[i]["midi"] for i in range(len(notes_b) - 1)]

    # Seed on six note-to-note intervals. A one-semitone tolerance handles a
    # few altered notes; comparing intervals ignores an overall transposition.
    anchor_size = 6
    if len(intervals_a) < anchor_size or len(intervals_b) < anchor_size:
        return []

    candidates = []
    for start_a in range(len(intervals_a) - anchor_size + 1):
        for start_b in range(len(intervals_b) - anchor_size + 1):
            anchor_diffs = [
                abs(intervals_a[start_a + offset] - intervals_b[start_b + offset])
                for offset in range(anchor_size)
            ]
            if max(anchor_diffs) > 1:
                continue

            # Keep only maximal runs so one passage does not produce many
            # shorter overlapping matches.
            if (
                start_a > 0
                and start_b > 0
                and abs(intervals_a[start_a - 1] - intervals_b[start_b - 1]) <= 1
            ):
                continue

            length = anchor_size
            total_difference = sum(anchor_diffs)
            while (
                start_a + length < len(intervals_a)
                and start_b + length < len(intervals_b)
            ):
                difference = abs(intervals_a[start_a + length] - intervals_b[start_b + length])
                if difference > 1:
                    break
                total_difference += difference
                length += 1

            note_count = length + 1
            start_event_a = notes_a[start_a]
            end_event_a = notes_a[start_a + length]
            start_event_b = notes_b[start_b]
            end_event_b = notes_b[start_b + length]
            duration_a = end_event_a["end_seconds"] - start_event_a["start_seconds"]
            duration_b = end_event_b["end_seconds"] - start_event_b["start_seconds"]
            score = 1.0 - total_difference / (2.0 * length)
            candidates.append(
                {
                    "song_a": {
                        "start_seconds": start_event_a["start_seconds"],
                        "end_seconds": end_event_a["end_seconds"],
                    },
                    "song_b": {
                        "start_seconds": start_event_b["start_seconds"],
                        "end_seconds": end_event_b["end_seconds"],
                    },
                    "matched_notes": note_count,
                    "melody_similarity": round(score, 3),
                    "tempo_ratio_b_to_a": round(duration_b / duration_a, 3) if duration_a > 0 else None,
                }
            )

    candidates.sort(key=lambda item: (item["matched_notes"], item["melody_similarity"]), reverse=True)
    selected = []
    for candidate in candidates:
        a = candidate["song_a"]
        b = candidate["song_b"]
        overlaps_existing = False
        for existing in selected:
            ea = existing["song_a"]
            eb = existing["song_b"]
            overlap_a = max(0.0, min(a["end_seconds"], ea["end_seconds"]) - max(a["start_seconds"], ea["start_seconds"]))
            overlap_b = max(0.0, min(b["end_seconds"], eb["end_seconds"]) - max(b["start_seconds"], eb["start_seconds"]))
            duration_a = min(a["end_seconds"] - a["start_seconds"], ea["end_seconds"] - ea["start_seconds"])
            duration_b = min(b["end_seconds"] - b["start_seconds"], eb["end_seconds"] - eb["start_seconds"])
            if duration_a > 0 and duration_b > 0 and overlap_a / duration_a > 0.5 and overlap_b / duration_b > 0.5:
                overlaps_existing = True
                break
        if not overlaps_existing:
            selected.append(candidate)
        if len(selected) >= 20:
            break
    return selected


@app.post("/compare")
def compare_songs(
    file_a: UploadFile = File(..., description="第一首 MP3"),
    file_b: UploadFile = File(..., description="第二首 MP3"),
) -> dict:
    """Compare vocal melody passages between two MP3 files."""
    result_a = analyze_audio(file_a, include_frames=False)
    result_b = analyze_audio(file_b, include_frames=False)
    matches = find_similar_sections(result_a["note_events"], result_b["note_events"])
    return {
        "song_a": result_a["filename"],
        "song_b": result_b["filename"],
        "comparison_basis": "vocals_only_transposition_tolerant_melody_intervals",
        "tolerance": "允許每個相鄰音程最多差 1 個半音；整體移調不影響比對",
        "minimum_match_notes": 7,
        "similar_sections": matches,
    }

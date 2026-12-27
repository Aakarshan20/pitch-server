from __future__ import annotations

import logging
import math
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

import demucs.api
import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from scipy.ndimage import median_filter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("pitch_server")

app = FastAPI(
    title="Pitch Server",
    description="Analyze and compare vocal melodies in uploaded MP3 files.",
    version="0.2.0",
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_separator = None
_separator_lock = threading.Lock()
_whisper_model = None
_whisper_lock = threading.Lock()


def midi_to_note(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


@app.get("/", include_in_schema=False)
def comparison_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def get_separator() -> demucs.api.Separator:
    global _separator
    if _separator is None:
        logger.info("Loading Demucs vocal separation model on CPU")
        _separator = demucs.api.Separator(model="htdemucs", device="cpu", shifts=1)
    return _separator


def get_whisper_model() -> Any:
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        logger.info("Loading Faster-Whisper small multilingual model on CPU (int8)")
        _whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    return _whisper_model


def transcribe_vocals(vocals: np.ndarray, sample_rate: int, filename: str) -> tuple[list[dict], Optional[str]]:
    mono = np.mean(vocals, axis=0).astype(np.float32, copy=False)
    audio_16k = librosa.resample(mono, orig_sr=sample_rate, target_sr=16000)
    with _whisper_lock:
        model = get_whisper_model()
        logger.info("Transcribing vocal stem: %s", filename)
        segments, info = model.transcribe(
            audio_16k,
            beam_size=5,
            word_timestamps=True,
            vad_filter=False,
        )
        words = []
        for segment in segments:
            if segment.words:
                for word in segment.words:
                    text = word.word.strip()
                    if text:
                        words.append(
                            {
                                "text": text,
                                "start_seconds": round(float(word.start), 3),
                                "end_seconds": round(float(word.end), 3),
                            }
                        )
            elif segment.text.strip():
                words.append(
                    {
                        "text": segment.text.strip(),
                        "start_seconds": round(float(segment.start), 3),
                        "end_seconds": round(float(segment.end), 3),
                    }
                )
    return words, getattr(info, "language", None)


@app.post("/analyze")
def analyze_audio(
    file: UploadFile = File(...),
    include_frames: bool = Query(False, description="附加每 0.1 秒取樣的音高資料"),
    include_lyrics: bool = Query(False, description="轉錄分離後的人聲並回傳詞級時間"),
) -> dict:
    """Separate vocals from an MP3 upload, then estimate vocal pitch."""
    if not file.filename or not file.filename.lower().endswith(".mp3"):
        raise HTTPException(status_code=415, detail="目前只接受 MP3 音檔")

    logger.info("Analyze started: %s", file.filename)
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="音檔大小上限為 25 MB")
    if not raw:
        raise HTTPException(status_code=400, detail="上傳的音檔是空的")

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_audio = Path(temp_dir) / "upload.mp3"
            temp_audio.write_bytes(raw)
            logger.info("Separating vocals: %s", file.filename)
            with _separator_lock:
                separator = get_separator()
                _, separated = separator.separate_audio_file(str(temp_audio))
        vocals = separated["vocals"].detach().cpu().numpy()
        sample_rate = int(separator.samplerate)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Vocal separation failed: %s", file.filename)
        raise HTTPException(
            status_code=422,
            detail="MP3 解碼或人聲分離失敗。首次執行會下載模型，請稍後重試。",
        ) from exc

    mono = np.mean(vocals, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(mono).all():
        raise HTTPException(status_code=400, detail="分離後的人聲包含無效音訊數值")
    if len(mono) < sample_rate * 0.05:
        raise HTTPException(status_code=400, detail="音檔至少需要 0.05 秒")

    logger.info("Estimating vocal pitch: %s", file.filename)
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
        logger.exception("Pitch estimation failed: %s", file.filename)
        raise HTTPException(status_code=422, detail="人聲音高分析失敗") from exc

    frame_times = np.arange(len(f0), dtype=np.float64) * hop_length / sample_rate
    frame_midi = np.full(len(f0), -1, dtype=np.int32)
    voiced = voiced_flag & np.isfinite(f0)
    frame_midi[voiced] = np.rint(librosa.hz_to_midi(f0[voiced])).astype(np.int32)
    if len(frame_midi) >= 9:
        frame_midi = median_filter(frame_midi, size=9, mode="nearest")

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

    if include_lyrics:
        try:
            logger.info("Starting vocal transcription: %s", file.filename)
            words, language = transcribe_vocals(vocals, sample_rate, file.filename)
            result["lyrics_words"] = words
            result["transcription_language"] = language
            result["lyrics_status"] = "ok" if words else "no_words_detected"
        except Exception:
            logger.exception("Vocal transcription failed: %s", file.filename)
            result["lyrics_words"] = []
            result["lyrics_status"] = "failed"

    logger.info("Analyze completed: %s; %d note events", file.filename, len(note_events))
    return result


def find_similar_sections(events_a: list[dict], events_b: list[dict]) -> list[dict]:
    """Find matching vocal melody contours while allowing small note changes."""
    notes_a = [event for event in events_a if "midi" in event]
    notes_b = [event for event in events_b if "midi" in event]
    intervals_a = [notes_a[i + 1]["midi"] - notes_a[i]["midi"] for i in range(len(notes_a) - 1)]
    intervals_b = [notes_b[i + 1]["midi"] - notes_b[i]["midi"] for i in range(len(notes_b) - 1)]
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
            if (
                start_a > 0
                and start_b > 0
                and abs(intervals_a[start_a - 1] - intervals_b[start_b - 1]) <= 1
            ):
                continue

            length = anchor_size
            total_difference = sum(anchor_diffs)
            while start_a + length < len(intervals_a) and start_b + length < len(intervals_b):
                difference = abs(intervals_a[start_a + length] - intervals_b[start_b + length])
                if difference > 1:
                    break
                total_difference += difference
                length += 1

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
                    "matched_notes": length + 1,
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


def align_words_to_pitch(words: list[dict], events: list[dict], start: float, end: float) -> list[dict]:
    aligned = []
    for word in words:
        word_start = word["start_seconds"]
        word_end = word["end_seconds"]
        if word_end <= start or word_start >= end:
            continue
        pitches = [
            {
                "note": event["note"],
                "pitch_hz": event["pitch_hz"],
                "start_seconds": event["start_seconds"],
                "end_seconds": event["end_seconds"],
            }
            for event in events
            if event["end_seconds"] > word_start and event["start_seconds"] < word_end
        ]
        aligned.append(
            {
                "word": word["text"],
                "start_seconds": word_start,
                "end_seconds": word_end,
                "pitches": pitches,
            }
        )
    return aligned


def union_duration(ranges: list[tuple[float, float]]) -> float:
    if not ranges:
        return 0.0
    ranges.sort()
    total = 0.0
    current_start, current_end = ranges[0]
    for start, end in ranges[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


@app.post("/compare")
def compare_songs(
    file_a: UploadFile = File(..., description="第一首 MP3"),
    file_b: UploadFile = File(..., description="第二首 MP3"),
) -> dict:
    """Compare vocal melody passages between two MP3 files."""
    logger.info("Comparison started: %s vs %s", file_a.filename, file_b.filename)
    result_a = analyze_audio(file_a, include_frames=False, include_lyrics=True)
    result_b = analyze_audio(file_b, include_frames=False, include_lyrics=True)
    logger.info("Matching vocal melody contours")
    matches = find_similar_sections(result_a["note_events"], result_b["note_events"])

    for match in matches:
        a_start, a_end = match["song_a"]["start_seconds"], match["song_a"]["end_seconds"]
        b_start, b_end = match["song_b"]["start_seconds"], match["song_b"]["end_seconds"]
        match["lyrics_a"] = " ".join(
            word["text"] for word in result_a.get("lyrics_words", [])
            if word["end_seconds"] > a_start and word["start_seconds"] < a_end
        )
        match["lyrics_b"] = " ".join(
            word["text"] for word in result_b.get("lyrics_words", [])
            if word["end_seconds"] > b_start and word["start_seconds"] < b_end
        )
        match["pitch_by_word_a"] = align_words_to_pitch(
            result_a.get("lyrics_words", []), result_a["note_events"], a_start, a_end
        )
        match["pitch_by_word_b"] = align_words_to_pitch(
            result_b.get("lyrics_words", []), result_b["note_events"], b_start, b_end
        )

    duration_a = result_a["duration_seconds"]
    duration_b = result_b["duration_seconds"]
    covered_a = union_duration([
        (match["song_a"]["start_seconds"], match["song_a"]["end_seconds"])
        for match in matches
    ])
    covered_b = union_duration([
        (match["song_b"]["start_seconds"], match["song_b"]["end_seconds"])
        for match in matches
    ])
    weight_total = sum(match["matched_notes"] for match in matches)
    overall_score = (
        sum(match["melody_similarity"] * match["matched_notes"] for match in matches) / weight_total
        if weight_total else 0.0
    )
    summary = {
        "similar_section_count": len(matches),
        "overall_melody_similarity": round(overall_score, 3),
        "song_a_duration_seconds": duration_a,
        "song_b_duration_seconds": duration_b,
        "song_a_covered_seconds": round(covered_a, 2),
        "song_b_covered_seconds": round(covered_b, 2),
        "song_a_coverage_percent": round(100 * covered_a / duration_a, 2) if duration_a else 0,
        "song_b_coverage_percent": round(100 * covered_b / duration_b, 2) if duration_b else 0,
        "score_note": "旋律分數比較人聲音程輪廓，不是歌曲抄襲機率；歌詞由語音辨識模型估計。",
    }
    logger.info(
        "Comparison completed: %d sections; overall vocal contour score %.3f",
        len(matches), overall_score,
    )
    return {
        "song_a": result_a["filename"],
        "song_b": result_b["filename"],
        "comparison_basis": "vocals_only_transposition_tolerant_melody_intervals",
        "tolerance": "允許每個相鄰音程最多差 1 個半音；整體移調不影響比對",
        "minimum_match_notes": 7,
        "transcription_status": {
            "song_a": result_a.get("lyrics_status", "unknown"),
            "song_b": result_b.get("lyrics_status", "unknown"),
        },
        "summary": summary,
        "similar_sections": matches,
    }

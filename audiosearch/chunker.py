"""Audio chunking logic (adapted from sentrysearch/chunker.py).

Splits audio files into overlapping chunks using ffmpeg, outputting
16kHz mono WAV suitable for VAD and transcription.
"""

import functools
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS = (
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
)


def is_supported_audio_file(path: str) -> bool:
    """Return True when *path* has a supported audio extension."""
    return Path(path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def _ffmpeg_runs(path: str) -> bool:
    """Return True if *path* can write a trivial output file."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            probe_path = tmp.name
        try:
            result = subprocess.run(
                [path, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.1",
                 "-frames:a", "1", probe_path],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0 and os.path.getsize(probe_path) > 0
        finally:
            os.unlink(probe_path)
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _get_ffmpeg_executable() -> str:
    """Return a usable ffmpeg executable path.

    Search order:
    1. System ffmpeg on PATH (only if it actually runs)
    2. imageio-ffmpeg bundled binary (if installed)
    """
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg and _ffmpeg_runs(system_ffmpeg):
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg is not available. "
            "Install ffmpeg system-wide or `uv add imageio-ffmpeg`."
        ) from exc


def _parse_duration_from_ffmpeg_output(stderr_text: str) -> float:
    """Extract duration from ffmpeg stderr line: Duration: HH:MM:SS.xx"""
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if not match:
        for line in stderr_text.splitlines():
            lower = line.lower()
            if "no such file" in lower:
                raise FileNotFoundError(f"Audio file not found: {line.strip()}")
            if "error" in lower:
                raise RuntimeError(f"ffmpeg error: {line.strip()}")
        raise RuntimeError("Could not determine audio duration from ffmpeg output.")

    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def get_audio_duration(audio_path: str) -> float:
    """Get the duration of an audio file in seconds."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe:
        result = subprocess.run(
            [
                ffprobe_exe,
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                audio_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])

    ffmpeg_exe = _get_ffmpeg_executable()
    result = subprocess.run(
        [ffmpeg_exe, "-i", audio_path],
        capture_output=True,
        text=True,
        check=False,
    )
    return _parse_duration_from_ffmpeg_output(result.stderr)


def chunk_audio(
    audio_path: str,
    chunk_duration: int = 30,
    overlap: int = 5,
    target_sample_rate: int = 16000,
) -> list[dict]:
    """Split an audio file into overlapping chunks using ffmpeg.

    Output format: 16kHz mono WAV (required by Whisper and Silero VAD).

    Args:
        audio_path: Path to the input audio file.
        chunk_duration: Duration of each chunk in seconds.
        overlap: Overlap between consecutive chunks in seconds.
        target_sample_rate: Target sample rate in Hz.

    Returns:
        List of dicts with keys: chunk_path, source_file, start_time, end_time.
    """
    audio_path = str(Path(audio_path).resolve())
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    ffmpeg_exe = _get_ffmpeg_executable()
    duration = get_audio_duration(audio_path)
    tmp_dir = tempfile.mkdtemp(prefix="audiosearch_")
    step = chunk_duration - overlap
    chunks = []

    if duration <= chunk_duration:
        chunk_path = os.path.join(tmp_dir, "chunk_000.wav")
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-ss", "0",
                "-i", audio_path,
                "-t", str(duration),
                "-ar", str(target_sample_rate),
                "-ac", "1",
                "-c:a", "pcm_s16le",
                chunk_path,
            ],
            capture_output=True,
            check=True,
        )
        return [
            {
                "chunk_path": chunk_path,
                "source_file": audio_path,
                "start_time": 0.0,
                "end_time": duration,
            }
        ]

    start = 0.0
    idx = 0
    while start < duration:
        end = min(start + chunk_duration, duration)
        t = end - start
        chunk_path = os.path.join(tmp_dir, f"chunk_{idx:03d}.wav")

        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-ss", str(start),
                "-i", audio_path,
                "-t", str(t),
                "-ar", str(target_sample_rate),
                "-ac", "1",
                "-c:a", "pcm_s16le",
                chunk_path,
            ],
            capture_output=True,
            check=True,
        )

        chunks.append(
            {
                "chunk_path": chunk_path,
                "source_file": audio_path,
                "start_time": start,
                "end_time": end,
            }
        )

        start += step
        idx += 1

        if start + overlap >= duration:
            break

    return chunks


def scan_directory(directory_path: str) -> list[str]:
    """Recursively find supported audio files in a directory."""
    audio_files = []
    for root, _dirs, files in os.walk(directory_path):
        for f in files:
            if is_supported_audio_file(f):
                audio_files.append(os.path.join(root, f))
    audio_files.sort()
    return audio_files

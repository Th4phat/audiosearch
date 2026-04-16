"""Audio clip extraction (adapted from sentrysearch/trimmer.py).

Extracts matching audio segments from source files using ffmpeg.
Outputs WAV format.
"""

import os
import re

from .chunker import _get_ffmpeg_executable, get_audio_duration


def trim_clip(
    source_file: str,
    start_time: float,
    end_time: float,
    output_path: str,
    padding: float = 2.0,
) -> str:
    """Extract a segment from the original source audio using ffmpeg.

    Args:
        source_file: Path to the original audio file.
        start_time: Match start time in seconds.
        end_time: Match end time in seconds.
        output_path: Where to write the trimmed clip.
        padding: Extra seconds to include before/after the match window.

    Returns:
        The output_path on success.
    """
    if end_time <= start_time:
        raise ValueError(
            f"end_time ({end_time}) must be greater than start_time ({start_time})."
        )

    duration = get_audio_duration(source_file)
    padded_start = max(0.0, start_time - padding)
    padded_end = min(duration, end_time + padding)
    length = padded_end - padded_start

    ffmpeg_exe = _get_ffmpeg_executable()
    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    if not os.access(out_dir, os.W_OK):
        raise PermissionError(
            f"Cannot write to '{out_dir}'. "
            f"Use --output-dir to specify a writable directory."
        )

    copy_result = subprocess_run(
        [
            ffmpeg_exe,
            "-y",
            "-ss",
            str(padded_start),
            "-i",
            source_file,
            "-t",
            str(length),
            "-c",
            "copy",
            output_path,
        ],
    )

    if os.path.isfile(output_path) and os.path.getsize(output_path) > 1024:
        return output_path

    reencode_result = subprocess_run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            source_file,
            "-ss",
            str(padded_start),
            "-t",
            str(length),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            output_path,
        ],
    )

    if reencode_result.returncode == 0 and os.path.isfile(output_path):
        return output_path

    final_result = subprocess_run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            source_file,
            "-ss",
            str(padded_start),
            "-t",
            str(length),
            "-c",
            "copy",
            output_path,
        ],
    )

    if final_result.returncode == 0 and os.path.isfile(output_path):
        return output_path

    raise RuntimeError(
        f"Failed to trim audio clip from {source_file}.\n"
        f"Tried 3 different ffmpeg approaches but none succeeded.\n\n"
        f"ffmpeg stderr from last attempt:\n{final_result.stderr}"
    )


def subprocess_run(cmd):
    import subprocess

    return subprocess.run(cmd, capture_output=True, text=True)


def _fmt_time(seconds: float) -> str:
    """Format seconds as e.g. '02m15s'."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}m{s:02d}s"


def _safe_filename(source_file: str, start: float, end: float) -> str:
    """Build a filesystem-safe descriptive filename."""
    base = os.path.splitext(os.path.basename(source_file))[0]
    base = re.sub(r"[^\w\-]", "_", base)
    return f"match_{base}_{_fmt_time(start)}-{_fmt_time(end)}.wav"


def trim_top_results(results: list[dict], output_dir: str, count: int = 1) -> list[str]:
    """Trim the top count search results and save them to output_dir."""
    if not results:
        raise ValueError("No results to trim.")
    if count < 1:
        raise ValueError("count must be at least 1.")

    paths = []
    for r in results[:count]:
        filename = _safe_filename(r["source_file"], r["start_time"], r["end_time"])
        output_path = os.path.join(output_dir, filename)
        clip = trim_clip(
            source_file=r["source_file"],
            start_time=r["start_time"],
            end_time=r["end_time"],
            output_path=output_path,
        )
        paths.append(clip)

    return paths

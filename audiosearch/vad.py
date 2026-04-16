"""Voice Activity Detection using Silero VAD.

Primary cost-saver: cheaply identifies speech segments so we skip
silence/noise chunks before expensive transcription and embedding.
"""

import os
import tempfile

import torch


_vad_model = None
_vad_utils = None


def _load_vad():
    """Load Silero VAD model (cached globally)."""
    global _vad_model, _vad_utils
    if _vad_model is not None:
        return _vad_model, _vad_utils

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    _vad_model = model
    _vad_utils = utils
    return model, utils


def has_speech(audio_path: str, threshold: float = 0.3) -> bool:
    """Quick check: does this audio contain any speech?

    This is the cheapest operation in the pipeline. Run on every chunk
    before any expensive transcription/embedding.

    Args:
        audio_path: Path to a 16kHz mono WAV file.
        threshold: Minimum speech probability to consider as speech.

    Returns:
        True if any speech is detected.
    """
    try:
        model, utils = _load_vad()
        (get_speech_timestamps, _, read_audio, *_) = utils

        wav = read_audio(audio_path, sampling_rate=16000)
        speech_ts = get_speech_timestamps(wav, model, threshold=threshold)
        return len(speech_ts) > 0
    except Exception:
        return True


def detect_speech_with_check(
    audio_path: str,
    skip_threshold: float = 0.3,
    segment_threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
) -> tuple[bool, list[dict]]:
    """Combined VAD check + segment detection in a single audio read.

    Reads the audio file and runs VAD only once, then returns both
    a boolean (any speech?) and the speech segments. Use this instead
    of calling has_speech() then detect_speech_segments() separately.

    Args:
        audio_path: Path to a 16kHz mono WAV file.
        skip_threshold: Threshold for the initial speech/not-speech check.
        segment_threshold: Threshold for fine-grained segment detection.
        min_speech_duration_ms: Minimum speech segment duration in ms.
        min_silence_duration_ms: Minimum silence between segments in ms.

    Returns:
        (has_speech, segments) where segments is a list of
        {"start_sample": int, "end_sample": int} dicts.
    """
    try:
        model, utils = _load_vad()
        (get_speech_timestamps, _, read_audio, *_) = utils

        wav = read_audio(audio_path, sampling_rate=16000)

        quick_ts = get_speech_timestamps(wav, model, threshold=skip_threshold)
        if not quick_ts:
            return False, []

        speech_ts = get_speech_timestamps(
            wav,
            model,
            threshold=segment_threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
        )

        segments = [
            {"start_sample": seg["start"], "end_sample": seg["end"]}
            for seg in speech_ts
        ]
        return True, segments
    except Exception:
        return True, []


def detect_speech_segments(
    audio_path: str,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
) -> list[dict]:
    """Detect speech segments in an audio file.

    Args:
        audio_path: Path to a 16kHz mono WAV file.
        threshold: Speech probability threshold.
        min_speech_duration_ms: Minimum speech segment duration in ms.
        min_silence_duration_ms: Minimum silence between segments in ms.

    Returns:
        List of dicts: [{"start_sample": int, "end_sample": int}]
        Sample indices at 16kHz. Use start_sample // 16 for milliseconds.
    """
    model, utils = _load_vad()
    (get_speech_timestamps, _, read_audio, *_) = utils

    wav = read_audio(audio_path, sampling_rate=16000)
    speech_ts = get_speech_timestamps(
        wav,
        model,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
    )

    return [
        {"start_sample": seg["start"], "end_sample": seg["end"]} for seg in speech_ts
    ]


def extract_speech_only(
    audio_path: str,
    speech_segments: list[dict] | None = None,
) -> str | None:
    """Extract only speech portions from audio, discarding silence/noise.

    This is the key cost-saver: a 30s chunk with 5s of speech becomes
    a ~5s file for transcription.

    Args:
        audio_path: Path to a 16kHz mono WAV file.
        speech_segments: Pre-detected segments with start_sample/end_sample keys.
            If None, runs detection first.

    Returns:
        Path to speech-only WAV file, or None if no speech found.
    """
    if speech_segments is None:
        speech_segments = detect_speech_segments(audio_path)

    if not speech_segments:
        return None

    model, utils = _load_vad()
    (_, _, read_audio, *_) = utils

    wav = read_audio(audio_path, sampling_rate=16000)

    speech_samples = []
    for seg in speech_segments:
        speech_samples.append(wav[seg["start_sample"] : seg["end_sample"]])

    if not speech_samples:
        return None

    combined = torch.cat(speech_samples)

    if combined.numel() == 0:
        return None

    tmp_dir = tempfile.mkdtemp(prefix="audiosearch_speech_")
    output_path = os.path.join(tmp_dir, "speech_only.wav")

    import torchaudio

    torchaudio.save(
        output_path,
        combined.unsqueeze(0).float(),
        16000,
    )

    return output_path

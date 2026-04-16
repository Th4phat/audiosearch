"""Speech-to-text transcription backends."""

import os
import sys
import time
import warnings
from abc import ABC, abstractmethod

warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")
warnings.filterwarnings(
    "ignore", message="A custom logits processor.*has been passed to `.generate()`"
)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")def _retry(fn, *, max_retries=3, initial_delay=5.0, max_delay=120.0, verbose=False, label="API"):
    """Call *fn* with exponential back-off on transient errors."""
    delay = initial_delay
    for attempt in range(max_retries + 1):
        try:
            t0 = time.monotonic()
            result = fn()
            elapsed = time.monotonic() - t0
            if verbose:
                print(
                    f"    [verbose] {label}: {elapsed:.1f}s",
                    file=sys.stderr,
                )
            return result
        except Exception as exc:
            msg = str(exc).lower()
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            retryable = (
                "timeout" in msg
                or "connection" in msg
                or status in (429, 503, 502, 500)
                or "rate" in msg
                or "resource" in msg
            )
            if not retryable or attempt == max_retries:
                raise
            wait = min(delay, max_delay)
            print(
                f"  {label} error (attempt {attempt + 1}/{max_retries}), "
                f"retrying in {wait:.0f}s: {exc}",
                file=sys.stderr,
            )
            time.sleep(wait)
            delay *= 2


class BaseTranscriber(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str, verbose: bool = False) -> str:
        """Return transcript text for an audio file."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Return identifier for this transcriber (used in metadata)."""
        ...


class WhisperTranscriber(BaseTranscriber):
    """OpenAI Whisper local transcription backend.

    Supports built-in models (tiny/base/small/medium/large) or custom models
    from local file paths (e.g., /path/to/model.pt) or HuggingFace IDs.
    """

    def __init__(self, model_name: str | None = "small", language: str | None = None):
        self._model_name = model_name or "small"
        self._language = None if language == "auto" else language
        self._model = None
        self._is_custom = self._is_custom_model(self._model_name)
        self._is_hf_model = False

    @staticmethod
    def _is_custom_model(model_name: str) -> bool:
        if not model_name:
            return False
        built_in = ["tiny", "base", "small", "medium", "large"]
        return (
            "/" in model_name
            or model_name.endswith(".pt")
            or model_name.endswith(".pth")
            or model_name not in built_in
        )

    def _load_model(self):
        if self._model is not None:
            return

        model_label = (
            f"custom model '{self._model_name}'" if self._is_custom else f"{self._model_name}"
        )
        print(f"Loading Whisper {model_label}...", file=sys.stderr)

        if "/" in self._model_name:
            try:
                from transformers import pipeline
            except ImportError as e:
                raise RuntimeError(
                    "transformers is not installed.\n\nInstall with: uv add transformers"
                ) from e

            self._model = pipeline(
                "automatic-speech-recognition",
                model=self._model_name,
                device="cpu",
            )
            self._is_hf_model = True
        else:
            try:
                import whisper
            except ImportError as e:
                raise RuntimeError(
                    "Whisper is not installed.\n\nInstall with: uv add openai-whisper"
                ) from e

            self._model = whisper.load_model(self._model_name)
            self._is_hf_model = False

        print(f"Whisper model loaded", file=sys.stderr)

    def transcribe(self, audio_path: str, verbose: bool = False) -> str:
        self._load_model()

        if verbose:
            size_kb = os.path.getsize(audio_path) / 1024
            print(
                f"    [verbose] transcribing {size_kb:.0f}KB with whisper-{self._model_name}",
                file=sys.stderr,
            )

        t0 = time.monotonic()

        if self._is_hf_model:
            generate_kwargs = {}
            if self._language:
                generate_kwargs["language"] = f"<|{self._language}|>"

            result = self._model(audio_path, generate_kwargs=generate_kwargs)
            text = result.get("text", "").strip()
            detected_lang = self._language or "auto"
        else:
            kwargs = {}
            if self._language:
                kwargs["language"] = self._language

            result = self._model.transcribe(audio_path, **kwargs)
            text = result.get("text", "").strip()
            detected_lang = result.get("language", "unknown")

        elapsed = time.monotonic() - t0
        if verbose:
            print(
                f"    [verbose] transcribed: {len(text)} chars, "
                f"lang={detected_lang}, "
                f"time={elapsed:.2f}s",
                file=sys.stderr,
            )

        return text

    def name(self) -> str:
        if self._is_custom:
            return f"whisper-custom-{self._model_name}"
        return f"whisper-{self._model_name}"


class GeminiTranscriber(BaseTranscriber):
    """Gemini API transcription backend."""

    def __init__(self, language: str | None = None):
        from google import genai

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set.\n\n"
                "Run: audiosearch init\n"
                "Or use --transcriber whisper for local transcription."
            )
        self._client = genai.Client(api_key=api_key)
        self._language = None if language == "auto" else language

    def transcribe(self, audio_path: str, verbose: bool = False) -> str:
        ext = os.path.splitext(audio_path)[1].lower()
        mime_types = {
            ".wav": "audio/wav",
            ".mp3": "audio/mp3",
            ".m4a": "audio/mp4",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".opus": "audio/opus",
        }
        mime_type = mime_types.get(ext, "audio/wav")

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        if verbose:
            print(
                f"    [verbose] sending {len(audio_bytes) / 1024:.0f}KB to Gemini "
                f"for transcription ({mime_type})",
                file=sys.stderr,
            )

        t0 = time.monotonic()

        lang_instruction = ""
        if self._language:
            lang_names = {"th": "Thai", "en": "English"}
            lang_name = lang_names.get(self._language, self._language)
            lang_instruction = f" The audio is in {lang_name}."

        prompt = (
            f"Transcribe the following audio accurately.{lang_instruction} "
            "Return only the transcript text, no additional commentary."
        )

        from google.genai import types

        response = self._client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                prompt,
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            ],
        )

        text = response.text.strip() if response.text else ""
        elapsed = time.monotonic() - t0

        if verbose:
            print(
                f"    [verbose] transcribed: {len(text)} chars, time={elapsed:.2f}s",
                file=sys.stderr,
            )

        return text

    def name(self) -> str:
        return "gemini"


class ElevenLabsTranscriber(BaseTranscriber):
    """ElevenLabs Scribe v2 transcription backend."""

    MAX_CONCURRENCY = 8

    def __init__(
        self,
        language: str | None = None,
        use_multi_channel: bool = False,
    ):
        try:
            from elevenlabs import ElevenLabs
        except ImportError as e:
            raise RuntimeError(
                "ElevenLabs SDK is not installed.\n\nInstall with: uv add elevenlabs"
            ) from e

        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ELEVENLABS_API_KEY is not set.\n\n"
                "Set it with:\n"
                "  export ELEVENLABS_API_KEY=your_key  (Linux/macOS)\n"
                "  set ELEVENLABS_API_KEY=your_key     (Windows CMD)\n"
                '  $env:ELEVENLABS_API_KEY="your_key"  (PowerShell)\n'
                "Or use --transcriber whisper for local transcription."
            )

        self._client = ElevenLabs(api_key=api_key, timeout=600)
        self._language = None if language == "auto" else language
        self._use_multi_channel = use_multi_channel

    def transcribe(self, audio_path: str, verbose: bool = False) -> str:
        if verbose:
            mode = "multi-channel" if self._use_multi_channel else "single-channel"
            print(
                f"    [verbose] sending {audio_path} to ElevenLabs ({mode})",
                file=sys.stderr,
            )

        kwargs = {
            "model_id": "scribe_v2",
            "timestamps_granularity": "none",
            "diarize": False,
            "use_multi_channel": self._use_multi_channel,
        }

        if self._language:
            kwargs["language_code"] = self._language

        result = _retry(
            lambda: self._call_api(audio_path, kwargs),
            max_retries=3,
            initial_delay=5.0,
            verbose=verbose,
            label="ElevenLabs",
        )

        text = (result.text or "").strip()
        return text

    def _call_api(self, audio_path: str, kwargs: dict):
        with open(audio_path, "rb") as audio_file:
            return self._client.speech_to_text.convert(
                file=audio_file,
                **kwargs,
            )

    def name(self) -> str:
        if self._use_multi_channel:
            return "elevenlabs-scribe-v2-multichannel"
        return "elevenlabs-scribe-v2"


def get_transcriber(
    backend: str = "whisper",
    model: str = "small",
    language: str | None = None,
    use_multi_channel: bool = False,
) -> BaseTranscriber:
    """Factory function for transcriber backends."""
    if backend == "whisper":
        return WhisperTranscriber(model_name=model, language=language)
    elif backend == "gemini":
        return GeminiTranscriber(language=language)
    elif backend == "elevenlabs":
        return ElevenLabsTranscriber(
            language=language,
            use_multi_channel=use_multi_channel,
        )
    else:
        raise ValueError(f"Unknown transcriber backend: {backend}")

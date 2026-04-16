"""Click-based CLI entry point."""

import multiprocessing
import os
import platform
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import click
from dotenv import load_dotenv
from tqdm import tqdm

_ENV_DIR = (
    os.environ.get("APPDATA", os.path.join(os.path.expanduser("~"), "AppData", "Roaming"))
    if platform.system() == "Windows"
    else os.path.join(os.path.expanduser("~"), ".audiosearch")
)
_ENV_PATH = os.path.join(_ENV_DIR, ".env")

load_dotenv(_ENV_PATH)
load_dotenv()


def _fmt_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _open_file(path: str) -> None:
    """Open a file with the system's default application."""
    try:
        system = platform.system()
        if system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)
        else:
            subprocess.Popen(
                ["xdg-open", path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass


def _handle_error(e: Exception) -> None:
    """Print a user-friendly error and exit."""
    from .gemini_embedder import GeminiAPIKeyError, GeminiQuotaError
    from .store import BackendMismatchError

    if isinstance(e, GeminiAPIKeyError):
        click.secho("Error: " + str(e), fg="red", err=True)
        raise SystemExit(1)
    if isinstance(e, GeminiQuotaError):
        click.secho("Error: " + str(e), fg="yellow", err=True)
        raise SystemExit(1)
    if isinstance(e, BackendMismatchError):
        click.secho("Error: " + str(e), fg="red", err=True)
        raise SystemExit(1)
    if isinstance(e, PermissionError):
        click.secho("Error: " + str(e), fg="red", err=True)
        raise SystemExit(1)
    if isinstance(e, FileNotFoundError):
        click.secho("Error: " + str(e), fg="red", err=True)
        raise SystemExit(1)
    if isinstance(e, RuntimeError) and "ffmpeg not found" in str(e).lower():
        click.secho(
            "Error: ffmpeg is not available.\n\n"
            "Install it with one of:\n"
            "  Ubuntu/Debian:  sudo apt install ffmpeg\n"
            "  macOS:          brew install ffmpeg\n"
            "  Windows:        winget install ffmpeg\n"
            "  pip fallback:   uv add imageio-ffmpeg",
            fg="red",
            err=True,
        )
        raise SystemExit(1)
    raise e


_worker_state = {}


def _init_worker(transcriber_type, whisper_model, language, elevenlabs_multichannel):
    """Initialize worker process: load transcription model once."""
    from .transcriber import get_transcriber

    _worker_state["transcriber"] = get_transcriber(
        transcriber_type,
        model=whisper_model,
        language=language,
        use_multi_channel=elevenlabs_multichannel,
    )


def _process_chunk_for_transcription(args):
    """Process a single chunk: VAD, speech extraction, denoising, transcription.

    Designed for use with ProcessPoolExecutor.
    Returns dict with chunk data + transcript, or a skip marker.
    """
    from .vad import detect_speech_with_check, extract_speech_only
    from .denoise import denoise_audio

    chunk, skip_silence, denoise, verbose = args

    transcriber_obj = _worker_state["transcriber"]

    chunk_path = chunk["chunk_path"]
    files_to_cleanup = []

    if skip_silence:
        has_speech, speech_segments = detect_speech_with_check(chunk_path)
        if not has_speech:
            return {"skip": "no_speech", "cleanup": [chunk_path]}
    else:
        from .vad import detect_speech_segments

        speech_segments = detect_speech_segments(chunk_path)

    audio_for_transcription = chunk_path

    if speech_segments:
        speech_only_path = extract_speech_only(chunk_path, speech_segments)
        if speech_only_path:
            audio_for_transcription = speech_only_path
            files_to_cleanup.append(speech_only_path)

    if denoise:
        try:
            denoised_path = denoise_audio(audio_for_transcription, verbose=verbose)
            if denoised_path != audio_for_transcription:
                files_to_cleanup.append(denoised_path)
            audio_for_transcription = denoised_path
        except Exception:
            pass

    transcript = transcriber_obj.transcribe(audio_for_transcription, verbose=verbose)

    if not transcript or not transcript.strip():
        return {"skip": "empty_transcript", "cleanup": [chunk_path] + files_to_cleanup}

    return {
        "chunk": chunk,
        "transcript": transcript,
        "cleanup": [chunk_path] + files_to_cleanup,
    }


@click.group()
def cli():
    """Search audio recordings using natural language queries."""


@cli.command()
def init():
    """Set up your Gemini API key for audiosearch."""
    env_path = _ENV_PATH
    os.makedirs(os.path.dirname(env_path), exist_ok=True)

    if os.path.exists(env_path):
        with open(env_path) as f:
            contents = f.read()
        if "GEMINI_API_KEY=" in contents:
            if not click.confirm("API key already configured. Overwrite?", default=False):
                return

    api_key = click.prompt(
        "Enter your Gemini API key\n"
        "  Get one at https://aistudio.google.com/apikey\n"
        "  (input is hidden)",
        hide_input=True,
    )

    if os.path.exists(env_path):
        with open(env_path) as f:
            lines = f.readlines()
        with open(env_path, "w") as f:
            found = False
            for line in lines:
                if line.startswith("GEMINI_API_KEY="):
                    f.write(f"GEMINI_API_KEY={api_key}\n")
                    found = True
                else:
                    f.write(line)
            if not found:
                f.write(f"GEMINI_API_KEY={api_key}\n")
    else:
        with open(env_path, "w") as f:
            f.write(f"GEMINI_API_KEY={api_key}\n")

    os.environ["GEMINI_API_KEY"] = api_key
    click.echo("Validating API key...")
    try:
        from .embedder import get_embedder

        embedder = get_embedder("gemini")
        vec = embedder.embed_query("test")
        if len(vec) != 768:
            click.secho(
                f"Unexpected embedding dimension: {len(vec)} (expected 768).",
                fg="yellow",
                err=True,
            )
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as e:
        click.secho(f"Validation failed: {e}", fg="red", err=True)
        click.secho("Please check your API key and try again.", fg="red", err=True)
        raise SystemExit(1)

    click.secho(
        "Setup complete. You're ready to go — run `audiosearch index <directory>` to get started.",
        fg="green",
    )
    click.secho(
        "\nTip: Set a spending limit at https://aistudio.google.com/billing "
        "to prevent accidental overspending.",
        fg="yellow",
    )


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=True, dir_okay=True))
@click.option(
    "--preset",
    type=click.Choice(["balanced", "fast", "accurate", "cheapest"]),
    default="balanced",
    show_default=True,
    help="Indexing profile (speed/quality/cost tradeoff).",
)
@click.option(
    "--chunk-duration",
    default=None,
    type=int,
    hidden=True,
    help="Advanced: chunk duration in seconds.",
)
@click.option(
    "--overlap",
    default=None,
    type=int,
    hidden=True,
    help="Advanced: overlap between chunks in seconds.",
)
@click.option(
    "--skip-silence/--no-skip-silence",
    default=True,
    show_default=True,
    help="Skip chunks with no detected speech.",
)
@click.option(
    "--denoise/--no-denoise",
    default=None,
    hidden=True,
    help="Advanced: apply noise reduction before transcription.",
)
@click.option(
    "--transcriber",
    "-t",
    type=click.Choice(["whisper", "elevenlabs", "gemini"]),
    default="whisper",
    show_default=True,
    help="Transcription backend.",
)
@click.option(
    "--whisper-model",
    default=None,
    hidden=True,
    help="Advanced: whisper model (tiny/base/small/medium/large or custom).",
)
@click.option(
    "--language",
    "-l",
    type=click.Choice(["auto", "tha", "eng"]),
    default="auto",
    show_default=True,
    help="Language: auto-detect, Thai, or English. ISO 639-2 Code",
)
@click.option(
    "--elevenlabs-multichannel/--no-elevenlabs-multichannel",
    default=False,
    hidden=True,
    help="Advanced: ElevenLabs multi-channel mode (for true multi-track audio only).",
)
@click.option(
    "--backend",
    type=click.Choice(["gemini", "local"]),
    default=None,
    hidden=True,
    help="Advanced: embedding backend (default: gemini).",
)
@click.option(
    "--model",
    default=None,
    show_default=False,
    hidden=True,
    help="Advanced: model for local embedding backend.",
)
@click.option(
    "--workers",
    default=None,
    type=int,
    hidden=True,
    help="Advanced: number of concurrent transcription workers.",
)
@click.option(
    "--batch-size",
    default=None,
    type=int,
    hidden=True,
    help="Advanced: batch size for embedding API calls.",
)
@click.option("--verbose", is_flag=True, help="Show debug info.")
def index(
    directory,
    preset,
    chunk_duration,
    overlap,
    skip_silence,
    denoise,
    transcriber,
    whisper_model,
    language,
    elevenlabs_multichannel,
    backend,
    model,
    workers,
    batch_size,
    verbose,
):
    """Index supported audio files in DIRECTORY for searching."""
    from .chunker import (
        SUPPORTED_AUDIO_EXTENSIONS,
        chunk_audio,
        scan_directory,
    )
    from .denoise import denoise_audio
    from .embedder import get_embedder, reset_embedder
    from .store import AudioStore
    from .transcriber import get_transcriber
    from .vad import detect_speech_segments, extract_speech_only, has_speech

    try:
        preset_defaults = {
            "balanced": {
                "chunk_duration": 30,
                "overlap": 5,
                "denoise": True,
                "whisper_model": "small",
                "workers": 4,
                "batch_size": 100,
            },
            "fast": {
                "chunk_duration": 45,
                "overlap": 3,
                "denoise": False,
                "whisper_model": "tiny",
                "workers": 8,
                "batch_size": 200,
            },
            "accurate": {
                "chunk_duration": 20,
                "overlap": 8,
                "denoise": True,
                "whisper_model": "medium",
                "workers": 4,
                "batch_size": 100,
            },
            "cheapest": {
                "chunk_duration": 30,
                "overlap": 5,
                "denoise": False,
                "whisper_model": "small",
                "workers": 4,
                "batch_size": 200,
            },
        }[preset]

        chunk_duration = (
            chunk_duration if chunk_duration is not None else preset_defaults["chunk_duration"]
        )
        overlap = overlap if overlap is not None else preset_defaults["overlap"]
        denoise = denoise if denoise is not None else preset_defaults["denoise"]
        whisper_model = (
            whisper_model if whisper_model is not None else preset_defaults["whisper_model"]
        )
        workers = workers if workers is not None else preset_defaults["workers"]
        batch_size = batch_size if batch_size is not None else preset_defaults["batch_size"]

        if transcriber == "elevenlabs":
            from .transcriber import ElevenLabsTranscriber

            cap = ElevenLabsTranscriber.MAX_CONCURRENCY
            if workers > cap:
                if verbose:
                    click.echo(
                        f"  [verbose] capping workers {workers} -> {cap} "
                        f"(ElevenLabs max concurrency)",
                        err=True,
                    )
                workers = cap

        if preset == "cheapest" and transcriber != "whisper":
            click.secho(
                "Note: 'cheapest' preset is cheapest with --transcriber whisper. "
                "API transcribers may incur usage costs.",
                fg="yellow",
            )

        if backend is None:
            backend = "gemini"

        embedder = get_embedder(backend, model=model)
        transcriber_obj = get_transcriber(
            transcriber,
            model=whisper_model,
            language=language,
            use_multi_channel=elevenlabs_multichannel,
        )

        if os.path.isfile(directory):
            audio_files = [os.path.abspath(directory)]
        else:
            audio_files = scan_directory(directory)

        if not audio_files:
            supported = ", ".join(SUPPORTED_AUDIO_EXTENSIONS)
            click.echo(f"No supported audio files found ({supported}).")
            return

        store = AudioStore(backend=backend, model=model)
        new_files = 0
        new_chunks = 0
        skipped_silence = 0
        skipped_empty = 0
        total_chunks = 0
        file_pbar = tqdm(audio_files, desc="Processing files", unit="file", disable=verbose)

        for audio_path in file_pbar:
            abs_path = os.path.abspath(audio_path)
            basename = os.path.basename(audio_path)
            file_pbar.set_postfix_str(basename[:40])

            if store.is_indexed(abs_path):
                if not verbose:
                    file_pbar.write(f"Skipping: {basename} (already indexed)")
                else:
                    click.echo(f"Skipping: {basename} (already indexed)")
                continue

            chunks = chunk_audio(abs_path, chunk_duration=chunk_duration, overlap=overlap)
            total_chunks += len(chunks)

            transcribed_chunks = []
            all_cleanup_files = []

            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(
                    transcriber,
                    whisper_model,
                    language,
                    elevenlabs_multichannel,
                ),
                mp_context=multiprocessing.get_context("spawn"),
            ) as executor:
                chunk_args = [(chunk, skip_silence, denoise, verbose) for chunk in chunks]
                futures = [
                    executor.submit(_process_chunk_for_transcription, args) for args in chunk_args
                ]
                chunk_pbar = tqdm(
                    total=len(chunks),
                    desc=f"  Transcribing",
                    unit="chunk",
                    leave=False,
                    disable=verbose,
                )

                for future in as_completed(futures):
                    result = future.result()
                    chunk_pbar.update(1)

                    if result.get("skip"):
                        all_cleanup_files.extend(result.get("cleanup", []))
                        if result["skip"] == "no_speech":
                            skipped_silence += 1
                        elif result["skip"] == "empty_transcript":
                            skipped_empty += 1
                    else:
                        transcribed_chunks.append(result)
                        all_cleanup_files.extend(result.get("cleanup", []))

                chunk_pbar.close()

            if verbose:
                click.echo(
                    f"  [verbose] Transcription complete. {len(transcribed_chunks)} chunks ready for embedding",
                    err=True,
                )

            if transcribed_chunks:
                embedded = []
                for i in range(0, len(transcribed_chunks), batch_size):
                    batch = transcribed_chunks[i : i + batch_size]
                    transcripts = [item["transcript"] for item in batch]

                    if verbose:
                        click.echo(
                            f"  [verbose] Embedding batch {i // batch_size + 1}: {len(transcripts)} texts",
                            err=True,
                        )
                    elif not verbose and len(transcribed_chunks) > batch_size:
                        file_pbar.write(
                            f"  Embedding batch {i // batch_size + 1}/{(len(transcribed_chunks) - 1) // batch_size + 1}..."
                        )

                    try:
                        embeddings = embedder.embed_batch(transcripts, verbose=verbose)
                    except AttributeError:
                        embeddings = [embedder.embed_text(t, verbose=verbose) for t in transcripts]

                    for item, embedding in zip(batch, embeddings):
                        embedded.append(
                            {
                                **item["chunk"],
                                "embedding": embedding,
                                "transcript": item["transcript"],
                                "transcriber": transcriber_obj.name(),
                                "language": language,
                                "has_denoise": denoise,
                            }
                        )
            else:
                embedded = []

            for f in all_cleanup_files:
                try:
                    os.unlink(f)
                except OSError:
                    pass

            if chunks:
                tmp_dir = os.path.dirname(chunks[0]["chunk_path"])
                shutil.rmtree(tmp_dir, ignore_errors=True)

            if embedded:
                store.add_chunks(embedded)
                new_files += 1
                new_chunks += len(embedded)

        file_pbar.close()

        stats = store.get_stats()
        skipped_msg = ""
        if skipped_silence or skipped_empty:
            parts = []
            if skipped_silence:
                parts.append(f"{skipped_silence} no speech")
            if skipped_empty:
                parts.append(f"{skipped_empty} empty transcript")
            skipped_msg = f" (skipped: {', '.join(parts)})"

        pct = (new_chunks / total_chunks * 100) if total_chunks > 0 else 0
        click.echo(
            f"\nIndexed {new_chunks} chunks from {new_files} files{skipped_msg}. "
            f"Total: {stats['total_chunks']} chunks from "
            f"{stats['unique_source_files']} files."
        )
        if total_chunks > 0 and skipped_silence > 0:
            click.echo(
                f"Cost savings: {skipped_silence}/{total_chunks} chunks "
                f"skipped before transcription ({100 - pct:.0f}% reduction)"
            )

    except Exception as e:
        _handle_error(e)
    finally:
        reset_embedder()


@cli.command()
@click.argument("query")
@click.option(
    "-n",
    "--results",
    "n_results",
    default=5,
    show_default=True,
    help="Number of results to return.",
)
@click.option(
    "-o",
    "--output-dir",
    default="~/audiosearch_clips",
    show_default=True,
    help="Directory to save trimmed clips.",
)
@click.option(
    "--trim/--no-trim",
    default=True,
    show_default=True,
    help="Auto-trim the top result.",
)
@click.option(
    "--save-top",
    default=None,
    type=click.IntRange(min=1),
    help="Save the top N matching clips.",
)
@click.option(
    "--threshold",
    default=0.41,
    show_default=True,
    type=float,
    help="Minimum similarity score for confident match.",
)
@click.option(
    "--backend",
    type=click.Choice(["gemini", "local"]),
    default=None,
    help="Embedding backend (auto-detected from index if omitted).",
)
@click.option("--model", default=None, show_default=False, help="Model for local backend.")
@click.option("--verbose", is_flag=True, help="Show debug info.")
def search(query, n_results, output_dir, trim, save_top, threshold, backend, model, verbose):
    """Search indexed audio with a natural language QUERY (Thai or English)."""
    from .embedder import get_embedder, reset_embedder
    from .search import search_audio
    from .store import AudioStore, detect_index

    output_dir = os.path.expanduser(output_dir)

    try:
        if backend is None:
            detected_backend, detected_model = detect_index()
            backend = detected_backend or "gemini"
            if model is None:
                model = detected_model
        elif backend == "local" and model is None:
            _, detected_model = detect_index()
            model = detected_model

        store = AudioStore(backend=backend, model=model)

        if store.get_stats()["total_chunks"] == 0:
            det_backend, det_model = detect_index()
            if det_backend and det_backend != backend:
                click.echo(
                    f"No audio indexed with the {backend} backend. Your index uses {det_backend}."
                )
            else:
                click.echo("No indexed audio found. Run `audiosearch index <directory>` first.")
            return

        get_embedder(backend, model=model)

        if save_top is not None and save_top > n_results:
            n_results = save_top

        if verbose:
            click.echo(f"  [verbose] backend={backend}, threshold={threshold}", err=True)

        click.echo("Searching...")
        results = search_audio(query, store, n_results=n_results, verbose=verbose)

        if not results:
            click.echo(
                "No results found.\n\n"
                "Suggestions:\n"
                "  - Try a broader or different query (Thai or English)\n"
                "  - Re-index with smaller --chunk-duration\n"
                "  - Check `audiosearch stats` to see what's indexed"
            )
            return

        best_score = results[0]["similarity_score"]
        low_confidence = best_score < threshold

        for i, r in enumerate(results, 1):
            basename = os.path.basename(r["source_file"])
            start_str = _fmt_time(r["start_time"])
            end_str = _fmt_time(r["end_time"])
            score = r["similarity_score"]
            transcript = r.get("transcript", "")

            if verbose:
                click.echo(f"  #{i} [{score:.6f}] {basename} @ {start_str}-{end_str}")
            else:
                click.echo(f"  #{i} [{score:.2f}] {basename} @ {start_str}-{end_str}")

            if transcript:
                preview = transcript[:120]
                if len(transcript) > 120:
                    preview += "..."
                click.echo(f'    "{preview}"')

        should_trim = trim or save_top is not None
        if should_trim:
            if low_confidence:
                if not click.confirm(
                    f"No confident match (best score: {best_score:.2f}). Show results anyway?",
                    default=False,
                ):
                    return

            from .trimmer import trim_top_results

            count = save_top if save_top is not None else 1
            click.echo(f"\nSaving {count} clip(s)...")
            clip_paths = trim_top_results(results, output_dir, count=count)

            for clip_path in clip_paths:
                click.echo(f"\nSaved clip: {clip_path}")

            clip_cache = {i: path for i, path in enumerate(clip_paths)}

            def _open_result_clip(idx: int) -> None:
                clip_path = clip_cache.get(idx)
                if clip_path is None:
                    clip_path = trim_top_results([results[idx]], output_dir, count=1)[0]
                    clip_cache[idx] = clip_path
                    click.echo(f"\nSaved clip: {clip_path}")
                _open_file(clip_path)

            if results:
                current_idx = 0
                _open_result_clip(current_idx)

                if len(results) > 1:
                    click.echo("\nNavigation: [n] next, [p] previous, [o] open current, [q] quit")
                    while True:
                        action = (
                            click.prompt("Action", default="q", show_default=False).strip().lower()
                        )
                        if action in {"q", "quit", "exit"}:
                            break
                        if action in {"n", "next"}:
                            if current_idx + 1 >= len(results):
                                click.echo("Already at the last result.")
                                continue
                            current_idx += 1
                            click.echo(f"Opening result #{current_idx + 1}...")
                            _open_result_clip(current_idx)
                            continue
                        if action in {"p", "prev", "previous"}:
                            if current_idx == 0:
                                click.echo("Already at the first result.")
                                continue
                            current_idx -= 1
                            click.echo(f"Opening result #{current_idx + 1}...")
                            _open_result_clip(current_idx)
                            continue
                        if action in {"o", "open"}:
                            click.echo(f"Opening result #{current_idx + 1}...")
                            _open_result_clip(current_idx)
                            continue
                        click.echo("Unknown action. Use n, p, o, or q.")

    except Exception as e:
        _handle_error(e)
    finally:
        reset_embedder()


@cli.command()
def stats():
    """Print index statistics."""
    from .store import AudioStore, detect_index

    backend, model = detect_index()
    if backend is None:
        backend = "gemini"
    store = AudioStore(backend=backend, model=model)
    s = store.get_stats()

    if s["total_chunks"] == 0:
        click.echo("Index is empty. Run `audiosearch index <directory>` first.")
        return

    click.echo(f"Total chunks:  {s['total_chunks']}")
    click.echo(f"Source files:  {s['unique_source_files']}")
    backend_label = store.get_backend()
    if model:
        backend_label += f" ({model})"
    click.echo(f"Backend:       {backend_label}")
    click.echo("\nIndexed files:")
    for f in s["source_files"]:
        exists = os.path.exists(f)
        label = "" if exists else "  [missing]"
        click.echo(f"  {f}{label}")


@cli.command()
@click.option(
    "--backend",
    type=click.Choice(["gemini", "local"]),
    default=None,
    help="Backend to reset (auto-detected if omitted).",
)
@click.option("--model", default=None, help="Model to reset (auto-detected if omitted).")
@click.confirmation_option(prompt="This will delete all indexed data. Continue?")
def reset(backend, model):
    """Delete all indexed data."""
    from .store import AudioStore, detect_index

    if backend is None:
        backend, detected_model = detect_index()
        backend = backend or "gemini"
        if model is None:
            model = detected_model

    store = AudioStore(backend=backend, model=model)
    s = store.get_stats()

    if s["total_chunks"] == 0:
        click.echo("Index is already empty.")
        return

    for f in s["source_files"]:
        store.remove_file(f)

    click.echo(f"Removed {s['total_chunks']} chunks from {s['unique_source_files']} files.")


@cli.command()
@click.argument("files", nargs=-1, required=True)
@click.option(
    "--backend",
    type=click.Choice(["gemini", "local"]),
    default=None,
    help="Backend to remove from (auto-detected if omitted).",
)
@click.option("--model", default=None, help="Model to remove from (auto-detected if omitted).")
def remove(files, backend, model):
    """Remove specific files from the index."""
    from .store import AudioStore, detect_index

    if backend is None:
        backend, detected_model = detect_index()
        backend = backend or "gemini"
        if model is None:
            model = detected_model

    store = AudioStore(backend=backend, model=model)
    s = store.get_stats()

    if s["total_chunks"] == 0:
        click.echo("Index is empty.")
        return

    total_removed = 0
    for pattern in files:
        matches = [f for f in s["source_files"] if pattern in f]
        if not matches:
            click.echo(f"No indexed files matching '{pattern}'")
            continue
        for source_file in matches:
            removed = store.remove_file(source_file)
            click.echo(f"Removed {removed} chunks from {source_file}")
            total_removed += removed

    if total_removed:
        click.echo(f"\nTotal: removed {total_removed} chunks.")


if __name__ == "__main__":
    cli()

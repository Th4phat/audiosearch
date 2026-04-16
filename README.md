# audiosearch

Index and search audio recordings using natural language queries. Works in Thai and English. Handles noisy environments (boats, engines, wind) with built-in silence filtering and noise reduction.

Fully offline capable -- Whisper handles transcription locally, and sentence-transformers handle embedding locally. API backends (Gemini, ElevenLabs) are optional.

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Backends](#backends)
- [Configuration](#configuration)
- [Supported Audio Formats](#supported-audio-formats)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [License](#license)

## Installation

### Requirements

- Python >= 3.13
- ffmpeg (system install or `imageio-ffmpeg` fallback)
- No API keys required for fully offline mode

### Install

```bash
git clone https://github.com/th4phat/audiosearch.git
cd audiosearch

# Recommended: use uv
uv sync

# CPU-only PyTorch (for systems without GPU)
uv pip install --reinstall torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cpu

# Or with pip
pip install -e .
```

### System ffmpeg

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
winget install ffmpeg
```

If ffmpeg is not on PATH, the tool falls back to `imageio-ffmpeg` automatically.

## Quick Start

### Fully Local (No API Keys)

Everything runs on your machine. Whisper transcribes locally, sentence-transformers embed locally. No internet needed after the models are downloaded.

```bash
audiosearch index /path/to/audio --backend local

audiosearch search "engine temperature warning"
```

### Fully Remote (API-Based)

Uses ElevenLabs for transcription and Gemini for embedding. Requires API keys but no local GPU or heavy model downloads.

```bash
# Set up API keys (one-time)
audiosearch init

# Index with remote backends
audiosearch index /path/to/audio \
  --transcriber elevenlabs \
  --backend gemini

audiosearch search "engine temperature warning"
```

## Usage

### Indexing

```bash
# Default: balanced preset (Whisper small, 30s chunks, denoise on)
audiosearch index <directory>

# Single file works too
audiosearch index recording.wav

# Presets control the speed/quality tradeoff
audiosearch index <dir> --preset fast       # faster, less accurate
audiosearch index <dir> --preset accurate   # slower, more accurate
audiosearch index <dir> --preset cheapest   # lowest cost, free-tier friendly

# Fully offline
audiosearch index <dir> --backend local

# Use ElevenLabs transcription instead of Whisper
audiosearch index <dir> --transcriber elevenlabs --language eng

# Specify language (auto-detect by default)
audiosearch index <dir> --language tha    # Thai
audiosearch index <dir> --language eng    # English
```

### Preset Comparison

| Preset | Chunk | Overlap | Denoise | Whisper Model | Workers |
|--------|-------|---------|---------|---------------|---------|
| balanced | 30s | 5s | on | small | 4 |
| fast | 45s | 3s | off | tiny | 8 |
| accurate | 20s | 8s | on | medium | 4 |
| cheapest | 30s | 5s | off | small | 4 |

### Searching

```bash
# Basic search
audiosearch search "your query"

# More results
audiosearch search "your query" -n 10

# Save top N matching clips
audiosearch search "your query" --save-top 3

# Skip clip extraction (just show results)
audiosearch search "your query" --no-trim

# Custom output directory for clips
audiosearch search "your query" --output-dir ~/my_clips

# Adjust confidence threshold (default 0.41)
audiosearch search "your query" --threshold 0.5
```

Search results show the file name, timestamp range, similarity score, and a transcript preview. When trimming is enabled, the top clip opens in your system audio player. If there are multiple results, you can navigate with `[n]` next, `[p]` previous, `[o]` open, `[q]` quit.

### Management

```bash
audiosearch stats              # Show indexed files, chunk count, backend
audiosearch remove <pattern>   # Remove files matching pattern from index
audiosearch reset              # Delete entire index (with confirmation)
```

`stats` also shows which source files are missing from disk (marked `[missing]`).

### Advanced Options

```bash
# Override individual preset values
audiosearch index <dir> --chunk-duration 20 --overlap 8
audiosearch index <dir> --whisper-model large
audiosearch index <dir> --workers 8 --batch-size 200

# Disable silence skipping or denoising
audiosearch index <dir> --no-skip-silence
audiosearch index <dir> --no-denoise

# Local embedding with specific model
audiosearch index <dir> --backend local --model bge-m3

# Use a custom Whisper model (HuggingFace path or local .pt file)
audiosearch index <dir> --whisper-model openai/whisper-large-v3
```

## How It Works

```
INDEXING (audiosearch index)                          SEARCH (audiosearch search)

Audio Files                                           Natural Language Query
   |                                                            |
   v                                                            v
Chunking (ffmpeg)                                     Embed Query
- split into overlapping segments                     (same backend as index)
- convert to 16kHz mono WAV                                     |
   |                                                            |
   v                                                            |
Voice Activity Detection (Silero VAD)                           |
   |                                                            |
   +---> no speech ---> SKIP                                    |
   |                                                            v
   v                                                     +------------------+
Speech Extraction                                        |     ChromaDB     |
- concatenate speech-only segments                       |  (vector store)  |
   |                                                     |                  |
   v                                                     |  cosine distance |
Denoise (noisereduce)                                    |  similarity      |
- spectral gating, 80% noise reduction                   |  search          |
- tuned for stationary noise (engines, hum)              |                  |
   |                                                     |                  |
   v                                                     |                  |
Transcription                                            |                  |
(Whisper local / ElevenLabs / Gemini)                    |                  |
   |                                                     |                  |
   v                                                     |                  |
Embedding                                                |                  |
(Gemini API / sentence-transformers local)               |                  |
   |                                                     |                  |
   v                                                     |                  |
+------------------+ <-----------------------------------+------------------+
|     ChromaDB     |                                               |
|  (vector store)  |                                               |
+------------------+                                               |
                                                                    v
                                                         Results (file, timestamp,
                                                         transcript, score)
                                                                    |
                                                                    v
                                                         Extract Clips (ffmpeg)
                                                         - trim with 2s padding
                                                         - open in system player
```

### Processing Pipeline Detail

Each audio file goes through these steps during indexing:

1. **Chunking** - ffmpeg splits audio into overlapping segments (default 30s, 5s overlap) and converts to 16kHz mono WAV
2. **Voice Activity Detection** - Silero VAD checks if each chunk contains speech. Silent chunks are skipped entirely (saves transcription cost)
3. **Speech Extraction** - Only the speech portions are concatenated, discarding silence within a chunk
4. **Denoising** - Spectral gating (`noisereduce`) removes constant background noise (engines, hum, AC). Optimized for stationary noise with 80% reduction
5. **Transcription** - Speech-to-text via Whisper (local, free), ElevenLabs (API), or Gemini (API)
6. **Embedding** - Text converted to vectors via Gemini API or local sentence-transformers
7. **Storage** - Embeddings and metadata stored in ChromaDB with HNSW cosine similarity index

During search, your query is embedded using the same backend, matched against stored vectors, and the top results are extracted as playable audio clips.

## Backends

### Transcription

| | Whisper (default) | ElevenLabs | Gemini |
|---|---|---|---|
| **Runs** | Locally | API | API |
| **API Key** | None | `ELEVENLABS_API_KEY` | `GEMINI_API_KEY` |
| **Models** | tiny, base, small, medium, large, custom | Scribe v2 | gemini-2.0-flash |
| **Language** | Auto-detect or specify | Auto or specify | Auto or specify |
| **Cost** | Free | Per-use | Per-use |
| **Concurrency** | Unlimited (local) | Max 8 parallel | Rate limited |

### Embedding

| | Gemini (default) | Local |
|---|---|---|
| **Runs** | API | Locally |
| **API Key** | `GEMINI_API_KEY` | None |
| **Model** | gemini-embedding-2-preview | paraphrase-multilingual-MiniLM-L12-v2 or BAAI/bge-m3 |
| **Dimensions** | 768 | 384 (MiniLM) or 1024 (bge-m3) |
| **Cost** | Free tier available | Free |
| **Auto-select** | Default | GPU: bge-m3 / CPU: multilingual-minilm |

Gemini uses separate task types for documents vs queries (asymmetric retrieval). Local uses the same encoding for both (symmetric).

Collections are stored separately in ChromaDB (`audio_chunks` for Gemini, `audio_chunks_local_{model}` for local). The `search` command auto-detects which backend was used for indexing.

## Configuration

| Location | Path |
|---|---|
| API keys | `~/.audiosearch/.env` (Linux/Mac) or `%APPDATA%/audiosearch/.env` (Windows) |
| Vector database | `~/.audiosearch/db` (Linux/Mac) or `%APPDATA%/audiosearch/db` (Windows) |
| Saved clips | `~/audiosearch_clips/` (default, configurable with `--output-dir`) |

Set `GEMINI_API_KEY` and `ELEVENLABS_API_KEY` via `audiosearch init` or manually in the `.env` file.

## Supported Audio Formats

`.mp3` `.wav` `.m4a` `.flac` `.ogg` `.opus` `.aac` `.wma`

## Project Structure

```
audiosearch/
  cli.py              Click CLI (index, search, stats, remove, reset, init)
  chunker.py          Audio splitting with ffmpeg
  vad.py              Voice activity detection (Silero VAD)
  denoise.py          Noise reduction (noisereduce spectral gating)
  transcriber.py      Whisper / ElevenLabs / Gemini transcription
  embedder.py         Embedding factory and cache
  gemini_embedder.py  Gemini API embedding with rate limiting and retries
  local_embedder.py   Sentence-transformers embedding (offline)
  search.py           Query embedding + vector similarity search
  store.py            ChromaDB storage, collection management, auto-detect
  trimmer.py          Audio clip extraction with ffmpeg (3-attempt fallback)
```

## Troubleshooting

**"Audio file not found"** -- The source audio files referenced in the index have been moved or the drive is not mounted. Run `audiosearch stats` to check for `[missing]` files. Either restore the files to their original path, re-index, or `audiosearch remove` the missing entries.

**"ffmpeg not found"** -- Install ffmpeg system-wide (`apt install ffmpeg`, `brew install ffmpeg`, `winget install ffmpeg`) or add `imageio-ffmpeg` as a fallback.

**Poor search results** -- Try re-indexing with smaller chunks (`--chunk-duration 20`) or the `accurate` preset. Check that transcription quality is acceptable by looking at transcript previews in search results.

**Quota errors with Gemini** -- The tool retries automatically with exponential backoff (up to 5 attempts). Reduce `--batch-size` or switch to `--backend local` if limits are hit frequently.

## Development

```bash
pip install -e .[dev]

# Lint
ruff check .
ruff format .

# Tests
pytest
```

## License

[MIT](LICENSE)

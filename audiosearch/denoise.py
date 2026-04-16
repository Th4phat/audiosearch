"""Noise reduction using noisereduce.

Good for stationary background noise like boat engines, air conditioning,
or constant hum.
"""

import os
import tempfile

import numpy as np


def denoise_audio(
    input_path: str,
    output_path: str | None = None,
    stationary_noise: bool = True,
    prop_decrease: float = 0.8,
    verbose: bool = False,
) -> str:
    """Apply spectral gating noise reduction to an audio file.

    Args:
        input_path: Path to input WAV file (16kHz mono).
        output_path: Path for output WAV. If None, creates a temp file.
        stationary_noise: True for constant background noise (engine hum).
        prop_decrease: How much noise to remove (0.0-1.0). Higher = more aggressive.
        verbose: Print debug info.

    Returns:
        Path to denoised WAV file.
    """
    import scipy.io.wavfile as wavfile
    from noisereduce import reduce_noise

    sample_rate, data = wavfile.read(input_path)

    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0

    if data.ndim > 1:
        data = data.mean(axis=1)

    if verbose:
        import sys

        print(
            f"    [verbose] denoising: {len(data) / sample_rate:.1f}s, "
            f"stationary={stationary_noise}, prop_decrease={prop_decrease}",
            file=sys.stderr,
        )

    reduced = reduce_noise(
        y=data,
        sr=sample_rate,
        stationary=stationary_noise,
        prop_decrease=prop_decrease,
    )

    reduced = np.clip(reduced * 32768.0, -32768, 32767).astype(np.int16)

    if output_path is None:
        tmp_dir = tempfile.mkdtemp(prefix="audiosearch_denoise_")
        output_path = os.path.join(tmp_dir, "denoised.wav")

    wavfile.write(output_path, sample_rate, reduced)

    if verbose:
        import sys

        orig_size = os.path.getsize(input_path)
        new_size = os.path.getsize(output_path)
        print(
            f"    [verbose] denoised: {orig_size / 1024:.0f}KB -> {new_size / 1024:.0f}KB",
            file=sys.stderr,
        )

    return output_path

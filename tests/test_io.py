# tests for the ffmpeg fallbacks in app.io (M4A/AAC is not a libsndfile format)
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.io import probe_audio, read_audio, write_audio

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg/ffprobe not installed",
)

SR = 44100
DUR = 2.0


@pytest.fixture
def m4a(tmp_path):
    """2 s stereo sine WAV encoded to M4A/AAC."""
    t = np.arange(int(DUR * SR)) / SR
    x = np.stack([0.3 * np.sin(2 * np.pi * 440 * t),
                  0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    wav = str(tmp_path / "src.wav")
    out = str(tmp_path / "src.m4a")
    write_audio(wav, x, SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                    "-c:a", "aac", "-b:a", "128k", out], check=True)
    return out


def test_probe_audio_m4a_via_ffprobe(m4a):
    sr, duration, fmt = probe_audio(m4a)
    assert sr == SR
    assert abs(duration - DUR) < 0.1
    assert fmt == "AAC"


def test_read_audio_m4a_via_ffmpeg(m4a):
    x, sr, fmt = read_audio(m4a)
    assert fmt == "ffmpeg-decoded"
    assert sr == SR
    assert x.shape[1] == 2
    assert abs(len(x) / sr - DUR) < 0.1
    assert np.sqrt(np.mean(x ** 2)) > 0.05  # decoded audio is not silence


def test_broken_file_gives_clear_error(tmp_path):
    broken = tmp_path / "broken.m4a"
    broken.write_bytes(b"this is not an audio file")

    with pytest.raises(RuntimeError) as err:
        read_audio(str(broken))
    assert str(err.value).strip()  # ffmpeg's own message, not an empty/generic one

    with pytest.raises(RuntimeError):
        probe_audio(str(broken))

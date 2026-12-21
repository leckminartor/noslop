"""Audio I/O: soundfile-native formats + ffmpeg decode fallback (opus/m4a/webm/aac)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def read_audio(path: str) -> tuple[np.ndarray, int, str]:
    """Read any audio file. Returns (audio (n,ch) float64, sr, format_name).

    soundfile reads WAV/FLAC/OGG/MP3/AIFF; on ANY soundfile failure (the
    format probe fails before a single sample is read) ffmpeg decodes instead.
    """
    try:
        info = sf.info(path)
        x, sr = sf.read(path, always_2d=True, dtype="float64")
        return x, int(sr), info.format or "unknown"
    except Exception:
        pass  # M4A/AAC, WEBM: not a soundfile format -> ffmpeg
    tmp = tempfile.mktemp(suffix=".wav", dir=tempfile.gettempdir())
    try:
        proc = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", path,
                               "-c:a", "pcm_f32le", tmp],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()
                               or "ffmpeg could not decode this file")
        x, sr = sf.read(tmp, always_2d=True, dtype="float64")
        return x, int(sr), "ffmpeg-decoded"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def probe_audio(path: str) -> tuple[int, float, str]:
    """Metadata only, no decode: (sr, duration_s, format_name).

    soundfile covers its own formats; ffprobe covers the rest (M4A/WEBM).
    """
    try:
        info = sf.info(path)
        return int(info.samplerate), info.frames / info.samplerate, info.format or "unknown"
    except Exception:
        pass
    proc = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,duration,codec_name:format=duration",
         "-of", "json", path], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "cannot read audio metadata")
    try:
        meta = json.loads(proc.stdout)
        s = meta["streams"][0]
        duration = float(s.get("duration") or (meta.get("format") or {}).get("duration") or 0.0)
        return int(s["sample_rate"]), duration, s["codec_name"].upper()
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError(f"no audio stream in {os.path.basename(path)}") from None


def write_audio(path: str, audio: np.ndarray, sr: int, subtype: str = "PCM_24"):
    """Write WAV/FLAC. audio: (n,) or (n,ch)."""
    x = np.asarray(audio)
    if x.ndim == 1:
        x = x[:, None]
    sf.write(path, x, sr, subtype=subtype)


def encode_opus(src: str, dst: str, bitrate: int = 96):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src,
                    "-c:a", "libopus", "-b:a", f"{bitrate}k", dst], check=True)


def encode_mp3(src: str, dst: str, bitrate: int = 192):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src,
                    "-c:a", "libmp3lame", "-b:a", f"{bitrate}k", dst], check=True)
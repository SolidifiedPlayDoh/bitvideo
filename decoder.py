#!/usr/bin/env python3
"""
Viewer decoder — video file in, original payload out. No settings.

Parameters are fixed to match the published encoder build:
  logical grid 160×90, pixel scale 8, lossless MP4 video track (1280×720 frames).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np

# --- fixed to match encoder (do not change without re-encoding the published video) ---
PIXEL_SCALE = 8


def _bit_array_to_bytes(bits: np.ndarray, num_bytes: int) -> bytes:
    need = num_bytes * 8
    if bits.size < need:
        raise ValueError(
            f"Not enough bits for payload: need {need}, have {bits.size}"
        )
    chunk = bits[:need]
    pad = (-len(chunk)) % 8
    if pad:
        chunk = np.pad(chunk, (0, pad), constant_values=0)
    packed = np.packbits(chunk)
    return packed[:num_bytes].tobytes()


def decode_payload_bits_to_bytes(bits: np.ndarray) -> bytes:
    if bits.size < 64:
        raise ValueError("Bit stream too short for length header")
    header_bytes = _bit_array_to_bytes(bits[:64], 8)
    (length,) = struct.unpack(">Q", header_bytes)
    need_bits = 64 + length * 8
    if bits.size < need_bits:
        raise ValueError(
            f"Truncated payload: expected {length} bytes ({need_bits} bits), "
            f"have {bits.size} bits"
        )
    data_bits = bits[64 : 64 + length * 8]
    return _bit_array_to_bytes(data_bits, length)


def _frames_to_bits(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    bits_list: list[np.ndarray] = []
    for frame in frames:
        if frame.ndim == 3:
            g = frame[..., 0]
        else:
            g = frame
        if g.shape != (height, width):
            raise ValueError(
                f"Expected each frame {width}x{height}, got {g.shape[1]}x{g.shape[0]}"
            )
        b = (g >= 128).astype(np.uint8)
        bits_list.append(b.reshape(-1))
    return np.concatenate(bits_list) if bits_list else np.zeros(0, dtype=np.uint8)


def _read_video_frames_mono(input_path: Path) -> tuple[list[np.ndarray], int, int]:
    frames: list[np.ndarray] = []
    for frame in iio.imiter(input_path):
        if frame.ndim == 2:
            frames.append(frame)
        else:
            frames.append(
                (0.299 * frame[..., 0]
                 + 0.587 * frame[..., 1]
                 + 0.114 * frame[..., 2]).astype(np.uint8)
            )
    if not frames:
        raise ValueError("No frames in video")
    h0, w0 = frames[0].shape[:2]
    return frames, w0, h0


def decode_to_bytes(input_path: Path) -> bytes:
    frames, w0, h0 = _read_video_frames_mono(input_path)
    if w0 % PIXEL_SCALE != 0 or h0 % PIXEL_SCALE != 0:
        raise ValueError(
            f"Video frame size {w0}x{h0} is not compatible with this decoder."
        )
    lw, lh = w0 // PIXEL_SCALE, h0 // PIXEL_SCALE
    logical = np.stack(
        [f[::PIXEL_SCALE, ::PIXEL_SCALE] for f in frames],
        axis=0,
    )
    bits = _frames_to_bits(logical, lw, lh)
    return decode_payload_bits_to_bytes(bits)


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: python decoder.py <video_file> <output_file>\n")
        return 1
    video = Path(sys.argv[1])
    out = Path(sys.argv[2])
    try:
        data = decode_to_bytes(video)
    except Exception as e:
        sys.stderr.write(f"{e}\n")
        return 1
    try:
        out.write_bytes(data)
    except OSError as e:
        sys.stderr.write(f"{e}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

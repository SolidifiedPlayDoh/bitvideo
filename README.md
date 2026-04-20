# Decoder

Recovers the original file from a video made with the matching encoder.

## Setup

Python 3.11+ recommended.

```bash
pip install numpy "imageio[ffmpeg]"
```

(Or use [uv](https://docs.astral.sh/uv/): `uv pip install numpy "imageio[ffmpeg]"`.)

## Run

```bash
python decoder.py path/to/video.mp4 path/to/output.png
```

There are no options: the script uses the same fixed parameters as the published encode (see comments at the top of `decoder.py`).

If decoding fails after downloading from YouTube, try the highest-quality file you can get, or the original `.mp4` from the creator — recompression can damage the payload.

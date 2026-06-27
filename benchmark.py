#!/usr/bin/env python3

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )


def ffprobe_json(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    result = run_cmd(cmd)
    return json.loads(result.stdout)


def get_video_info(path: Path) -> dict:
    data = ffprobe_json(path)
    video_stream = next(s for s in data["streams"] if s.get("codec_type") == "video")

    width = int(video_stream["width"])
    height = int(video_stream["height"])

    duration = float(data["format"]["duration"])

    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw is not None:
        nb_frames = int(nb_frames_raw)
    else:
        avg_frame_rate = video_stream.get("avg_frame_rate", "0/1")
        num, den = avg_frame_rate.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 0.0
        nb_frames = int(round(duration * fps))

    avg_frame_rate = video_stream.get("avg_frame_rate", "0/1")
    num, den = avg_frame_rate.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 0.0

    pix_fmt = video_stream.get("pix_fmt", "unknown")
    codec_name = video_stream.get("codec_name", "unknown")

    return {
        "width": width,
        "height": height,
        "duration_s": duration,
        "frames": nb_frames,
        "fps": fps,
        "pix_fmt": pix_fmt,
        "codec_name": codec_name,
    }


def file_size_bytes(path: Path) -> int:
    return path.stat().st_size


def bits_per_pixel(
    size_bytes: int,
    width: int,
    height: int,
    frames: int,
) -> float:
    total_bits = size_bytes * 8.0
    total_pixels = width * height * frames
    if total_pixels == 0:
        return 0.0
    return total_bits / total_pixels


def bitrate_kbps(size_bytes: int, duration_s: float) -> float:
    if duration_s == 0:
        return 0.0
    return (size_bytes * 8.0) / duration_s / 1000.0


def parse_psnr(stderr: str) -> float | None:
    for line in stderr.splitlines():
        if "average:" in line:
            parts = line.split()
            for part in parts:
                if part.startswith("average:"):
                    try:
                        return float(part.split(":")[1])
                    except ValueError:
                        return None
    return None


def parse_ssim(stderr: str) -> float | None:
    for line in stderr.splitlines():
        if "All:" in line:
            parts = line.split()
            for part in parts:
                if part.startswith("All:"):
                    try:
                        return float(part.split(":")[1])
                    except ValueError:
                        return None
    return None


def compute_psnr(ref_path: Path, dist_path: Path) -> float | None:
    cmd = [
        "ffmpeg",
        "-i",
        str(ref_path),
        "-i",
        str(dist_path),
        "-lavfi",
        "psnr",
        "-f",
        "null",
        "-",
        "-y",
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return parse_psnr(result.stderr)


def compute_ssim(ref_path: Path, dist_path: Path) -> float | None:
    cmd = [
        "ffmpeg",
        "-i",
        str(ref_path),
        "-i",
        str(dist_path),
        "-lavfi",
        "ssim",
        "-f",
        "null",
        "-",
        "-y",
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return parse_ssim(result.stderr)


def encode_video(
    input_path: Path,
    output_path: Path,
    codec: str,
    preset: str,
    crf: int,
    scale: str | None,
    fps: int | None,
) -> float:
    vf_parts = []
    if scale is not None:
        vf_parts.append(f"scale={scale}")
    if fps is not None:
        vf_parts.append(f"fps={fps}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
    ]

    if vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]

    if codec == "hevc":
        cmd += [
            "-c:v",
            "libx265",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    elif codec == "av1":
        cmd += [
            "-c:v",
            "libsvtav1",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    start = time.perf_counter()
    run_cmd(cmd)
    end = time.perf_counter()
    return end - start


def decode_video(input_path: Path, output_path: Path) -> float:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "ffv1",
        str(output_path),
    ]
    start = time.perf_counter()
    run_cmd(cmd)
    end = time.perf_counter()
    return end - start


def ensure_clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument(
        "--no-quality-metrics",
        action="store_true",
        help="Skip PSNR/SSIM to make runs faster",
    )
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe must be installed")

    ensure_clean_dir(args.outdir)

    src_info = get_video_info(args.input)

    test_matrix = [
        {
            "name": "hevc_crf28",
            "codec": "hevc",
            "preset": "medium",
            "crf": 28,
            "scale": None,
            "fps": None,
        },
        # {
        #     "name": "hevc_crf34",
        #     "codec": "hevc",
        #     "preset": "medium",
        #     "crf": 34,
        #     "scale": None,
        #     "fps": None,
        # },
        # {
        #     "name": "hevc_crf40",
        #     "codec": "hevc",
        #     "preset": "medium",
        #     "crf": 40,
        #     "scale": None,
        #     "fps": None,
        # },
        # {
        #     "name": "av1_crf30",
        #     "codec": "av1",
        #     "preset": "6",
        #     "crf": 30,
        #     "scale": None,
        #     "fps": None,
        # },
        # {
        #     "name": "av1_crf40",
        #     "codec": "av1",
        #     "preset": "6",
        #     "crf": 40,
        #     "scale": None,
        #     "fps": None,
        # },
        # {
        #     "name": "hevc_crf34_960w_15fps",
        #     "codec": "hevc",
        #     "preset": "medium",
        #     "crf": 34,
        #     "scale": "960:-2",
        #     "fps": 15,
        # },
    ]

    csv_path = args.outdir / "results.csv"
    rows = []

    for cfg in test_matrix:
        encoded_path = args.outdir / f"{cfg['name']}.mkv"
        decoded_path = args.outdir / f"{cfg['name']}_decoded.mkv"

        print(f"Running {cfg['name']} ...")

        encode_s = encode_video(
            input_path=args.input,
            output_path=encoded_path,
            codec=cfg["codec"],
            preset=cfg["preset"],
            crf=cfg["crf"],
            scale=cfg["scale"],
            fps=cfg["fps"],
        )

        decode_s = decode_video(encoded_path, decoded_path)

        enc_info = get_video_info(encoded_path)
        size_bytes = file_size_bytes(encoded_path)

        psnr = None
        ssim = None
        if not args.no_quality_metrics:
            try:
                psnr = compute_psnr(args.input, decoded_path)
            except Exception:
                psnr = None

            try:
                ssim = compute_ssim(args.input, decoded_path)
            except Exception:
                ssim = None

        row = {
            "name": cfg["name"],
            "codec": cfg["codec"],
            "preset": cfg["preset"],
            "crf": cfg["crf"],
            "scale": cfg["scale"] or "source",
            "fps_override": cfg["fps"] or "source",
            "encoded_size_bytes": size_bytes,
            "duration_s": enc_info["duration_s"],
            "bitrate_kbps": round(bitrate_kbps(size_bytes, enc_info["duration_s"]), 3),
            "width": enc_info["width"],
            "height": enc_info["height"],
            "frames": enc_info["frames"],
            "fps": round(enc_info["fps"], 3),
            "bpp": round(
                bits_per_pixel(
                    size_bytes=size_bytes,
                    width=enc_info["width"],
                    height=enc_info["height"],
                    frames=enc_info["frames"],
                ),
                6,
            ),
            "encode_time_s": round(encode_s, 3),
            "decode_time_s": round(decode_s, 3),
            "encode_realtime_factor": round(
                encode_s / max(src_info["duration_s"], 1e-9),
                3,
            ),
            "decode_realtime_factor": round(
                decode_s / max(src_info["duration_s"], 1e-9),
                3,
            ),
            "psnr_db": psnr,
            "ssim": ssim,
        }

        rows.append(row)

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Done. Results written to: {csv_path}")
    for row in rows:
        print(
            f"{row['name']}: "
            f"{row['bitrate_kbps']} kbps, "
            f"bpp={row['bpp']}, "
            f"enc_rt={row['encode_realtime_factor']}x, "
            f"PSNR={row['psnr_db']}, "
            f"SSIM={row['ssim']}"
        )


if __name__ == "__main__":
    main()

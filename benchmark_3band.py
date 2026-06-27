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

    avg_frame_rate = video_stream.get("avg_frame_rate", "0/1")
    num, den = avg_frame_rate.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 0.0

    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw is not None:
        frames = int(nb_frames_raw)
    else:
        frames = int(round(duration * fps))

    return {
        "width": width,
        "height": height,
        "duration_s": duration,
        "fps": fps,
        "frames": frames,
    }


def file_size_bytes(path: Path) -> int:
    return path.stat().st_size


def bitrate_kbps(size_bytes: int, duration_s: float) -> float:
    if duration_s == 0:
        return 0.0
    return (size_bytes * 8.0) / duration_s / 1000.0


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


def compute_crop_psnr(
    ref_path: Path,
    dist_path: Path,
    width: int,
    height: int,
    x: int,
    y: int,
) -> float | None:
    lavfi = (
        f"[0:v]crop={width}:{height}:{x}:{y}[ref];"
        f"[1:v]crop={width}:{height}:{x}:{y}[dist];"
        "[ref][dist]psnr"
    )
    cmd = [
        "ffmpeg",
        "-i",
        str(ref_path),
        "-i",
        str(dist_path),
        "-lavfi",
        lavfi,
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


def compute_crop_ssim(
    ref_path: Path,
    dist_path: Path,
    width: int,
    height: int,
    x: int,
    y: int,
) -> float | None:
    lavfi = (
        f"[0:v]crop={width}:{height}:{x}:{y}[ref];"
        f"[1:v]crop={width}:{height}:{x}:{y}[dist];"
        "[ref][dist]ssim"
    )
    cmd = [
        "ffmpeg",
        "-i",
        str(ref_path),
        "-i",
        str(dist_path),
        "-lavfi",
        lavfi,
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


def make_even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def compute_band_layout(
    width: int,
    height: int,
    top_ratio: float,
    mid_ratio: float,
) -> dict:
    top_h = make_even(int(height * top_ratio))
    mid_h = make_even(int(height * mid_ratio))
    bottom_h = height - top_h - mid_h

    if bottom_h <= 0:
        raise ValueError("Band ratios are too large")

    if bottom_h % 2 != 0:
        if mid_h >= 2:
            mid_h -= 2
        elif top_h >= 2:
            top_h -= 2
        bottom_h = height - top_h - mid_h

    if top_h <= 0 or mid_h <= 0 or bottom_h <= 0:
        raise ValueError("Invalid band sizes")

    return {
        "width": width,
        "top_h": top_h,
        "mid_h": mid_h,
        "bottom_h": bottom_h,
        "top_y": 0,
        "mid_y": top_h,
        "bottom_y": top_h + mid_h,
    }


def encode_band(
    input_path: Path,
    output_path: Path,
    crop_w: int,
    crop_h: int,
    crop_x: int,
    crop_y: int,
    crf: int,
    preset: str,
) -> float:
    vf = f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-an",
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
    start = time.perf_counter()
    run_cmd(cmd)
    end = time.perf_counter()
    return end - start


def reconstruct_bands(
    top_path: Path,
    mid_path: Path,
    bottom_path: Path,
    output_path: Path,
) -> float:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(top_path),
        "-i",
        str(mid_path),
        "-i",
        str(bottom_path),
        "-filter_complex",
        "[0:v][1:v][2:v]vstack=inputs=3[v]",
        "-map",
        "[v]",
        "-c:v",
        "ffv1",
        str(output_path),
    ]
    start = time.perf_counter()
    run_cmd(cmd)
    end = time.perf_counter()
    return end - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default="stabilized/stabilized_ffv1.mkv")
    parser.add_argument("--outdir", type=Path, default="stabilized_benchout")
    parser.add_argument("--name", default="stabilized")
    parser.add_argument("--top-ratio", type=float, default=0.30)
    parser.add_argument("--mid-ratio", type=float, default=0.30)
    parser.add_argument("--top-crf", type=int, default=48)
    parser.add_argument("--mid-crf", type=int, default=28)
    parser.add_argument("--bottom-crf", type=int, default=48)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--skip-quality-metrics", action="store_true")
    parser.add_argument("--keep-intermediates", action="store_true")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe must be installed")

    args.outdir.mkdir(parents=True, exist_ok=True)

    src = args.input
    src_info = get_video_info(src)

    layout = compute_band_layout(
        width=src_info["width"],
        height=src_info["height"],
        top_ratio=args.top_ratio,
        mid_ratio=args.mid_ratio,
    )

    run_dir = args.outdir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    top_enc = run_dir / "top_hevc.mkv"
    mid_enc = run_dir / "mid_hevc.mkv"
    bottom_enc = run_dir / "bottom_hevc.mkv"
    reconstructed = run_dir / "reconstructed_ffv1.mkv"

    print("Encoding top band ...")
    top_encode_s = encode_band(
        input_path=src,
        output_path=top_enc,
        crop_w=layout["width"],
        crop_h=layout["top_h"],
        crop_x=0,
        crop_y=layout["top_y"],
        crf=args.top_crf,
        preset=args.preset,
    )

    print("Encoding middle band ...")
    mid_encode_s = encode_band(
        input_path=src,
        output_path=mid_enc,
        crop_w=layout["width"],
        crop_h=layout["mid_h"],
        crop_x=0,
        crop_y=layout["mid_y"],
        crf=args.mid_crf,
        preset=args.preset,
    )

    print("Encoding bottom band ...")
    bottom_encode_s = encode_band(
        input_path=src,
        output_path=bottom_enc,
        crop_w=layout["width"],
        crop_h=layout["bottom_h"],
        crop_x=0,
        crop_y=layout["bottom_y"],
        crf=args.bottom_crf,
        preset=args.preset,
    )

    print("Reconstructing stacked output ...")
    reconstruct_s = reconstruct_bands(
        top_path=top_enc,
        mid_path=mid_enc,
        bottom_path=bottom_enc,
        output_path=reconstructed,
    )

    top_size = file_size_bytes(top_enc)
    mid_size = file_size_bytes(mid_enc)
    bottom_size = file_size_bytes(bottom_enc)
    total_size = top_size + mid_size + bottom_size

    full_psnr = None
    full_ssim = None
    mid_psnr = None
    mid_ssim = None

    if not args.skip_quality_metrics:
        print("Computing full-frame PSNR/SSIM ...")
        full_psnr = compute_psnr(src, reconstructed)
        full_ssim = compute_ssim(src, reconstructed)

        print("Computing middle-band PSNR/SSIM ...")
        mid_psnr = compute_crop_psnr(
            ref_path=src,
            dist_path=reconstructed,
            width=layout["width"],
            height=layout["mid_h"],
            x=0,
            y=layout["mid_y"],
        )
        mid_ssim = compute_crop_ssim(
            ref_path=src,
            dist_path=reconstructed,
            width=layout["width"],
            height=layout["mid_h"],
            x=0,
            y=layout["mid_y"],
        )

    row = {
        "name": args.name,
        "method": "three_band_hevc",
        "preset": args.preset,
        "top_ratio": args.top_ratio,
        "mid_ratio": args.mid_ratio,
        "bottom_ratio": round(
            1.0 - args.top_ratio - args.mid_ratio,
            6,
        ),
        "top_crf": args.top_crf,
        "mid_crf": args.mid_crf,
        "bottom_crf": args.bottom_crf,
        "width": src_info["width"],
        "height": src_info["height"],
        "frames": src_info["frames"],
        "fps": round(src_info["fps"], 3),
        "duration_s": round(src_info["duration_s"], 3),
        "top_h": layout["top_h"],
        "mid_h": layout["mid_h"],
        "bottom_h": layout["bottom_h"],
        "top_size_bytes": top_size,
        "mid_size_bytes": mid_size,
        "bottom_size_bytes": bottom_size,
        "encoded_size_bytes_total": total_size,
        "bitrate_kbps_total": round(
            bitrate_kbps(total_size, src_info["duration_s"]),
            3,
        ),
        "bpp_total": round(
            bits_per_pixel(
                size_bytes=total_size,
                width=src_info["width"],
                height=src_info["height"],
                frames=src_info["frames"],
            ),
            6,
        ),
        "encode_time_s_total": round(
            top_encode_s + mid_encode_s + bottom_encode_s,
            3,
        ),
        "reconstruct_time_s": round(reconstruct_s, 3),
        "encode_realtime_factor": round(
            (top_encode_s + mid_encode_s + bottom_encode_s)
            / max(src_info["duration_s"], 1e-9),
            3,
        ),
        "reconstruct_realtime_factor": round(
            reconstruct_s / max(src_info["duration_s"], 1e-9),
            3,
        ),
        "full_psnr_db": full_psnr,
        "full_ssim": full_ssim,
        "mid_psnr_db": mid_psnr,
        "mid_ssim": mid_ssim,
    }

    csv_path = args.outdir / "results_3band.csv"
    write_header = not csv_path.exists()

    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print()
    print("Done.")
    print(f"Results CSV: {csv_path}")
    print(f"Run directory: {run_dir}")
    print()
    for k, v in row.items():
        print(f"{k}: {v}")

    if not args.keep_intermediates:
        # Keep reconstructed video and remove encoded band files.
        top_enc.unlink(missing_ok=True)
        mid_enc.unlink(missing_ok=True)
        bottom_enc.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import argparse
import csv
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class HorizonEstimate:
    x1: float
    y1: float
    x2: float
    y2: float
    y_mid: float
    angle_deg: float
    score: float
    detected: bool


class FFmpegRawVideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float):
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "ffv1",
            str(path),
        ]

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Unexpected frame shape {frame.shape}, expected "
                f"({self.height}, {self.width}, 3)"
            )

        if frame.dtype != np.uint8:
            raise ValueError(f"Unexpected dtype {frame.dtype}, expected uint8")

        if self.proc.stdin is None:
            raise RuntimeError("ffmpeg stdin is not available")

        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()

        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg failed while writing {self.path}, return code {rc}"
            )


def make_even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def synthetic_line_from_y_angle(
    width: int,
    y_mid: float,
    angle_deg: float,
) -> tuple[float, float, float, float]:
    cx = (width - 1) / 2.0
    slope = math.tan(math.radians(angle_deg))

    x1 = 0.0
    y1 = y_mid + slope * (x1 - cx)

    x2 = float(width - 1)
    y2 = y_mid + slope * (x2 - cx)

    return x1, y1, x2, y2


def draw_horizon_overlay(
    frame: np.ndarray,
    estimate: HorizonEstimate | None,
    target_y: float,
    mid_ratio: float,
    color_line: tuple[int, int, int],
    label: str,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    mid_h = make_even(int(h * mid_ratio))
    band_top = int(round(target_y - mid_h / 2))
    band_bottom = band_top + mid_h

    band_top = max(0, band_top)
    band_bottom = min(h - 1, band_bottom)

    cv2.rectangle(
        out,
        (0, band_top),
        (w - 1, band_bottom),
        (0, 0, 255),
        2,
    )

    cv2.line(
        out,
        (0, int(round(target_y))),
        (w - 1, int(round(target_y))),
        (0, 255, 255),
        2,
    )

    if estimate is not None:
        p1 = (int(round(estimate.x1)), int(round(estimate.y1)))
        p2 = (int(round(estimate.x2)), int(round(estimate.y2)))
        cv2.line(out, p1, p2, color_line, 2)

        text = (
            f"{label} | y={estimate.y_mid:.1f} "
            f"angle={estimate.angle_deg:.2f} "
            f"score={estimate.score:.2f} "
            f"detected={estimate.detected}"
        )
    else:
        text = f"{label} | no estimate"

    cv2.putText(
        out,
        text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return out


def detect_horizon(
    frame_bgr: np.ndarray,
    prev_y: float | None,
    prev_angle_deg: float | None,
    target_y_ratio: float,
    max_width: int,
    max_abs_angle_deg: float,
    search_y_min_ratio: float,
    search_y_max_ratio: float,
) -> HorizonEstimate | None:
    h, w = frame_bgr.shape[:2]

    scale = min(1.0, max_width / float(w))
    sw = max(2, int(round(w * scale)))
    sh = max(2, int(round(h * scale)))

    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)

    # Suppress extreme top/bottom regions to reduce clutter.
    top_cut = int(0.05 * sh)
    bottom_cut = int(0.95 * sh)
    edges[:top_cut, :] = 0
    edges[bottom_cut:, :] = 0

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=max(30, int(0.25 * sw)),
        maxLineGap=max(10, int(0.05 * sw)),
    )

    if lines is None:
        return None

    expected_y = prev_y * scale if prev_y is not None else target_y_ratio * sh
    expected_angle = prev_angle_deg if prev_angle_deg is not None else 0.0

    search_y_min = search_y_min_ratio * sh
    search_y_max = search_y_max_ratio * sh

    best: HorizonEstimate | None = None

    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = [float(v) for v in line]
        dx = x2 - x1
        dy = y2 - y1

        if abs(dx) < 1e-6:
            continue

        angle_deg = math.degrees(math.atan2(dy, dx))
        abs_angle = abs(angle_deg)

        if abs_angle > max_abs_angle_deg:
            continue

        length = math.hypot(dx, dy)
        mid_y = (y1 + y2) / 2.0

        if mid_y < search_y_min or mid_y > search_y_max:
            continue

        if min(y1, y2) < 0.08 * sh:
            continue

        if max(y1, y2) > 0.92 * sh:
            continue

        if length < 0.45 * sw:
            continue

        length_score = length / float(sw)
        angle_penalty = abs_angle / max_abs_angle_deg
        y_penalty = abs(mid_y - expected_y) / float(sh)
        temporal_angle_penalty = abs(angle_deg - expected_angle) / max(
            max_abs_angle_deg,
            1e-6,
        )

        score = (
            4.0 * length_score
            - 1.8 * angle_penalty
            - 2.5 * y_penalty
            - 0.8 * temporal_angle_penalty
        )

        x1_full = x1 / scale
        y1_full = y1 / scale
        x2_full = x2 / scale
        y2_full = y2 / scale
        y_mid_full = mid_y / scale

        candidate = HorizonEstimate(
            x1=x1_full,
            y1=y1_full,
            x2=x2_full,
            y2=y2_full,
            y_mid=y_mid_full,
            angle_deg=angle_deg,
            score=score,
            detected=True,
        )

        if best is None or candidate.score > best.score:
            best = candidate

    return best


def smooth_value(
    prev_value: float | None,
    new_value: float,
    alpha: float,
) -> float:
    if prev_value is None:
        return new_value
    return alpha * new_value + (1.0 - alpha) * prev_value


def stabilize_frame(
    frame_bgr: np.ndarray,
    y_mid: float,
    angle_deg: float,
    target_y: float,
) -> tuple[np.ndarray, HorizonEstimate]:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = synthetic_line_from_y_angle(w, y_mid, angle_deg)

    center = (w / 2.0, h / 2.0)
    rot = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)

    pts = np.array([[[x1, y1], [x2, y2]]], dtype=np.float32)
    pts_rot = cv2.transform(pts, rot)[0]

    y_rot_mid = float((pts_rot[0, 1] + pts_rot[1, 1]) / 2.0)
    rot[1, 2] += target_y - y_rot_mid

    stabilized = cv2.warpAffine(
        frame_bgr,
        rot,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    pts_final = cv2.transform(pts, rot)[0]
    estimate = HorizonEstimate(
        x1=float(pts_final[0, 0]),
        y1=float(pts_final[0, 1]),
        x2=float(pts_final[1, 0]),
        y2=float(pts_final[1, 1]),
        y_mid=float((pts_final[0, 1] + pts_final[1, 1]) / 2.0),
        angle_deg=0.0,
        score=0.0,
        detected=True,
    )

    return stabilized, estimate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("Video1.mp4"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("stabilized/stabilized_ffv1.mkv"),
    )
    parser.add_argument("--debug-output", type=Path, default=None)
    parser.add_argument(
        "--csv-output", type=Path, default="stabilized_benchout/results.csv"
    )
    parser.add_argument("--target-y-ratio", type=float, default=0.45)
    parser.add_argument("--mid-ratio", type=float, default=0.30)
    parser.add_argument("--alpha-y", type=float, default=0.15)
    parser.add_argument("--alpha-angle", type=float, default=0.15)
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--max-abs-angle-deg", type=float, default=12.0)
    parser.add_argument("--search-y-min-ratio", type=float, default=0.20)
    parser.add_argument("--search-y-max-ratio", type=float, default=0.75)
    parser.add_argument("--max-y-jump-ratio", type=float, default=0.10)
    parser.add_argument("--max-angle-jump-deg", type=float, default=4.0)
    parser.add_argument("--min-score", type=float, default=0.15)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg must be installed")

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0

    target_y = height * args.target_y_ratio

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFmpegRawVideoWriter(
        path=args.output,
        width=width,
        height=height,
        fps=fps,
    )

    debug_writer = None
    if args.debug_output is not None:
        args.debug_output.parent.mkdir(parents=True, exist_ok=True)
        debug_writer = FFmpegRawVideoWriter(
            path=args.debug_output,
            width=width * 2,
            height=height,
            fps=fps,
        )

    csv_rows: list[dict] = []

    smooth_y: float | None = height * args.target_y_ratio
    smooth_angle: float | None = 0.0
    last_detected = False

    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detected = detect_horizon(
            frame_bgr=frame,
            prev_y=smooth_y,
            prev_angle_deg=smooth_angle,
            target_y_ratio=args.target_y_ratio,
            max_width=args.max_width,
            max_abs_angle_deg=args.max_abs_angle_deg,
            search_y_min_ratio=args.search_y_min_ratio,
            search_y_max_ratio=args.search_y_max_ratio,
        )

        if detected is not None and detected.score < args.min_score:
            detected = None

        if (
            detected is not None
            and smooth_y is not None
            and abs(detected.y_mid - smooth_y) > args.max_y_jump_ratio * height
        ):
            detected = None

        if (
            detected is not None
            and smooth_angle is not None
            and abs(detected.angle_deg - smooth_angle) > args.max_angle_jump_deg
        ):
            detected = None

        if detected is not None:
            smooth_y = smooth_value(smooth_y, detected.y_mid, args.alpha_y)
            smooth_angle = smooth_value(
                smooth_angle,
                detected.angle_deg,
                args.alpha_angle,
            )
            last_detected = True
        else:
            last_detected = False

        stabilized, stabilized_line = stabilize_frame(
            frame_bgr=frame,
            y_mid=smooth_y,
            angle_deg=smooth_angle,
            target_y=target_y,
        )

        writer.write(stabilized)

        if debug_writer is not None:
            raw_overlay = draw_horizon_overlay(
                frame=frame,
                estimate=detected,
                target_y=smooth_y,
                mid_ratio=args.mid_ratio,
                color_line=(0, 255, 0),
                label="raw detection",
            )

            stabilized_overlay = draw_horizon_overlay(
                frame=stabilized,
                estimate=stabilized_line,
                target_y=target_y,
                mid_ratio=args.mid_ratio,
                color_line=(0, 255, 0),
                label="stabilized output",
            )

            combined = np.hstack([raw_overlay, stabilized_overlay])
            debug_writer.write(combined)

        csv_rows.append(
            {
                "frame_idx": frame_idx,
                "detected": int(last_detected),
                "measured_y": (
                    round(detected.y_mid, 3) if detected is not None else ""
                ),
                "measured_angle_deg": (
                    round(detected.angle_deg, 3) if detected is not None else ""
                ),
                "smooth_y": round(smooth_y, 3),
                "smooth_angle_deg": round(smooth_angle, 3),
            }
        )

        frame_idx += 1

    cap.release()
    writer.close()

    if debug_writer is not None:
        debug_writer.close()

    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_output.open("w", newline="") as f:
            writer_csv = csv.DictWriter(
                f,
                fieldnames=[
                    "frame_idx",
                    "detected",
                    "measured_y",
                    "measured_angle_deg",
                    "smooth_y",
                    "smooth_angle_deg",
                ],
            )
            writer_csv.writeheader()
            writer_csv.writerows(csv_rows)

    print("Done.")
    print(f"Stabilized video: {args.output}")
    if args.debug_output is not None:
        print(f"Debug video: {args.debug_output}")
    if args.csv_output is not None:
        print(f"CSV log: {args.csv_output}")


if __name__ == "__main__":
    main()

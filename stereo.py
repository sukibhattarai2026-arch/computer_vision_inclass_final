#!/usr/bin/env python3
"""
Uncalibrated stereo distance estimation for a classroom object.

What this script does
---------------------
1. Loads either:
   - a stereo image pair, or
   - a synchronized left/right video pair and extracts chosen frames.
2. Detects ORB features and estimates the Fundamental Matrix F with RANSAC.
3. Builds an approximate camera intrinsic matrix K (unless fx/fy/cx/cy are supplied).
4. Computes the Essential Matrix E = K^T F K.
5. Recovers the relative pose (R, t_direction) from E.
6. Scales translation using the known physical stereo baseline.
7. Lets the user click the same object point in left and right images.
8. Triangulates the 3D point and estimates the object distance from the left camera.
9. Saves:
   - matrices (F, E, R, t)
   - match visualization
   - annotated result image
   - summary text report for easy PDF inclusion.

Important notes
---------------
- This is still *uncalibrated stereo*: F is estimated directly from correspondences.
- E and R require an intrinsic matrix K. If you do not know K, the script uses a reasonable
  approximation from image size. In that case E, R, and distance are approximate.
- Metric distance requires a physical scale. This script uses the known baseline between the
  two camera centers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class StereoData:
    left: np.ndarray
    right: np.ndarray
    left_name: str
    right_name: str


@dataclass
class MatchResult:
    F: np.ndarray
    inlier_pts1: np.ndarray
    inlier_pts2: np.ndarray
    all_kp1: Sequence[cv2.KeyPoint]
    all_kp2: Sequence[cv2.KeyPoint]
    good_matches: List[cv2.DMatch]
    inlier_mask: np.ndarray


@dataclass
class PoseResult:
    K: np.ndarray
    E: np.ndarray
    R: np.ndarray
    t_unit: np.ndarray
    t_scaled: np.ndarray
    pose_inlier_mask: np.ndarray


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Estimate distance to a classroom object using an uncalibrated stereo pair."
    )

    input_group = p.add_mutually_exclusive_group(required=False)
    # Kept for help text grouping only; validation happens later.
    input_group.add_argument(
        "--use-images",
        action="store_true",
        help="Use left/right image files.",
    )
    input_group.add_argument(
        "--use-videos",
        action="store_true",
        help="Use left/right video files and extract chosen frames.",
    )

    p.add_argument("--left-image", type=str, help="Path to left image.")
    p.add_argument("--right-image", type=str, help="Path to right image.")
    p.add_argument("--left-video", type=str, help="Path to left video.")
    p.add_argument("--right-video", type=str, help="Path to right video.")
    p.add_argument("--left-frame", type=int, default=0, help="Frame index for left video.")
    p.add_argument("--right-frame", type=int, default=0, help="Frame index for right video.")

    p.add_argument(
        "--baseline-m",
        type=float,
        required=True,
        help="Distance between the two camera centers in meters.",
    )
    p.add_argument(
        "--ground-truth-m",
        type=float,
        default=None,
        help="Optional manually measured ground-truth object distance in meters.",
    )

    p.add_argument("--fx", type=float, default=None, help="Camera focal length fx in pixels.")
    p.add_argument("--fy", type=float, default=None, help="Camera focal length fy in pixels.")
    p.add_argument("--cx", type=float, default=None, help="Principal point cx in pixels.")
    p.add_argument("--cy", type=float, default=None, help="Principal point cy in pixels.")

    p.add_argument(
        "--max-features",
        type=int,
        default=4000,
        help="Maximum ORB features to detect.",
    )
    p.add_argument(
        "--ratio-test",
        type=float,
        default=0.75,
        help="Lowe ratio threshold for feature matching.",
    )
    p.add_argument(
        "--ransac-thresh",
        type=float,
        default=1.5,
        help="RANSAC reprojection threshold for F estimation.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="stereo_uncalibrated_results",
        help="Directory for all saved outputs.",
    )
    p.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable interactive point picking. Use --x1 --y1 --x2 --y2 instead.",
    )
    p.add_argument("--x1", type=float, default=None, help="Selected object x in left image.")
    p.add_argument("--y1", type=float, default=None, help="Selected object y in left image.")
    p.add_argument("--x2", type=float, default=None, help="Selected object x in right image.")
    p.add_argument("--y2", type=float, default=None, help="Selected object y in right image.")

    args = p.parse_args()
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> None:
    using_images = args.left_image and args.right_image
    using_videos = args.left_video and args.right_video

    if not (using_images or using_videos):
        raise SystemExit(
            "Provide either --left-image/--right-image OR --left-video/--right-video."
        )

    if using_images and using_videos:
        raise SystemExit(
            "Use either image inputs or video inputs, not both in the same run."
        )

    if args.baseline_m <= 0:
        raise SystemExit("--baseline-m must be positive.")

    if args.no_gui:
        coords = [args.x1, args.y1, args.x2, args.y2]
        if any(v is None for v in coords):
            raise SystemExit(
                "With --no-gui you must provide --x1 --y1 --x2 --y2."
            )


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def read_video_frame(video_path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(
            f"Could not read frame {frame_idx} from video: {video_path}"
        )
    return frame


def load_stereo_data(args: argparse.Namespace, out_dir: Path) -> StereoData:
    if args.left_image and args.right_image:
        left = read_image(args.left_image)
        right = read_image(args.right_image)
        return StereoData(
            left=left,
            right=right,
            left_name=Path(args.left_image).name,
            right_name=Path(args.right_image).name,
        )

    left = read_video_frame(args.left_video, args.left_frame)
    right = read_video_frame(args.right_video, args.right_frame)

    cv2.imwrite(str(out_dir / "left_extracted_frame.png"), left)
    cv2.imwrite(str(out_dir / "right_extracted_frame.png"), right)

    return StereoData(
        left=left,
        right=right,
        left_name=f"{Path(args.left_video).name}:frame{args.left_frame}",
        right_name=f"{Path(args.right_video).name}:frame{args.right_frame}",
    )


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def estimate_fundamental_matrix(
    left: np.ndarray,
    right: np.ndarray,
    max_features: int,
    ratio_test: float,
    ransac_thresh: float,
) -> MatchResult:
    gray1 = to_gray(left)
    gray2 = to_gray(right)

    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) < 20 or len(kp2) < 20:
        raise RuntimeError(
            "Not enough features detected. Use sharper frames with more texture."
        )

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw = bf.knnMatch(des1, des2, k=2)

    good_matches: List[cv2.DMatch] = []
    for pair in raw:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_test * n.distance:
            good_matches.append(m)

    if len(good_matches) < 15:
        raise RuntimeError(
            f"Only {len(good_matches)} good matches found; need at least 15 for stable F."
        )

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    F, mask = cv2.findFundamentalMat(
        pts1,
        pts2,
        method=cv2.FM_RANSAC,
        ransacReprojThreshold=ransac_thresh,
        confidence=0.99,
    )

    if F is None or F.shape != (3, 3):
        raise RuntimeError("Fundamental matrix estimation failed.")

    if mask is None:
        raise RuntimeError("RANSAC did not return an inlier mask.")

    mask = mask.ravel().astype(bool)
    inlier_pts1 = pts1[mask]
    inlier_pts2 = pts2[mask]

    if len(inlier_pts1) < 8:
        raise RuntimeError(
            f"Only {len(inlier_pts1)} inliers remained after RANSAC; not enough for stable geometry."
        )

    return MatchResult(
        F=F,
        inlier_pts1=inlier_pts1,
        inlier_pts2=inlier_pts2,
        all_kp1=kp1,
        all_kp2=kp2,
        good_matches=good_matches,
        inlier_mask=mask,
    )


def build_intrinsic_matrix(
    width: int,
    height: int,
    fx: float | None,
    fy: float | None,
    cx: float | None,
    cy: float | None,
) -> np.ndarray:
    # If no intrinsics are known, use a reasonable approximation.
    # This is acceptable for an uncalibrated classroom assignment as long as reported transparently.
    if fx is None:
        fx = 0.9 * max(width, height)
    if fy is None:
        fy = fx
    if cx is None:
        cx = width / 2.0
    if cy is None:
        cy = height / 2.0

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K


def enforce_essential_rank2(E: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(E)
    E_rank2 = U @ np.diag([1.0, 1.0, 0.0]) @ Vt
    return E_rank2


def recover_pose_from_F(
    F: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
    baseline_m: float,
) -> PoseResult:
    E = K.T @ F @ K
    E = enforce_essential_rank2(E)

    _, R, t_unit, pose_mask = cv2.recoverPose(E, pts1, pts2, K)
    if t_unit is None or R is None:
        raise RuntimeError("recoverPose failed.")

    t_norm = np.linalg.norm(t_unit)
    if t_norm < 1e-12:
        raise RuntimeError("Recovered translation has near-zero norm.")

    t_unit = t_unit / t_norm
    t_scaled = t_unit * baseline_m

    return PoseResult(
        K=K,
        E=E,
        R=R,
        t_unit=t_unit,
        t_scaled=t_scaled,
        pose_inlier_mask=pose_mask,
    )


def draw_inlier_matches(
    left: np.ndarray,
    right: np.ndarray,
    kp1: Sequence[cv2.KeyPoint],
    kp2: Sequence[cv2.KeyPoint],
    good_matches: List[cv2.DMatch],
    inlier_mask: np.ndarray,
    out_path: Path,
) -> None:
    inlier_matches = [m for m, ok in zip(good_matches, inlier_mask.tolist()) if ok]
    vis = cv2.drawMatches(
        left,
        kp1,
        right,
        kp2,
        inlier_matches[:150],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(str(out_path), vis)


def compute_epiline_for_left_point(F: np.ndarray, x: float, y: float) -> np.ndarray:
    p = np.array([x, y, 1.0], dtype=np.float64)
    line = F @ p  # ax + by + c = 0 in right image
    return line


def show_line_on_image(ax, image_bgr: np.ndarray, line: np.ndarray, title: str) -> None:
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(img_rgb)
    h, w = image_bgr.shape[:2]
    a, b, c = line.astype(float)

    pts = []
    eps = 1e-9
    if abs(b) > eps:
        y0 = -(c + a * 0) / b
        y1 = -(c + a * (w - 1)) / b
        pts.append((0, y0))
        pts.append((w - 1, y1))
    elif abs(a) > eps:
        x = -c / a
        pts.append((x, 0))
        pts.append((x, h - 1))

    if len(pts) == 2:
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], linewidth=2)
    ax.set_title(title)
    ax.axis("off")


def pick_object_points(
    left: np.ndarray,
    right: np.ndarray,
    F: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    if args.no_gui:
        p1 = np.array([args.x1, args.y1], dtype=np.float64)
        p2 = np.array([args.x2, args.y2], dtype=np.float64)
        return p1, p2

    left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

    fig1, ax1 = plt.subplots(figsize=(9, 6))
    ax1.imshow(left_rgb)
    ax1.set_title("Click the selected object point in the LEFT image, then close window")
    ax1.axis("off")
    pts_left = plt.ginput(1, timeout=-1)
    plt.close(fig1)

    if len(pts_left) != 1:
        raise RuntimeError("No point selected in left image.")

    x1, y1 = pts_left[0]
    epi = compute_epiline_for_left_point(F, x1, y1)

    fig2, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(left_rgb)
    axes[0].scatter([x1], [y1], s=60)
    axes[0].set_title("Selected point in LEFT image")
    axes[0].axis("off")

    show_line_on_image(
        axes[1],
        right,
        epi,
        "RIGHT image: click the same object point near the epipolar line",
    )
    pts_right = plt.ginput(1, timeout=-1)
    plt.close(fig2)

    if len(pts_right) != 1:
        raise RuntimeError("No point selected in right image.")

    x2, y2 = pts_right[0]

    # Save a helper visualization for the report.
    helper_fig, helper_axes = plt.subplots(1, 2, figsize=(14, 6))
    helper_axes[0].imshow(left_rgb)
    helper_axes[0].scatter([x1], [y1], s=60)
    helper_axes[0].set_title("Left object point")
    helper_axes[0].axis("off")
    show_line_on_image(helper_axes[1], right, epi, "Right image with epipolar line")
    helper_axes[1].scatter([x2], [y2], s=60)
    helper_axes[1].axis("off")
    helper_fig.tight_layout()
    helper_fig.savefig(out_dir / "object_selection_helper.png", dpi=200, bbox_inches="tight")
    plt.close(helper_fig)

    return np.array([x1, y1], dtype=np.float64), np.array([x2, y2], dtype=np.float64)


def triangulate_distance(
    p1: np.ndarray,
    p2: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t_scaled: np.ndarray,
) -> Tuple[np.ndarray, float]:
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1), dtype=np.float64)])
    P2 = K @ np.hstack([R, t_scaled.reshape(3, 1)])

    x1 = np.array([[p1[0]], [p1[1]]], dtype=np.float64)
    x2 = np.array([[p2[0]], [p2[1]]], dtype=np.float64)

    X_h = cv2.triangulatePoints(P1, P2, x1, x2)
    X = (X_h[:3] / X_h[3]).reshape(3)
    distance = float(np.linalg.norm(X))
    return X, distance


def annotate_result_image(
    left: np.ndarray,
    right: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    estimated_distance: float,
    ground_truth: float | None,
    out_path: Path,
) -> None:
    left_draw = left.copy()
    right_draw = right.copy()

    cv2.circle(left_draw, (int(round(p1[0])), int(round(p1[1]))), 12, (0, 255, 0), 3)
    cv2.circle(right_draw, (int(round(p2[0])), int(round(p2[1]))), 12, (0, 255, 0), 3)

    pad = 40
    h = max(left_draw.shape[0], right_draw.shape[0]) + 170
    w = left_draw.shape[1] + right_draw.shape[1] + pad
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    canvas[0 : left_draw.shape[0], 0 : left_draw.shape[1]] = left_draw
    x_off = left_draw.shape[1] + pad
    canvas[0 : right_draw.shape[0], x_off : x_off + right_draw.shape[1]] = right_draw

    font = cv2.FONT_HERSHEY_SIMPLEX
    y0 = max(left_draw.shape[0], right_draw.shape[0]) + 35
    cv2.putText(canvas, "Selected classroom object (annotated in both views)", (20, y0), font, 0.8, (0, 0, 0), 2)
    cv2.putText(
        canvas,
        f"Estimated distance from left camera: {estimated_distance:.4f} m",
        (20, y0 + 40),
        font,
        0.8,
        (0, 0, 255),
        2,
    )
    if ground_truth is not None:
        err = abs(estimated_distance - ground_truth)
        rel = 100.0 * err / max(ground_truth, 1e-9)
        cv2.putText(
            canvas,
            f"Ground truth distance: {ground_truth:.4f} m",
            (20, y0 + 80),
            font,
            0.8,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            canvas,
            f"Absolute error: {err:.4f} m   Relative error: {rel:.2f}%",
            (20, y0 + 120),
            font,
            0.8,
            (0, 100, 0),
            2,
        )

    cv2.imwrite(str(out_path), canvas)


def matrix_to_pretty_string(name: str, M: np.ndarray) -> str:
    return f"{name} =\n{np.array2string(M, precision=6, suppress_small=False)}\n"


def save_outputs(
    out_dir: Path,
    stereo: StereoData,
    match_result: MatchResult,
    pose_result: PoseResult,
    p1: np.ndarray,
    p2: np.ndarray,
    X: np.ndarray,
    estimated_distance: float,
    ground_truth: float | None,
) -> None:
    draw_inlier_matches(
        stereo.left,
        stereo.right,
        match_result.all_kp1,
        match_result.all_kp2,
        match_result.good_matches,
        match_result.inlier_mask,
        out_dir / "inlier_matches.png",
    )

    annotate_result_image(
        stereo.left,
        stereo.right,
        p1,
        p2,
        estimated_distance,
        ground_truth,
        out_dir / "annotated_setup.png",
    )

    matrices_txt = []
    matrices_txt.append(matrix_to_pretty_string("K", pose_result.K))
    matrices_txt.append(matrix_to_pretty_string("F", match_result.F))
    matrices_txt.append(matrix_to_pretty_string("E", pose_result.E))
    matrices_txt.append(matrix_to_pretty_string("R", pose_result.R))
    matrices_txt.append(matrix_to_pretty_string("t_unit", pose_result.t_unit))
    matrices_txt.append(matrix_to_pretty_string("t_scaled_m", pose_result.t_scaled))
    matrices_txt.append(matrix_to_pretty_string("triangulated_point_m", X.reshape(3, 1)))
    matrices_txt.append(f"estimated_distance_m = {estimated_distance:.6f}\n")
    if ground_truth is not None:
        abs_err = abs(estimated_distance - ground_truth)
        rel_err = 100.0 * abs_err / max(ground_truth, 1e-9)
        matrices_txt.append(f"ground_truth_distance_m = {ground_truth:.6f}\n")
        matrices_txt.append(f"absolute_error_m = {abs_err:.6f}\n")
        matrices_txt.append(f"relative_error_percent = {rel_err:.4f}\n")

    (out_dir / "matrices_and_results.txt").write_text("\n".join(matrices_txt), encoding="utf-8")

    serializable = {
        "left_source": stereo.left_name,
        "right_source": stereo.right_name,
        "num_inlier_matches": int(len(match_result.inlier_pts1)),
        "selected_left_point": p1.tolist(),
        "selected_right_point": p2.tolist(),
        "K": pose_result.K.tolist(),
        "F": match_result.F.tolist(),
        "E": pose_result.E.tolist(),
        "R": pose_result.R.tolist(),
        "t_unit": pose_result.t_unit.reshape(-1).tolist(),
        "t_scaled_m": pose_result.t_scaled.reshape(-1).tolist(),
        "triangulated_point_m": X.reshape(-1).tolist(),
        "estimated_distance_m": estimated_distance,
        "ground_truth_m": ground_truth,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    report_lines = [
        "UNCALIBRATED STEREO REPORT SUMMARY",
        "=" * 40,
        f"Left source : {stereo.left_name}",
        f"Right source: {stereo.right_name}",
        f"Inlier correspondences used for geometry: {len(match_result.inlier_pts1)}",
        "",
        "Method summary:",
        "1. ORB features + Lowe ratio test for tentative correspondences.",
        "2. Fundamental matrix F estimated with RANSAC.",
        "3. Essential matrix E computed as K^T F K.",
        "4. Relative pose recovered from E.",
        "5. Translation scaled using the known stereo baseline.",
        "6. Selected object point triangulated to estimate metric distance.",
        "",
        f"Estimated distance from left camera: {estimated_distance:.6f} m",
    ]
    if ground_truth is not None:
        abs_err = abs(estimated_distance - ground_truth)
        rel_err = 100.0 * abs_err / max(ground_truth, 1e-9)
        report_lines.extend(
            [
                f"Ground truth distance: {ground_truth:.6f} m",
                f"Absolute error: {abs_err:.6f} m",
                f"Relative error: {rel_err:.4f} %",
            ]
        )

    report_lines.extend(
        [
            "",
            "Report figure files:",
            "- annotated_setup.png",
            "- inlier_matches.png",
            "- object_selection_helper.png (if GUI selection was used)",
            "",
            "Matrix file:",
            "- matrices_and_results.txt",
        ]
    )

    (out_dir / "report_summary.txt").write_text("\n".join(report_lines), encoding="utf-8")


def print_terminal_summary(
    match_result: MatchResult,
    pose_result: PoseResult,
    X: np.ndarray,
    estimated_distance: float,
    ground_truth: float | None,
    out_dir: Path,
) -> None:
    print("\n" + "=" * 70)
    print(f"Inlier correspondences: {len(match_result.inlier_pts1)}")
    print(matrix_to_pretty_string("F", match_result.F))
    print(matrix_to_pretty_string("E", pose_result.E))
    print(matrix_to_pretty_string("R", pose_result.R))
    print(matrix_to_pretty_string("t_scaled_m", pose_result.t_scaled))
    print(matrix_to_pretty_string("triangulated_point_m", X.reshape(3, 1)))
    print(f"Estimated distance from left camera: {estimated_distance:.6f} m")
    if ground_truth is not None:
        abs_err = abs(estimated_distance - ground_truth)
        rel_err = 100.0 * abs_err / max(ground_truth, 1e-9)
        print(f"Ground truth distance: {ground_truth:.6f} m")
        print(f"Absolute error: {abs_err:.6f} m")
        print(f"Relative error: {rel_err:.4f} %")
    print(f"Saved outputs to: {out_dir.resolve()}")
    print("=" * 70 + "\n")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    stereo = load_stereo_data(args, out_dir)
    if stereo.left.shape[:2] != stereo.right.shape[:2]:
        raise RuntimeError(
            "Left and right images must have the same resolution for this script."
        )

    match_result = estimate_fundamental_matrix(
        stereo.left,
        stereo.right,
        max_features=args.max_features,
        ratio_test=args.ratio_test,
        ransac_thresh=args.ransac_thresh,
    )

    h, w = stereo.left.shape[:2]
    K = build_intrinsic_matrix(w, h, args.fx, args.fy, args.cx, args.cy)
    pose_result = recover_pose_from_F(
        match_result.F,
        match_result.inlier_pts1,
        match_result.inlier_pts2,
        K,
        args.baseline_m,
    )

    p1, p2 = pick_object_points(stereo.left, stereo.right, match_result.F, args, out_dir)
    X, estimated_distance = triangulate_distance(
        p1, p2, pose_result.K, pose_result.R, pose_result.t_scaled
    )

    if not np.isfinite(estimated_distance) or estimated_distance <= 0:
        raise RuntimeError(
            "Triangulation produced an invalid distance. Try a different object point or better frames."
        )

    save_outputs(
        out_dir,
        stereo,
        match_result,
        pose_result,
        p1,
        p2,
        X,
        estimated_distance,
        args.ground_truth_m,
    )

    print_terminal_summary(
        match_result,
        pose_result,
        X,
        estimated_distance,
        args.ground_truth_m,
        out_dir,
    )


if __name__ == "__main__":
    main()

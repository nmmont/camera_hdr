import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from burst_hdr.alignment import align_bayer_burst
from burst_hdr.config import get_hardware_info, load_camera_and_config
from burst_hdr.io_bayer import (
    apply_ccm,
    demosaic_bayer_bilinear,
    linear_to_display_gamma,
    load_burst_directory,
)
from burst_hdr.merging import frequency_robust_merge, linear_average_merge
from burst_hdr.metrics import moving_hand_roi
from burst_hdr.noise_est import estimate_reference_residual_noise
from burst_hdr.runner import run_burst_experiment
from burst_hdr.tone_mapping import (
    global_tone_map_reinhard,
    laplacian_pyramid_exposure_fusion,
)

plt.style.use("default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["figure.dpi"] = 150

EXAMPLE_FILENAMES = {
    "c2": "IMG_20261205_193755.jpg",
    "c3": "IMG_20261205_190910.jpg",
    "c4": "IMG_20261205_191257.jpg",
    "c5": "IMG_20261205_192135.jpg",
}


def _load_example_rgb(path: Path | None) -> np.ndarray | None:
    """Loads an example burst capture in its native orientation as float32 RGB in [0, 1]."""
    if path is None or not Path(path).exists():
        return None
    img = plt.imread(str(path)).astype(np.float32)
    if img.max() > 1.5:
        img /= 255.0
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    return np.clip(img[..., :3], 0.0, 1.0)


def _get_example_jpg(burst_dir: Path, burst_name: str) -> np.ndarray | None:
    """Finds the matching burst JPEG (exact walkthrough filename first, else first .jpg)."""
    preferred = EXAMPLE_FILENAMES.get(burst_name)
    if preferred is not None and (burst_dir / preferred).exists():
        return _load_example_rgb(burst_dir / preferred)
    fallback = next(iter(sorted(burst_dir.glob("*.jpg"))), None)
    return _load_example_rgb(fallback)


def make_roi(
    h: int,
    w: int,
    y_center_frac: float,
    x_center_frac: float,
    size: int = 160,
    label: str = "roi",
    visual_rotated_180: bool = True,
) -> tuple[int, int, int, int, str]:
    """Maps fractional upright center coords to raw CFA-aligned (y0, x0, rh, rw, label)."""
    yc = (1.0 - y_center_frac) if visual_rotated_180 else y_center_frac
    xc = (1.0 - x_center_frac) if visual_rotated_180 else x_center_frac
    cs = min(size, (h // 2) * 2, (w // 2) * 2)
    y0 = int(np.clip(yc * h - cs // 2, 0, h - cs)) & ~1
    x0 = int(np.clip(xc * w - cs // 2, 0, w - cs)) & ~1
    return (y0, x0, cs, cs, label)


def get_burst_rois(
    b_name: str, h: int, w: int, rotate_180: bool = True
) -> list[tuple[int, int, int, int, str]] | None:
    """Returns exact walkthrough ROIs per burst."""
    roi_table = {
        "c2": [
            make_roi(h, w, 0.60, 0.05, size=160, label="shadow_texture", visual_rotated_180=rotate_180),
            make_roi(h, w, 0.59, 0.49, size=160, label="edge_contrast", visual_rotated_180=rotate_180),
        ],
        "c3": [
            moving_hand_roi(h, w, y_box=(0.38, 0.59), x_box=(0.40, 0.53), label="moving_hand"),
        ],
        "c4": [
            make_roi(h, w, 0.20, 0.40, size=180, label="highlight_sconces", visual_rotated_180=rotate_180),
            make_roi(h, w, 0.40, 0.55, size=180, label="shadow_hallway", visual_rotated_180=rotate_180),
            make_roi(h, w, 0.73, 0.35, size=180, label="midtone_faucets", visual_rotated_180=rotate_180),
        ],
        "c5": [
            make_roi(h, w, 0.50, 0.57, size=180, label="failure_occlusion", visual_rotated_180=rotate_180),
            make_roi(h, w, 0.68, 0.23, size=180, label="failure_bg_misalign", visual_rotated_180=rotate_180),
            make_roi(h, w, 0.20, 0.50, size=180, label="failure_sconce_reflection", visual_rotated_180=rotate_180),
        ],
    }
    return roi_table.get(b_name)


def _sanitize(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return float(f"{val:.5g}") if (val != 0.0 and abs(val) < 1e-3) else round(val, 5)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _generate_diagnostic_figures(
    images_root: Path,
    out_dir: Path,
    params: dict,
    sigma_for_merge: float,
    burst_results: dict,
    align_logs_by_burst: dict,
    rotate_180: bool,
) -> None:
    """Generates all 6 diagnostic plots from the walkthrough notebook into out_dir."""
    # 1. Subpixel Alignment Shift Vectors (C2)
    if "c2" in align_logs_by_burst:
        c2_logs = align_logs_by_burst["c2"]
        frames_idx = [entry["frame"] for entry in c2_logs]
        dx_vals = [entry["dx_full"] for entry in c2_logs]
        dy_vals = [entry["dy_full"] for entry in c2_logs]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(frames_idx, dx_vals, "o-", color="#0072b2", label="Horizontal Shift Δx (px)", linewidth=2)
        ax.plot(frames_idx, dy_vals, "s--", color="#e69f00", label="Vertical Shift Δy (px)", linewidth=2)
        ax.axhline(0, color="#888888", linestyle="--", linewidth=1.5, label="Reference Frame 0")
        ax.set_xlabel("Burst Frame Index", fontsize=11)
        ax.set_ylabel("Subpixel Shift (pixels)", fontsize=11)
        ax.set_title("Subpixel Alignment Shift Vectors Across Handheld Burst (C2)", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        p1 = out_dir / "alignment_shift_vectors.png"
        plt.savefig(p1, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p1}")

    # 2. 1/sqrt(N) Noise Reduction Decay Curve (C2)
    c2_dir = images_root / "c2"
    if c2_dir.exists():
        c2_frames, _ = load_burst_directory(
            c2_dir,
            black_level=params["black_level"],
            white_level=params["white_level"],
            wb_gains=params["wb_gains"],
            cfa_pattern=params["cfa_pattern"],
        )
        c2_aligned, _ = align_bayer_burst(c2_frames, cfa_pattern=params["cfa_pattern"], ref_idx=0)
        n_range = list(range(1, len(c2_aligned) + 1))
        emp_sigma = [
            float(np.std(np.mean(c2_aligned[:n], axis=0)[100:150, 100:150]))
            for n in n_range
        ]
        theo_sigma = [emp_sigma[0] / np.sqrt(n) for n in n_range]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(n_range, emp_sigma, "o-", color="#0072b2", label="Empirical Noise Std (Normalized)", linewidth=2)
        ax.plot(n_range, theo_sigma, "--", color="#d55e00", label="Theoretical 1/√N Decay", linewidth=2)
        ax.set_xlabel("Number of Merged Burst Frames (N)", fontsize=11)
        ax.set_ylabel("Patch Noise Std (Normalized)", fontsize=11)
        ax.set_title("Noise Reduction Decay Curve: 1/√N Signal-to-Noise Ratio Gain", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        p2 = out_dir / "noise_reduction_decay_curve.png"
        plt.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p2}")
        del c2_frames, c2_aligned
        gc.collect()

    # 3. Wiener Ghost Suppression Comparison (C3)
    c3_dir = images_root / "c3"
    if c3_dir.exists():
        c3_frames, _ = load_burst_directory(
            c3_dir,
            black_level=params["black_level"],
            white_level=params["white_level"],
            wb_gains=params["wb_gains"],
            cfa_pattern=params["cfa_pattern"],
        )
        c3_aligned, _ = align_bayer_burst(c3_frames, cfa_pattern=params["cfa_pattern"], ref_idx=0)
        c3_wiener_bayer = frequency_robust_merge(
            c3_aligned,
            cfa_pattern=params["cfa_pattern"],
            ref_idx=0,
            tile_size=16,
            k_thresh=16.0,
            noise_sigma=sigma_for_merge,
            gain_k=params["gain_k"],
            read_noise_e=params["read_noise_e"],
            denom=params["denom"],
            wb_gains=params["wb_gains"],
        )
        c3_lin_avg_bayer = linear_average_merge(c3_aligned)

        c3_single = linear_to_display_gamma(
            apply_ccm(demosaic_bayer_bilinear(c3_frames[0], params["cfa_pattern"]), params["ccm_matrix"])
        )
        c3_lin_avg = linear_to_display_gamma(
            apply_ccm(demosaic_bayer_bilinear(c3_lin_avg_bayer, params["cfa_pattern"]), params["ccm_matrix"])
        )
        c3_wiener = linear_to_display_gamma(
            apply_ccm(demosaic_bayer_bilinear(c3_wiener_bayer, params["cfa_pattern"]), params["ccm_matrix"])
        )

        c3_example = _get_example_jpg(c3_dir, "c3")
        h3, w3 = c3_single.shape[:2]
        if c3_example is not None and c3_example.shape[:2] != (h3, w3):
            c3_example = cv2.resize(c3_example, (w3, h3), interpolation=cv2.INTER_AREA)

        panels = []
        if c3_example is not None:
            panels.append(("Burst Capture (JPG)", c3_example))
        panels.extend([
            ("Single Frame (Noisy Reference)", c3_single),
            ("Linear Average Merge (Motion Ghosts)", c3_lin_avg),
            ("Wiener Robust Merge (Ghost Rejection)", c3_wiener),
        ])

        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
        for ax, (title, img) in zip(axes, panels):
            disp_img = img[::-1, ::-1] if rotate_180 else img
            ax.imshow(np.clip(disp_img, 0.0, 1.0))
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        plt.suptitle("Wiener Robust Merge (HDR+) vs. Linear Average Ghost Suppression (C3)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        p3 = out_dir / "wiener_ghost_suppression_comparison.png"
        plt.savefig(p3, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p3}")
        del c3_frames, c3_aligned
        gc.collect()

    # 4 & 5. HDR Tone Mapping Comparison & Log Histograms (C4)
    c4_dir = images_root / "c4"
    if c4_dir.exists():
        c4_frames, _ = load_burst_directory(
            c4_dir,
            black_level=params["black_level"],
            white_level=params["white_level"],
            wb_gains=params["wb_gains"],
            cfa_pattern=params["cfa_pattern"],
        )
        c4_aligned, _ = align_bayer_burst(c4_frames, cfa_pattern=params["cfa_pattern"], ref_idx=0)
        c4_merged = frequency_robust_merge(
            c4_aligned,
            cfa_pattern=params["cfa_pattern"],
            ref_idx=0,
            tile_size=16,
            k_thresh=16.0,
            noise_sigma=sigma_for_merge,
            gain_k=params["gain_k"],
            read_noise_e=params["read_noise_e"],
            denom=params["denom"],
            wb_gains=params["wb_gains"],
        )
        c4_lin_rgb = apply_ccm(
            demosaic_bayer_bilinear(c4_merged, params["cfa_pattern"]),
            params["ccm_matrix"],
        )
        c4_disp_linear = linear_to_display_gamma(c4_lin_rgb)
        c4_disp_reinhard = global_tone_map_reinhard(c4_lin_rgb)
        c4_disp_fusion = laplacian_pyramid_exposure_fusion(
            c4_lin_rgb, gains=(1.0, 2.5), levels=7, sigma_well_exp=0.2
        )

        c4_example = _get_example_jpg(c4_dir, "c4")
        h4, w4 = c4_disp_linear.shape[:2]
        if c4_example is not None and c4_example.shape[:2] != (h4, w4):
            c4_example = cv2.resize(c4_example, (w4, h4), interpolation=cv2.INTER_AREA)

        panels = []
        if c4_example is not None:
            panels.append(("Burst Capture (JPG)", c4_example))
        panels.extend([
            ("Linear sRGB (Gamma Only)", c4_disp_linear),
            ("Global Reinhard Tone Mapping", c4_disp_reinhard),
            ("7-Level Laplacian Exposure Fusion", c4_disp_fusion),
        ])

        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
        for ax, (title, img) in zip(axes, panels):
            disp_img = img[::-1, ::-1] if rotate_180 else img
            ax.imshow(np.clip(disp_img, 0.0, 1.0))
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        plt.suptitle("Tone Mapping Strategy Comparison on High Dynamic Range Scene (C4)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        p4 = out_dir / "hdr_tone_mapping_comparison.png"
        plt.savefig(p4, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p4}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(c4_disp_linear.ravel(), bins=100, range=(0, 1), density=True, histtype="step", color="#0072b2", label="Linear Gamma", linewidth=1.8)
        ax.hist(c4_disp_reinhard.ravel(), bins=100, range=(0, 1), density=True, histtype="step", color="#e69f00", label="Global Reinhard", linewidth=1.8)
        ax.hist(c4_disp_fusion.ravel(), bins=100, range=(0, 1), density=True, histtype="step", color="#009e73", label="7-Level Laplacian Fusion", linewidth=1.8)
        ax.set_yscale("log")
        ax.set_xlabel("Display Intensity (0.0 to 1.0)", fontsize=11)
        ax.set_ylabel("Log Density", fontsize=11)
        ax.set_title("Log Pixel Intensity Distribution Across Tone Mapping Methods", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        p5 = out_dir / "tone_mapping_histograms.png"
        plt.savefig(p5, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p5}")
        del c4_frames, c4_aligned
        gc.collect()

    # 6. Pipeline Stage Latency Breakdown (C2 Full-Resolution Burst)
    if "c2" in burst_results:
        t_c2 = burst_results["c2"]["timing_ms"]
        n_f, h_full, w_full = t_c2["image_shape"]
        stage_keys = [
            ("Alignment", "latency_alignment_ms"),
            ("Wiener Merging", "latency_wiener_merge_ms"),
            ("Demosaic + CCM", "latency_demosaic_ccm_ms"),
            ("Global Tone Map", "latency_global_tm_ms"),
            ("7-Level Laplacian Fusion", "latency_local_fusion_ms"),
        ]
        stages = [label for label, _ in stage_keys]
        mean_times = [t_c2[k][0] / 1000.0 for _, k in stage_keys]
        std_times = [t_c2[k][1] / 1000.0 for _, k in stage_keys]
        e2e_local_s = t_c2["latency_end_to_end_local_ms"][0] / 1000.0
        e2e_local_std_s = t_c2["latency_end_to_end_local_ms"][1] / 1000.0

        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        y_pos = np.arange(len(stages))
        ax.barh(
            y_pos,
            mean_times,
            xerr=std_times,
            align="center",
            color="#0072b2",
            ecolor="#333333",
            capsize=4,
            alpha=0.88,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(stages, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Execution Latency (seconds)", fontsize=11)
        ax.set_title(
            f"Pipeline Stage Latency Breakdown ({n_f} × {h_full} × {w_full} Burst)\n"
            f"End-to-End Local Fusion: {e2e_local_s:.2f} ± {e2e_local_std_s:.2f} s",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, linestyle=":", alpha=0.6)

        max_right = max(m + s for m, s in zip(mean_times, std_times))
        ax.set_xlim(0, max_right * 1.28)
        for idx, (m, s) in enumerate(zip(mean_times, std_times)):
            ax.text(
                m + s + max_right * 0.02,
                idx,
                f"{m:.2f} ± {s:.2f} s",
                va="center",
                fontsize=10,
                fontweight="bold",
            )

        plt.tight_layout()
        p6 = out_dir / "pipeline_stage_latency_breakdown.png"
        plt.savefig(p6, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p6}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track A RAW Burst HDR Pipeline (EE 513 Project 3)")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--p1-json", type=Path, default=Path("data/camera_characterization.json"))
    parser.add_argument("--images-root", type=Path, default=Path("images"))
    parser.add_argument("--ref-dir", type=Path, default=None, help="Defaults to <images-root>/c1")
    parser.add_argument("--bursts", nargs="+", default=["c2", "c3", "c4", "c5"])
    parser.add_argument("--same-scene-bursts", nargs="*", default=["c2"])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/results3.json"))
    parser.add_argument("--k-thresh", type=float, default=16.0)
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--levels", type=int, default=7)
    parser.add_argument("--fusion-gains", nargs="+", type=float, default=[1.0, 2.5])
    parser.add_argument("--sigma-well-exp", type=float, default=0.2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--rotate-180",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rotate saved crops & figures 180 degrees upright (default: True).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_json.parent:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)

    params = load_camera_and_config(config_path=args.config, p1_results_path=args.p1_json)
    hw_info = get_hardware_info()

    ref_dir = args.ref_dir if args.ref_dir is not None else (args.images_root / "c1")
    print(f"Loading tripod static reference C1 from: {ref_dir}")
    ref_frames, _ = load_burst_directory(
        ref_dir,
        black_level=params["black_level"],
        white_level=params["white_level"],
        wb_gains=params["wb_gains"],
        cfa_pattern=params["cfa_pattern"],
    )
    ref_aligned, _ = align_bayer_burst(ref_frames, cfa_pattern=params["cfa_pattern"], ref_idx=0)
    ref_bayer = linear_average_merge(ref_aligned)
    ref_rgb_lin = apply_ccm(
        demosaic_bayer_bilinear(ref_bayer, cfa_pattern=params["cfa_pattern"]),
        params["ccm_matrix"],
    )
    ref_rgb_disp = linear_to_display_gamma(ref_rgb_lin)
    ref_noise = estimate_reference_residual_noise(
        ref_aligned, read_noise_norm=params["read_noise_norm"]
    )
    sigma_for_merge = max(ref_noise["per_frame_sigma"], params["read_noise_norm"], 1e-4)

    del ref_frames, ref_aligned
    gc.collect()

    same_scene_set = set(args.same_scene_bursts)
    burst_results = {}
    align_logs_by_burst = {}

    for b_name in args.bursts:
        b_dir = args.images_root / b_name
        if not b_dir.exists():
            print(f"[SKIP] {b_dir} does not exist.")
            continue

        burst_frames, b_files = load_burst_directory(
            b_dir,
            black_level=params["black_level"],
            white_level=params["white_level"],
            wb_gains=params["wb_gains"],
            cfa_pattern=params["cfa_pattern"],
        )
        _, h_b, w_b = burst_frames.shape
        burst_rois = get_burst_rois(b_name, h_b, w_b, rotate_180=args.rotate_180)
        example_img = _get_example_jpg(b_dir, b_name)

        is_same_scene = b_name in same_scene_set
        use_ref = ref_rgb_disp if is_same_scene else None
        runs_for_burst = args.runs if is_same_scene else 1
        print(f"Running {b_name.upper()} ({len(b_files)} frames, {runs_for_burst} timed run(s))...")

        res = run_burst_experiment(
            burst_name=b_name,
            burst_frames=burst_frames,
            ref_rgb_disp=use_ref,
            cfa_pattern=params["cfa_pattern"],
            ccm_matrix=params["ccm_matrix"],
            wb_gains=params["wb_gains"],
            noise_sigma=sigma_for_merge,
            gain_k=params["gain_k"],
            read_noise_e=params["read_noise_e"],
            denom=params["denom"],
            out_dir=args.out_dir,
            k_thresh=args.k_thresh,
            tile_size=args.tile_size,
            levels=args.levels,
            fusion_gains=tuple(args.fusion_gains),
            sigma_well_exp=args.sigma_well_exp,
            rois=burst_rois,
            benchmark_runs=runs_for_burst,
            burst_example_img=example_img,
            rotate_crops_180=args.rotate_180,
            register_ref=is_same_scene,
        )

        burst_results[b_name] = {
            "n_frames": len(b_files),
            "compared_against_c1": is_same_scene,
            "metrics": res["metrics"],
            "timing_ms": res["timing_ms"],
        }
        align_logs_by_burst[b_name] = res["alignment_logs"]

        del burst_frames
        gc.collect()

    _generate_diagnostic_figures(
        images_root=args.images_root,
        out_dir=args.out_dir,
        params=params,
        sigma_for_merge=sigma_for_merge,
        burst_results=burst_results,
        align_logs_by_burst=align_logs_by_burst,
        rotate_180=args.rotate_180,
    )

    results3_payload = {
        "_README": "EE 513 Project 3 Track A Deliverable Summary - RAW Burst HDR Pipeline",
        "camera_characterization": {
            "camera_name": params.get("camera_name", "Google Pixel 9"),
            "cfa_pattern": params.get("cfa_pattern", "GBRG"),
            "black_level_dn": [
                params.get("black_level", None),
                params.get("black_level_std", None),
            ],
            "white_level_dn": params.get("white_level", None),
            "conversion_gain_dn_per_e": [
                params.get("gain_k", None),
                params.get("gain_k_std", None),
            ],
            "read_noise_e": [
                params.get("read_noise_e", None),
                params.get("read_noise_e_std", None),
            ],
        },
        "reference_c1": {
            "type": "tripod_static_burst_average",
            "n_frames": int(ref_noise.get("n_frames", 20)),
            "per_frame_noise_std_norm": round(float(ref_noise.get("per_frame_sigma", 0.0)), 5),
            "residual_noise_floor_norm": round(float(ref_noise.get("averaged_residual_sigma", 0.0)), 5),
        },
        "operating_point": {
            "alignment": {
                "method": "coarse_to_fine_pyramid_phase_correlation",
                "pyramid_levels": 4,
                "fallback": "orb_ransac_homography",
            },
            "merge": {
                "method": "frequency_domain_wiener_shrinkage",
                "tile_size": args.tile_size,
                "overlap": 0.5,
                "k_thresh": args.k_thresh,
            },
            "tone_mapping": {
                "global_method": "reinhard_luminance",
                "local_method": "7_level_laplacian_pyramid_fusion",
                "fusion_gains": list(args.fusion_gains),
                "sigma_well_exp": args.sigma_well_exp,
            },
        },
        "evaluation_by_burst": burst_results,
        "runtime": {
            "hardware": f"{hw_info['processor']} ({hw_info['cpu_count']} CPUs)",
            "warmup_discarded": True,
            "n_runs": args.runs,
        },
    }

    args.out_json.write_text(json.dumps(_sanitize(results3_payload), indent=2), encoding="utf-8")
    print(f"[SUCCESS] All figures saved to: {args.out_dir}")
    print(f"[SUCCESS] Saved results3.json to: {args.out_json}")


if __name__ == "__main__":
    main()
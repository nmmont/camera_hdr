import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from burst_hdr.alignment import align_bayer_burst
from burst_hdr.config import load_camera_and_config
from burst_hdr.io_bayer import (
    apply_ccm,
    demosaic_bayer_bilinear,
    linear_to_display_gamma,
    load_burst_directory,
)
from burst_hdr.merging import frequency_robust_merge, linear_average_merge
from burst_hdr.tone_mapping import (
    global_tone_map_reinhard,
    laplacian_pyramid_exposure_fusion,
    single_frame_classical_isp,
)


def _discover_dng_folders() -> list[Path]:
    """Finds all burst directories with .dng files under sample_data/ and images/."""
    found: list[Path] = []
    for root_name in ("sample_data", "images"):
        root = Path(root_name)
        if not root.exists():
            continue
        if any(p.is_file() and p.suffix.lower() == ".dng" for p in root.iterdir()):
            found.append(root)
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and any(p.is_file() and p.suffix.lower() == ".dng" for p in sub.iterdir()):
                found.append(sub)
    return found


def _default_input_dir() -> Path:
    folders = _discover_dng_folders()
    if folders:
        return folders[0]
    return Path("sample_data/c3")


def _prompt_choice(prompt: str, valid: set[str], default: str) -> str:
    while True:
        raw = input(f"{prompt} [default: {default}]: ").strip().lower()
        if not raw:
            return default
        if raw in valid:
            return raw
        print(f"  Invalid choice '{raw}'. Expected one of {sorted(valid)}.")


def _prompt_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} ({hint}): ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("  Please enter 'y' or 'n'.")


def _prompt_int(prompt: str, default: int, min_val: int = 1) -> int:
    while True:
        raw = input(f"{prompt} [default: {default}]: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if val >= min_val:
                return val
        except ValueError:
            pass
        print(f"  Please enter an integer >= {min_val}.")


def _save_png(path: Path, rgb_img: np.ndarray, rotate_180: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    disp = rgb_img[::-1, ::-1] if rotate_180 else rgb_img
    u8_bgr = cv2.cvtColor(np.clip(disp * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), u8_bgr)


def _save_before_after(
    path: Path,
    before_rgb: np.ndarray,
    after_panels: list[tuple[str, np.ndarray]],
    rotate_180: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [("Before: Single-Frame Classical ISP", before_rgb)] + after_panels

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.5), dpi=150)
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, img) in zip(axes, panels):
        disp = np.clip(img[::-1, ::-1] if rotate_180 else img, 0.0, 1.0)
        ax.imshow(disp)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _run_interactive_menu() -> tuple[Path, str, str, int, bool]:
    print("=" * 66)
    print("  EE 513 Project 3 — Interactive RAW Burst HDR Pipeline")
    print("=" * 66)

    folders = _discover_dng_folders()
    print("\n1. Select input DNG burst folder:")
    valid_choices: set[str] = set()
    for idx, folder in enumerate(folders, start=1):
        n_dng = sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".dng")
        print(f"   [{idx}] {folder.as_posix()} ({n_dng} DNG frames)")
        valid_choices.add(str(idx))

    custom_idx = str(len(folders) + 1)
    valid_choices.add(custom_idx)
    print(f"   [{custom_idx}] Enter custom folder path")

    folder_choice = _prompt_choice("Choice", valid_choices, default="1")
    if folder_choice == custom_idx:
        while True:
            raw_path = input("   Enter path to folder containing .dng files: ").strip()
            if raw_path and Path(raw_path).exists():
                input_dir = Path(raw_path)
                break
            print(f"   Folder '{raw_path}' not found. Try again.")
    else:
        input_dir = folders[int(folder_choice) - 1]

    print("\n2. Select burst merging strategy:")
    print("   [1] Frequency-domain Wiener robust merge (HDR+ ghost rejection)")
    print("   [2] Uniform linear average merge (baseline)")
    print("   [3] Both (compare Linear Average vs. Wiener Robust)")
    m_choice = _prompt_choice("Choice", {"1", "2", "3"}, default="1")
    merge_mode = {"1": "wiener", "2": "linear", "3": "both"}[m_choice]

    print("\n3. Select tone-mapping stage:")
    print("   [1] 7-Level Laplacian Exposure Fusion (local HDR+)")
    print("   [2] Global Reinhard tone mapping")
    print("   [3] Linear sRGB gamma only (no HDR compression)")
    print("   [4] All three (Gamma vs. Reinhard vs. 7-Level Fusion)")
    t_choice = _prompt_choice("Choice", {"1", "2", "3", "4"}, default="1")
    tm_mode = {"1": "fusion", "2": "reinhard", "3": "gamma", "4": "all"}[t_choice]

    max_frames = _prompt_int("\n4. Max frames to load from burst (20 = full burst)", default=20, min_val=1)
    rotate_180 = _prompt_yes_no("5. Rotate output 180° upright (Pixel 9 sensor orientation)?", default=True)
    print("\n" + "-" * 66)
    return input_dir, merge_mode, tm_mode, max_frames, rotate_180


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track A RAW Burst HDR CLI — Processes a folder of DNG frames into a merged HDR image."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Folder containing RAW .dng burst frames (e.g., sample_data/c3).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/demo"),
        help="Output folder for rendered HDR PNG and before/after comparison.",
    )
    parser.add_argument(
        "--merge",
        choices=["wiener", "linear", "both"],
        default="wiener",
        help="Burst merge method: 'wiener', 'linear', or 'both'.",
    )
    parser.add_argument(
        "--tone-map",
        choices=["fusion", "reinhard", "gamma", "all"],
        default="fusion",
        help="Tone mapping operator: 'fusion', 'reinhard', 'gamma', or 'all'.",
    )
    parser.add_argument("--max-frames", type=int, default=20, help="Maximum DNG frames to load from folder.")
    parser.add_argument("--k-thresh", type=float, default=16.0, help="Wiener shrinkage threshold.")
    parser.add_argument("--tile-size", type=int, default=16, help="Wiener DFT tile size.")
    parser.add_argument(
        "--rotate-180",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rotate Pixel 9 sensor output 180 degrees upright (default: True).",
    )
    parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Launch interactive prompts (automatically enabled when run with no arguments).",
    )
    return parser.parse_args()


def _render_tone_maps(lin_rgb: np.ndarray, tm_mode: str, prefix: str) -> list[tuple[str, np.ndarray]]:
    panels: list[tuple[str, np.ndarray]] = []
    if tm_mode in {"gamma", "all"}:
        panels.append((f"{prefix} + Linear Gamma", linear_to_display_gamma(lin_rgb)))
    if tm_mode in {"reinhard", "all"}:
        panels.append((f"{prefix} + Global Reinhard", global_tone_map_reinhard(lin_rgb)))
    if tm_mode in {"fusion", "all"}:
        panels.append(
            (
                f"{prefix} + 7-Lv Laplacian Fusion",
                laplacian_pyramid_exposure_fusion(lin_rgb, gains=(1.0, 2.5), levels=7, sigma_well_exp=0.2),
            )
        )
    return panels


def main() -> None:
    args = parse_args()

    # Default to interactive menu when invoked with no CLI flags (e.g., `uv run run_hdr.py`)
    use_interactive = (len(sys.argv) == 1) if args.interactive is None else args.interactive

    if use_interactive:
        input_dir, merge_mode, tm_mode, max_frames, rotate_180 = _run_interactive_menu()
    else:
        input_dir = args.input_dir if args.input_dir is not None else _default_input_dir()
        merge_mode = args.merge
        tm_mode = args.tone_map
        max_frames = args.max_frames
        rotate_180 = args.rotate_180

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory '{input_dir}' does not exist. Pass --input-dir <folder_with_dngs>."
        )

    params = load_camera_and_config(
        config_path=Path("config.yaml"),
        p1_results_path=Path("data/camera_characterization.json"),
    )
    sigma_est = max(params["read_noise_norm"], 0.00327, 1e-4)

    t0 = time.perf_counter()
    print(f"[1/4] Loading RAW DNG burst from: {input_dir}")
    frames, files = load_burst_directory(
        input_dir,
        black_level=params["black_level"],
        white_level=params["white_level"],
        wb_gains=params["wb_gains"],
        cfa_pattern=params["cfa_pattern"],
        max_frames=max_frames,
    )
    print(f"      Loaded {len(files)} frames ({frames.shape[1]}x{frames.shape[2]} Bayer mosaic)")

    _, single_disp = single_frame_classical_isp(
        frames[0], cfa_pattern=params["cfa_pattern"], ccm_matrix=params["ccm_matrix"]
    )

    print("[2/4] Aligning frames (4-level pyramid phase correlation + ORB-RANSAC fallback)...")
    aligned, align_logs = align_bayer_burst(frames, cfa_pattern=params["cfa_pattern"], ref_idx=0)
    max_shift = max(max(abs(x["dx_full"]), abs(x["dy_full"])) for x in align_logs)
    print(f"      Alignment complete (max shift: {max_shift:.2f} px)")

    print(f"[3/4] Merging burst ({merge_mode})...")
    after_panels: list[tuple[str, np.ndarray]] = []

    if merge_mode in {"linear", "both"}:
        lin_bayer = linear_average_merge(aligned)
        lin_rgb = apply_ccm(
            demosaic_bayer_bilinear(lin_bayer, cfa_pattern=params["cfa_pattern"]),
            params["ccm_matrix"],
        )
        after_panels.extend(_render_tone_maps(lin_rgb, tm_mode, prefix="Linear Avg"))

    if merge_mode in {"wiener", "both"}:
        wiener_bayer = frequency_robust_merge(
            aligned,
            cfa_pattern=params["cfa_pattern"],
            ref_idx=0,
            tile_size=args.tile_size,
            k_thresh=args.k_thresh,
            noise_sigma=sigma_est,
            gain_k=params["gain_k"],
            read_noise_e=params["read_noise_e"],
            denom=params["denom"],
            wb_gains=params["wb_gains"],
        )
        wiener_rgb = apply_ccm(
            demosaic_bayer_bilinear(wiener_bayer, cfa_pattern=params["cfa_pattern"]),
            params["ccm_matrix"],
        )
        after_panels.extend(_render_tone_maps(wiener_rgb, tm_mode, prefix="Wiener Merge"))

    print(f"[4/4] Saving rendered outputs ({tm_mode})...")
    tag = input_dir.name
    out_hdr = args.out_dir / f"{tag}_hdr_output.png"
    out_cmp = args.out_dir / f"{tag}_before_after.png"

    # Save the primary final image (last rendered panel) plus the side-by-side comparison figure
    _save_png(out_hdr, after_panels[-1][1], rotate_180=rotate_180)
    _save_before_after(out_cmp, single_disp, after_panels, rotate_180=rotate_180)

    elapsed = time.perf_counter() - t0
    print(f"\n[DONE] Completed in {elapsed:.2f} s")
    print(f"       HDR Output:         {out_hdr}")
    print(f"       Before/After Panel: {out_cmp}")


if __name__ == "__main__":
    main()
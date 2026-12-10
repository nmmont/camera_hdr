import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def register_reference_to_target(
    ref_rgb: np.ndarray,
    target_rgb: np.ndarray,
    scale: float = 0.25,
    min_patch: int = 128,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, dict]:
    """Registers Tripod Reference (C1) to target burst frame 0 at evaluation time only."""
    h, w = target_rgb.shape[:2]
    ref_resized = (
        cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        if ref_rgb.shape[:2] != (h, w)
        else ref_rgb
    )

    sw, sh = max(int(w * scale), 64), max(int(h * scale), 64)
    sx, sy = sw / float(w), sh / float(h)

    ref_gray = cv2.cvtColor(
        np.clip(cv2.resize(ref_resized, (sw, sh)) * 255.0, 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )
    tgt_gray = cv2.cvtColor(
        np.clip(cv2.resize(target_rgb, (sw, sh)) * 255.0, 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )

    orb = cv2.ORB_create(nfeatures=3000)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(tgt_gray, None)

    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return ref_resized, None, {"status": "failed_few_keypoints", "inliers": 0, "matches": 0}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    good = sorted(good, key=lambda m: m.distance)[:400]

    if len(good) < 12:
        return ref_resized, None, {"status": "failed_few_matches", "inliers": 0, "matches": len(good)}

    src_pts = np.float32([[kp1[m.queryIdx].pt[0] / sx, kp1[m.queryIdx].pt[1] / sy] for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([[kp2[m.trainIdx].pt[0] / sx, kp2[m.trainIdx].pt[1] / sy] for m in good]).reshape(-1, 1, 2)

    h_mat, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    n_inliers = int(inliers.sum()) if inliers is not None else 0
    if h_mat is None or n_inliers < 12:
        return ref_resized, None, {"status": "failed_ransac", "inliers": n_inliers, "matches": len(good)}

    warped = cv2.warpPerspective(
        ref_resized, h_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
    )

    # Compute interior bounding box free of reflected border padding
    valid_mask = cv2.warpPerspective(
        np.ones((h, w), dtype=np.uint8),
        h_mat,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    row_valid = np.where(valid_mask.mean(axis=1) > 0.98)[0]
    col_valid = np.where(valid_mask.mean(axis=0) > 0.98)[0]
    valid_bbox = None
    if len(row_valid) >= min_patch and len(col_valid) >= min_patch:
        valid_bbox = (
            int(row_valid[0]),
            int(row_valid[-1]) + 1,
            int(col_valid[0]),
            int(col_valid[-1]) + 1,
        )

    info = {
        "status": "registered",
        "inliers": n_inliers,
        "matches": len(good),
        "dx_center_px": round(float(h_mat[0, 2]), 2),
        "dy_center_px": round(float(h_mat[1, 2]), 2),
        "valid_bbox": list(valid_bbox) if valid_bbox is not None else None,
    }
    return np.clip(warped, 0.0, 1.0).astype(np.float32), valid_bbox, info


def evaluate_patch_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    patch_size: int = 128,
    valid_bbox: tuple[int, int, int, int] | None = None,
) -> dict[str, float]:
    """Evaluates PSNR and SSIM across non-overlapping patches (mean +/- 1 SD)."""
    p_c = np.clip(pred, 0.0, 1.0).astype(np.float32)
    r_c = np.clip(ref, 0.0, 1.0).astype(np.float32)
    if valid_bbox is not None:
        y0, y1, x0, x1 = valid_bbox
        p_c = p_c[y0:y1, x0:x1]
        r_c = r_c[y0:y1, x0:x1]
    h, w, _ = r_c.shape

    ny = h // patch_size
    nx = w // patch_size
    if ny == 0 or nx == 0:
        psnr_val = float(peak_signal_noise_ratio(r_c, p_c, data_range=1.0))
        ssim_val = float(structural_similarity(r_c, p_c, channel_axis=-1, data_range=1.0))
        return {
            "n_patches": 1.0,
            "psnr_mean": psnr_val,
            "psnr_std": 0.0,
            "ssim_mean": ssim_val,
            "ssim_std": 0.0,
        }

    h_crop, w_crop = ny * patch_size, nx * patch_size
    p_grid = p_c[:h_crop, :w_crop].reshape(ny, patch_size, nx, patch_size, 3)
    r_grid = r_c[:h_crop, :w_crop].reshape(ny, patch_size, nx, patch_size, 3)

    mse_patches = np.mean((r_grid - p_grid) ** 2, axis=(1, 3, 4)).ravel()
    psnrs = -10.0 * np.log10(np.maximum(mse_patches, 1e-12))

    _, ssim_map = structural_similarity(
        r_c[:h_crop, :w_crop],
        p_c[:h_crop, :w_crop],
        channel_axis=-1,
        data_range=1.0,
        full=True,
    )
    ssims = (
        ssim_map.reshape(ny, patch_size, nx, patch_size, 3)
        .mean(axis=(1, 3, 4))
        .ravel()
    )

    return {
        "n_patches": float(len(psnrs)),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs, ddof=1)) if len(psnrs) > 1 else 0.0,
        "ssim_mean": float(np.mean(ssims)),
        "ssim_std": float(np.std(ssims, ddof=1)) if len(ssims) > 1 else 0.0,
    }

def moving_hand_roi(
    h: int,
    w: int,
    y_box: tuple[float, float] = (0.38, 0.59),
    x_box: tuple[float, float] = (0.40, 0.53),
    pad_frac: float = 0.02,
    label: str = "moving_hand",
) -> tuple[int, int, int, int, str]:
    """Returns a CFA-aligned (y0, x0, rh, rw, label) ROI around the circled moving hand."""
    y0 = max(0, int((y_box[0] - pad_frac) * h))
    y1 = min(h, int((y_box[1] + pad_frac) * h))
    x0 = max(0, int((x_box[0] - pad_frac) * w))
    x1 = min(w, int((x_box[1] + pad_frac) * w))

    y0 -= y0 % 2
    x0 -= x0 % 2
    rh = max(2, ((y1 - y0) // 2) * 2)
    rw = max(2, ((x1 - x0) // 2) * 2)
    return (y0, x0, rh, rw, label)


def _default_rois(h: int, w: int, crop_size: int = 160) -> list[tuple[int, int, int, int, str]]:
    cs = min(crop_size, h, w)
    rois = [
        moving_hand_roi(h, w),
        (max(0, h // 2 - cs // 2), max(0, w // 2 - cs // 2), cs, cs, "center"),
        (max(0, h // 4 - cs // 2), max(0, w // 4 - cs // 2), cs, cs, "upper_left"),
        (
            min(max(0, h - cs), max(0, (3 * h) // 4 - cs // 2)),
            min(max(0, w - cs), max(0, (3 * w) // 4 - cs // 2)),
            cs,
            cs,
            "lower_right",
        ),
    ]
    return rois

def save_comparison_crops(
    out_dir: Path,
    tag: str,
    single_disp: np.ndarray,
    lin_disp: np.ndarray,
    global_disp: np.ndarray,
    local_disp: np.ndarray,
    ref_disp: np.ndarray | None = None,
    burst_example_img: np.ndarray | None = None,
    rois: list[tuple[int, int, int, int, str]] | None = None,
    crop_size: int = 160,
    rotate_180: bool = False,
) -> list[str]:
    """Saves full-resolution crop grids for each ROI (y, x, h, w, label)."""
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    h, w, _ = single_disp.shape
    roi_list = rois if rois else _default_rois(h, w, crop_size=crop_size)
    saved_paths: list[str] = []

    example_norm = None
    if burst_example_img is not None:
        ex = np.asarray(burst_example_img, dtype=np.float32)
        if ex.max() > 1.5:
            ex = ex / 255.0
        if ex.shape[:2] != (h, w):
            ex = cv2.resize(ex, (w, h), interpolation=cv2.INTER_AREA)
        example_norm = np.clip(ex, 0.0, 1.0)

    for y0, x0, rh, rw, label in roi_list:
        y0_c = max(0, min(y0, h - 1))
        x0_c = max(0, min(x0, w - 1))
        y1 = min(h, y0_c + max(rh, 1))
        x1 = min(w, x0_c + max(rw, 1))

        panels = []
        if example_norm is not None:
            panels.append(("Burst Capture (JPG)", example_norm[y0_c:y1, x0_c:x1]))
        panels.extend([
            ("Single ISP (Gamma)", single_disp[y0_c:y1, x0_c:x1]),
            ("Linear Avg (Gamma)", lin_disp[y0_c:y1, x0_c:x1]),
            ("Robust + Global TM", global_disp[y0_c:y1, x0_c:x1]),
            ("Robust + 7-Lv Fusion", local_disp[y0_c:y1, x0_c:x1]),
        ])
        if ref_disp is not None:
            panels.append(("Tripod Ref (C1 Gamma)", ref_disp[y0_c:y1, x0_c:x1]))

        fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.6))
        for ax, (title, crop) in zip(axes, panels):
            disp_crop = crop[::-1, ::-1] if rotate_180 else crop
            ax.imshow(np.clip(disp_crop, 0.0, 1.0))
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        plt.suptitle(
            f"Full-Res Crop ({label}: y={y0_c}:{y1}, x={x0_c}:{x1}) — {tag}",
            fontsize=11,
        )
        plt.tight_layout()
        out_path = out_path_dir / f"crops_{tag}_{label}.png"
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(str(out_path))

    return saved_paths

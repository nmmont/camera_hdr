from pathlib import Path
import cv2
import numpy as np

from .config import validate_cfa_pattern, bayer_channel_roles

RAW_EXTS = {".dng", ".raw", ".tif", ".tiff", ".png", ".npy"}


def extract_bayer_channels(
    raw: np.ndarray, cfa_pattern: str = "GBRG"
) -> dict[str, np.ndarray]:
    """Splits 2D Bayer mosaic into 4 quarter-res spatial planes (p00, p01, p10, p11)."""
    validate_cfa_pattern(cfa_pattern)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D Bayer array, got shape {arr.shape}")
    h2, w2 = (arr.shape[0] // 2) * 2, (arr.shape[1] // 2) * 2
    arr = arr[:h2, :w2]
    return {
        "p00": arr[0::2, 0::2],
        "p01": arr[0::2, 1::2],
        "p10": arr[1::2, 0::2],
        "p11": arr[1::2, 1::2],
    }


def assemble_bayer_channels(
    p00: np.ndarray, p01: np.ndarray, p10: np.ndarray, p11: np.ndarray
) -> np.ndarray:
    """Reassembles 4 quarter-res planes back into a 2D Bayer mosaic."""
    h2, w2 = p00.shape[0] * 2, p00.shape[1] * 2
    out = np.empty((h2, w2), dtype=np.float32)
    out[0::2, 0::2] = p00
    out[0::2, 1::2] = p01
    out[1::2, 0::2] = p10
    out[1::2, 1::2] = p11
    return out


def expand_wb_gains(
    wb_gains: list | tuple | np.ndarray | None, cfa_pattern: str = "GBRG"
) -> tuple[float, float, float, float]:
    """Expands 3-channel (R, G, B) or 4-channel (p00, p01, p10, p11) WB gains into 4 sub-plane gains."""
    if wb_gains is None:
        return (1.0, 1.0, 1.0, 1.0)
    g_list = [float(x) for x in wb_gains]
    if len(g_list) == 4:
        return (g_list[0], g_list[1], g_list[2], g_list[3])
    if len(g_list) == 3:
        r_g, g_g, b_g = g_list[0], g_list[1], g_list[2]
        roles = bayer_channel_roles(cfa_pattern)
        role_gain = {"R": r_g, "G1": g_g, "G2": g_g, "B": b_g}
        return (
            role_gain[roles["p00"]],
            role_gain[roles["p01"]],
            role_gain[roles["p10"]],
            role_gain[roles["p11"]],
        )
    return (1.0, 1.0, 1.0, 1.0)


_expand_wb_gains = expand_wb_gains


def normalize_raw(
    raw: np.ndarray,
    black_level: float,
    white_level: float,
    wb_gains: list | tuple | np.ndarray | None = (1.0, 1.0, 1.0, 1.0),
    cfa_pattern: str = "GBRG",
    clip_post_wb: bool = False,
) -> np.ndarray:
    """Subtracts black level, normalizes to [0, 1], and applies WB gains without early highlight clipping."""
    arr = np.asarray(raw, dtype=np.float32).copy()
    denom = max(float(white_level - black_level), 1e-6)

    arr -= float(black_level)
    arr /= denom
    np.clip(arr, 0.0, 1.0, out=arr)

    g00, g01, g10, g11 = expand_wb_gains(wb_gains, cfa_pattern=cfa_pattern)
    if g00 != 1.0:
        arr[0::2, 0::2] *= g00
    if g01 != 1.0:
        arr[0::2, 1::2] *= g01
    if g10 != 1.0:
        arr[1::2, 0::2] *= g10
    if g11 != 1.0:
        arr[1::2, 1::2] *= g11

    if clip_post_wb:
        return np.clip(arr, 0.0, 1.0, out=arr)
    return np.maximum(arr, 0.0, out=arr)


def _load_single_frame(
    path: Path,
    black_level: float,
    white_level: float,
    wb_gains: list | tuple | np.ndarray | None,
    cfa_pattern: str,
) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.max() > 1.5:
            return normalize_raw(arr, black_level, white_level, wb_gains, cfa_pattern)
        return np.maximum(arr, 0.0).astype(np.float32)

    if ext in {".dng", ".raw"}:
        try:
            import rawpy

            with rawpy.imread(str(path)) as rp:
                raw_img = rp.raw_image.astype(np.float32)
                bl = (
                    float(np.mean(rp.black_level_per_channel))
                    if getattr(rp, "black_level_per_channel", None) is not None
                    else black_level
                )
                wl = (
                    float(getattr(rp, "white_level", white_level))
                    if getattr(rp, "white_level", None) is not None
                    else white_level
                )
                return normalize_raw(raw_img, bl, wl, wb_gains, cfa_pattern)
        except ImportError:
            pass

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Unable to read image file: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    arr = img.astype(np.float32)
    if arr.max() > 1.5:
        return normalize_raw(arr, black_level, white_level, wb_gains, cfa_pattern)
    return np.maximum(arr, 0.0).astype(np.float32)


def load_burst_directory(
    burst_dir: Path,
    black_level: float,
    white_level: float,
    wb_gains: list | tuple | np.ndarray | None,
    cfa_pattern: str,
    max_frames: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Loads sorted burst frames directly into a pre-allocated (N, H, W) float32 array."""
    if not burst_dir.exists() or not burst_dir.is_dir():
        raise FileNotFoundError(f"Burst directory not found: {burst_dir}")

    files = sorted(
        [p for p in burst_dir.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTS]
    )
    if not files:
        raise ValueError(f"No supported image files found in {burst_dir}")
    if max_frames is not None:
        files = files[:max_frames]

    first_frame = _load_single_frame(files[0], black_level, white_level, wb_gains, cfa_pattern)
    h, w = (first_frame.shape[0] // 2) * 2, (first_frame.shape[1] // 2) * 2
    n = len(files)

    out_stack = np.empty((n, h, w), dtype=np.float32)
    out_stack[0] = first_frame[:h, :w]
    del first_frame

    for i in range(1, n):
        fr = _load_single_frame(files[i], black_level, white_level, wb_gains, cfa_pattern)
        out_stack[i] = fr[:h, :w]
        del fr

    return out_stack, [f.name for f in files]


def demosaic_bayer_bilinear(
    bayer: np.ndarray, cfa_pattern: str = "GBRG"
) -> np.ndarray:
    """Exact bilinear demosaicing for 2x2 Bayer patterns -> linear RGB float32."""
    roles = bayer_channel_roles(cfa_pattern)
    arr = np.asarray(bayer, dtype=np.float32)
    h2, w2 = (arr.shape[0] // 2) * 2, (arr.shape[1] // 2) * 2
    arr = arr[:h2, :w2]

    r_mask = np.zeros((h2, w2), dtype=np.float32)
    g_mask = np.zeros((h2, w2), dtype=np.float32)
    b_mask = np.zeros((h2, w2), dtype=np.float32)

    slices = {
        "p00": (slice(0, h2, 2), slice(0, w2, 2)),
        "p01": (slice(0, h2, 2), slice(1, w2, 2)),
        "p10": (slice(1, h2, 2), slice(0, w2, 2)),
        "p11": (slice(1, h2, 2), slice(1, w2, 2)),
    }
    for key, sl in slices.items():
        role = roles[key]
        if role == "R":
            r_mask[sl] = 1.0
        elif role == "B":
            b_mask[sl] = 1.0
        else:
            g_mask[sl] = 1.0

    k_g = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
    k_rb = np.array(
        [[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], dtype=np.float32
    )

    def _interp(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        num = cv2.filter2D(arr * mask, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT101)
        den = cv2.filter2D(mask, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT101)
        return np.where(mask > 0.5, arr, num / np.maximum(den, 1e-6))

    r = _interp(r_mask, k_rb)
    g = _interp(g_mask, k_g)
    b = _interp(b_mask, k_rb)
    return np.maximum(np.stack([r, g, b], axis=-1), 0.0).astype(np.float32)


def apply_ccm(rgb: np.ndarray, ccm_matrix: np.ndarray) -> np.ndarray:
    """Applies a 3x3 color correction matrix (CCM) to linear RGB."""
    mat = np.asarray(ccm_matrix, dtype=np.float32)
    arr = np.maximum(np.asarray(rgb, dtype=np.float32), 0.0)
    if mat.shape != (3, 3) or np.allclose(mat, 0.0):
        return arr
    out = np.tensordot(arr, mat.T, axes=([-1], [0]))
    return np.maximum(out, 0.0).astype(np.float32)


def linear_to_display_gamma(rgb: np.ndarray, gamma: float = 1.0 / 2.2) -> np.ndarray:
    """Converts linear RGB to display RGB via gamma encoding."""
    return np.clip(np.maximum(np.asarray(rgb, dtype=np.float32), 0.0) ** gamma, 0.0, 1.0)

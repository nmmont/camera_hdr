import cv2
import numpy as np

from .io_bayer import demosaic_bayer_bilinear, apply_ccm, linear_to_display_gamma


def single_frame_classical_isp(
    bayer_frame: np.ndarray,
    cfa_pattern: str = "GBRG",
    ccm_matrix: np.ndarray | None = None,
    gamma: float = 1.0 / 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Baseline: returns (linear_rgb, display_gamma_rgb)."""
    rgb_lin = demosaic_bayer_bilinear(bayer_frame, cfa_pattern=cfa_pattern)
    if ccm_matrix is not None:
        rgb_lin = apply_ccm(rgb_lin, ccm_matrix)
    rgb_disp = linear_to_display_gamma(rgb_lin, gamma=gamma)
    return np.clip(rgb_lin, 0.0, 1.0), rgb_disp


def global_tone_map_reinhard(
    rgb_linear: np.ndarray, key: float = 0.18, gamma: float = 1.0 / 2.2
) -> np.ndarray:
    """Lecture 14 Slides 10 & 20: Reinhard global tone mapping on luminance L."""
    rgb = np.maximum(np.asarray(rgb_linear, dtype=np.float32).copy(), 0.0)

    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    log_lum_mean = float(np.mean(np.log(np.maximum(lum, 1e-4))))
    avg_lum = max(float(np.exp(log_lum_mean)), 1e-4)

    s = key / avg_lum
    lum_new = (s * lum) / (1.0 + s * lum)
    scale = lum_new / np.maximum(lum, 1e-6)
    rgb *= scale[..., None]

    max_c = np.max(rgb, axis=-1, keepdims=True)
    over_mask = max_c > 1.0
    if np.any(over_mask):
        l_keep = lum_new[..., None]
        denom = np.maximum(max_c - l_keep, 1e-6)
        alpha = (1.0 - l_keep) / denom
        rgb_over = l_keep + alpha * (rgb - l_keep)
        np.copyto(rgb, rgb_over, where=over_mask)

    np.clip(rgb, 0.0, 1.0, out=rgb)
    return linear_to_display_gamma(rgb, gamma=gamma)


def laplacian_pyramid_exposure_fusion(
    merged_rgb_linear: np.ndarray,
    gains: tuple[float, ...] = (1.0, 2.5),
    levels: int = 7,
    mid_gray: float = 0.5,
    sigma_well_exp: float = 0.2,
    gamma: float = 1.0 / 2.2,
) -> np.ndarray:
    """Lecture 14 Slides 11-18 & 23: HDR+ local tone mapping via exposure fusion."""
    if sigma_well_exp <= 0.0:
        raise ValueError("sigma_well_exp must be positive.")
    base = np.maximum(np.asarray(merged_rgb_linear, dtype=np.float32), 0.0)
    candidates = [
        linear_to_display_gamma(np.clip(base * float(g), 0.0, 1.0), gamma=gamma)
        for g in gains
    ]

    well_denom = 2.0 * (sigma_well_exp**2)
    weights = []
    for img in candidates:
        gray = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        gray_blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
        contrast = np.abs(cv2.Laplacian(gray_blur, cv2.CV_32F, ksize=3)) + 0.01
        well_exp = np.exp(-((gray - mid_gray) ** 2) / well_denom).astype(np.float32)
        weights.append((contrast * well_exp).astype(np.float32))

    w_sum = np.sum(weights, axis=0) + 1e-6
    norm_weights = [w / w_sum for w in weights]

    eff_levels = min(levels, max(2, int(np.floor(np.log2(min(base.shape[:2])))) - 1))

    def _g_pyr(img: np.ndarray) -> list[np.ndarray]:
        p = [img.astype(np.float32)]
        for _ in range(1, eff_levels):
            p.append(cv2.pyrDown(p[-1]))
        return p

    def _l_pyr(img: np.ndarray) -> list[np.ndarray]:
        gp = _g_pyr(img)
        lp = []
        for l in range(eff_levels - 1):
            h_l, w_l = gp[l].shape[:2]
            lp.append(gp[l] - cv2.pyrUp(gp[l + 1], dstsize=(w_l, h_l)))
        lp.append(gp[-1])
        return lp

    fused_l_pyr: list[np.ndarray] | None = None
    for img, w_map in zip(candidates, norm_weights):
        img_lp = _l_pyr(img)
        w_gp = _g_pyr(w_map)
        if fused_l_pyr is None:
            fused_l_pyr = [np.zeros_like(x) for x in img_lp]
        for l in range(eff_levels):
            fused_l_pyr[l] += w_gp[l][..., None] * img_lp[l]

    assert fused_l_pyr is not None
    cur = fused_l_pyr[-1]
    for l in range(eff_levels - 2, -1, -1):
        h_l, w_l = fused_l_pyr[l].shape[:2]
        cur = cv2.pyrUp(cur, dstsize=(w_l, h_l)) + fused_l_pyr[l]

    return np.clip(cur, 0.0, 1.0).astype(np.float32)
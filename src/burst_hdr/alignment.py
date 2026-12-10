import cv2
import numpy as np

from .config import validate_cfa_pattern
from .io_bayer import extract_bayer_channels, assemble_bayer_channels


def _bayer_to_gray_2x2(raw: np.ndarray, cfa_pattern: str = "GBRG") -> np.ndarray:
    """Lecture 14 Slide 26: gray image of averaged 2x2 Bayer blocks for alignment."""
    ch = extract_bayer_channels(raw, cfa_pattern=cfa_pattern)
    return 0.25 * (ch["p00"] + ch["p01"] + ch["p10"] + ch["p11"])


def _try_homography_fallback(
    ref_ch: np.ndarray, mov_ch: np.ndarray
) -> tuple[np.ndarray | None, int, int]:
    """Global ORB + RANSAC homography fallback on quarter-res 2x2-averaged gray."""
    r_u8 = np.clip(ref_ch * 255.0, 0, 255).astype(np.uint8)
    m_u8 = np.clip(mov_ch * 255.0, 0, 255).astype(np.uint8)
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(r_u8, None)
    kp2, des2 = orb.detectAndCompute(m_u8, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None, 0, 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des2, des1), key=lambda x: x.distance)[:150]
    n_matches = len(matches)
    if n_matches < 8:
        return None, 0, n_matches
    src_pts = np.float32([kp2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    h_mat, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    n_inliers = int(np.sum(inliers)) if inliers is not None else 0
    if h_mat is None or n_inliers < 8:
        return None, n_inliers, n_matches
    return h_mat, n_inliers, n_matches


def _build_pyramid_and_windows(
    ref_ch: np.ndarray, levels: int = 4
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    ref_pyr = [ref_ch.astype(np.float32)]
    for _ in range(1, levels):
        if ref_pyr[-1].shape[0] < 32 or ref_pyr[-1].shape[1] < 32:
            break
        ref_pyr.append(cv2.pyrDown(ref_pyr[-1]))
    win_pyr = [
        cv2.createHanningWindow((lvl_img.shape[1], lvl_img.shape[0]), cv2.CV_32F)
        for lvl_img in ref_pyr
    ]
    return ref_pyr, win_pyr


def _pyramid_shift_channel(
    ref_pyr: list[np.ndarray], win_pyr: list[np.ndarray], mov_ch: np.ndarray
) -> tuple[float, float]:
    """Coarse-to-fine Gaussian pyramid alignment (Lecture 14 Slide 26)."""
    mov_pyr = [mov_ch.astype(np.float32)]
    for _ in range(1, len(ref_pyr)):
        mov_pyr.append(cv2.pyrDown(mov_pyr[-1]))

    dx, dy = 0.0, 0.0
    for lvl in reversed(range(len(ref_pyr))):
        r = ref_pyr[lvl]
        m = mov_pyr[lvl]
        win = win_pyr[lvl]
        scale = 2.0**lvl
        cur_dx = dx / scale
        cur_dy = dy / scale
        h, w = m.shape
        mat = np.float32([[1.0, 0.0, cur_dx], [0.0, 1.0, cur_dy]])
        m_shifted = cv2.warpAffine(
            m, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
        )
        shift_x, shift_y = cv2.phaseCorrelate(m_shifted * win, r * win)[0]
        dx = (cur_dx + shift_x) * scale
        dy = (cur_dy + shift_y) * scale

    return float(dx), float(dy)


def align_bayer_burst(
    frames: np.ndarray,
    cfa_pattern: str = "GBRG",
    ref_idx: int = 0,
    interp_flag: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, list[dict]]:
    """Aligns an (N, H, W) Bayer burst to ref_idx while preserving 2x2 CFA parity."""
    validate_cfa_pattern(cfa_pattern)
    arr = np.asarray(frames, dtype=np.float32)
    n, _, _ = arr.shape
    if not (0 <= ref_idx < n):
        raise ValueError(f"ref_idx ({ref_idx}) out of range for burst of length {n}.")

    ref_gray = _bayer_to_gray_2x2(arr[ref_idx], cfa_pattern=cfa_pattern)
    ref_pyr, win_pyr = _build_pyramid_and_windows(ref_gray, levels=4)
    aligned = np.empty_like(arr, dtype=np.float32)
    aligned[ref_idx] = arr[ref_idx]
    logs: list[dict] = [
        {
            "frame": ref_idx,
            "mode": "reference",
            "dx_quarter": 0.0,
            "dy_quarter": 0.0,
            "dx_full": 0.0,
            "dy_full": 0.0,
            "homography": None,
        }
    ]

    for i in range(n):
        if i == ref_idx:
            continue
        mov_gray = _bayer_to_gray_2x2(arr[i], cfa_pattern=cfa_pattern)
        mov_ch = extract_bayer_channels(arr[i], cfa_pattern=cfa_pattern)
        dx_q, dy_q = _pyramid_shift_channel(ref_pyr, win_pyr, mov_gray)
        homography_log = None

        if abs(dx_q) < min(ref_gray.shape) // 4 and abs(dy_q) < min(ref_gray.shape) // 4:
            mode = "pyramid_translation"
            mat = np.float32([[1.0, 0.0, dx_q], [0.0, 1.0, dy_q]])
            out_planes = {
                k: np.maximum(
                    cv2.warpAffine(
                        plane,
                        mat,
                        (plane.shape[1], plane.shape[0]),
                        flags=interp_flag,
                        borderMode=cv2.BORDER_REFLECT101,
                    ),
                    0.0,
                )
                for k, plane in mov_ch.items()
            }
            aligned[i] = assemble_bayer_channels(
                out_planes["p00"], out_planes["p01"], out_planes["p10"], out_planes["p11"]
            )
        else:
            h_mat, n_inliers, n_matches = _try_homography_fallback(ref_gray, mov_gray)
            if h_mat is not None:
                mode = "homography_fallback"
                homography_log = {
                    "coord_frame": "quarter_res",
                    "inliers": n_inliers,
                    "matches": n_matches,
                    "inlier_ratio": float(n_inliers / max(n_matches, 1)),
                    "matrix": h_mat.tolist(),
                }
                out_planes = {
                    k: np.maximum(
                        cv2.warpPerspective(
                            plane,
                            h_mat,
                            (plane.shape[1], plane.shape[0]),
                            flags=interp_flag,
                            borderMode=cv2.BORDER_REFLECT101,
                        ),
                        0.0,
                    )
                    for k, plane in mov_ch.items()
                }
                aligned[i] = assemble_bayer_channels(
                    out_planes["p00"],
                    out_planes["p01"],
                    out_planes["p10"],
                    out_planes["p11"],
                )
            else:
                mode = "unshifted_fallback"
                aligned[i] = arr[i]

        logs.append(
            {
                "frame": i,
                "mode": mode,
                "dx_quarter": float(dx_q),
                "dy_quarter": float(dy_q),
                "dx_full": float(dx_q * 2.0),
                "dy_full": float(dy_q * 2.0),
                "homography": homography_log,
            }
        )

    return aligned, logs
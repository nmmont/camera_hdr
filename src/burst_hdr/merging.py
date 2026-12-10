import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .config import validate_cfa_pattern
from .io_bayer import (
    expand_wb_gains,
    assemble_bayer_channels,
    extract_bayer_channels,
)


def linear_average_merge(aligned_frames: np.ndarray) -> np.ndarray:
    """Baseline merge: uniform average of aligned frames."""
    return np.mean(np.asarray(aligned_frames, dtype=np.float32), axis=0).astype(
        np.float32
    )


def _raised_cosine_window_2d(tile_h: int, tile_w: int) -> np.ndarray:
    """2D raised-cosine (Hann) window whose 50%-overlapped sum is 1.0 in interior."""
    wy = 0.5 * (
        1.0 - np.cos(2.0 * np.pi * (np.arange(tile_h, dtype=np.float32) + 0.5) / tile_h)
    )
    wx = 0.5 * (
        1.0 - np.cos(2.0 * np.pi * (np.arange(tile_w, dtype=np.float32) + 0.5) / tile_w)
    )
    return np.outer(wy, wx).astype(np.float32)


def _merge_single_plane_wiener(
    plane_stack: np.ndarray,
    ref_idx: int,
    tile_size: int,
    k_thresh: float,
    noise_sigma_fallback: float,
    gain_k: float,
    read_noise_e: float,
    denom: float,
    g_c: float = 1.0,
) -> np.ndarray:
    """Lecture 14 Slides 27-28: HDR+ per-tile, per-frequency Wiener shrinkage merge."""
    n, h, w = plane_stack.shape
    if n == 1:
        return plane_stack[0].copy()

    step = max(tile_size // 2, 1)
    pad = step
    extra_y = (step - ((h + 2 * pad - tile_size) % step)) % step
    extra_x = (step - ((w + 2 * pad - tile_size) % step)) % step
    padded = np.pad(
        plane_stack,
        ((0, 0), (pad, pad + extra_y), (pad, pad + extra_x)),
        mode="reflect",
    )
    _, ph, pw = padded.shape

    win = _raised_cosine_window_2d(tile_size, tile_size)
    win_sq = win**2
    win_energy = float(np.sum(win_sq))

    num_acc = np.zeros((ph, pw), dtype=np.float32)
    den_acc = np.zeros((ph, pw), dtype=np.float32)

    use_p1_model = gain_k > 0.0 and denom > 0.0 and g_c > 0.0
    other_idx = [k for k in range(n) if k != ref_idx]

    windows = sliding_window_view(padded, (tile_size, tile_size), axis=(1, 2))[
        :, ::step, ::step, :, :
    ]
    _, ny, nx, _, _ = windows.shape

    can_fast_oa = (tile_size % 2 == 0) and (step == tile_size // 2)
    if can_fast_oa:
        n_even = (nx + 1) // 2
        n_odd = nx // 2
        win_even_row = np.tile(win_sq, (1, n_even)) if n_even > 0 else None
        win_odd_row = np.tile(win_sq, (1, n_odd)) if n_odd > 0 else None

    for yi in range(ny):
        y0 = yi * step
        y1 = y0 + tile_size

        tiles = np.ascontiguousarray(windows[:, yi], dtype=np.float32)
        t_all = np.fft.rfft2(tiles * win[None, None, :, :], axes=(-2, -1))
        t0 = t_all[ref_idx]

        if use_p1_model:
            ref_tiles = tiles[ref_idx]
            mu_e = np.maximum(
                np.mean(ref_tiles, axis=(-2, -1)) * denom / (gain_k * g_c), 0.0
            )
            sigma_e2 = mu_e + (read_noise_e**2)
            sigma_pix2 = sigma_e2 * ((gain_k * g_c / denom) ** 2)
        else:
            sigma_pix2 = np.full(
                (nx,), float((noise_sigma_fallback * max(g_c, 1e-6)) ** 2), dtype=np.float32
            )

        sigma_t2 = np.maximum(sigma_pix2 * win_energy, 1e-12)[:, None, None]

        tk = t_all[other_idx]
        diff = t0[None, ...] - tk
        diff_pow = (diff.real**2) + (diff.imag**2)
        a_k = diff_pow / (diff_pow + k_thresh * sigma_t2[None, ...])
        x_hat_fft = (t0 + np.sum(tk + a_k * diff, axis=0)) / float(n)

        merged_tiles = np.fft.irfft2(
            x_hat_fft, s=(tile_size, tile_size), axes=(-2, -1)
        ).astype(np.float32)
        weighted_tiles = merged_tiles * win[None, :, :]

        if can_fast_oa:
            if n_even > 0:
                even_strip = weighted_tiles[0::2].transpose(1, 0, 2).reshape(
                    tile_size, n_even * tile_size
                )
                num_acc[y0:y1, 0 : n_even * tile_size] += even_strip
                den_acc[y0:y1, 0 : n_even * tile_size] += win_even_row
            if n_odd > 0:
                odd_strip = weighted_tiles[1::2].transpose(1, 0, 2).reshape(
                    tile_size, n_odd * tile_size
                )
                num_acc[y0:y1, step : step + n_odd * tile_size] += odd_strip
                den_acc[y0:y1, step : step + n_odd * tile_size] += win_odd_row
        else:
            for xi in range(nx):
                x0 = xi * step
                num_acc[y0:y1, x0 : x0 + tile_size] += weighted_tiles[xi]
                den_acc[y0:y1, x0 : x0 + tile_size] += win_sq

    out_full = num_acc / np.maximum(den_acc, 1e-6)
    return np.maximum(out_full[pad : pad + h, pad : pad + w], 0.0).astype(np.float32)


def frequency_robust_merge(
    aligned_frames: np.ndarray,
    cfa_pattern: str = "GBRG",
    ref_idx: int = 0,
    tile_size: int = 16,
    k_thresh: float = 16.0,
    noise_sigma: float = 0.025,
    gain_k: float = 0.0,
    read_noise_e: float = 0.0,
    denom: float = 1023.0,
    wb_gains: list | tuple | np.ndarray = (1.0, 1.0, 1.0, 1.0),
) -> np.ndarray:
    """Lecture 14 Slides 23, 27-28: Merges on raw mosaic per color plane using Wiener shrinkage."""
    validate_cfa_pattern(cfa_pattern)
    frames = np.asarray(aligned_frames, dtype=np.float32)
    n = frames.shape[0]
    if n == 1:
        return frames[0].copy()

    g00, g01, g10, g11 = expand_wb_gains(wb_gains, cfa_pattern=cfa_pattern)
    plane_gains = {"p00": g00, "p01": g01, "p10": g10, "p11": g11}

    planes = {k: [] for k in ("p00", "p01", "p10", "p11")}
    for i in range(n):
        ch = extract_bayer_channels(frames[i], cfa_pattern=cfa_pattern)
        for k in planes:
            planes[k].append(ch[k])

    merged_planes = {}
    for k, plist in planes.items():
        stack = np.stack(plist, axis=0)
        merged_planes[k] = _merge_single_plane_wiener(
            plane_stack=stack,
            ref_idx=ref_idx,
            tile_size=tile_size,
            k_thresh=k_thresh,
            noise_sigma_fallback=noise_sigma,
            gain_k=gain_k,
            read_noise_e=read_noise_e,
            denom=denom,
            g_c=plane_gains[k],
        )

    return assemble_bayer_channels(
        merged_planes["p00"],
        merged_planes["p01"],
        merged_planes["p10"],
        merged_planes["p11"],
    )
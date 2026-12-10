import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import burst_hdr as bh


def _make_synthetic_bayer(h: int = 128, w: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.35
        + 0.2 * np.sin(2.0 * np.pi * xx / 32.0) * np.cos(2.0 * np.pi * yy / 24.0)
        + 0.15 * np.exp(-((xx - w * 0.4) ** 2 + (yy - h * 0.6) ** 2) / (2.0 * 14.0**2))
    )
    base[h // 3 : h // 3 + 24, w // 3 : w // 3 + 24] = 0.78
    base += rng.normal(0.0, 0.002, size=(h, w)).astype(np.float32)
    return np.clip(base, 0.05, 0.95).astype(np.float32)


def test_cfa_validation_and_roundtrip():
    raw = _make_synthetic_bayer(64, 64)
    for pat in ("RGGB", "BGGR", "GRBG", "GBRG"):
        ch = bh.extract_bayer_channels(raw, cfa_pattern=pat)
        rebuilt = bh.assemble_bayer_channels(ch["p00"], ch["p01"], ch["p10"], ch["p11"])
        assert np.allclose(raw, rebuilt)


def test_single_frame_wiener_identity():
    raw = _make_synthetic_bayer(64, 64)
    stack = np.stack([raw], axis=0)
    merged = bh.frequency_robust_merge(
        stack, cfa_pattern="GBRG", ref_idx=0, tile_size=16, k_thresh=16.0
    )
    assert np.allclose(raw, merged)


def test_wiener_ghost_suppression():
    f0 = _make_synthetic_bayer(64, 64, seed=1)
    f1 = f0.copy()
    f1[20:30, 20:30] = 0.05

    stack = np.stack([f0, f1], axis=0)
    merged = bh.frequency_robust_merge(
        stack,
        cfa_pattern="GBRG",
        ref_idx=0,
        tile_size=16,
        k_thresh=16.0,
        noise_sigma=0.01,
        wb_gains=[1.8, 1.0, 1.0, 1.4],
    )
    diff_ref = np.abs(merged[20:30, 20:30] - f0[20:30, 20:30]).mean()
    diff_mov = np.abs(merged[20:30, 20:30] - f1[20:30, 20:30]).mean()
    assert diff_ref < diff_mov


def test_laplacian_exposure_fusion_and_roi():
    raw = _make_synthetic_bayer(128, 128)
    rgb_lin = bh.demosaic_bayer_bilinear(raw, "GBRG")
    fused = bh.laplacian_pyramid_exposure_fusion(rgb_lin, gains=(1.0, 2.0), levels=4)
    assert fused.shape == rgb_lin.shape
    assert fused.min() >= 0.0 and fused.max() <= 1.0

    y0, x0, rh, rw, label = bh.moving_hand_roi(128, 128)
    assert label == "moving_hand"
    assert y0 % 2 == 0 and x0 % 2 == 0 and rh % 2 == 0 and rw % 2 == 0


if __name__ == "__main__":
    print("Running unit tests...")
    test_cfa_validation_and_roundtrip()
    test_single_frame_wiener_identity()
    test_wiener_ghost_suppression()
    test_laplacian_exposure_fusion_and_roi()
    print("All unit tests passed successfully!")

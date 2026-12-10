import numpy as np


def estimate_reference_residual_noise(
    stack: np.ndarray, read_noise_norm: float = 0.0
) -> dict[str, float]:
    """Estimates residual noise std of an N-frame averaged reference stack (1/sqrt(N))."""
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim == 2:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sigma = 1.4826 * mad
        return {
            "per_frame_sigma": sigma,
            "averaged_residual_sigma": sigma,
            "p1_read_noise_norm": float(read_noise_norm),
            "n_frames": 1.0,
        }
    n = max(int(arr.shape[0]), 1)
    per_frame_std = float(np.mean(np.std(arr, axis=0, ddof=1))) if n > 1 else 0.0
    residual_std = per_frame_std / np.sqrt(n)
    return {
        "per_frame_sigma": per_frame_std,
        "averaged_residual_sigma": float(residual_std),
        "p1_read_noise_norm": float(read_noise_norm),
        "n_frames": float(n),
    }

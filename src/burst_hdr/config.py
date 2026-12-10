import json
import os
import platform
from pathlib import Path
import numpy as np

try:
    import utils
except ImportError:
    utils = None

VALID_CFA_PATTERNS = {"RGGB", "BGGR", "GRBG", "GBRG"}


def _first_float(val, default: float = 0.0) -> float:
    if isinstance(val, (list, tuple, np.ndarray)):
        return float(val[0]) if len(val) > 0 else default
    if val is None:
        return default
    return float(val)

def _unpack_val_std(entry, default_val: float = 0.0) -> tuple[float, float | None]:
    """Extracts (mean, std) from a [mean, std] list/tuple or scalar value."""
    if isinstance(entry, (list, tuple)):
        val = float(entry[0]) if len(entry) >= 1 and entry[0] is not None else default_val
        std = float(entry[1]) if len(entry) >= 2 and entry[1] is not None else None
        return val, std
    if entry is not None:
        return float(entry), None
    return default_val, None

def get_hardware_info() -> dict:
    """Returns host CPU/platform metadata for Project 3 speed reporting."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
    }


def validate_cfa_pattern(cfa_pattern: str) -> str:
    """Validates and normalizes a 2x2 Bayer CFA pattern string."""
    pat = str(cfa_pattern).upper()
    if pat not in VALID_CFA_PATTERNS:
        raise ValueError(
            f"Unsupported CFA pattern '{cfa_pattern}'. Expected one of {sorted(VALID_CFA_PATTERNS)}."
        )
    return pat


def bayer_channel_roles(cfa_pattern: str) -> dict[str, str]:
    """Maps spatial 2x2 Bayer sub-plane keys (p00, p01, p10, p11) to color roles."""
    pat = validate_cfa_pattern(cfa_pattern)
    mapping = {
        "RGGB": {"p00": "R", "p01": "G1", "p10": "G2", "p11": "B"},
        "BGGR": {"p00": "B", "p01": "G1", "p10": "G2", "p11": "R"},
        "GRBG": {"p00": "G1", "p01": "R", "p10": "B", "p11": "G2"},
        "GBRG": {"p00": "G1", "p01": "B", "p10": "R", "p11": "G2"},
    }
    return mapping[pat]


def load_camera_and_config(
    config_path: Path = Path("config.yaml"),
    p1_results_path: Path = Path("data/camera_characterization.json"),
) -> dict:
    """Loads Project 1 characterization JSON and pipeline config YAML with validation."""
    cfg = {}
    p1_params = {}

    if utils is not None and hasattr(utils, "load_config") and config_path.exists():
        cfg = utils.load_config(str(config_path)) or {}
    elif config_path.exists():
        try:
            import yaml

            cfg = yaml.safe_load(config_path.read_text()) or {}
        except Exception:
            cfg = {}

    if (
        utils is not None
        and hasattr(utils, "load_project1_results")
        and p1_results_path.exists()
    ):
        p1_params = utils.load_project1_results(str(p1_results_path)) or {}
    elif p1_results_path.exists():
        try:
            p1_params = json.loads(p1_results_path.read_text()) or {}
        except Exception:
            p1_params = {}

    camera_name = str(
        p1_params.get("camera", p1_params.get("camera_name", cfg.get("camera_name", "Google Pixel 9")))
    )
    cfa_pattern = str(p1_params.get("cfa_pattern", cfg.get("cfa_pattern", "GBRG"))).upper()

    black_level, black_level_std = _unpack_val_std(
        p1_params.get("black_level_dn", cfg.get("black_level", 64.0)),
        default_val=64.0,
    )
    white_level, _ = _unpack_val_std(
        p1_params.get("white_level_dn", cfg.get("white_level", 1023.0)),
        default_val=1023.0,
    )
    gain_k, gain_k_std = _unpack_val_std(
        p1_params.get("conversion_gain_dn_per_e", cfg.get("gain_k", 0.0)),
        default_val=0.0,
    )
    read_noise_e, read_noise_e_std = _unpack_val_std(
        p1_params.get("read_noise_e", cfg.get("read_noise_e", 0.0)),
        default_val=0.0,
    )

    wb_gains = cfg.get("preprocessing", {}).get("wb_gains", [1.0, 1.0, 1.0, 1.0])
    ccm_matrix = np.asarray(
        cfg.get("color", {}).get(
            "ccm_matrix",
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        dtype=np.float32,
    )

    denom = max(white_level - black_level, 1.0)
    if denom <= 0.0:
        raise ValueError(
            f"Invalid sensor levels: white_level ({white_level}) must exceed black_level ({black_level})."
        )

    p1_noise_model_valid = gain_k > 0.0 and read_noise_e >= 0.0
    if p1_noise_model_valid and read_noise_e > 0.0:
        read_noise_norm = (read_noise_e * gain_k) / denom if (read_noise_e > 0 and gain_k > 0) else 0.0
    else:
        read_noise_norm = 0.01

    return {
        "camera_name": camera_name,
        "cfa_pattern": cfa_pattern,
        "black_level": black_level,
        "black_level_std": black_level_std,
        "white_level": white_level,
        "denom": denom,
        "gain_k": gain_k,
        "gain_k_std": gain_k_std,
        "read_noise_e": read_noise_e,
        "read_noise_e_std": read_noise_e_std,
        "read_noise_norm": read_noise_norm,
        "wb_gains": wb_gains,
        "ccm_matrix": ccm_matrix,
    }

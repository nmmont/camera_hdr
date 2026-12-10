"""
burst_hdr: Track A RAW Burst HDR Pipeline Package
"""

from .config import (
    load_camera_and_config,
    get_hardware_info,
    validate_cfa_pattern,
    bayer_channel_roles,
)
from .io_bayer import (
    extract_bayer_channels,
    assemble_bayer_channels,
    expand_wb_gains,
    normalize_raw,
    load_burst_directory,
    demosaic_bayer_bilinear,
    apply_ccm,
    linear_to_display_gamma,
)
from .noise_est import estimate_reference_residual_noise
from .alignment import align_bayer_burst
from .merging import linear_average_merge, frequency_robust_merge
from .tone_mapping import (
    single_frame_classical_isp,
    global_tone_map_reinhard,
    laplacian_pyramid_exposure_fusion,
)
from .metrics import evaluate_patch_metrics, moving_hand_roi, save_comparison_crops
from .runner import run_burst_experiment

__all__ = [
    "load_camera_and_config",
    "get_hardware_info",
    "validate_cfa_pattern",
    "bayer_channel_roles",
    "extract_bayer_channels",
    "assemble_bayer_channels",
    "expand_wb_gains",
    "normalize_raw",
    "load_burst_directory",
    "demosaic_bayer_bilinear",
    "apply_ccm",
    "linear_to_display_gamma",
    "estimate_reference_residual_noise",
    "align_bayer_burst",
    "linear_average_merge",
    "frequency_robust_merge",
    "single_frame_classical_isp",
    "global_tone_map_reinhard",
    "laplacian_pyramid_exposure_fusion",
    "evaluate_patch_metrics",
    "moving_hand_roi",
    "save_comparison_crops",
    "run_burst_experiment",
]

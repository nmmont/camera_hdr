import time
from pathlib import Path
import numpy as np

from .alignment import align_bayer_burst
from .io_bayer import apply_ccm, demosaic_bayer_bilinear, linear_to_display_gamma
from .merging import frequency_robust_merge, linear_average_merge
from .metrics import evaluate_patch_metrics, register_reference_to_target, save_comparison_crops

from .tone_mapping import (
    global_tone_map_reinhard,
    laplacian_pyramid_exposure_fusion,
    single_frame_classical_isp,
)


def run_burst_experiment(
    burst_name: str,
    burst_frames: np.ndarray,
    ref_rgb_disp: np.ndarray | None,
    cfa_pattern: str,
    ccm_matrix: np.ndarray,
    noise_sigma: float,
    gain_k: float,
    read_noise_e: float,
    denom: float,
    out_dir: Path,
    wb_gains: list | tuple | np.ndarray = (1.0, 1.0, 1.0, 1.0),
    k_thresh: float = 16.0,
    tile_size: int = 16,
    levels: int = 7,
    fusion_gains: tuple[float, ...] = (1.0, 2.5),
    sigma_well_exp: float = 0.2,
    rois: list[tuple[int, int, int, int, str]] | None = None,
    benchmark_runs: int = 10,
    burst_example_img: np.ndarray | None = None,
    rotate_crops_180: bool = False,
    register_ref: bool = False,
) -> dict:
    if ref_rgb_disp is not None:
        h = min(burst_frames.shape[1], ref_rgb_disp.shape[0])
        w = min(burst_frames.shape[2], ref_rgb_disp.shape[1])
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        frames = burst_frames[:, :h2, :w2]
        ref_d = ref_rgb_disp[:h2, :w2]
    else:
        h2, w2 = (burst_frames.shape[1] // 2) * 2, (burst_frames.shape[2] // 2) * 2
        frames = burst_frames[:, :h2, :w2]
        ref_d = None

    w_n = min(2, frames.shape[0])
    w_h = min(128, h2)
    w_w = min(128, w2)
    _w_frames = frames[:w_n, :w_h, :w_w]
    _w_al, _ = align_bayer_burst(_w_frames, cfa_pattern=cfa_pattern, ref_idx=0)
    _w_mg = frequency_robust_merge(
        _w_al,
        cfa_pattern=cfa_pattern,
        ref_idx=0,
        tile_size=tile_size,
        k_thresh=k_thresh,
        noise_sigma=noise_sigma,
        gain_k=gain_k,
        read_noise_e=read_noise_e,
        denom=denom,
        wb_gains=wb_gains,
    )
    _w_rgb = apply_ccm(demosaic_bayer_bilinear(_w_mg, cfa_pattern=cfa_pattern), ccm_matrix)
    _ = global_tone_map_reinhard(_w_rgb)
    _ = laplacian_pyramid_exposure_fusion(
        _w_rgb, gains=fusion_gains, levels=levels, sigma_well_exp=sigma_well_exp
    )
    del _w_frames, _w_al, _w_mg, _w_rgb

    t_align, t_merge, t_demosaic_ccm, t_global_only, t_local_only = [], [], [], [], []
    aligned = merged_robust = merged_rgb_lin = global_rgb = local_rgb = None
    align_logs: list[dict] = []

    for _ in range(max(benchmark_runs, 1)):
        t0 = time.perf_counter()
        aligned, align_logs = align_bayer_burst(frames, cfa_pattern=cfa_pattern, ref_idx=0)
        t1 = time.perf_counter()

        merged_robust = frequency_robust_merge(
            aligned,
            cfa_pattern=cfa_pattern,
            ref_idx=0,
            tile_size=tile_size,
            k_thresh=k_thresh,
            noise_sigma=noise_sigma,
            gain_k=gain_k,
            read_noise_e=read_noise_e,
            denom=denom,
            wb_gains=wb_gains,
        )
        t2 = time.perf_counter()

        merged_rgb_lin = apply_ccm(
            demosaic_bayer_bilinear(merged_robust, cfa_pattern=cfa_pattern), ccm_matrix
        )
        t3 = time.perf_counter()

        global_rgb = global_tone_map_reinhard(merged_rgb_lin)
        t4 = time.perf_counter()

        local_rgb = laplacian_pyramid_exposure_fusion(
            merged_rgb_lin, gains=fusion_gains, levels=levels, sigma_well_exp=sigma_well_exp
        )
        t5 = time.perf_counter()

        t_align.append((t1 - t0) * 1000.0)
        t_merge.append((t2 - t1) * 1000.0)
        t_demosaic_ccm.append((t3 - t2) * 1000.0)
        t_global_only.append((t4 - t3) * 1000.0)
        t_local_only.append((t5 - t4) * 1000.0)

    assert aligned is not None and merged_rgb_lin is not None and global_rgb is not None and local_rgb is not None

    _, single_disp = single_frame_classical_isp(
        frames[0], cfa_pattern=cfa_pattern, ccm_matrix=ccm_matrix
    )
    lin_avg_lin = apply_ccm(
        demosaic_bayer_bilinear(linear_average_merge(aligned), cfa_pattern=cfa_pattern),
        ccm_matrix,
    )
    lin_avg_disp = linear_to_display_gamma(lin_avg_lin)
    robust_gamma_disp = linear_to_display_gamma(merged_rgb_lin)

    valid_bbox = None
    reg_info = None
    if ref_d is not None and register_ref:
        ref_d, valid_bbox, reg_info = register_reference_to_target(ref_d, single_disp)

    crop_files = save_comparison_crops(
        out_dir=out_dir,
        tag=burst_name,
        single_disp=single_disp,
        lin_disp=lin_avg_disp,
        global_disp=global_rgb,
        local_disp=local_rgb,
        ref_disp=ref_d,
        burst_example_img=burst_example_img,
        rois=rois,
        rotate_180=rotate_crops_180,
    )

    eval_metrics = {}
    if ref_d is not None:
        eval_metrics = {
            "single_frame_isp_gamma": evaluate_patch_metrics(single_disp, ref_d, valid_bbox=valid_bbox),
            "linear_avg_gamma": evaluate_patch_metrics(lin_avg_disp, ref_d, valid_bbox=valid_bbox),
            "robust_merge_gamma": evaluate_patch_metrics(robust_gamma_disp, ref_d, valid_bbox=valid_bbox),
            "robust_merge_global_reinhard": evaluate_patch_metrics(global_rgb, ref_d, valid_bbox=valid_bbox),
            "robust_merge_7lv_fusion": evaluate_patch_metrics(local_rgb, ref_d, valid_bbox=valid_bbox),
        }

    def _mean_std(vals: list[float]) -> list[float]:
        arr = np.asarray(vals, dtype=np.float64)
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        return [round(float(np.mean(arr)), 2), round(std, 2)]

    arr_al = np.asarray(t_align, dtype=np.float64)
    arr_mg = np.asarray(t_merge, dtype=np.float64)
    arr_dc = np.asarray(t_demosaic_ccm, dtype=np.float64)
    arr_gl = np.asarray(t_global_only, dtype=np.float64)
    arr_lo = np.asarray(t_local_only, dtype=np.float64)

    arr_e2e_local = arr_al + arr_mg + arr_dc + arr_lo
    arr_e2e_global = arr_al + arr_mg + arr_dc + arr_gl

    timing_ms = {
        "image_shape": [int(frames.shape[0]), int(h2), int(w2)],
        "latency_end_to_end_local_ms": _mean_std(arr_e2e_local.tolist()),
        "latency_end_to_end_global_ms": _mean_std(arr_e2e_global.tolist()),
        "latency_alignment_ms": _mean_std(arr_al.tolist()),
        "latency_wiener_merge_ms": _mean_std(arr_mg.tolist()),
        "latency_demosaic_ccm_ms": _mean_std(arr_dc.tolist()),
        "latency_global_tm_ms": _mean_std(arr_gl.tolist()),
        "latency_local_fusion_ms": _mean_std(arr_lo.tolist()),
    }

    return {
        "metrics": eval_metrics,
        "timing_ms": timing_ms,
        "alignment_logs": align_logs,
        "crop_files": crop_files,
        "ref_registration": reg_info,
    }
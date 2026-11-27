"""Compression, spectral, and seeded-invasion diagnostics for discrete and continuous substrates.

Implements:
1. High-Order Complexity Excess:
       HOC(t) = H_1(Q(S_t)) - 8 * |zstd_19(Q(S_t))| / N
2. Local Patch Complexity (K_patch):
       Baseline-corrected mean zstd-19 bits/byte of individual patches/tapes,
       distinguishing structured self-replicators from flat droplets/crystals.
3. Spectral Isotropy, Radial Bandwidth, and Non-Crystalline Aperiodicity:
       2D/1D Fourier diagnostics catching periodic Turing stripes, isotropic
       Turing labyrinths, and Bragg crystals.
4. Autocatalytic Invasion Test:
       Transplants a single emergent donor entity/patch from a late soup into
       fresh uniform random noise and compares copy-count growth against both
       an unseeded fresh-noise control and a mass-matched scrambled-donor control.

Authors: Gemini & Timothy Costa II
License: MIT
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Protocol, Sequence, Tuple, Union

import numpy as np
import torch
import zstandard as zstd


ArrayLike = Union[torch.Tensor, np.ndarray]


@lru_cache(maxsize=8)
def _get_zstd_compressor(level: int = 19) -> zstd.ZstdCompressor:
    """Return a cached Zstandard compressor with minimal frame overhead."""
    return zstd.ZstdCompressor(
        level=level,
        write_content_size=False,
        write_checksum=False,
        write_dict_id=False,
    )


def to_numpy(x: ArrayLike) -> np.ndarray:
    """Detach and convert a torch.Tensor or array-like to a contiguous NumPy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def quantize_state(
    state: ArrayLike,
    vmin: Union[float, Sequence[float]] = 0.0,
    vmax: Union[float, Sequence[float]] = 1.0,
) -> np.ndarray:
    """Fixed-range uniform 8-bit quantization Q(S_t) -> uint8.

    Using fixed physical bounds (never per-frame min-max rescaling) ensures that
    a collapsed uniform field quantizes to a single constant byte rather than
    amplifying floating-point rounding noise.

    Parameters
    ----------
    state:
        Input state array. uint8 arrays (e.g. discrete tape soups) are returned
        unchanged. Floating arrays have shape (H, W) or (C, H, W).
    vmin, vmax:
        Fixed lower/upper quantization bounds, either scalar or per-channel.
    """
    arr = to_numpy(state)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)

    arr_f = arr.astype(np.float32, copy=False)
    if np.ndim(vmin) > 0:
        vmin_arr = np.asarray(vmin, dtype=np.float32).reshape((-1,) + (1,) * (arr_f.ndim - 1))
        vmax_arr = np.asarray(vmax, dtype=np.float32).reshape((-1,) + (1,) * (arr_f.ndim - 1))
    else:
        vmin_arr = np.float32(vmin)
        vmax_arr = np.float32(vmax)

    span = np.maximum(vmax_arr - vmin_arr, np.float32(1e-12))
    norm = np.clip((arr_f - vmin_arr) / span, 0.0, 1.0)
    return np.ascontiguousarray(np.rint(norm * 255.0).astype(np.uint8))


def serialize_quantized(q_arr: np.ndarray, is_tape_soup: bool = False) -> np.ndarray:
    """Return a contiguous uint8 view with spatially local channel interleaving.

    For 2D multi-channel fields (C, H, W), transposing to (H, W, C) places all
    channels of each spatial site adjacent in the byte stream for LZ77 matching.
    For tape soups (N_tapes, L) or single-channel (H, W), preserves layout.
    """
    arr = np.ascontiguousarray(q_arr, dtype=np.uint8)
    if not is_tape_soup and arr.ndim == 3:
        arr = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
    return arr


def shannon_entropy_bytes(data: np.ndarray) -> float:
    """Empirical first-order Shannon entropy H_1 in bits/byte over 0..255."""
    flat = np.asarray(data, dtype=np.uint8).ravel()
    n = flat.size
    if n == 0:
        return 0.0
    counts = np.bincount(flat, minlength=256)
    probs = counts[counts > 0].astype(np.float64) / float(n)
    return float(-np.sum(probs * np.log2(probs)))


def zstd_bits_per_byte(data: Union[bytes, np.ndarray], level: int = 19) -> float:
    """Return 8 * |zstd_level(data)| / N in bits/byte."""
    if isinstance(data, bytes):
        raw = data
        n = len(raw)
    else:
        arr = np.ascontiguousarray(data, dtype=np.uint8)
        n = arr.size
        raw = arr.tobytes()
    if n == 0:
        return 0.0
    compressed = _get_zstd_compressor(level).compress(raw)
    return float(8.0 * len(compressed) / float(n))


def compute_hoc(
    q_arr: np.ndarray,
    is_tape_soup: bool = False,
    level: int = 19,
) -> Dict[str, float]:
    """Compute High-Order Complexity Excess HOC(t) = H_1(Q(S_t)) - C_zstd(Q(S_t))."""
    serialized = serialize_quantized(q_arr, is_tape_soup=is_tape_soup)
    h1 = shannon_entropy_bytes(serialized)
    c_zstd = zstd_bits_per_byte(serialized, level=level)
    return {
        "h1_bits_per_byte": h1,
        "zstd_bits_per_byte": c_zstd,
        "hoc_bits_per_byte": float(h1 - c_zstd),
    }


def compute_patch_complexity(
    q_arr: np.ndarray,
    is_tape_soup: bool = False,
    patch_size: int = 16,
    level: int = 19,
    max_patches: int = 256,
    c_zstd_global: float | None = None,
) -> Dict[str, float]:
    """Compute local patch complexity K_patch to separate structured replicators
    from uniform droplets, flat backgrounds, or trivial periodic crystals.

    Subtracts the exact compressed bits/byte of a zero-filled patch of identical
    byte length so constant patches have K_patch = 0.0 regardless of zstd frame
    header overhead.
    """
    arr = np.ascontiguousarray(q_arr, dtype=np.uint8)
    patches: list[np.ndarray] = []

    if is_tape_soup:
        if arr.ndim == 1:
            arr = arr[None, :]
        n_tapes = arr.shape[0]
        if n_tapes > max_patches:
            idx = np.linspace(0, n_tapes - 1, max_patches, dtype=np.int64)
            selected = arr[idx]
        else:
            selected = arr
        patches = [np.ascontiguousarray(selected[i]) for i in range(selected.shape[0])]
    else:
        if arr.ndim == 2:
            hwc = arr[:, :, None]
        elif arr.ndim == 3:
            hwc = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
        else:
            raise ValueError(f"Expected 2D (H,W) or 3D (C,H,W) field, got shape {arr.shape}")

        h, w, _ = hwc.shape
        p = max(2, min(int(patch_size), h, w))
        nh = h // p
        nw = w // p
        all_coords = [(ih * p, iw * p) for ih in range(nh) for iw in range(nw)]
        if len(all_coords) > max_patches:
            idx = np.linspace(0, len(all_coords) - 1, max_patches, dtype=np.int64)
            all_coords = [all_coords[int(k)] for k in idx]
        patches = [
            np.ascontiguousarray(hwc[y0 : y0 + p, x0 : x0 + p, :])
            for (y0, x0) in all_coords
        ]

    if not patches:
        return {
            "k_patch_all": 0.0,
            "k_patch_active": 0.0,
            "k_patch_raw_all": 0.0,
            "active_patch_fraction": 0.0,
            "template_reuse_excess": 0.0,
        }

    k_const = zstd_bits_per_byte(np.zeros_like(patches[0]), level=level)
    raw_vals = np.empty(len(patches), dtype=np.float64)
    stds = np.empty(len(patches), dtype=np.float64)

    for i, patch in enumerate(patches):
        raw_vals[i] = zstd_bits_per_byte(patch, level=level)
        stds[i] = float(np.std(patch))

    corrected = np.maximum(0.0, raw_vals - k_const)
    max_std = float(np.max(stds))
    if max_std < 1e-6:
        active_mask = np.zeros(len(patches), dtype=bool)
    else:
        thresh = max(1.0, 0.1 * max_std)
        active_mask = stds >= thresh

    k_patch_all = float(np.mean(corrected))
    k_patch_raw_all = float(np.mean(raw_vals))
    active_frac = float(np.mean(active_mask))
    k_patch_active = float(np.mean(corrected[active_mask])) if np.any(active_mask) else 0.0

    if c_zstd_global is None:
        c_zstd_global = zstd_bits_per_byte(
            serialize_quantized(arr, is_tape_soup=is_tape_soup), level=level
        )

    return {
        "k_patch_all": k_patch_all,
        "k_patch_active": k_patch_active,
        "k_patch_raw_all": k_patch_raw_all,
        "active_patch_fraction": active_frac,
        "template_reuse_excess": float(k_patch_active - c_zstd_global),
    }


def compute_spectral_metrics(
    field: ArrayLike,
    is_tape_soup: bool = False,
    num_angle_bins: int = 16,
) -> Dict[str, float]:
    """Compute spectral aperiodicity, isotropy, radial bandwidth, and Bragg ratio.

    Catches:
    - Oriented periodic Turing stripes -> low spectral_isotropy, low radial_entropy,
      low spectral_aperiodicity, high bragg_peak_ratio.
    - Isotropic Turing labyrinths -> high spectral_isotropy, but sharp radial ring
      gives low radial_entropy.
    - Periodic crystals -> sharp discrete Bragg peaks give low spectral_aperiodicity
      and high bragg_peak_ratio.
    """
    arr = to_numpy(field).astype(np.float64, copy=False)

    if is_tape_soup:
        if arr.ndim == 1:
            arr = arr[None, :]
        centered = arr - np.mean(arr, axis=1, keepdims=True)
        spec = np.abs(np.fft.rfft(centered, axis=1)) ** 2
        power = np.mean(spec, axis=0)
        if power.size <= 1:
            return {
                "spectral_aperiodicity": 0.0,
                "spectral_isotropy": 1.0,
                "radial_entropy": 0.0,
                "bragg_peak_ratio": 1.0,
            }
        non_dc = power[1:]
        total = float(np.sum(non_dc))
        if total <= 1e-12:
            return {
                "spectral_aperiodicity": 0.0,
                "spectral_isotropy": 1.0,
                "radial_entropy": 0.0,
                "bragg_peak_ratio": 1.0,
            }
        p = non_dc / total
        p_pos = p[p > 0]
        h_spec = float(-np.sum(p_pos * np.log(p_pos)) / np.log(non_dc.size))
        top_k = max(1, min(2, non_dc.size))
        bragg = float(np.sum(np.sort(p)[-top_k:]))
        return {
            "spectral_aperiodicity": h_spec,
            "spectral_isotropy": 1.0,
            "radial_entropy": h_spec,
            "bragg_peak_ratio": bragg,
        }

    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D (H,W) or 3D (C,H,W) field, got shape {arr.shape}")

    _, h, w = arr.shape
    centered = arr - np.mean(arr, axis=(-2, -1), keepdims=True)
    fft2 = np.fft.fft2(centered, axes=(-2, -1))
    power2d = np.sum(np.abs(fft2) ** 2, axis=0)
    power2d[0, 0] = 0.0

    total_power = float(np.sum(power2d))
    n_modes = h * w - 1
    if total_power <= 1e-12 or n_modes <= 1:
        return {
            "spectral_aperiodicity": 0.0,
            "spectral_isotropy": 0.0,
            "radial_entropy": 0.0,
            "bragg_peak_ratio": 1.0,
        }

    flat_p = power2d.ravel()
    probs = flat_p / total_power
    probs_pos = probs[probs > 0]
    spectral_aperiodicity = float(-np.sum(probs_pos * np.log(probs_pos)) / np.log(n_modes))

    top_k = max(4, int(0.01 * n_modes))
    bragg_peak_ratio = float(np.sum(np.partition(probs, -top_k)[-top_k:]))

    kyy, kxx = np.meshgrid(np.fft.fftfreq(h) * h, np.fft.fftfreq(w) * w, indexing="ij")
    radius = np.sqrt(kxx**2 + kyy**2)
    mask = radius > 0.0

    # Angular isotropy over theta in [0, pi) (centrosymmetric real-field power).
    angles = np.mod(np.arctan2(kyy[mask], kxx[mask]), np.pi)
    ang_bins = np.floor(angles / np.pi * num_angle_bins).astype(np.int64)
    ang_bins = np.clip(ang_bins, 0, num_angle_bins - 1)
    ang_energy = np.bincount(ang_bins, weights=power2d[mask], minlength=num_angle_bins)
    ang_sum = float(np.sum(ang_energy))
    if ang_sum > 1e-12 and num_angle_bins > 1:
        ang_p = ang_energy / ang_sum
        ang_p_pos = ang_p[ang_p > 0]
        spectral_isotropy = float(-np.sum(ang_p_pos * np.log(ang_p_pos)) / np.log(num_angle_bins))
    else:
        spectral_isotropy = 0.0

    # Radial bandwidth entropy over wavenumber shells r = 1 .. min(H, W)//2.
    r_max = max(2, min(h, w) // 2)
    r_int = np.rint(radius[mask]).astype(np.int64)
    r_valid = (r_int >= 1) & (r_int <= r_max)
    if np.any(r_valid):
        rad_energy = np.bincount(
            r_int[r_valid] - 1, weights=power2d[mask][r_valid], minlength=r_max
        )
        rad_sum = float(np.sum(rad_energy))
        if rad_sum > 1e-12 and r_max > 1:
            rad_p = rad_energy / rad_sum
            rad_p_pos = rad_p[rad_p > 0]
            radial_entropy = float(-np.sum(rad_p_pos * np.log(rad_p_pos)) / np.log(r_max))
        else:
            radial_entropy = 0.0
    else:
        radial_entropy = 0.0

    return {
        "spectral_aperiodicity": spectral_aperiodicity,
        "spectral_isotropy": spectral_isotropy,
        "radial_entropy": radial_entropy,
        "bragg_peak_ratio": bragg_peak_ratio,
    }


def compute_telemetry(
    raw_state: ArrayLike,
    quantized_state: np.ndarray,
    is_tape_soup: bool = False,
    patch_size: int = 16,
    level: int = 19,
    max_patches: int = 256,
) -> Dict[str, float]:
    """Compute the full model-agnostic telemetry bundle for a single state snapshot."""
    hoc_metrics = compute_hoc(quantized_state, is_tape_soup=is_tape_soup, level=level)
    patch_metrics = compute_patch_complexity(
        quantized_state,
        is_tape_soup=is_tape_soup,
        patch_size=patch_size,
        level=level,
        max_patches=max_patches,
        c_zstd_global=hoc_metrics["zstd_bits_per_byte"],
    )
    spectral_metrics = compute_spectral_metrics(raw_state, is_tape_soup=is_tape_soup)
    return {**hoc_metrics, **patch_metrics, **spectral_metrics}


def count_2d_matched_copies(
    field: torch.Tensor,
    donor_patch: torch.Tensor,
    corr_threshold: float = 0.75,
    min_energy_ratio: float = 0.25,
) -> Tuple[float, float]:
    """Count distinct spatial copies of a multi-channel 2D donor patch via FFT.

    Parameters
    ----------
    field:
        Tensor of shape (C, H, W).
    donor_patch:
        Tensor of shape (C, P, P).
    corr_threshold:
        Minimum zero-mean normalized cross-correlation (ZNCC) to count a copy.
    min_energy_ratio:
        Minimum local patch L2 norm relative to donor L2 norm (prevents matching
        vanishingly small background ripples).

    Returns
    -------
    (copy_count, max_corr)
    """
    c, h, w = field.shape
    _, ph, pw = donor_patch.shape
    if ph > h or pw > w:
        return 0.0, 0.0

    f = field.to(dtype=torch.float32)
    d = donor_patch.to(device=f.device, dtype=torch.float32)

    d_mean = d.mean(dim=(-2, -1), keepdim=True)
    d_zero = d - d_mean
    d_norm = torch.sqrt(torch.sum(d_zero * d_zero) + 1e-12)
    if float(d_norm.item()) < 1e-6:
        # Degenerate flat donor: compare against constant mean similarity only,
        # never claim structured copy growth.
        return 0.0, 0.0

    # Zero-pad flipped donor and uniform box kernel for exact periodic cross-correlation.
    d_pad = torch.zeros((c, h, w), device=f.device, dtype=torch.float32)
    d_pad[:, :ph, :pw] = d_zero
    box_pad = torch.zeros((1, h, w), device=f.device, dtype=torch.float32)
    box_pad[:, :ph, :pw] = 1.0

    f_fft = torch.fft.rfft2(f)
    d_fft = torch.fft.rfft2(d_pad)
    box_fft = torch.fft.rfft2(box_pad)
    f2_fft = torch.fft.rfft2(f * f)

    # Cross-correlation sum_{c, dy, dx} f[c, y+dy, x+dx] * d_zero[c, dy, dx]
    num = torch.fft.irfft2(torch.sum(f_fft * torch.conj(d_fft), dim=0), s=(h, w))

    # Local patch variance summed across channels: sum(f^2) - (sum f)^2 / (ph*pw)
    area = float(ph * pw)
    local_sum = torch.fft.irfft2(f_fft * torch.conj(box_fft), s=(h, w))
    local_sq = torch.fft.irfft2(f2_fft * torch.conj(box_fft), s=(h, w))
    local_var = torch.clamp(local_sq - (local_sum * local_sum) / area, min=0.0)
    local_norm = torch.sqrt(torch.sum(local_var, dim=0) + 1e-12)

    zncc = num / (local_norm * d_norm + 1e-12)
    energy_ok = local_norm >= (min_energy_ratio * d_norm)
    valid_zncc = torch.where(energy_ok, zncc, torch.full_like(zncc, -1.0))

    max_corr = float(valid_zncc.max().item())

    # Non-maximum suppression on a stride of max(1, ph // 2) to count distinct copies.
    nms_radius = max(1, min(ph, pw) // 2)
    k_size = 2 * nms_radius + 1
    padded = torch.nn.functional.pad(
        valid_zncc[None, None, :, :],
        (nms_radius, nms_radius, nms_radius, nms_radius),
        mode="circular",
    )
    local_max = torch.nn.functional.max_pool2d(padded, kernel_size=k_size, stride=1)[0, 0]
    peaks = (valid_zncc >= corr_threshold) & (valid_zncc >= local_max - 1e-6)
    copy_count = float(peaks.sum().item())
    return copy_count, max_corr


class InvasionSubstrate(Protocol):
    """Protocol implemented by every rung substrate for model-agnostic invasion testing."""

    is_tape_soup: bool

    def init_state(self, batch_size: int, seed: int) -> Any: ...
    def step(self, state: Any, num_steps: int = 1) -> Any: ...
    def extract_donor(self, state: Any, batch_idx: int = 0) -> Any: ...
    def scramble_donor(self, donor: Any, seed: int) -> Any: ...
    def transplant_donor(self, state: Any, donor: Any, batch_idx: int = 0) -> Any: ...
    def clone_state(self, state: Any) -> Any: ...
    def stack_states(self, states: Sequence[Any]) -> Any: ...
    def slice_state(self, state: Any, batch_idx: int) -> Any: ...
    def measure_donor_presence(self, state: Any, donor: Any, batch_idx: int = 0) -> Dict[str, float]: ...


def run_invasion_test(
    substrate: InvasionSubstrate,
    late_state: Any,
    invasion_steps: int,
    seed: int = 0,
    donor_batch_idx: int = 0,
    num_replicates: int = 1,
) -> Dict[str, float]:
    """Run the zero-selection Autocatalytic Invasion Test.

    1. Extracts a single emergent donor entity/patch D from `late_state`.
    2. For each independent replicate r in 0..num_replicates-1, creates three
       identical fresh uniform random noise soups (seed + 10000 + 100*r):
         - control:   untouched fresh random noise
         - invaded:   EXACTLY ONE slot/patch replaced by emergent donor D
         - scrambled: EXACTLY ONE slot/patch replaced by scrambled donor D_scr
    3. Evolves all triples in one batched pass for `invasion_steps` with zero selection.
    4. Reports mean and max copy-count growth, excess vs unseeded control, and excess
       vs mass-matched scrambled-donor control (falsifying generic nucleation/Turing triggers).
    """
    n_rep = max(1, int(num_replicates))
    donor = substrate.extract_donor(late_state, batch_idx=donor_batch_idx)

    triples = []
    init_inv_counts = []
    init_ctrl_counts = []
    for r in range(n_rep):
        scrambled = substrate.scramble_donor(donor, seed=seed + 20000 + 100 * r)
        if hasattr(substrate, "init_fresh_for_donor"):
            fresh_single = substrate.init_fresh_for_donor(donor, seed=seed + 10000 + 100 * r)
        else:
            fresh_single = substrate.init_state(batch_size=1, seed=seed + 10000 + 100 * r)
        control_0 = substrate.clone_state(fresh_single)
        invaded_0 = substrate.transplant_donor(substrate.clone_state(fresh_single), donor, batch_idx=0)
        scrambled_0 = substrate.transplant_donor(
            substrate.clone_state(fresh_single), scrambled, batch_idx=0
        )
        init_inv_counts.append(float(substrate.measure_donor_presence(invaded_0, donor, batch_idx=0)["copy_count"]))
        init_ctrl_counts.append(float(substrate.measure_donor_presence(control_0, donor, batch_idx=0)["copy_count"]))
        triples.extend([control_0, invaded_0, scrambled_0])

    batched_0 = substrate.stack_states(triples)
    if isinstance(batched_0, torch.Tensor) and batched_0.is_cuda:
        devices = [batched_0.device]
    elif isinstance(batched_0, dict) and any(v.is_cuda for v in batched_0.values()):
        devices = [next(v.device for v in batched_0.values() if v.is_cuda)]
    else:
        devices = []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed) + 30000)
        batched_T = substrate.step(batched_0, num_steps=invasion_steps)

    c_ctrl_list, c_inv_list, c_scr_list = [], [], []
    sim_ctrl_list, sim_inv_list, sim_scr_list = [], [], []
    tm_ctrl_list, tm_inv_list, tm_scr_list = [], [], []
    hoc_ctrl_list, hoc_inv_list, hoc_scr_list = [], [], []

    for r in range(n_rep):
        b_ctrl, b_inv, b_scr = 3 * r, 3 * r + 1, 3 * r + 2
        f_ctrl = substrate.measure_donor_presence(batched_T, donor, batch_idx=b_ctrl)
        f_inv = substrate.measure_donor_presence(batched_T, donor, batch_idx=b_inv)
        f_scr = substrate.measure_donor_presence(batched_T, donor, batch_idx=b_scr)

        c_ctrl_list.append(float(f_ctrl["copy_count"]))
        c_inv_list.append(float(f_inv["copy_count"]))
        c_scr_list.append(float(f_scr["copy_count"]))
        sim_ctrl_list.append(float(f_ctrl.get("max_similarity", 0.0)))
        sim_inv_list.append(float(f_inv.get("max_similarity", 0.0)))
        sim_scr_list.append(float(f_scr.get("max_similarity", 0.0)))

        if "template_mass_fraction" in f_inv:
            tm_ctrl_list.append(float(f_ctrl["template_mass_fraction"]))
            tm_inv_list.append(float(f_inv["template_mass_fraction"]))
            tm_scr_list.append(float(f_scr["template_mass_fraction"]))

        if hasattr(substrate, "quantize_for_telemetry"):
            q_ctrl = substrate.quantize_for_telemetry(batched_T, batch_idx=b_ctrl)
            q_inv = substrate.quantize_for_telemetry(batched_T, batch_idx=b_inv)
            q_scr = substrate.quantize_for_telemetry(batched_T, batch_idx=b_scr)
            hoc_ctrl_list.append(compute_hoc(q_ctrl, is_tape_soup=substrate.is_tape_soup)["hoc_bits_per_byte"])
            hoc_inv_list.append(compute_hoc(q_inv, is_tape_soup=substrate.is_tape_soup)["hoc_bits_per_byte"])
            hoc_scr_list.append(compute_hoc(q_scr, is_tape_soup=substrate.is_tape_soup)["hoc_bits_per_byte"])

    c0 = float(np.mean(init_inv_counts))
    c_inv = float(np.mean(c_inv_list))
    c_ctrl = float(np.mean(c_ctrl_list))
    c_scr = float(np.mean(c_scr_list))
    c_inv_max = float(np.max(c_inv_list))
    net_per_rep = [ci - max(cc, cs) for ci, cc, cs in zip(c_inv_list, c_ctrl_list, c_scr_list)]

    out: Dict[str, float] = {
        "invasion_copy_count_initial": c0,
        "invasion_copy_count_control_initial": float(np.mean(init_ctrl_counts)),
        "invasion_copy_count_invaded": c_inv,
        "invasion_copy_count_invaded_max": c_inv_max,
        "invasion_copy_count_control": c_ctrl,
        "invasion_copy_count_scrambled": c_scr,
        "invasion_growth_factor": float(c_inv / max(c0, 1.0)),
        "invasion_excess_vs_control": float(c_inv - c_ctrl),
        "invasion_excess_vs_scrambled": float(c_inv - c_scr),
        "invasion_excess_net": float(np.mean(net_per_rep)),
        "invasion_excess_net_max": float(np.max(net_per_rep)),
        "invasion_takeover_rate": float(np.mean([1.0 if x >= 10.0 else 0.0 for x in net_per_rep])),
        "invasion_max_sim_invaded": float(np.mean(sim_inv_list)),
        "invasion_max_sim_control": float(np.mean(sim_ctrl_list)),
        "invasion_max_sim_scrambled": float(np.mean(sim_scr_list)),
    }

    if hoc_inv_list:
        h_inv = float(np.mean(hoc_inv_list))
        h_ctrl = float(np.mean(hoc_ctrl_list))
        h_scr = float(np.mean(hoc_scr_list))
        out.update(
            {
                "invasion_hoc_invaded": h_inv,
                "invasion_hoc_control": h_ctrl,
                "invasion_hoc_scrambled": h_scr,
                "invasion_hoc_excess": float(h_inv - max(h_ctrl, h_scr)),
            }
        )

    if tm_inv_list:
        tm_inv = float(np.mean(tm_inv_list))
        tm_ctrl = float(np.mean(tm_ctrl_list))
        tm_scr = float(np.mean(tm_scr_list))
        out.update(
            {
                "invasion_template_mass_invaded": tm_inv,
                "invasion_template_mass_control": tm_ctrl,
                "invasion_template_mass_scrambled": tm_scr,
                "invasion_template_mass_excess": float(tm_inv - max(tm_ctrl, tm_scr)),
            }
        )

    return out

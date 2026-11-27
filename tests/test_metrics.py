"""Fast CPU unit tests for model-agnostic telemetry and falsification metrics."""

from __future__ import annotations

import numpy as np
import torch

from src.metrics import (
    compute_hoc,
    compute_patch_complexity,
    compute_spectral_metrics,
    compute_telemetry,
    count_2d_matched_copies,
    quantize_state,
)


def test_quantize_state_fixed_bounds_prevents_noise_amplification() -> None:
    rng = np.random.default_rng(0)
    nearly_const = np.full((16, 16), 0.4, dtype=np.float32) + 1e-6 * rng.standard_normal((16, 16)).astype(np.float32)
    q = quantize_state(nearly_const, vmin=0.0, vmax=1.0)
    assert q.dtype == np.uint8
    assert np.all(q == q[0, 0])

    # Even right on a half-integer boundary (0.5 * 255 = 127.5), spread is at most 1 LSB.
    boundary = np.full((16, 16), 0.5, dtype=np.float32) + 1e-7 * rng.standard_normal((16, 16)).astype(np.float32)
    qb = quantize_state(boundary, vmin=0.0, vmax=1.0)
    assert int(qb.max()) - int(qb.min()) <= 1


def test_hoc_and_kpatch_separate_noise_crystal_and_replicator() -> None:
    rng = np.random.default_rng(42)

    # 1. Uniform random tape soup (64 tapes x 64 bytes)
    noise_tapes = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    hoc_noise = compute_hoc(noise_tapes, is_tape_soup=True)
    kp_noise = compute_patch_complexity(
        noise_tapes, is_tape_soup=True, c_zstd_global=hoc_noise["zstd_bits_per_byte"]
    )
    assert hoc_noise["h1_bits_per_byte"] > 7.5
    assert hoc_noise["hoc_bits_per_byte"] < 0.2
    assert kp_noise["k_patch_active"] > 5.0

    # 2. Flat uniform crystal (all constant bytes)
    flat_tapes = np.full((64, 64), 77, dtype=np.uint8)
    hoc_flat = compute_hoc(flat_tapes, is_tape_soup=True)
    kp_flat = compute_patch_complexity(
        flat_tapes, is_tape_soup=True, c_zstd_global=hoc_flat["zstd_bits_per_byte"]
    )
    assert hoc_flat["h1_bits_per_byte"] == 0.0
    assert kp_flat["k_patch_active"] == 0.0

    # 3. Replicator soup: 64 copies of one complex 64-byte motif
    motif = rng.integers(0, 256, size=(1, 64), dtype=np.uint8)
    rep_tapes = np.repeat(motif, 64, axis=0)
    hoc_rep = compute_hoc(rep_tapes, is_tape_soup=True)
    kp_rep = compute_patch_complexity(
        rep_tapes, is_tape_soup=True, c_zstd_global=hoc_rep["zstd_bits_per_byte"]
    )
    assert hoc_rep["hoc_bits_per_byte"] > 4.0
    assert kp_rep["k_patch_active"] > 5.0
    assert kp_rep["template_reuse_excess"] > 4.0


def test_spectral_metrics_falsify_stripes_and_crystals() -> None:
    h, w = 32, 32
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    # Oriented periodic Turing stripe
    stripe = np.sin(2.0 * np.pi * x / 4.0).astype(np.float32)
    spec_stripe = compute_spectral_metrics(stripe)

    # 2D periodic crystal (checkerboard / square lattice)
    crystal = (np.sin(2.0 * np.pi * x / 4.0) * np.sin(2.0 * np.pi * y / 4.0)).astype(np.float32)
    spec_crystal = compute_spectral_metrics(crystal)

    # Uniform white noise
    noise = np.random.default_rng(7).random((h, w), dtype=np.float32)
    spec_noise = compute_spectral_metrics(noise)

    assert spec_stripe["bragg_peak_ratio"] > 0.9
    assert spec_stripe["spectral_isotropy"] < 0.2
    assert spec_stripe["radial_entropy"] < 0.2

    assert spec_crystal["bragg_peak_ratio"] > 0.9
    assert spec_crystal["spectral_aperiodicity"] < 0.3

    assert spec_noise["spectral_aperiodicity"] > 0.85
    assert spec_noise["spectral_isotropy"] > 0.85
    assert spec_noise["radial_entropy"] > 0.80
    assert spec_noise["bragg_peak_ratio"] < 0.15


def test_compute_telemetry_bundle_on_2d_field() -> None:
    rng = np.random.default_rng(3)
    field = rng.random((2, 16, 16), dtype=np.float32)
    q = quantize_state(field, vmin=0.0, vmax=1.0)
    tel = compute_telemetry(field, q, is_tape_soup=False, patch_size=8)
    for key in [
        "h1_bits_per_byte",
        "zstd_bits_per_byte",
        "hoc_bits_per_byte",
        "k_patch_all",
        "k_patch_active",
        "spectral_aperiodicity",
        "spectral_isotropy",
        "radial_entropy",
        "bragg_peak_ratio",
    ]:
        assert key in tel
        assert np.isfinite(tel[key])


def test_2d_matched_filter_counts_copies_and_rejects_flat_donor() -> None:
    g = torch.Generator().manual_seed(11)
    donor = torch.randn((2, 6, 6), generator=g)
    field = torch.zeros((2, 32, 32), dtype=torch.float32)
    # Place 3 disjoint copies of the structured donor motif.
    field[:, 2:8, 2:8] = donor
    field[:, 14:20, 12:18] = donor
    field[:, 22:28, 22:28] = donor

    copies, max_corr = count_2d_matched_copies(field, donor, corr_threshold=0.8)
    assert copies == 3.0
    assert max_corr > 0.99

    # Flat constant donor should return 0 copies.
    flat = torch.ones((2, 6, 6), dtype=torch.float32)
    flat_copies, _ = count_2d_matched_copies(torch.ones((2, 32, 32)), flat)
    assert flat_copies == 0.0

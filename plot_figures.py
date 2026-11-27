#!/usr/bin/env python3
"""Matplotlib figure generator for Rungs 0-6 benchmark telemetry and snapshots.

Reads JSON telemetry and compressed snapshots produced by `run_suite.py` and
generates clean multi-panel Matplotlib figures.

Authors: Gemini & Timothy Costa II
License: MIT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "savefig.bbox": "tight",
    }
)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_curve(result: Dict[str, Any], key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    traj = result["trajectory"]
    steps = np.array([pt["step"] for pt in traj], dtype=np.float64)
    means = np.array([pt["summary"][key]["mean"] for pt in traj], dtype=np.float64)
    stds = np.array([pt["summary"][key]["std"] for pt in traj], dtype=np.float64)
    return steps, means, stds


def plot_fig1_control_separation(results_dir: Path, fig_dir: Path) -> None:
    """Figure 1: Telemetry trajectories and anti-crystal/anti-stripe falsification."""
    entries: List[Tuple[str, Dict[str, Any], str]] = []
    specs = [
        ("rung0_bff.json", "Rung 0: BFF (+Control)", "#1b9e77", None),
        ("rung1a_gray_scott.json", "Rung 1a: Gray-Scott (-Control)", "#d95f02", None),
        ("rung1b_cahn_hilliard.json", "Rung 1b: Cahn-Hilliard (-Control)", "#7570b3", None),
        ("rung2_flow_lenia.json", "Rung 2: Pure Flow-Lenia", "#e7298a", None),
    ]
    for fname, label, color, _ in specs:
        data = _load_json(results_dir / fname)
        if data is not None:
            entries.append((label, data["result"], color))

    r4 = _load_json(results_dir / "rung4_droplet_division.json")
    if r4 is not None:
        for cond in r4["conditions"]:
            if cond["tag"] == "lambda1.0":
                entries.append(("Rung 4: Template Division (lam=1)", cond["result"], "#1f78b4"))
                break

    if not entries:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax_hoc, ax_kp, ax_spec, ax_inv = axes.ravel()

    for label, res, color in entries:
        steps, m, s = _extract_curve(res, "hoc_bits_per_byte")
        t_norm = steps / max(steps[-1], 1.0)
        ax_hoc.plot(t_norm, m, label=label, color=color, linewidth=2.0)
        ax_hoc.fill_between(t_norm, m - s, m + s, color=color, alpha=0.16)

        _, mk, sk = _extract_curve(res, "k_patch_active")
        ax_kp.plot(t_norm, mk, label=label, color=color, linewidth=2.0)
        ax_kp.fill_between(t_norm, mk - sk, mk + sk, color=color, alpha=0.16)

        _, mr, sr = _extract_curve(res, "radial_entropy")
        ax_spec.plot(t_norm, mr, label=label, color=color, linewidth=2.0)
        ax_spec.fill_between(t_norm, mr - sr, mr + sr, color=color, alpha=0.16)

    ax_hoc.set_title("A. High-Order Complexity Excess HOC(t)")
    ax_hoc.set_xlabel("Normalized Simulation Progress (t / T)")
    ax_hoc.set_ylabel("HOC (bits / byte)")
    ax_hoc.grid(alpha=0.3)
    ax_hoc.legend(loc="best")

    ax_kp.set_title("B. Local Patch Complexity K_patch (Active Patches)")
    ax_kp.set_xlabel("Normalized Simulation Progress (t / T)")
    ax_kp.set_ylabel("K_patch (bits / byte above constant)")
    ax_kp.grid(alpha=0.3)

    ax_spec.set_title("C. Radial Spectral Bandwidth Entropy")
    ax_spec.set_xlabel("Normalized Simulation Progress (t / T)")
    ax_spec.set_ylabel("Normalized Radial Entropy [0, 1]")
    ax_spec.set_ylim(0.0, 1.05)
    ax_spec.grid(alpha=0.3)

    # Panel D: Autocatalytic Invasion Test (Invaded vs Control vs Scrambled).
    x = np.arange(len(entries))
    width = 0.26
    inv_m = [e[1]["invasion_summary"]["invasion_copy_count_invaded"]["mean"] for e in entries]
    ctrl_m = [e[1]["invasion_summary"]["invasion_copy_count_control"]["mean"] for e in entries]
    scr_m = [e[1]["invasion_summary"]["invasion_copy_count_scrambled"]["mean"] for e in entries]

    ax_inv.bar(x - width, inv_m, width, label="Emergent Donor", color="#1b9e77")
    ax_inv.bar(x, ctrl_m, width, label="Unseeded Control", color="#999999")
    ax_inv.bar(x + width, scr_m, width, label="Scrambled Donor", color="#d95f02")
    ax_inv.set_title("D. Zero-Selection Autocatalytic Invasion Test")
    ax_inv.set_xticks(x)
    ax_inv.set_xticklabels([e[0].split(":")[0] for e in entries], rotation=20, ha="right")
    ax_inv.set_ylabel("Final Copy Count (log1p scale)")
    ax_inv.set_yscale("symlog", linthresh=1.0)
    ax_inv.grid(alpha=0.3, axis="y")
    ax_inv.legend(loc="best")

    fig.suptitle(
        "Compression, Spectral, and Seeded-Invasion Diagnostics (Rungs 0-2 & Controls)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_control_separation.png")
    plt.close(fig)


def plot_fig2_phase_diagram(results_dir: Path, fig_dir: Path) -> None:
    """Figure 2: Rung 3 4x4 phase diagram (sigma x beta)."""
    r3 = _load_json(results_dir / "rung3_phase_diagram.json")
    if r3 is None:
        return

    sigmas = r3["sigma_grid"]
    betas = r3["beta_grid"]
    metrics_spec = [
        ("hoc_bits_per_byte", "A. HOC (bits/byte)", "viridis"),
        ("k_patch_active", "B. K_patch Active (bits/byte)", "magma"),
        ("theta_mass_variance", "C. Mass-Weighted Parameter Variance", "plasma"),
        ("theta_quantization", "D. State Quantization E[theta^2]", "cividis"),
    ]

    cell_lookup = {(c["sigma"], c["beta"]): c["result"]["final_summary"] for c in r3["cells"]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    for ax, (key, title, cmap) in zip(axes.ravel(), metrics_spec):
        grid = np.zeros((len(sigmas), len(betas)), dtype=np.float64)
        for i, s in enumerate(sigmas):
            for j, b in enumerate(betas):
                grid[i, j] = cell_lookup[(s, b)][key]["mean"]

        im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([str(int(b)) if b == int(b) else str(b) for b in betas])
        ax.set_yticks(range(len(sigmas)))
        ax.set_yticklabels([str(s) for s in sigmas])
        ax.set_xlabel("Bistable Restoration Strength beta")
        ax.set_ylabel("Membrane Immiscibility sigma")
        ax.set_title(title)

        mid = 0.5 * (float(np.min(grid)) + float(np.max(grid)))
        for i in range(len(sigmas)):
            for j in range(len(betas)):
                val = grid[i, j]
                txt_color = "white" if val < mid else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Rung 3 Phase Diagram: Overcoming Blending Inheritance via Immiscibility (sigma) x Bistability (beta)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_rung3_phase_diagram.png")
    plt.close(fig)


def plot_fig3_rung4_ablations(results_dir: Path, fig_dir: Path) -> None:
    """Figure 3: Rung 4 template-catalyzed droplet division & causal ablations."""
    r4 = _load_json(results_dir / "rung4_droplet_division.json")
    if r4 is None:
        return

    conds = r4["conditions"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    ax_traj, ax_coh, ax_fiss, ax_inv = axes.ravel()

    colors = plt.cm.tab10(np.linspace(0, 0.85, len(conds)))
    for cond, col in zip(conds, colors):
        steps, m_hoc, s_hoc = _extract_curve(cond["result"], "hoc_bits_per_byte")
        ax_traj.plot(steps, m_hoc, label=cond["tag"], color=col, linewidth=2.0)
        ax_traj.fill_between(steps, m_hoc - s_hoc, m_hoc + s_hoc, color=col, alpha=0.14)

    ax_traj.set_title("A. High-Order Complexity Excess HOC(t)")
    ax_traj.set_xlabel("Simulation Step")
    ax_traj.set_ylabel("HOC (bits / byte)")
    ax_traj.grid(alpha=0.3)
    ax_traj.legend(loc="best", fontsize=7.5)

    x = np.arange(len(conds))
    short_labels = [c["tag"].replace("ablation_", "abl:") for c in conds]

    adj_m = [c["result"]["final_summary"].get("theta_adj_corr", {"mean": 0.0})["mean"] for c in conds]
    q_m = [c["result"]["final_summary"].get("theta_quantization", {"mean": 0.0})["mean"] for c in conds]
    w = 0.36
    ax_coh.bar(x - w / 2, adj_m, w, label="Spatial Coherence (adj corr)", color="#1f78b4")
    ax_coh.bar(x + w / 2, q_m, w, label="State Quantization E[theta^2]", color="#33a02c")
    ax_coh.set_title("B. Intra-Droplet Coherence vs Spin-Glass Pinning")
    ax_coh.set_xticks(x)
    ax_coh.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8)
    ax_coh.set_ylabel("Order Parameter [0, 1]")
    ax_coh.set_ylim(0.0, 1.24)
    ax_coh.grid(alpha=0.3, axis="y")
    ax_coh.legend(loc="upper center", ncol=2, fontsize=8)

    dmax_m = [c["result"]["final_summary"].get("droplet_max_density", {"mean": 0.0})["mean"] for c in conds]
    dmax_s = [c["result"]["final_summary"].get("droplet_max_density", {"std": 0.0})["std"] for c in conds]
    ax_fiss.bar(x, dmax_m, yerr=dmax_s, color=colors, capsize=3)
    ax_fiss.set_title("C. Peak Droplet Density (Rayleigh Fission Capping)")
    ax_fiss.set_xticks(x)
    ax_fiss.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8)
    ax_fiss.set_ylabel("Peak Local Droplet Mass Density")
    ax_fiss.grid(alpha=0.3, axis="y")

    tm_excess = [
        c["result"]["invasion_summary"].get("invasion_template_mass_excess", {"mean": 0.0})["mean"]
        for c in conds
    ]
    tm_err = [
        c["result"]["invasion_summary"].get("invasion_template_mass_excess", {"std": 0.0})["std"]
        for c in conds
    ]
    ax_inv.bar(x, tm_excess, yerr=tm_err, color=colors, capsize=3)
    ax_inv.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax_inv.set_title("D. Template-Specific Invasion Mass Excess")
    ax_inv.set_xticks(x)
    ax_inv.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8)
    ax_inv.set_ylabel("Delta Template Mass Fraction vs Controls")
    ax_inv.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Rung 4: Continuous Template-Catalyzed Droplet Division & Causal Ablations",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_rung4_droplet_division.png")
    plt.close(fig)


def _render_theta_rgb(mass: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Map droplet density `mass` and 4-channel `theta` in [-1, 1] to an RGB image."""
    d = np.sum(mass.astype(np.float32), axis=0)
    d_norm = np.clip(d / (np.percentile(d, 99) + 1e-6), 0.0, 1.0)
    th = theta.astype(np.float32)
    r = 0.5 * (th[0] + 1.0)
    g = 0.5 * (th[1] + 1.0) if th.shape[0] > 1 else r
    b = 0.5 * (th[2] + 1.0) if th.shape[0] > 2 else 1.0 - r
    rgb = np.stack([r, g, b], axis=-1) * d_norm[:, :, None]
    return np.clip(rgb, 0.0, 1.0)


def plot_fig4_snapshots(results_dir: Path, fig_dir: Path) -> None:
    """Figure 4: Late-stage spatial field gallery across rungs."""
    snap_dir = results_dir / "snapshots"
    if not snap_dir.exists():
        return

    candidates = [
        ("rung0_bff.npz", "Rung 0: BFF Tapes (256x64)", "tapes"),
        ("rung1a_gray_scott.npz", "Rung 1a: Gray-Scott Stripes", "gs"),
        ("rung1b_cahn_hilliard.npz", "Rung 1b: Cahn-Hilliard Droplets", "ch"),
        ("rung2_flow_lenia.npz", "Rung 2: Pure Flow-Lenia", "theta_rgb"),
        ("rung3_s1.0_b8.npz", "Rung 3: sigma=1.0, beta=8", "theta_rgb"),
        ("rung4_lambda1.0.npz", "Rung 4: Template Division (lam=1)", "theta_rgb"),
    ]
    available = [(p, title, kind) for p, title, kind in candidates if (snap_dir / p).exists()]
    if not available:
        return

    ncols = 3
    nrows = (len(available) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.0 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (fname, title, kind) in zip(axes_flat, available):
        npz = np.load(snap_dir / fname)
        if kind == "tapes":
            ax.imshow(npz["tapes"], aspect="auto", cmap="turbo", interpolation="nearest")
            ax.set_xlabel("Byte Position")
            ax.set_ylabel("Tape Index")
        elif kind == "gs":
            ax.imshow(npz["field"][1].astype(np.float32), cmap="inferno", vmin=0.0, vmax=0.6)
            ax.axis("off")
        elif kind == "ch":
            ax.imshow(npz["field"][0].astype(np.float32), cmap="coolwarm", vmin=-1.2, vmax=1.2)
            ax.axis("off")
        elif kind == "theta_rgb":
            rgb = _render_theta_rgb(npz["mass"], npz["theta"])
            ax.imshow(rgb)
            ax.axis("off")
        ax.set_title(title)

    for ax in axes_flat[len(available) :]:
        ax.axis("off")

    fig.suptitle(
        "Emergent Late-Stage Spatial States Across the Discrete-Continuous Ladder",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_field_snapshots.png")
    plt.close(fig)


def plot_fig5_eigen_threshold(results_dir: Path, fig_dir: Path) -> None:
    """Figure 5: Eigen's Error-Catastrophe Phase Transition curve on Rung 0 BFF."""
    data = _load_json(results_dir / "rung0_eigen_threshold.json")
    if data is None:
        return

    pts = data["points"]
    mus = [float(p["mutation_rate"]) for p in pts]
    # Plot mu=0 at left edge (2^-17) with explicit "0" tick label.
    x_vals = [2.0**-17 if m == 0.0 else m for m in mus]
    hoc_m = np.array([p["summary"]["hoc_bits_per_byte"]["mean"] for p in pts])
    hoc_s = np.array([p["summary"]["hoc_bits_per_byte"]["std"] for p in pts])
    kp_m = np.array([p["summary"]["k_patch_active"]["mean"] for p in pts])
    uniq_m = np.array([p["summary"]["unique_tape_fraction"]["mean"] for p in pts])
    emerg = np.array([float(p["emerged_fraction"]) for p in pts])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.errorbar(x_vals, hoc_m, yerr=hoc_s, marker="o", linewidth=2.0, color="#1b9e77", capsize=3, label="HOC (bits/byte)")
    ax1.plot(x_vals, kp_m, marker="s", linewidth=1.8, linestyle="--", color="#7570b3", label="K_patch active (bits/byte)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(x_vals)
    ax1.set_xticklabels(["0"] + [f"$2^{{{int(round(np.log2(m)))}}}$" for m in mus[1:]], rotation=35, fontsize=8)
    ax1.set_xlabel("Per-Byte Per-Epoch Mutation Rate $\\mu$")
    ax1.set_ylabel("Complexity (bits / byte)")
    ax1.set_title("A. Complexity & Error Catastrophe Across $\\mu$")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best")

    ax2.plot(x_vals, emerg, marker="o", linewidth=2.0, color="#d95f02", label="Abiogenesis Rate (HOC > 2)")
    ax2.plot(x_vals, uniq_m, marker="^", linewidth=2.0, color="#1f78b4", label="Unique Tape Fraction")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(x_vals)
    ax2.set_xticklabels(["0"] + [f"$2^{{{int(round(np.log2(m)))}}}$" for m in mus[1:]], rotation=35, fontsize=8)
    ax2.set_xlabel("Per-Byte Per-Epoch Mutation Rate $\\mu$")
    ax2.set_ylabel("Fraction [0, 1]")
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_title("B. Replicator Emergence vs Sequence Diversity Collapse")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="best")

    fig.suptitle(
        "Rung 0 Discrete BFF: Spontaneous Emergence at $\\mu = 0$ and Eigen's Error Threshold",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_eigen_error_threshold.png")
    plt.close(fig)


def plot_fig6_rung5_self_referential(results_dir: Path, fig_dir: Path) -> None:
    """Figure 6: Rung 5 Self-Referential Catalytic Protocells (K=8 & K=16, quenched J)."""
    r5 = _load_json(results_dir / "rung5_self_referential.json")
    if r5 is None:
        return
    r5_k16 = _load_json(results_dir / "rung5_k16_scaling.json")

    conds = r5["conditions"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    ax_ent, ax_cat, ax_inv, ax_snap = axes.ravel()
    colors = plt.cm.tab10(np.linspace(0, 0.7, len(conds)))

    for cond, col in zip(conds, colors):
        steps, m_ent, s_ent = _extract_curve(cond["result"], "genotype_entropy_bits")
        label = cond["tag"].replace("rung5_", "")
        ax_ent.plot(steps, m_ent, label=label, color=col, linewidth=2.0)
        ax_ent.fill_between(steps, m_ent - s_ent, m_ent + s_ent, color=col, alpha=0.14)

        _, m_ac, s_ac = _extract_curve(cond["result"], "mean_autocatalytic_closure")
        ax_cat.plot(steps, m_ac, label=label, color=col, linewidth=2.0)
        ax_cat.fill_between(steps, m_ac - s_ac, m_ac + s_ac, color=col, alpha=0.14)

    ax_ent.axhline(8.0, color="gray", linestyle=":", linewidth=1.0)
    ax_ent.set_title("A. Genotype Entropy Collapse (K=8, 256 States, max = 8 bits)")
    ax_ent.set_xlabel("Simulation Step")
    ax_ent.set_ylabel("Mass-Weighted Orthant Entropy (bits)")
    ax_ent.set_ylim(-0.2, 8.5)
    ax_ent.grid(alpha=0.3)
    ax_ent.legend(loc="best", fontsize=8)

    ax_cat.set_title("B. Emergent Self-Catalytic Closure E[A_cat(theta)]")
    ax_cat.set_xlabel("Simulation Step")
    ax_cat.set_ylabel("Mean Closure (1/K) theta . tanh(J(theta, theta))")
    ax_cat.grid(alpha=0.3)

    # Panel C: Net Autocatalytic Invasion Template-Mass Excess across K=8 & K=16!
    inv_labels: List[str] = []
    inv_vals: List[float] = []
    inv_errs: List[float] = []
    inv_cols: List[str] = []
    for c in conds:
        inv_labels.append("K8:" + c["tag"].replace("rung5_", "").replace("blending_washout", "blend").replace("passive_neutral", "passive"))
        iv = c["result"]["invasion_summary"]["invasion_template_mass_excess"]
        inv_vals.append(iv["mean"])
        inv_errs.append(iv["std"])
        inv_cols.append("#4daf4a" if c["use_self_ref"] and c["sigma"] > 0 else "#999999")
    if r5_k16 is not None:
        for c in r5_k16["conditions"]:
            lbl = "K16:full" if c["use_self_ref"] else "K16:passive"
            inv_labels.append(lbl)
            iv = c["result"]["invasion_summary"]["invasion_template_mass_excess"]
            inv_vals.append(iv["mean"])
            inv_errs.append(iv["std"])
            inv_cols.append("#1b9e77" if c["use_self_ref"] else "#d95f02")

    x = np.arange(len(inv_labels))
    bars = ax_inv.bar(x, inv_vals, yerr=inv_errs, color=inv_cols, capsize=3)
    ax_inv.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    for bar, val, err in zip(bars, inv_vals, inv_errs):
        if val > 0.005:
            ax_inv.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err + 0.004,
                f"+{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax_inv.set_title("C. Zero-Selection Invasion Excess (K=8 Dense vs K=16 Sparse)")
    ax_inv.set_xticks(x)
    ax_inv.set_xticklabels(inv_labels, rotation=26, ha="right", fontsize=8.5)
    ax_inv.set_ylabel("Net Delta Template Mass vs Controls")
    ax_inv.set_ylim(-0.01, max(v + e for v, e in zip(inv_vals, inv_errs)) * 1.18 + 0.01)
    ax_inv.grid(alpha=0.3, axis="y")

    # Panel D: Late-stage spatial field of rung5_full colored by first 3 quantized theta channels.
    snap_path = results_dir / "snapshots" / "rung5_full.npz"
    if snap_path.exists():
        npz = np.load(snap_path)
        rgb = _render_theta_rgb(npz["mass"], npz["theta"])
        ax_snap.imshow(rgb)
        ax_snap.set_title("D. Emergent Self-Catalytic Protocells (rung5_full, Seed 0)")
    else:
        ax_snap.text(0.5, 0.5, "Snapshot unavailable", ha="center", va="center")
    ax_snap.axis("off")

    fig.suptitle(
        "Rung 5: Self-Referential Catalytic Protocells (Quenched Random Bilinear Chemistry J)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_rung5_self_referential.png")
    plt.close(fig)


def _render_hypercycle_rgb(species: np.ndarray) -> np.ndarray:
    """Map 5 cyclic hypercycle species (rainbow hues) + parasite (bright white) to RGB."""
    sp = species.astype(np.float32)
    # 5 distinct cyclic colors + white for parasite (index 5)
    palette = np.array(
        [
            [0.95, 0.20, 0.20],  # A0 red
            [0.95, 0.75, 0.10],  # A1 yellow
            [0.15, 0.85, 0.30],  # A2 green
            [0.15, 0.65, 0.95],  # A3 cyan
            [0.70, 0.25, 0.95],  # A4 magenta
            [1.00, 1.00, 1.00],  # P  white (Spiegelman parasite)
        ],
        dtype=np.float32,
    )
    n_ch = min(sp.shape[0], palette.shape[0])
    rgb = np.tensordot(sp[:n_ch], palette[:n_ch], axes=([0], [0]))
    scale = float(np.percentile(rgb, 99.5)) + 1e-6
    return np.clip(rgb / max(scale, 0.5), 0.0, 1.0)


def plot_fig7_rung6_hypercycles(results_dir: Path, fig_dir: Path) -> None:
    """Figure 7: Rung 6 Spiegelman's Monster vs Spatial Hypercycles & Protocell Compartments."""
    r6 = _load_json(results_dir / "rung6_hypercycles.json")
    if r6 is None:
        return

    alphas = r6["alpha_grid"]
    modes = r6["modes"]
    lookup = {(c["mode"], c["alpha_para"]): c["result"]["final_summary"] for c in r6["conditions"]}
    style = {
        "well_mixed": ("Well-Mixed ODE", "#d95f02", "o", "--"),
        "spatial_rd": ("2D Spatial RD (Spiral Waves)", "#1b9e77", "s", "-"),
        "spatial_protocells": ("2D Dividing Protocells", "#1f78b4", "^", "-"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    ax_surv, ax_alive, ax_rd, ax_pc = axes.ravel()

    for m in modes:
        label, col, mk, ls = style[m]
        hm = [lookup[(m, a)]["hypercycle_mass_fraction"]["mean"] for a in alphas]
        hs = [lookup[(m, a)]["hypercycle_mass_fraction"]["std"] for a in alphas]
        al = [lookup[(m, a)]["hypercycle_species_alive"]["mean"] for a in alphas]
        als = [lookup[(m, a)]["hypercycle_species_alive"]["std"] for a in alphas]
        ax_surv.errorbar(alphas, hm, yerr=hs, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.0, capsize=3)
        ax_alive.errorbar(alphas, al, yerr=als, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.0, capsize=3)

    ax_surv.axvline(1.0, color="gray", linestyle=":", linewidth=1.2)
    ax_surv.set_title("A. Hypercycle Survival vs Parasite Catalytic Advantage")
    ax_surv.set_xlabel("Parasite Advantage $\\alpha_{\\mathrm{para}}$ ($>1$ = Faster Than Host Cycle)")
    ax_surv.set_ylabel("Final Hypercycle Mass Fraction")
    ax_surv.set_ylim(-0.05, 1.0)
    ax_surv.grid(alpha=0.3)
    ax_surv.legend(loc="best", fontsize=8.5)

    ax_alive.axvline(1.0, color="gray", linestyle=":", linewidth=1.2)
    ax_alive.set_title("B. Intact Cooperative Species Alive (Max = 5)")
    ax_alive.set_xlabel("Parasite Advantage $\\alpha_{\\mathrm{para}}$")
    ax_alive.set_ylabel("Number of Surviving Cycle Species")
    ax_alive.set_ylim(-0.2, 5.4)
    ax_alive.grid(alpha=0.3)

    snap_dir = results_dir / "snapshots"
    for ax, fname, title in [
        (ax_rd, "rung6_spatial_rd_a2.npz", "C. 2D Spatial RD Spiral Waves ($\\alpha_{\\mathrm{para}} = 2.0$)"),
        (ax_pc, "rung6_spatial_protocells_a2.npz", "D. 2D Dividing Protocell Hypercycles ($\\alpha_{\\mathrm{para}} = 2.0$)"),
    ]:
        p = snap_dir / fname
        if p.exists():
            npz = np.load(p)
            ax.imshow(_render_hypercycle_rgb(npz["species"]))
        else:
            ax.text(0.5, 0.5, "Snapshot unavailable", ha="center", va="center")
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        "Rung 6: Spiegelman's Monster vs Spatial Hypercycles & Compartmentalized Protocells",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_rung6_hypercycle_parasites.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot figures from abiogenesis suite results.")
    parser.add_argument("--results", type=str, default="results", help="Results directory.")
    parser.add_argument("--out", type=str, default="figures", help="Output figures directory.")
    args = parser.parse_args()

    results_dir = Path(args.results)
    fig_dir = Path(args.out)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_control_separation(results_dir, fig_dir)
    plot_fig2_phase_diagram(results_dir, fig_dir)
    plot_fig3_rung4_ablations(results_dir, fig_dir)
    plot_fig4_snapshots(results_dir, fig_dir)
    plot_fig5_eigen_threshold(results_dir, fig_dir)
    plot_fig6_rung5_self_referential(results_dir, fig_dir)
    plot_fig7_rung6_hypercycles(results_dir, fig_dir)
    print(f"Figures saved to {fig_dir}", flush=True)


if __name__ == "__main__":
    main()

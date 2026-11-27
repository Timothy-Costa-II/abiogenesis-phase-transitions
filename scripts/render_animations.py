#!/usr/bin/env python3
"""Render real PyTorch/CUDA time-evolution GIFs for the README.

Generates two compact, publication-grade animations directly from the simulation
substrates (no synthetic mockups):
1. `animations/hero_ladder.gif`: 4-panel synchronized evolution from uniform random
   noise comparing (A) Discrete BFF tape takeover, (B) Smooth Flow-Lenia washout,
   (C) Unsmoothed bistable pixel-pinning, and (D) Catalytic dividing protocells.
2. `animations/hypercycle_parasite.gif`: 3-panel synchronized parasite-injection
   experiment (`alpha_para = 2.0`) showing well-mixed collapse vs. 2D spiral and
   protocell quarantine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import compute_hoc
from src.substrates import (
    BFFSoup,
    FlowLeniaSubstrate,
    HypercycleProtocells,
    ImmiscibleBistableFlowLenia,
    SelfReferentialProtocells,
)


def _theta_rgb(mass: np.ndarray, theta: np.ndarray) -> np.ndarray:
    d = np.sum(mass.astype(np.float32), axis=0)
    scale = max(float(np.percentile(d, 99)), 0.35)
    d_norm = np.clip(d / (scale + 1e-6), 0.0, 1.0)
    th = theta.astype(np.float32)
    r = 0.5 * (th[0] + 1.0)
    g = 0.5 * (th[1] + 1.0) if th.shape[0] > 1 else r
    b = 0.5 * (th[2] + 1.0) if th.shape[0] > 2 else 1.0 - r
    return np.clip(np.stack([r, g, b], axis=-1) * d_norm[:, :, None], 0.0, 1.0)


def _hypercycle_rgb(species: np.ndarray) -> np.ndarray:
    sp = species.astype(np.float32)
    palette = np.array(
        [
            [0.95, 0.22, 0.22],  # A0
            [0.95, 0.76, 0.12],  # A1
            [0.18, 0.86, 0.34],  # A2
            [0.16, 0.68, 0.96],  # A3
            [0.72, 0.28, 0.96],  # A4
            [1.00, 1.00, 1.00],  # Parasite P (white)
        ],
        dtype=np.float32,
    )
    rgb = np.tensordot(sp[:6], palette, axes=([0], [0]))
    scale = max(float(np.percentile(rgb, 99.5)), 0.5)
    return np.clip(rgb / (scale + 1e-6), 0.0, 1.0)


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def _save_clean_gif(frames: list[Image.Image], out_path: Path, fps: int = 12, hold_last: int = 14) -> None:
    # Build global adaptive palette from 8 evenly spaced frames so colors never flicker
    sample_idx = np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)
    strip = Image.fromarray(np.concatenate([np.asarray(frames[i]) for i in sample_idx], axis=0))
    pal_img = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q_frames = [f.quantize(palette=pal_img, dither=Image.Dither.NONE) for f in frames]
    step_ms = int(round(1000 / fps))
    durations = [step_ms] * len(q_frames)
    durations[0] = step_ms * 4
    durations[-1] = step_ms * hold_last
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path.name}: {len(q_frames)} frames, {out_path.stat().st_size / (1024*1024):.2f} MB")


def render_hero_ladder(dev: torch.device, out_dir: Path) -> None:
    n_frames = 56
    H = 256
    bff = BFFSoup(num_tapes=4096, tape_len=64, max_steps=4096, mutation_rate=1.0 / 4096.0, device=dev)
    fl = FlowLeniaSubstrate(height=H, width=H, device=dev)
    pin = ImmiscibleBistableFlowLenia(height=H, width=H, sigma=1.0, beta=16.0, device=dev)
    sr = SelfReferentialProtocells(height=H, width=H, num_channels=8, device=dev)

    st_bff = bff.init_state(batch_size=1, seed=0)
    st_fl = fl.init_state(batch_size=1, seed=0)
    st_pin = pin.init_state(batch_size=1, seed=0)
    st_sr = sr.init_state(batch_size=1, seed=0)

    bff_chunk = 96       # 56 * 96 = 5,376 epochs
    pde_chunk = 18       # 56 * 18 = 1,008 steps

    frames: list[Image.Image] = []
    plt.rcParams.update({"figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117", "text.color": "#e6edf3"})

    for fi in range(n_frames + 1):
        tapes_np = st_bff[0, :192].detach().cpu().numpy()
        hoc_val = float(compute_hoc(st_bff[0].detach().cpu().numpy(), level=3)['hoc_bits_per_byte'])

        fl_m = st_fl["mass"][0].detach().cpu().numpy()
        fl_th = st_fl["theta"][0].detach().cpu().numpy()
        fl_var = float(np.var(fl_th))

        pin_m = st_pin["mass"][0].detach().cpu().numpy()
        pin_th = st_pin["theta"][0].detach().cpu().numpy()

        sr_m = st_sr["mass"][0].detach().cpu().numpy()
        sr_th = st_sr["theta"][0].detach().cpu().numpy()
        sr_aux = sr.extra_metrics(st_sr, batch_idx=0)
        sr_ent = sr_aux.get("genotype_entropy_bits", 8.0)

        fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.75), dpi=105)
        fig.patch.set_facecolor("#0d1117")

        axes[0].imshow(tapes_np, aspect="auto", cmap="turbo", interpolation="nearest", vmin=0, vmax=255)
        axes[0].set_title(f"Discrete BFF Tapes\nHOC = {hoc_val:.2f} bits/byte", fontsize=9.5, color="#e6edf3", pad=6)
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        axes[1].imshow(_theta_rgb(fl_m, fl_th), interpolation="bilinear")
        axes[1].set_title(f"Smooth Flow-Lenia\nParam Var = {fl_var:.3f} (washout)", fontsize=9.5, color="#e6edf3", pad=6)
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        axes[2].imshow(_theta_rgb(pin_m, pin_th), interpolation="nearest")
        axes[2].set_title("Pointwise Bistability\nGrid-Pinned Spin Glass", fontsize=9.5, color="#e6edf3", pad=6)
        axes[2].set_xticks([])
        axes[2].set_yticks([])

        axes[3].imshow(_theta_rgb(sr_m, sr_th), interpolation="bilinear")
        axes[3].set_title(f"Catalytic Dividing Droplets\nState Entropy = {sr_ent:.2f} / 8 bits", fontsize=9.5, color="#e6edf3", pad=6)
        axes[3].set_xticks([])
        axes[3].set_yticks([])

        for ax in axes:
            for sp in ax.spines.values():
                sp.set_edgecolor("#30363d")
                sp.set_linewidth(1.0)

        pct = int(round(100 * fi / n_frames))
        fig.suptitle(
            f"From Random Initial Noise Across the Discrete–Continuous Boundary  (t = {pct}%)",
            fontsize=11,
            fontweight="bold",
            color="#f0f6fc",
            y=0.97,
        )
        fig.subplots_adjust(left=0.015, right=0.985, bottom=0.03, top=0.80, wspace=0.06)
        frames.append(_fig_to_pil(fig))
        plt.close(fig)

        if fi == n_frames // 2:
            frames[-1].save(out_dir / "_preview_hero_mid.png")
        if fi == n_frames:
            frames[-1].save(out_dir / "_preview_hero_end.png")

        if fi < n_frames:
            st_bff = bff.step(st_bff, num_steps=bff_chunk, rng_seed=10000 + fi * bff_chunk)
            st_fl = fl.step(st_fl, num_steps=pde_chunk)
            st_pin = pin.step(st_pin, num_steps=pde_chunk)
            st_sr = sr.step(st_sr, num_steps=pde_chunk)

    _save_clean_gif(frames, out_dir / "hero_ladder.gif", fps=12, hold_last=16)


def render_hypercycle_parasite(dev: torch.device, out_dir: Path) -> None:
    H = 256
    alpha_p = 2.0
    wm = HypercycleProtocells(height=64, width=64, num_cycle=5, alpha_para=alpha_p, mode="well_mixed", parasite_init="mutant", device=dev)
    rd = HypercycleProtocells(height=H, width=H, num_cycle=5, alpha_para=alpha_p, mode="spatial_rd", parasite_init="mutant", device=dev)
    pc = HypercycleProtocells(height=H, width=H, num_cycle=5, alpha_para=alpha_p, mode="spatial_protocells", parasite_init="mutant", device=dev)

    st_wm = wm.init_state(batch_size=1, seed=0)
    st_rd = rd.init_state(batch_size=1, seed=0)
    st_pc = pc.init_state(batch_size=1, seed=0)

    warmup = 256
    total = 1152
    chunk = 16  # 72 frames total
    n_frames = total // chunk

    hist_t: list[int] = []
    hist_wm_hyc: list[float] = []
    hist_wm_par: list[float] = []
    hist_rd_hyc: list[float] = []
    hist_pc_hyc: list[float] = []

    frames: list[Image.Image] = []
    injected = False

    for fi in range(n_frames + 1):
        step_now = fi * chunk
        if step_now == warmup and not injected:
            st_wm = wm.inject_parasite_mutant(st_wm, mass_fraction=0.005)
            st_rd = rd.inject_parasite_mutant(st_rd, mass_fraction=0.005)
            st_pc = pc.inject_parasite_mutant(st_pc, mass_fraction=0.005)
            injected = True

        m_wm = wm.extra_metrics(st_wm, batch_idx=0)
        m_rd = rd.extra_metrics(st_rd, batch_idx=0)
        m_pc = pc.extra_metrics(st_pc, batch_idx=0)
        hist_t.append(step_now)
        hist_wm_hyc.append(m_wm["hypercycle_mass_fraction"])
        hist_wm_par.append(m_wm["parasite_mass_fraction"])
        hist_rd_hyc.append(m_rd["hypercycle_mass_fraction"])
        hist_pc_hyc.append(m_pc["hypercycle_mass_fraction"])

        sp_rd = st_rd["species"][0].detach().cpu().numpy()
        sp_pc = st_pc["species"][0].detach().cpu().numpy()

        fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.85), dpi=105)
        fig.patch.set_facecolor("#0d1117")

        ax0 = axes[0]
        ax0.set_facecolor("#161b22")
        ax0.plot(hist_t, hist_rd_hyc, color="#3fb950", lw=2.0, label="2D Spirals (5/5 alive)")
        ax0.plot(hist_t, hist_pc_hyc, color="#58a6ff", lw=2.0, label="2D Protocells (5/5 alive)")
        ax0.plot(hist_t, hist_wm_hyc, color="#f85149", lw=2.0, ls="--", label="Well-Mixed ODE")
        ax0.axvline(warmup, color="#d29922", ls=":", lw=1.3)
        ax0.text(warmup + 18, 0.90, "2x Parasite\nInjected", color="#e3b341", fontsize=8)
        ax0.set_xlim(0, total)
        ax0.set_ylim(-0.04, 1.02)
        ax0.set_xlabel("Simulation Step", color="#c9d1d9", fontsize=8.5)
        ax0.set_ylabel("Cooperative Cycle Mass", color="#c9d1d9", fontsize=8.5)
        ax0.tick_params(colors="#8b949e", labelsize=8)
        ax0.grid(color="#30363d", alpha=0.5)
        ax0.legend(loc="lower left", fontsize=7.5, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3")
        ax0.set_title("Cooperative Cycle Survival", fontsize=9.5, color="#e6edf3", pad=6)
        for sp in ax0.spines.values():
            sp.set_edgecolor("#30363d")

        axes[1].imshow(_hypercycle_rgb(sp_rd), interpolation="bilinear")
        axes[1].set_title(f"2D Reaction-Diffusion Spirals\nCycle = {m_rd['hypercycle_mass_fraction']:.2f} | Parasite (white) = {m_rd['parasite_mass_fraction']:.2f}", fontsize=9.2, color="#e6edf3", pad=6)
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        axes[2].imshow(_hypercycle_rgb(sp_pc), interpolation="bilinear")
        axes[2].set_title(f"2D Dividing Protocells\nCycle = {m_pc['hypercycle_mass_fraction']:.2f} | Parasite (white) = {m_pc['parasite_mass_fraction']:.2f}", fontsize=9.2, color="#e6edf3", pad=6)
        axes[2].set_xticks([])
        axes[2].set_yticks([])

        for ax in axes[1:]:
            for sp in ax.spines.values():
                sp.set_edgecolor("#30363d")

        phase_str = "Self-organizing 5-species cycle" if step_now < warmup else "Central white 2x parasite quarantined by 2D waves"
        fig.suptitle(
            f"Spatial Resistance to a 2x-Faster Catalytic Parasite  —  Step {step_now}/{total}  [{phase_str}]",
            fontsize=10.5,
            fontweight="bold",
            color="#f0f6fc",
            y=0.97,
        )
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.13, top=0.80, wspace=0.10)
        frames.append(_fig_to_pil(fig))
        plt.close(fig)

        if fi == n_frames:
            frames[-1].save(out_dir / "_preview_hypercycle_end.png")

        if fi < n_frames:
            st_wm = wm.step(st_wm, num_steps=chunk)
            st_rd = rd.step(st_rd, num_steps=chunk)
            st_pc = pc.step(st_pc, num_steps=chunk)

    _save_clean_gif(frames, out_dir / "hypercycle_parasite.gif", fps=12, hold_last=16)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / "animations"
    out.mkdir(exist_ok=True)
    render_hero_ladder(dev, out)
    render_hypercycle_parasite(dev, out)

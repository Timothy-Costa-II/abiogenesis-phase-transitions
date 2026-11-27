#!/usr/bin/env python3
"""Interactive sandbox for poking the discrete and continuous substrates.

Three hands-on experiments designed to show *why* each regime behaves the way it does:

  1. `python explore.py bff`
     Evolves a random 64-byte BFF instruction soup until a self-replicator takes
     over, then runs **single-byte knockout mutagenesis** across all 64 positions
     to separate the ~6-12 load-bearing copy instructions from neutral junk bytes.

  2. `python explore.py phase --sigma 1.0 --beta 1.0 --d-coh 0.5 --catalytic`
     Runs any point in continuous parameter space (washout vs. pixel spin-glass vs.
     dividing droplets) and tests whether a single transplanted droplet outgrows
     a scrambled control of identical mass.

  3. `python explore.py parasite --alpha 2.2`
     Injects a faster short-circuit parasite (`alpha` x host catalytic rate) into
     both a well-mixed reactor and a 2D spiral/compartment grid side by side.

Add `--out my_run.gif` on `phase` or `parasite` to save an animation, or `--live`
on a desktop machine to watch a live Matplotlib window.

Authors: Gemini & Timothy Costa II
License: MIT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.metrics import compute_hoc, run_invasion_test
from src.substrates import (
    BFFSoup,
    HypercycleProtocells,
    ImmiscibleBistableFlowLenia,
    SelfReferentialProtocells,
)

BFF_OPS = {
    ord("<"): "<",
    ord(">"): ">",
    ord("{"): "{",
    ord("}"): "}",
    ord("+"): "+",
    ord("-"): "-",
    ord("."): ".",
    ord(","): ",",
    ord("["): "[",
    ord("]"): "]",
}


def _copy_fidelity(bff: BFFSoup, donor_tape: torch.Tensor, trials: int = 64) -> float:
    """Pair `donor_tape` with `trials` random partner tapes and measure exact-copy yield."""
    dev = donor_tape.device
    gen = torch.Generator(device="cpu").manual_seed(777)
    partners = torch.randint(0, 256, (trials, 64), dtype=torch.uint8, generator=gen).to(dev)
    soup = torch.empty((1, trials * 2, 64), dtype=torch.uint8, device=dev)
    soup[0, 0::2] = donor_tape.unsqueeze(0).expand(trials, 64)
    soup[0, 1::2] = partners
    # Zero background mutation during single-step assay
    old_mu = bff.mutation_rate
    bff.mutation_rate = 0.0
    try:
        after = bff.step(soup, num_steps=4, rng_seed=4242)[0]
    finally:
        bff.mutation_rate = old_mu
    # Fraction of tapes in the mini-soup that now match donor_tape on >= 56/64 bytes (above initial 50%)
    matches = (after == donor_tape.unsqueeze(0)).float().mean(dim=-1)
    copied = float((matches >= 0.875).float().mean().item())
    return max(0.0, (copied - 0.5) / 0.5)


def cmd_bff(args: argparse.Namespace, dev: torch.device) -> None:
    print(f"[BFF] Evolving {args.tapes} random 64-byte tapes (seed={args.seed}, mu={args.mu:g}) on {dev}...")
    bff = BFFSoup(num_tapes=args.tapes, tape_len=64, max_steps=4096, mutation_rate=args.mu, device=dev)
    state = bff.init_state(batch_size=1, seed=args.seed)

    for ep in range(0, args.epochs, 256):
        chunk = min(256, args.epochs - ep)
        state = bff.step(state, num_steps=chunk, rng_seed=50000 + ep)
        tapes_np = state[0].detach().cpu().numpy()
        hoc = compute_hoc(tapes_np, level=3)["hoc_bits_per_byte"]
        if (ep + chunk) % 512 == 0 or hoc > 3.5:
            print(f"  epoch {ep + chunk:4d}/{args.epochs} | HOC = {hoc:.2f} bits/byte")
        if hoc > 4.5 and ep >= 1024:
            break

    tapes_np = state[0].detach().cpu().numpy()
    vals, counts = np.unique(tapes_np, axis=0, return_counts=True)
    top_idx = int(np.argmax(counts))
    winner_np = vals[top_idx]
    share = 100.0 * float(counts[top_idx]) / len(tapes_np)
    winner_t = torch.as_tensor(winner_np, dtype=torch.uint8, device=dev)

    base_fid = _copy_fidelity(bff, winner_t)
    print(f"\nDominant tape occupies {counts[top_idx]}/{len(tapes_np)} slots ({share:.1f}%), copy score = {base_fid:.2f}")
    if base_fid < 0.05:
        print("No self-replicator emerged at this mutation rate / epoch budget (try --epochs 4096 or lower --mu).")
        return

    print("Running 64-position single-byte knockout mutagenesis (replacing each byte with NOP)...")
    essential = []
    symbols = []
    for pos in range(64):
        mut = winner_t.clone()
        # Pick a guaranteed non-instruction byte (1) different from original
        mut[pos] = 1 if int(winner_np[pos]) != 1 else 2
        fid = _copy_fidelity(bff, mut)
        drop = base_fid - fid
        is_core = drop > 0.25 * base_fid
        essential.append(is_core)
        ch = BFF_OPS.get(int(winner_np[pos]), "·")
        symbols.append(ch)

    n_ops = sum(1 for b in winner_np if int(b) in BFF_OPS)
    n_core = sum(essential)
    print(f"\nTape anatomy: {n_core}/64 load-bearing core bytes | {n_ops - n_core} neutral instruction bytes | {64 - n_ops} NOP bytes\n")
    print("  Pos 00..63: " + "".join(symbols))
    print("  Knockout  : " + "".join("^" if e else " " for e in essential))
    core_prog = "".join(s for s, e in zip(symbols, essential) if e)
    print(f"\n  Single-point essential skeleton ({n_core} bytes): {core_prog}")
    # Also check redundant copy instructions (',' / '.') that survive 1-byte deletion because multiple copies sit in series
    for op_ch in (",", "."):
        op_b = ord(op_ch)
        positions = [i for i, b in enumerate(winner_np) if int(b) == op_b]
        if len(positions) > 1 and op_ch not in core_prog:
            mut_all = winner_t.clone()
            mut_all[positions] = 1
            if _copy_fidelity(bff, mut_all) < 0.25 * base_fid:
                print(f"  Redundant copy cluster: {len(positions)}x '{op_ch}' instructions at {positions} (individually buffered, jointly essential)")
    print("  ('^' marks positions whose single-byte deletion collapses self-copying)\n")


def cmd_phase(args: argparse.Namespace, dev: torch.device) -> None:
    H = args.grid
    if args.d_coh <= 0.0 and not args.catalytic:
        print(f"[Phase] Running unsmoothed bistable Flow-Lenia (sigma={args.sigma}, beta={args.beta}, d_coh=0) on {dev}...")
        sub = ImmiscibleBistableFlowLenia(height=H, width=H, sigma=args.sigma, beta=args.beta, device=dev)
    else:
        print(
            f"[Phase] Running droplets (sigma={args.sigma}, beta={args.beta}, d_coh={args.d_coh}, "
            f"fission={args.fission}, catalytic={args.catalytic}) on {dev}..."
        )
        sub = SelfReferentialProtocells(
            height=H,
            width=H,
            num_channels=8,
            sigma=args.sigma,
            beta=args.beta,
            gamma_fiss=args.fission,
            d_coh=args.d_coh,
            use_self_ref=args.catalytic,
            device=dev,
        )

    st = sub.init_state(batch_size=1, seed=args.seed)
    frames = []
    chunk = max(1, args.steps // 36)
    cur = 0
    while cur < args.steps:
        step_n = min(chunk, args.steps - cur)
        st = sub.step(st, num_steps=step_n)
        cur += step_n
        if args.out:
            frames.append((cur, st["mass"][0].detach().cpu().numpy(), st["theta"][0].detach().cpu().numpy()))

    aux = sub.extra_metrics(st, batch_idx=0)
    inv = run_invasion_test(sub, st, invasion_steps=max(64, args.steps // 4), seed=args.seed, donor_batch_idx=0)
    print("\nFinal state summary:")
    for k in sorted(aux):
        print(f"  {k:28s}: {aux[k]:.4f}")
    print(f"  {'seeded_invasion_excess':28s}: {inv['invasion_excess_net']:+.4f} (donor vs unseeded/scrambled noise)")

    if args.out and frames:
        from PIL import Image
        from scripts.render_animations import _save_clean_gif, _theta_rgb

        pil_frames = []
        for _, m, th in frames:
            rgb = (np.clip(_theta_rgb(m, th), 0.0, 1.0) * 255).astype(np.uint8)
            pil_frames.append(Image.fromarray(rgb).resize((384, 384), Image.Resampling.NEAREST))
        _save_clean_gif(pil_frames, Path(args.out), fps=12)


def cmd_parasite(args: argparse.Namespace, dev: torch.device) -> None:
    H = args.grid
    print(f"[Parasite] Comparing 5-species hypercycle under {args.alpha:g}x faster parasite (H={H}, dev={dev})...")
    for mode in ("well_mixed", "spatial_rd", "spatial_protocells"):
        sub = HypercycleProtocells(
            height=64 if mode == "well_mixed" else H,
            width=64 if mode == "well_mixed" else H,
            num_cycle=5,
            alpha_para=args.alpha,
            mode=mode,
            parasite_init="mutant",
            device=dev,
        )
        st = sub.init_state(batch_size=1, seed=args.seed)
        st = sub.step(st, num_steps=args.warmup)
        st = sub.inject_parasite_mutant(st, mass_fraction=0.005)
        st = sub.step(st, num_steps=args.steps)
        m = sub.extra_metrics(st, batch_idx=0)
        alive = int(round(m["hypercycle_species_alive"]))
        verdict = "SURVIVED" if alive == 5 and m["hypercycle_mass_fraction"] > 0.2 else "COLLAPSED"
        print(
            f"  {mode:20s} -> {verdict:9s} | cycle_mass={m['hypercycle_mass_fraction']:.3f} | "
            f"parasite_mass={m['parasite_mass_fraction']:.3f} | species_alive={alive}/5"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive sandbox for discrete & continuous self-replication.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    subp = p.add_subparsers(dest="cmd", required=True)

    p_bff = subp.add_parser("bff", help="Evolve random BFF tapes and run single-byte knockout mutagenesis.")
    p_bff.add_argument("--tapes", type=int, default=2048)
    p_bff.add_argument("--epochs", type=int, default=3072)
    p_bff.add_argument("--mu", type=float, default=1.0 / 4096.0)
    p_bff.add_argument("--seed", type=int, default=0)

    p_ph = subp.add_parser("phase", help="Explore continuous droplet phase space & single-droplet invasion.")
    p_ph.add_argument("--grid", type=int, default=256)
    p_ph.add_argument("--steps", type=int, default=512)
    p_ph.add_argument("--sigma", type=float, default=1.0, help="Surface immiscibility (0 = smooth washout).")
    p_ph.add_argument("--beta", type=float, default=1.0, help="State quantization strength.")
    p_ph.add_argument("--d-coh", type=float, default=0.5, help="Intra-droplet smoothing (0 = pixel spin glass).")
    p_ph.add_argument("--fission", type=float, default=1.0, help="Rayleigh droplet division strength.")
    p_ph.add_argument("--catalytic", action="store_true", help="Enable quenched random catalytic chemistry J_abc.")
    p_ph.add_argument("--seed", type=int, default=0)
    p_ph.add_argument("--out", type=str, default="", help="Optional .gif path to save rollout.")

    p_pa = subp.add_parser("parasite", help="Test spatial hypercycle resistance against a faster parasite.")
    p_pa.add_argument("--alpha", type=float, default=2.0, help="Parasite catalytic rate multiplier (>1 beats host).")
    p_pa.add_argument("--grid", type=int, default=192)
    p_pa.add_argument("--warmup", type=int, default=192)
    p_pa.add_argument("--steps", type=int, default=640)
    p_pa.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    dev = torch.device(args.device)
    if args.cmd == "bff":
        cmd_bff(args, dev)
    elif args.cmd == "phase":
        cmd_phase(args, dev)
    elif args.cmd == "parasite":
        cmd_parasite(args, dev)


if __name__ == "__main__":
    main()

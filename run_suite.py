#!/usr/bin/env python3
"""Batched PyTorch/CUDA benchmark runner for Rungs 0-6.

Discrete-to-Continuous Self-Replication and Spatial Hypercycle Benchmarks.

Authors: Gemini & Timothy Costa II
License: MIT
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from src.metrics import compute_telemetry, run_invasion_test
from src.substrates import (
    BFFSoup,
    CahnHilliardSubstrate,
    FlowLeniaSubstrate,
    GrayScottSubstrate,
    HypercycleProtocells,
    ImmiscibleBistableFlowLenia,
    SelfReferentialProtocells,
    TemplateDropletDivision,
)


SIGMA_GRID = [0.0, 0.5, 1.0, 2.0]
BETA_GRID = [0.0, 2.0, 8.0, 32.0]
LAMBDA_GRID = [0.0, 0.5, 1.0, 2.0]
HYPERCYCLE_ALPHA_GRID = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0]
EIGEN_MUT_GRID = [
    0.0,
    2.0**-15,
    2.0**-13,
    2.0**-12,
    2.0**-11,
    2.0**-10,
    2.0**-9,
    2.0**-8,
    2.0**-6,
    2.0**-5,
    2.0**-4,
    2.0**-3,
]


def _init_batched_seeds(substrate: Any, seeds: Sequence[int]) -> Any:
    """Initialize each seed independently and stack into a single batched state."""
    singles = [substrate.init_state(batch_size=1, seed=int(s)) for s in seeds]
    return substrate.stack_states(singles)


def _aggregate_seed_metrics(seed_dicts: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean and std across seeds for every scalar key."""
    if not seed_dicts:
        return {}
    keys = sorted(seed_dicts[0].keys())
    agg: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(d[k]) for d in seed_dicts], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return agg


def _downsample_for_snapshot(arr: np.ndarray, max_dim: int = 256) -> np.ndarray:
    """Downsample 2D spatial arrays `(C, H, W)` to `<= max_dim` for compact saving."""
    if arr.ndim == 3 and (arr.shape[1] > max_dim or arr.shape[2] > max_dim):
        stride_y = max(1, arr.shape[1] // max_dim)
        stride_x = max(1, arr.shape[2] // max_dim)
        return np.ascontiguousarray(arr[:, ::stride_y, ::stride_x])
    return np.ascontiguousarray(arr)


def _save_snapshot(
    snap_dir: Path,
    name: str,
    substrate: Any,
    state: Any,
    batch_idx: int = 0,
) -> str:
    snap_dir.mkdir(parents=True, exist_ok=True)
    path = snap_dir / f"{name}.npz"
    if isinstance(state, dict):
        payload = {}
        for k, v in state.items():
            arr = v[batch_idx].detach().cpu().numpy().astype(np.float32)
            payload[k] = _downsample_for_snapshot(arr).astype(np.float16)
        np.savez_compressed(path, **payload)
    else:
        arr = state[batch_idx].detach().cpu().numpy()
        if substrate.is_tape_soup:
            # Save first 256 tapes for visual raster inspection.
            np.savez_compressed(path, tapes=arr[:256].astype(np.uint8))
        else:
            np.savez_compressed(
                path, field=_downsample_for_snapshot(arr.astype(np.float32)).astype(np.float16)
            )
    return path.name


def run_single_condition(
    substrate: Any,
    seeds: Sequence[int],
    total_steps: int,
    log_every: int,
    invasion_steps: int,
    patch_size: int,
    zstd_level: int,
    invasion_replicates: int = 1,
    snapshot_dir: Path | None = None,
    snapshot_name: str | None = None,
    label: str = "",
) -> Dict[str, Any]:
    """Run one experimental condition batched across all seeds with telemetry & invasion test."""
    t0 = time.perf_counter()
    state = _init_batched_seeds(substrate, seeds)
    n_seeds = len(seeds)

    trajectory: List[Dict[str, Any]] = []

    def _record(step_num: int) -> None:
        per_seed = []
        for bi, seed in enumerate(seeds):
            q = substrate.quantize_for_telemetry(state, batch_idx=bi)
            raw = substrate.raw_for_telemetry(state, batch_idx=bi)
            tel = compute_telemetry(
                raw_state=raw,
                quantized_state=q,
                is_tape_soup=substrate.is_tape_soup,
                patch_size=patch_size,
                level=zstd_level,
            )
            aux = substrate.extra_metrics(state, batch_idx=bi)
            merged = {**tel, **aux}
            per_seed.append(merged)
        trajectory.append(
            {
                "step": int(step_num),
                "per_seed": per_seed,
                "summary": _aggregate_seed_metrics(per_seed),
            }
        )

    _record(0)
    cur_step = 0
    while cur_step < total_steps:
        chunk = min(log_every, total_steps - cur_step)
        if isinstance(substrate, BFFSoup):
            state = substrate.step(state, num_steps=chunk, rng_seed=100000 + cur_step)
        else:
            state = substrate.step(state, num_steps=chunk)
        cur_step += chunk
        _record(cur_step)

    # Zero-selection Autocatalytic Invasion Test for every seed's late soup.
    invasion_per_seed = []
    for bi, seed in enumerate(seeds):
        inv = run_invasion_test(
            substrate=substrate,
            late_state=state,
            invasion_steps=invasion_steps,
            seed=int(seed),
            donor_batch_idx=bi,
            num_replicates=invasion_replicates,
        )
        invasion_per_seed.append(inv)

    snap_file = None
    if snapshot_dir is not None and snapshot_name is not None:
        snap_file = _save_snapshot(snapshot_dir, snapshot_name, substrate, state, batch_idx=0)

    elapsed = time.perf_counter() - t0
    final_summary = trajectory[-1]["summary"]
    inv_summary = _aggregate_seed_metrics(invasion_per_seed)
    if label:
        hoc_m = final_summary["hoc_bits_per_byte"]["mean"]
        kp_m = final_summary["k_patch_active"]["mean"]
        inv_net = inv_summary["invasion_excess_net"]["mean"]
        print(
            f"[{label}] done in {elapsed:.1f}s | "
            f"HOC={hoc_m:.3f} b/B | K_patch={kp_m:.3f} b/B | "
            f"InvExcess={inv_net:.2f}",
            flush=True,
        )

    return {
        "seeds": [int(s) for s in seeds],
        "total_steps": int(total_steps),
        "invasion_steps": int(invasion_steps),
        "runtime_seconds": float(elapsed),
        "trajectory": trajectory,
        "final_summary": final_summary,
        "invasion_per_seed": invasion_per_seed,
        "invasion_summary": inv_summary,
        "snapshot_file": snap_file,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 5-rung spontaneous abiogenesis experimental suite."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results",
        help="Output directory for JSON telemetry and snapshots.",
    )
    parser.add_argument(
        "--rungs",
        nargs="+",
        default=["0", "0_eigen", "1a", "1b", "2", "3", "4", "5", "5_k16", "6"],
        choices=["0", "0_eigen", "1a", "1b", "2", "3", "4", "5", "5_k16", "6"],
        help="Which rungs to execute.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "quick"],
        help="'full' = publication scale (512x512, 8192 tapes); 'quick' = fast verification.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--bff-tapes", type=int, default=None)
    parser.add_argument("--bff-epochs", type=int, default=None)
    parser.add_argument("--bff-max-steps", type=int, default=None)
    parser.add_argument("--pde-steps", type=int, default=None)
    parser.add_argument("--rung3-steps", type=int, default=None)
    parser.add_argument("--zstd-level", type=int, default=19)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    out_dir = Path(args.out)
    snap_dir = out_dir / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "quick":
        grid_size = args.grid_size or 64
        bff_tapes = args.bff_tapes or 256
        bff_epochs = args.bff_epochs or 32
        bff_max_steps = args.bff_max_steps or 512
        pde_steps = args.pde_steps or 128
        rung3_steps = args.rung3_steps or 64
        log_every_bff = 8
        log_every_pde = 32
        inv_steps_bff = 16
        inv_steps_pde = 64
        patch_size = 8
    else:
        grid_size = args.grid_size or 512
        bff_tapes = args.bff_tapes or 8192
        bff_epochs = args.bff_epochs or 8192
        bff_max_steps = args.bff_max_steps or 4096
        pde_steps = args.pde_steps or 1024
        rung3_steps = args.rung3_steps or 512
        log_every_bff = 256
        log_every_pde = 64
        inv_steps_bff = 128
        inv_steps_pde = 256
        patch_size = 16

    seeds = list(args.seeds)
    meta = {
        "project": "Emergence Without Selection: Testing Spontaneous Abiogenesis Across the Discrete-Continuous Boundary",
        "authors": "Timothy Costa II",
        "license": "MIT",
        "mode": args.mode,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "grid_size": grid_size,
        "bff_tapes": bff_tapes,
        "bff_epochs": bff_epochs,
        "bff_max_steps": bff_max_steps,
        "pde_steps": pde_steps,
        "rung3_steps": rung3_steps,
        "seeds": seeds,
        "zstd_level": args.zstd_level,
    }
    print(f"Running suite ({args.mode}) on {meta['cuda_device_name']} | rungs={args.rungs}", flush=True)

    summary_index: Dict[str, Any] = {"meta": meta, "rungs": {}}

    def _save_json(filename: str, payload: Dict[str, Any]) -> None:
        with open(out_dir / filename, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if "0" in args.rungs:
        sub = BFFSoup(
            num_tapes=bff_tapes,
            tape_len=64,
            max_steps=bff_max_steps,
            mutation_rate=1.0 / 4096.0,
            device=device,
        )
        res = run_single_condition(
            substrate=sub,
            seeds=seeds,
            total_steps=bff_epochs,
            log_every=log_every_bff,
            invasion_steps=inv_steps_bff,
            patch_size=64,
            zstd_level=args.zstd_level,
            invasion_replicates=4 if args.mode == "full" else 1,
            snapshot_dir=snap_dir,
            snapshot_name="rung0_bff",
            label="Rung 0: BFF Positive Control",
        )
        payload = {"meta": meta, "rung": "0", "name": "BFFSoup", "result": res}
        _save_json("rung0_bff.json", payload)
        summary_index["rungs"]["0"] = {
            "final_summary": res["final_summary"],
            "invasion_summary": res["invasion_summary"],
            "runtime_seconds": res["runtime_seconds"],
        }

    if "0_eigen" in args.rungs:
        eigen_epochs = 6144 if args.mode == "full" else 32
        eigen_rows: List[Dict[str, Any]] = []
        for mu in EIGEN_MUT_GRID:
            t0_e = time.perf_counter()
            sub = BFFSoup(
                num_tapes=bff_tapes,
                tape_len=64,
                max_steps=bff_max_steps,
                mutation_rate=mu,
                device=device,
            )
            st = _init_batched_seeds(sub, seeds)
            st = sub.step(st, num_steps=eigen_epochs, rng_seed=100000)
            per_seed = []
            for bi, _ in enumerate(seeds):
                q = sub.quantize_for_telemetry(st, batch_idx=bi)
                raw = sub.raw_for_telemetry(st, batch_idx=bi)
                tel = compute_telemetry(
                    raw_state=raw,
                    quantized_state=q,
                    is_tape_soup=True,
                    patch_size=64,
                    level=args.zstd_level,
                )
                aux = sub.extra_metrics(st, batch_idx=bi)
                per_seed.append({**tel, **aux})
            agg = _aggregate_seed_metrics(per_seed)
            emerged_frac = float(np.mean([1.0 if ps["hoc_bits_per_byte"] > 2.0 else 0.0 for ps in per_seed]))
            elapsed_e = time.perf_counter() - t0_e
            print(
                f"[Rung 0 Eigen mu={mu:.6f}] {elapsed_e:.1f}s | emerged={emerged_frac:.2f} | "
                f"HOC={agg['hoc_bits_per_byte']['mean']:.3f} | K_p={agg['k_patch_active']['mean']:.3f} | "
                f"uniq={agg['unique_tape_fraction']['mean']:.3f}",
                flush=True,
            )
            eigen_rows.append(
                {
                    "mutation_rate": mu,
                    "epochs": eigen_epochs,
                    "emerged_fraction": emerged_frac,
                    "per_seed": per_seed,
                    "summary": agg,
                    "runtime_seconds": elapsed_e,
                }
            )
        payload = {"meta": meta, "rung": "0_eigen", "name": "BFFSoup_EigenThreshold", "points": eigen_rows}
        _save_json("rung0_eigen_threshold.json", payload)
        summary_index["rungs"]["0_eigen"] = [
            {
                "mutation_rate": r["mutation_rate"],
                "emerged_fraction": r["emerged_fraction"],
                "hoc_mean": r["summary"]["hoc_bits_per_byte"]["mean"],
                "hoc_std": r["summary"]["hoc_bits_per_byte"]["std"],
                "k_patch_mean": r["summary"]["k_patch_active"]["mean"],
                "unique_tape_fraction": r["summary"]["unique_tape_fraction"]["mean"],
            }
            for r in eigen_rows
        ]

    if "1a" in args.rungs:
        sub = GrayScottSubstrate(height=grid_size, width=grid_size, device=device)
        gs_steps = pde_steps * 4
        res = run_single_condition(
            substrate=sub,
            seeds=seeds,
            total_steps=gs_steps,
            log_every=log_every_pde * 4,
            invasion_steps=inv_steps_pde * 4,
            patch_size=patch_size,
            zstd_level=args.zstd_level,
            snapshot_dir=snap_dir,
            snapshot_name="rung1a_gray_scott",
            label="Rung 1a: Gray-Scott Negative Control",
        )
        payload = {"meta": meta, "rung": "1a", "name": "GrayScottSubstrate", "result": res}
        _save_json("rung1a_gray_scott.json", payload)
        summary_index["rungs"]["1a"] = {
            "final_summary": res["final_summary"],
            "invasion_summary": res["invasion_summary"],
            "runtime_seconds": res["runtime_seconds"],
        }

    if "1b" in args.rungs:
        sub = CahnHilliardSubstrate(height=grid_size, width=grid_size, device=device)
        res = run_single_condition(
            substrate=sub,
            seeds=seeds,
            total_steps=pde_steps,
            log_every=log_every_pde,
            invasion_steps=inv_steps_pde,
            patch_size=patch_size,
            zstd_level=args.zstd_level,
            snapshot_dir=snap_dir,
            snapshot_name="rung1b_cahn_hilliard",
            label="Rung 1b: Cahn-Hilliard Negative Control",
        )
        payload = {"meta": meta, "rung": "1b", "name": "CahnHilliardSubstrate", "result": res}
        _save_json("rung1b_cahn_hilliard.json", payload)
        summary_index["rungs"]["1b"] = {
            "final_summary": res["final_summary"],
            "invasion_summary": res["invasion_summary"],
            "runtime_seconds": res["runtime_seconds"],
        }

    if "2" in args.rungs:
        sub = FlowLeniaSubstrate(height=grid_size, width=grid_size, device=device)
        res = run_single_condition(
            substrate=sub,
            seeds=seeds,
            total_steps=pde_steps,
            log_every=log_every_pde,
            invasion_steps=inv_steps_pde,
            patch_size=patch_size,
            zstd_level=args.zstd_level,
            snapshot_dir=snap_dir,
            snapshot_name="rung2_flow_lenia",
            label="Rung 2: Pure Flow-Lenia (sigma=0, beta=0)",
        )
        payload = {"meta": meta, "rung": "2", "name": "FlowLeniaSubstrate", "result": res}
        _save_json("rung2_flow_lenia.json", payload)
        summary_index["rungs"]["2"] = {
            "final_summary": res["final_summary"],
            "invasion_summary": res["invasion_summary"],
            "runtime_seconds": res["runtime_seconds"],
        }

    if "3" in args.rungs:
        grid_results: List[Dict[str, Any]] = []
        for sigma in SIGMA_GRID:
            for beta in BETA_GRID:
                sub = ImmiscibleBistableFlowLenia(
                    height=grid_size,
                    width=grid_size,
                    sigma=sigma,
                    beta=beta,
                    device=device,
                )
                snap_name = (
                    f"rung3_s{sigma}_b{int(beta)}"
                    if (sigma in (0.0, 1.0, 2.0) and beta in (0.0, 8.0, 32.0))
                    else None
                )
                res = run_single_condition(
                    substrate=sub,
                    seeds=seeds,
                    total_steps=rung3_steps,
                    log_every=log_every_pde,
                    invasion_steps=inv_steps_pde,
                    patch_size=patch_size,
                    zstd_level=args.zstd_level,
                    snapshot_dir=snap_dir if snap_name else None,
                    snapshot_name=snap_name,
                    label=f"Rung 3: sigma={sigma}, beta={beta}",
                )
                grid_results.append({"sigma": sigma, "beta": beta, "result": res})
        payload = {
            "meta": meta,
            "rung": "3",
            "name": "ImmiscibleBistableFlowLenia_4x4",
            "sigma_grid": SIGMA_GRID,
            "beta_grid": BETA_GRID,
            "cells": grid_results,
        }
        _save_json("rung3_phase_diagram.json", payload)
        summary_index["rungs"]["3"] = [
            {
                "sigma": c["sigma"],
                "beta": c["beta"],
                "final_summary": c["result"]["final_summary"],
                "invasion_summary": c["result"]["invasion_summary"],
                "runtime_seconds": c["result"]["runtime_seconds"],
            }
            for c in grid_results
        ]

    if "4" in args.rungs:
        # Coarse powers-of-2 sweep over cross-boundary template alignment + causal ablations
        # (including Rayleigh no-fission, blending-washout no-membrane/bistability, and
        # Peierls-Nabarro pixel-pinned spin-glass ablation).
        conditions = [
            {"tag": "lambda0_no_align", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 0.0, "d_coh": 0.5},
            {"tag": "lambda0.5", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 0.5, "d_coh": 0.5},
            {"tag": "lambda1.0", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 1.0, "d_coh": 0.5},
            {"tag": "lambda2.0", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 2.0, "d_coh": 0.5},
            {"tag": "ablation_no_fission", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 0.0, "lambda_align": 1.0, "d_coh": 0.5},
            {"tag": "ablation_no_mem_bistab", "sigma": 0.0, "beta": 0.0, "gamma_fiss": 1.0, "lambda_align": 1.0, "d_coh": 0.0},
            {"tag": "ablation_pinned_spinglass", "sigma": 1.0, "beta": 32.0, "gamma_fiss": 1.0, "lambda_align": 1.0, "d_coh": 0.0},
        ]
        r4_results: List[Dict[str, Any]] = []
        for cfg in conditions:
            sub = TemplateDropletDivision(
                height=grid_size,
                width=grid_size,
                sigma=cfg["sigma"],
                beta=cfg["beta"],
                gamma_fiss=cfg["gamma_fiss"],
                lambda_align=cfg["lambda_align"],
                d_coh=cfg["d_coh"],
                device=device,
            )
            res = run_single_condition(
                substrate=sub,
                seeds=seeds,
                total_steps=pde_steps,
                log_every=log_every_pde,
                invasion_steps=inv_steps_pde,
                patch_size=patch_size,
                zstd_level=args.zstd_level,
                snapshot_dir=snap_dir,
                snapshot_name=f"rung4_{cfg['tag']}",
                label=f"Rung 4 ({cfg['tag']})",
            )
            r4_results.append({**cfg, "result": res})
        payload = {
            "meta": meta,
            "rung": "4",
            "name": "TemplateDropletDivision",
            "conditions": r4_results,
        }
        _save_json("rung4_droplet_division.json", payload)
        summary_index["rungs"]["4"] = [
            {
                "tag": c["tag"],
                "sigma": c["sigma"],
                "beta": c["beta"],
                "gamma_fiss": c["gamma_fiss"],
                "lambda_align": c["lambda_align"],
                "final_summary": c["result"]["final_summary"],
                "invasion_summary": c["result"]["invasion_summary"],
                "runtime_seconds": c["result"]["runtime_seconds"],
            }
            for c in r4_results
        ]

    if "5" in args.rungs:
        r5_conditions = [
            {"tag": "rung5_full", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 1.0, "d_coh": 0.5, "use_self_ref": True},
            {"tag": "rung5_no_align", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 0.0, "d_coh": 0.5, "use_self_ref": True},
            {"tag": "rung5_no_fission", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 0.0, "lambda_align": 1.0, "d_coh": 0.5, "use_self_ref": True},
            {"tag": "rung5_blending_washout", "sigma": 0.0, "beta": 0.0, "gamma_fiss": 1.0, "lambda_align": 1.0, "d_coh": 0.0, "use_self_ref": True},
            {"tag": "rung5_passive_neutral", "sigma": 1.0, "beta": 1.0, "gamma_fiss": 1.0, "lambda_align": 1.0, "d_coh": 0.5, "use_self_ref": False},
        ]
        r5_results: List[Dict[str, Any]] = []
        for cfg in r5_conditions:
            sub = SelfReferentialProtocells(
                height=grid_size,
                width=grid_size,
                num_channels=8,
                sigma=cfg["sigma"],
                beta=cfg["beta"],
                gamma_fiss=cfg["gamma_fiss"],
                lambda_align=cfg["lambda_align"],
                d_coh=cfg["d_coh"],
                use_self_ref=cfg["use_self_ref"],
                device=device,
            )
            res = run_single_condition(
                substrate=sub,
                seeds=seeds,
                total_steps=pde_steps,
                log_every=log_every_pde,
                invasion_steps=inv_steps_pde,
                patch_size=patch_size,
                zstd_level=args.zstd_level,
                snapshot_dir=snap_dir,
                snapshot_name=cfg["tag"],
                label=f"Rung 5 ({cfg['tag']})",
            )
            r5_results.append({**cfg, "result": res})
        payload = {
            "meta": meta,
            "rung": "5",
            "name": "SelfReferentialProtocells",
            "conditions": r5_results,
        }
        _save_json("rung5_self_referential.json", payload)
        summary_index["rungs"]["5"] = [
            {
                "tag": c["tag"],
                "use_self_ref": c["use_self_ref"],
                "sigma": c["sigma"],
                "beta": c["beta"],
                "gamma_fiss": c["gamma_fiss"],
                "lambda_align": c["lambda_align"],
                "d_coh": c["d_coh"],
                "final_summary": c["result"]["final_summary"],
                "invasion_summary": c["result"]["invasion_summary"],
                "runtime_seconds": c["result"]["runtime_seconds"],
            }
            for c in r5_results
        ]

    if "5_k16" in args.rungs:
        # Combinatorial coverage scaling test: K=16 (2^16 = 65,536 genotypes >> spatial droplet count)
        # testing whether sparse combinatorial coverage converts deterministic convergence into
        # large historical-contingency Autocatalytic Invasion excess vs control & scrambled!
        k16_steps = pde_steps if args.mode == "full" else 64
        k16_inv_steps = inv_steps_pde if args.mode == "full" else 32
        k16_conditions = [
            {"tag": "k16_full", "use_self_ref": True, "sigma": 1.0, "beta": 1.0, "d_coh": 0.5, "lambda_align": 1.0},
            {"tag": "k16_passive_neutral", "use_self_ref": False, "sigma": 1.0, "beta": 1.0, "d_coh": 0.5, "lambda_align": 1.0},
        ]
        k16_results: List[Dict[str, Any]] = []
        for cfg in k16_conditions:
            sub = SelfReferentialProtocells(
                height=grid_size,
                width=grid_size,
                num_channels=16,
                sigma=cfg["sigma"],
                beta=cfg["beta"],
                gamma_fiss=1.0,
                lambda_align=cfg["lambda_align"],
                d_coh=cfg["d_coh"],
                use_self_ref=cfg["use_self_ref"],
                device=device,
            )
            res = run_single_condition(
                substrate=sub,
                seeds=seeds,
                total_steps=k16_steps,
                log_every=log_every_pde * 2,
                invasion_steps=k16_inv_steps,
                patch_size=patch_size,
                zstd_level=args.zstd_level,
                snapshot_dir=snap_dir,
                snapshot_name=f"rung5_{cfg['tag']}",
                label=f"Rung 5 K=16 ({cfg['tag']})",
            )
            k16_results.append({**cfg, "num_channels": 16, "result": res})
        payload = {
            "meta": meta,
            "rung": "5_k16",
            "name": "SelfReferentialProtocells_K16",
            "conditions": k16_results,
        }
        _save_json("rung5_k16_scaling.json", payload)
        summary_index["rungs"]["5_k16"] = [
            {
                "tag": c["tag"],
                "use_self_ref": c["use_self_ref"],
                "final_summary": c["result"]["final_summary"],
                "invasion_summary": c["result"]["invasion_summary"],
                "runtime_seconds": c["result"]["runtime_seconds"],
            }
            for c in k16_results
        ]

    if "6" in args.rungs:
        # Exact Boerlijst & Hogeweg (1991) parasite-challenge protocol:
        # 1. Self-organize 5-species hypercycle from uniform noise for `warmup_steps`.
        # 2. Introduce strictly mass-conserving 0.5% Spiegelman parasite mutant P
        #    (uniform in well_mixed; localized central patch in 2D spatial modes).
        # 3. Evolve for `post_steps` and measure hypercycle survival vs collapse!
        warmup_steps = 256 if args.mode == "full" else 32
        post_steps = 1024 if args.mode == "full" else 64
        r6_log = 128 if args.mode == "full" else 32
        r6_rows: List[Dict[str, Any]] = []
        for mode_name in ["well_mixed", "spatial_rd", "spatial_protocells"]:
            for alpha_p in HYPERCYCLE_ALPHA_GRID:
                t0_r6 = time.perf_counter()
                sub = HypercycleProtocells(
                    height=grid_size,
                    width=grid_size,
                    num_cycle=5,
                    alpha_para=alpha_p,
                    mode=mode_name,
                    parasite_init="mutant",
                    device=device,
                )
                state = _init_batched_seeds(sub, seeds)
                traj = []

                def _log_r6(step_num: int) -> None:
                    per_seed = []
                    for bi in range(len(seeds)):
                        q = sub.quantize_for_telemetry(state, batch_idx=bi)
                        raw = sub.raw_for_telemetry(state, batch_idx=bi)
                        tel = compute_telemetry(
                            raw_state=raw,
                            quantized_state=q,
                            is_tape_soup=False,
                            patch_size=patch_size,
                            level=args.zstd_level,
                        )
                        aux = sub.extra_metrics(state, batch_idx=bi)
                        per_seed.append({**tel, **aux})
                    traj.append({"step": int(step_num), "per_seed": per_seed, "summary": _aggregate_seed_metrics(per_seed)})

                _log_r6(0)
                state = sub.step(state, num_steps=warmup_steps)
                state = sub.inject_parasite_mutant(state, mass_fraction=0.005)
                _log_r6(warmup_steps)

                cur = warmup_steps
                target_end = warmup_steps + post_steps
                while cur < target_end:
                    chunk = min(r6_log, target_end - cur)
                    state = sub.step(state, num_steps=chunk)
                    cur += chunk
                    _log_r6(cur)

                save_snap = mode_name != "well_mixed" and alpha_p in (0.0, 2.0, 3.0)
                snap_file = None
                if save_snap:
                    snap_file = _save_snapshot(snap_dir, f"rung6_{mode_name}_a{alpha_p:g}", sub, state, batch_idx=0)
                elapsed_r6 = time.perf_counter() - t0_r6
                fs = traj[-1]["summary"]
                print(
                    f"[Rung 6 ({mode_name}, alpha={alpha_p:g})] done in {elapsed_r6:.1f}s | "
                    f"Hyc={fs['hypercycle_mass_fraction']['mean']:.3f} | "
                    f"Para={fs['parasite_mass_fraction']['mean']:.3f} | "
                    f"Alive={fs['hypercycle_species_alive']['mean']:.2f}/5 | "
                    f"HOC={fs['hoc_bits_per_byte']['mean']:.3f}",
                    flush=True,
                )
                r6_rows.append(
                    {
                        "mode": mode_name,
                        "alpha_para": alpha_p,
                        "warmup_steps": warmup_steps,
                        "post_steps": post_steps,
                        "result": {
                            "seeds": [int(s) for s in seeds],
                            "total_steps": int(target_end),
                            "runtime_seconds": float(elapsed_r6),
                            "trajectory": traj,
                            "final_summary": fs,
                            "snapshot_file": snap_file,
                        },
                    }
                )
        payload = {
            "meta": meta,
            "rung": "6",
            "name": "HypercycleProtocells",
            "alpha_grid": HYPERCYCLE_ALPHA_GRID,
            "modes": ["well_mixed", "spatial_rd", "spatial_protocells"],
            "conditions": r6_rows,
        }
        _save_json("rung6_hypercycles.json", payload)
        summary_index["rungs"]["6"] = [
            {
                "mode": c["mode"],
                "alpha_para": c["alpha_para"],
                "final_summary": c["result"]["final_summary"],
                "runtime_seconds": c["result"]["runtime_seconds"],
            }
            for c in r6_rows
        ]

    _save_json("summary.json", summary_index)
    print(f"All requested rungs finished. Results written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

"""Fast CPU unit tests (< 2s, 16x16 grids) for all 5 experimental rungs."""

from __future__ import annotations

import torch

from src.metrics import run_invasion_test
from src.substrates import (
    BFFSoup,
    CahnHilliardSubstrate,
    FlowLeniaSubstrate,
    GrayScottSubstrate,
    HypercycleProtocells,
    ImmiscibleBistableFlowLenia,
    SelfReferentialProtocells,
    TemplateDropletDivision,
    _flory_huggins_force,
    _make_gaussian_kernel_fft,
    _sample_quenched_bilinear_chemistry,
)


def _encode_program(prog: str, length: int = 32, fill: int = 1) -> torch.Tensor:
    arr = torch.full((length,), fill, dtype=torch.uint8)
    for i, ch in enumerate(prog):
        arr[i] = ord(ch)
    return arr


# ---------------------------------------------------------------------------
# Rung 0: BFF Op Semantics & Quine Replication Tests
# ---------------------------------------------------------------------------


def test_bff_opcodes_arithmetic_heads_copy_and_aliasing() -> None:
    soup = BFFSoup(num_tapes=4, tape_len=16, max_steps=128, mutation_rate=0.0, device="cpu")

    # Test 1: `+`, `-`, `>`, `<`, `{`, `}`, `.`, `,`
    # Program starts with head0=0, head1=16.
    # Tape[0..6] = "+>.}>,-" ->
    #   ip=0 '+': tape[0] = ord('+') + 1 = 44
    #   ip=1 '>': head0 = 1 (tape[1] = ord('>') = 62)
    #   ip=2 '.': tape[16] = tape[1] = 62
    #   ip=3 '}': head1 = 17
    #   ip=4 '>': head0 = 2
    #   ip=5 ',': tape[2] = tape[17] (which we set to 99)
    #   ip=6 '-': tape[2] = 98
    a = _encode_program("+>.}>,-", length=16, fill=65)
    b = torch.full((16,), 65, dtype=torch.uint8)
    b[1] = 99  # index 17 in pair
    pair = torch.cat([a, b], dim=0)[None, :]
    out = soup.execute_pairs(pair, max_steps=64)[0]

    assert int(out[0].item()) == (ord("+") + 1) & 0xFF
    assert int(out[1].item()) == ord(">")  # verifying '>' did NOT clobber tape[1]
    assert int(out[16].item()) == ord(">")  # '.' copied tape[1] -> tape[16]
    assert int(out[2].item()) == 98         # ',' copied 99 then '-' decremented to 98

    # Test 2: head0 == head1 aliasing check and uint8 wrap-around (`0 - 1 -> 255`, `255 + 1 -> 0`)
    # 16 '{' ops move head1 from 16 -> 0 (now head0 == head1 == 0), then '+' increments tape[0].
    a_alias = torch.full((16,), ord("{"), dtype=torch.uint8)
    b_alias = torch.full((16,), 65, dtype=torch.uint8)
    b_alias[0] = ord("+")
    out_alias = soup.execute_pairs(torch.cat([a_alias, b_alias])[None, :], max_steps=64)[0]
    assert int(out_alias[0].item()) == ord("{") + 1

    # uint8 underflow/overflow wrap: '>' moves head0 to 1 (value 0), '-' -> 255, '+' -> 0.
    a_wrap = torch.full((16,), 65, dtype=torch.uint8)
    a_wrap[0] = ord(">")
    a_wrap[1] = 0
    a_wrap[2] = ord("-")
    out_under = soup.execute_pairs(torch.cat([a_wrap, b_alias])[None, :], max_steps=8)[0]
    assert int(out_under[1].item()) == 255

    a_wrap[3] = ord("+")
    out_over = soup.execute_pairs(torch.cat([a_wrap, b_alias])[None, :], max_steps=8)[0]
    assert int(out_over[1].item()) == 0


def test_bff_brackets_nested_and_unmatched_halt() -> None:
    soup = BFFSoup(num_tapes=4, tape_len=16, max_steps=128, mutation_rate=0.0, device="cpu")

    # Nested forward skip: set head0 to a zero byte at index 10, skip `[ [ + ] + ]`, then write '+' at index 10.
    # Put 0 at index 15 (head0 starts at 0, move `<` once? No, use 10 `>` then `[` ...).
    # Easier: set tape[0] = 0? No, ip=0 executes tape[0]! Put `>` at 0, tape[1]=0? No, `>` moves head0 to 1, ip=1 is tape[1]=0 (NOP!), ip=2 is `[`!
    a = torch.full((16,), 65, dtype=torch.uint8)
    a[0] = ord(">")
    a[1] = 0            # NOP at ip=1, and tape[head0=1] == 0!
    a[2] = ord("[")     # ip=2: tape[1]==0 -> jump past matching ']' at index 8!
    a[3] = ord("[")
    a[4] = ord("+")     # skipped
    a[5] = ord("]")
    a[6] = ord("+")     # skipped
    a[7] = ord("+")     # skipped
    a[8] = ord("]")     # matching ']'
    a[9] = ord("+")     # executes -> tape[1] becomes 1!
    b = torch.full((16,), 65, dtype=torch.uint8)
    out = soup.execute_pairs(torch.cat([a, b])[None, :], max_steps=64)[0]
    assert int(out[1].item()) == 1

    # Loop countdown: head0 moves to byte 1 (value 3), `[-]` decrements it to 0, then `+` sets it to 1.
    a_loop = torch.full((16,), 65, dtype=torch.uint8)
    a_loop[0] = ord(">")
    a_loop[1] = 3
    a_loop[2] = ord("[")
    a_loop[3] = ord("-")
    a_loop[4] = ord("]")
    a_loop[5] = ord("+")
    out_loop = soup.execute_pairs(torch.cat([a_loop, b])[None, :], max_steps=64)[0]
    assert int(out_loop[1].item()) == 1

    # Unmatched `]` halts immediately before later `+`.
    a_unm = torch.full((16,), 65, dtype=torch.uint8)
    a_unm[0] = ord("]")  # tape[0] != 0 -> tries backward jump, unmatched -> HALTS!
    a_unm[1] = ord("+")  # must NOT execute!
    out_unm = soup.execute_pairs(torch.cat([a_unm, b])[None, :], max_steps=64)[0]
    assert int(out_unm[0].item()) == ord("]")


def test_bff_quine_self_replication_and_invasion() -> None:
    soup = BFFSoup(num_tapes=32, tape_len=16, max_steps=256, mutation_rate=0.0, device="cpu")
    # Canonical 5-byte self-replicator `[.>}]` padded with non-zero NOPs (65 = 'A').
    quine = _encode_program("[.>}]", length=16, fill=65)
    partner = torch.full((16,), 77, dtype=torch.uint8)
    out_pair = soup.execute_pairs(torch.cat([quine, partner])[None, :], max_steps=256)[0]
    assert torch.equal(out_pair[:16], quine)
    assert torch.equal(out_pair[16:], quine)

    # Invasion test: late soup containing 2 copies of the quine (so extract_donor picks it)
    # transplanted into fresh 32-tape noise multiplies dramatically vs control & scrambled!
    late_state = soup.init_state(batch_size=1, seed=0)
    late_state[0, 0] = quine
    late_state[0, 1] = quine
    # Check deterministic invasion across 3 independent fresh-noise seeds:
    # control & scrambled stay at 0 copies on every seed, while surviving quines take over.
    excesses = []
    for inv_seed in (0, 1, 9):
        inv = run_invasion_test(soup, late_state, invasion_steps=12, seed=inv_seed)
        assert inv["invasion_copy_count_initial"] >= 1.0
        assert inv["invasion_copy_count_control"] == 0.0
        assert inv["invasion_copy_count_scrambled"] == 0.0
        excesses.append(inv["invasion_excess_net"])
    assert max(excesses) >= 15.0


# ---------------------------------------------------------------------------
# Rung 1: Negative Controls (Gray-Scott & Cahn-Hilliard)
# ---------------------------------------------------------------------------


def test_rung1_gray_scott_and_cahn_hilliard_sanity() -> None:
    gs = GrayScottSubstrate(height=16, width=16, device="cpu")
    s0 = gs.init_state(batch_size=2, seed=0)
    s1 = gs.step(s0, num_steps=20)
    assert s1.shape == (2, 2, 16, 16)
    assert torch.isfinite(s1).all()
    assert float(s1.min().item()) >= 0.0 and float(s1.max().item()) <= 1.0

    ch = CahnHilliardSubstrate(height=16, width=16, device="cpu")
    c0 = ch.init_state(batch_size=2, seed=0)
    c1 = ch.step(c0, num_steps=20)
    assert c1.shape == (2, 1, 16, 16)
    assert torch.isfinite(c1).all()
    # Exact order-parameter conservation (< 1e-6 per pixel).
    mass_err = torch.abs(c1.sum(dim=(-2, -1)) - c0.sum(dim=(-2, -1))) / (16.0 * 16.0)
    assert float(mass_err.max().item()) < 1e-6

    # Transplant preserves conserved total sum.
    donor = ch.extract_donor(c1, batch_idx=0)
    fresh = ch.init_state(batch_size=1, seed=5)
    trans = ch.transplant_donor(fresh, donor, batch_idx=0)
    assert abs(float(trans.sum().item() - fresh.sum().item())) / (16.0 * 16.0) < 1e-5


# ---------------------------------------------------------------------------
# Rungs 2 & 3: Flow-Lenia Conservation, Reduction, Immiscibility & Bistability
# ---------------------------------------------------------------------------


def test_rung2_and_rung3_mass_conservation_and_exact_reduction() -> None:
    r2 = FlowLeniaSubstrate(height=16, width=16, device="cpu")
    r3_zero = ImmiscibleBistableFlowLenia(height=16, width=16, sigma=0.0, beta=0.0, device="cpu")

    s0 = r2.init_state(batch_size=2, seed=0)
    s2 = r2.step(s0, num_steps=20)
    s3 = r3_zero.step(s0, num_steps=20)

    # Exact identity reduction when sigma=0, beta=0.
    assert torch.allclose(s2["mass"], s3["mass"], atol=1e-6)
    assert torch.allclose(s2["theta"], s3["theta"], atol=1e-6)

    # Strict per-species mass conservation (< 1e-6 relative error) and non-negativity.
    assert float(s2["mass"].min().item()) >= 0.0
    m0 = s0["mass"].sum(dim=(-2, -1))
    m1 = s2["mass"].sum(dim=(-2, -1))
    rel_err = torch.abs(m1 - m0) / torch.clamp(m0, min=1e-12)
    assert float(rel_err.max().item()) < 1e-6

    # Test corners of 4x4 grid: mass conservation (< 1e-6) and bistability quantization.
    for sigma, beta in [(2.0, 0.0), (0.0, 32.0), (2.0, 32.0)]:
        sub = ImmiscibleBistableFlowLenia(height=16, width=16, sigma=sigma, beta=beta, device="cpu")
        st = sub.step(s0, num_steps=16)
        assert torch.isfinite(st["mass"]).all() and torch.isfinite(st["theta"]).all()
        assert float(st["mass"].min().item()) >= 0.0
        mt = st["mass"].sum(dim=(-2, -1))
        err = torch.abs(mt - m0) / torch.clamp(m0, min=1e-12)
        assert float(err.max().item()) < 1e-6

    # Beta = 32 drives state quantization E[theta^2] near 1.0 compared to beta = 0.
    sub_b0 = ImmiscibleBistableFlowLenia(height=16, width=16, sigma=1.0, beta=0.0, device="cpu")
    sub_b32 = ImmiscibleBistableFlowLenia(height=16, width=16, sigma=1.0, beta=32.0, device="cpu")
    q_b0 = sub_b0.extra_metrics(sub_b0.step(s0, num_steps=12), 0)["theta_quantization"]
    q_b32 = sub_b32.extra_metrics(sub_b32.step(s0, num_steps=12), 0)["theta_quantization"]
    assert q_b32 > 0.95
    assert q_b32 > q_b0 + 0.3

    # Flory-Huggins pairwise mismatch force vanishes identically when theta is uniform
    # (only cohesion remains, which vanishes when d_tot is also uniform).
    k_mem = _make_gaussian_kernel_fft(16, 16, 4.0, torch.device("cpu"))
    d_unif = torch.full((1, 1, 16, 16), 0.5)
    th_unif = torch.ones((1, 4, 16, 16))
    fy, fx = _flory_huggins_force(d_unif, th_unif, k_mem, sigma=2.0)
    assert float(fy.abs().max().item()) < 1e-6
    assert float(fx.abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# Rung 4: Continuous Template-Catalyzed Droplet Division
# ---------------------------------------------------------------------------


def test_rung4_conservation_zero_fitness_symmetry_and_invasion() -> None:
    sub = TemplateDropletDivision(
        height=16,
        width=16,
        sigma=1.0,
        beta=8.0,
        gamma_fiss=1.0,
        lambda_align=1.0,
        device="cpu",
    )
    s0 = sub.init_state(batch_size=2, seed=0)
    s1 = sub.step(s0, num_steps=20)

    assert torch.isfinite(s1["mass"]).all()
    assert torch.isfinite(s1["monomer"]).all()
    assert torch.isfinite(s1["theta"]).all()
    assert float(s1["mass"].min().item()) >= 0.0
    assert float(s1["monomer"].min().item()) >= 0.0

    # Strict closed total mass conservation: sum(mass) + sum(monomer) == const to < 1e-6!
    tot0 = s0["mass"].sum(dim=(-3, -2, -1)) + s0["monomer"].sum(dim=(-3, -2, -1))
    tot1 = s1["mass"].sum(dim=(-3, -2, -1)) + s1["monomer"].sum(dim=(-3, -2, -1))
    rel_err = torch.abs(tot1 - tot0) / torch.clamp(tot0, min=1e-12)
    assert float(rel_err.max().item()) < 1e-6

    # Exact zero-fitness sign-flip equivariance: flipping theta[:, 1] -> -theta[:, 1]
    # must leave mass & monomer IDENTICAL and negate theta[:, 1] identically!
    s0_flip = sub.clone_state(s0)
    s0_flip["theta"][:, 1] = -s0_flip["theta"][:, 1]
    s_orig = sub.step(s0, num_steps=10)
    s_flip = sub.step(s0_flip, num_steps=10)
    assert torch.allclose(s_orig["mass"], s_flip["mass"], atol=1e-5)
    assert torch.allclose(s_orig["monomer"], s_flip["monomer"], atol=1e-5)
    assert torch.allclose(s_orig["theta"][:, 1], -s_flip["theta"][:, 1], atol=1e-5)
    assert torch.allclose(s_orig["theta"][:, 0], s_flip["theta"][:, 0], atol=1e-5)

    # Transplant preserves exact total conserved mass.
    donor = sub.extract_donor(s1, batch_idx=0)
    fresh = sub.init_state(batch_size=1, seed=9)
    trans = sub.transplant_donor(fresh, donor, batch_idx=0)
    m_fresh = float((fresh["mass"].sum() + fresh["monomer"].sum()).item())
    m_trans = float((trans["mass"].sum() + trans["monomer"].sum()).item())
    assert abs(m_trans - m_fresh) / max(m_fresh, 1e-12) < 1e-5

    # End-to-end zero-selection invasion test runs cleanly and returns finite keys.
    inv = run_invasion_test(sub, s1, invasion_steps=10, seed=3)
    assert "invasion_excess_net" in inv
    assert "invasion_template_mass_excess" in inv
    for v in inv.values():
        assert torch.isfinite(torch.tensor(v))


def test_runner_and_plotter_smoke(tmp_path) -> None:
    import json
    import plot_figures
    import run_suite

    sub = FlowLeniaSubstrate(height=16, width=16, device="cpu")
    res = run_suite.run_single_condition(
        substrate=sub,
        seeds=[0, 1],
        total_steps=4,
        log_every=2,
        invasion_steps=4,
        patch_size=4,
        zstd_level=19,
        snapshot_dir=tmp_path / "snapshots",
        snapshot_name="rung2_flow_lenia",
    )
    assert len(res["trajectory"]) == 3
    assert (tmp_path / "snapshots" / "rung2_flow_lenia.npz").exists()

    with open(tmp_path / "rung2_flow_lenia.json", "w", encoding="utf-8") as f:
        json.dump({"rung": "2", "name": "FlowLeniaSubstrate", "result": res}, f)

    fig_dir = tmp_path / "figs"
    fig_dir.mkdir(exist_ok=True)
    plot_figures.plot_fig1_control_separation(tmp_path, fig_dir)
    plot_figures.plot_fig4_snapshots(tmp_path, fig_dir)
    assert (fig_dir / "fig1_control_separation.png").exists()
    assert (fig_dir / "fig4_field_snapshots.png").exists()


# ---------------------------------------------------------------------------
# Rung 5: Self-Referential Catalytic Protocells
# ---------------------------------------------------------------------------


def test_rung5_conservation_unbiased_J_equivariance_and_invasion() -> None:
    sub = SelfReferentialProtocells(
        height=16,
        width=16,
        num_channels=8,
        sigma=1.0,
        beta=1.0,
        gamma_fiss=1.0,
        lambda_align=1.0,
        d_coh=0.5,
        device="cpu",
    )
    s0 = sub.init_state(batch_size=2, seed=0)
    s1 = sub.step(s0, num_steps=16)

    assert torch.isfinite(s1["mass"]).all()
    assert torch.isfinite(s1["monomer"]).all()
    assert torch.isfinite(s1["theta"]).all()
    assert float(s1["mass"].min().item()) >= 0.0
    assert float(s1["monomer"].min().item()) >= 0.0

    # Strict closed total mass conservation (< 1e-6 relative error).
    tot0 = s0["mass"].sum(dim=(-3, -2, -1)) + s0["monomer"].sum(dim=(-3, -2, -1))
    tot1 = s1["mass"].sum(dim=(-3, -2, -1)) + s1["monomer"].sum(dim=(-3, -2, -1))
    rel_err = torch.abs(tot1 - tot0) / torch.clamp(tot0, min=1e-12)
    assert float(rel_err.max().item()) < 1e-6

    # Exact joint Z_2^K gauge equivariance: flipping theta_a -> s_a * theta_a and
    # J_{abc} -> s_a * s_b * s_c * J_{abc} must leave mass & monomer IDENTICAL
    # and transform theta exactly by s_a (proving zero rigged genotype bias!).
    signs = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float32)
    s0_g = sub.clone_state(s0)
    s0_g["theta"] = s0_g["theta"] * signs.view(1, 8, 1, 1)
    s0_g["J"] = s0_g["J"] * (
        signs.view(1, 8, 1, 1) * signs.view(1, 1, 8, 1) * signs.view(1, 1, 1, 8)
    )
    e_orig = sub.step(s0, num_steps=8)
    e_gauge = sub.step(s0_g, num_steps=8)
    assert torch.allclose(e_orig["mass"], e_gauge["mass"], atol=1e-5)
    assert torch.allclose(e_orig["monomer"], e_gauge["monomer"], atol=1e-5)
    assert torch.allclose(e_orig["theta"] * signs.view(1, 8, 1, 1), e_gauge["theta"], atol=1e-5)

    # Zero rigged bias over random J ensemble: E_J[A_cat(theta)] ~ 0, Var_J[R_a(theta)] ~ 1.
    j_ens = _sample_quenched_bilinear_chemistry(64, 8, seed=123, device=torch.device("cpu"))
    g = torch.Generator().manual_seed(99)
    th_sample = (2 * torch.randint(0, 2, (64, 8, 1, 1), generator=g) - 1).float()
    rxn = torch.einsum("bijk,bjhw,bkhw->bihw", j_ens, th_sample, th_sample)
    a_cat = (th_sample * torch.tanh(rxn)).mean(dim=1)
    assert abs(float(a_cat.mean().item())) < 0.08
    assert 0.75 < float(rxn.var().item()) < 1.25

    # Fresh invasion uses donor's exact J, conserves mass, and returns finite keys.
    donor = sub.extract_donor(s1, batch_idx=0)
    fresh = sub.init_fresh_for_donor(donor, seed=55)
    assert torch.equal(fresh["J"][0], donor["J"])
    trans = sub.transplant_donor(fresh, donor, batch_idx=0)
    m_f = float((fresh["mass"].sum() + fresh["monomer"].sum()).item())
    m_t = float((trans["mass"].sum() + trans["monomer"].sum()).item())
    assert abs(m_t - m_f) / max(m_f, 1e-12) < 1e-5

    inv = run_invasion_test(sub, s1, invasion_steps=8, seed=2)
    assert "invasion_template_mass_excess" in inv
    for v in inv.values():
        assert torch.isfinite(torch.tensor(v))


# ---------------------------------------------------------------------------
# Rung 6: Spiegelman's Monster vs Spatial Hypercycles
# ---------------------------------------------------------------------------


def test_rung6_hypercycle_conservation_and_well_mixed_parasite_collapse() -> None:
    for mode in ("well_mixed", "spatial_rd", "spatial_protocells"):
        sub = HypercycleProtocells(
            height=16, width=16, num_cycle=5, alpha_para=2.0, mode=mode, device="cpu"
        )
        s0 = sub.init_state(batch_size=2, seed=0)
        s1 = sub.step(s0, num_steps=16)
        assert torch.isfinite(s1["species"]).all()
        assert torch.isfinite(s1["monomer"]).all()
        assert float(s1["species"].min().item()) >= 0.0
        assert float(s1["monomer"].min().item()) >= 0.0

        tot0 = s0["species"].sum(dim=(-3, -2, -1)) + s0["monomer"].sum(dim=(-3, -2, -1))
        tot1 = s1["species"].sum(dim=(-3, -2, -1)) + s1["monomer"].sum(dim=(-3, -2, -1))
        rel_err = torch.abs(tot1 - tot0) / torch.clamp(tot0, min=1e-12)
        assert float(rel_err.max().item()) < 1e-6

        # Boerlijst-Hogeweg mutant inoculation strictly conserves total mass (< 1e-6).
        s_mut = sub.inject_parasite_mutant(s1, mass_fraction=0.01)
        tot_m = s_mut["species"].sum(dim=(-3, -2, -1)) + s_mut["monomer"].sum(dim=(-3, -2, -1))
        mut_err = torch.abs(tot_m - tot1) / torch.clamp(tot1, min=1e-12)
        assert float(mut_err.max().item()) < 1e-6

    # Well-mixed mass-action collapse test: alive at alpha=0, severely suppressed at alpha=3.
    wm_clean = HypercycleProtocells(height=8, width=8, alpha_para=0.0, mode="well_mixed", device="cpu")
    wm_para = HypercycleProtocells(height=8, width=8, alpha_para=3.0, mode="well_mixed", device="cpu")
    st_clean = wm_clean.step(wm_clean.init_state(1, seed=0), num_steps=400)
    st_para = wm_para.step(wm_para.init_state(1, seed=0), num_steps=400)
    m_clean = wm_clean.extra_metrics(st_clean, 0)
    m_para = wm_para.extra_metrics(st_para, 0)
    assert m_clean["hypercycle_mass_fraction"] > 0.5
    assert m_clean["hypercycle_species_alive"] == 5.0
    assert m_para["hypercycle_mass_fraction"] < 0.05



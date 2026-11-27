# Abiogenesis Phase Transitions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Timothy-Costa-II/abiogenesis-phase-transitions/blob/main/notebooks/interactive_playground.ipynb)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch / CUDA](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)
![Tests](https://img.shields.io/badge/tests-14%20passed-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**PyTorch/CUDA simulation benchmarks comparing spontaneous self-replication in discrete instruction soups (`BFF`) against continuous reaction-diffusion PDEs, Flow-Lenia, dividing droplets, and spatial hypercycles.**

![From Random Initial Noise Across the Discrete-Continuous Boundary](animations/hero_ladder.gif)

---

## Overview & Key Findings

In [*Computational Life* (Agüera y Arcas et al., 2024)](https://arxiv.org/abs/2406.19108), soups of random 64-byte Brainfuck-variant (`BFF`) programs spontaneously form self-copying loops without any external fitness function. Moving that phenomenon from discrete symbol tapes to continuous 2D fluids is much harder: continuous state values blur together by diffusion, standard complexity metrics get tricked by simple stripes, and faster catalytic parasites collapse cooperative cycles in well-mixed reactors.

This repository implements a **7-substrate benchmark suite (`Rungs 0–6`)** on uniform random initial conditions (`512×512` periodic grids and `8,192`-tape soups, `4–5` seeds per condition, mass conservation $< 10^{-6}$) to isolate what fails and what works across the discrete–continuous boundary:

- **Discrete baseline (`Rung 0 — BFFSoup`):** Self-replicating loops emerge reliably across random seeds—even at zero background mutation ($\mu = 0$), where random tape-pair execution acts as recombination—up to a sharp Eigen error catastrophe near $\mu_c \approx 1/32$.
- **Continuous compartmentalization (`Rungs 2–4`):** Smooth parameter advection (`Flow-Lenia`) washes out internal state variance by $-92.5\%$, while naive binary state snapping traps interfaces on pixel boundaries (spin-glass static above). Combining droplet surface tension ($\sigma$), intra-droplet smoothing ($D_{\mathrm{coh}}$), and Rayleigh surface division ($\gamma$) yields stable dividing droplets.
- **Symmetry-breaking catalysis (`Rung 5`):** Dividing droplets carrying passive labels only drift neutrally. Coupling monomer uptake and boundary templating to a random $Z_2^K$-symmetric catalytic network $J_{abc}$ drives spontaneous state selection ($8.00 \to 2.36$ bits at $K=8$) and lets a single $0.4\%$-area transplanted droplet outgrow both unseeded noise and mass-matched scrambled controls ($+0.111 \pm 0.010$ template mass excess at $K=16$).
- **Spatial parasite resistance (`Rung 6`):** A $1.5\times$–$4.0\times$ faster short-circuit parasite drives a 5-species hypercycle extinct in well-mixed ODEs, whereas 2D spiral waves and dividing compartments physically wall off the parasite pocket and keep all `5/5` cooperative species alive.

> *Provenance:* Built by **Gemini** in an open-ended GPU research sandbox hosted, audited, and curated by **Timothy Costa II**, under the constraint that every positive claim be paired with negative controls, exact conservation/symmetry unit tests, and causal ablations.

---

## Quickstart & Interactive Exploration

### 1. Zero-Install Colab Playground (Sliders + Live Dissection)
Click **[Open in Colab](https://colab.research.google.com/github/Timothy-Costa-II/abiogenesis-phase-transitions/blob/main/notebooks/interactive_playground.ipynb)** to run [`notebooks/interactive_playground.ipynb`](notebooks/interactive_playground.ipynb) on a free GPU—dial mutation rates across Eigen's error threshold, slide continuously between diffusive washout, pixel pinning, and dividing protocells, or drop faster parasites into a live 5-species spiral.

### 2. Local Install & Hands-On Sandbox (`explore.py`)
```bash
pip install -r requirements.txt
pytest -q   # 14 fast CPU unit tests (conservation < 1e-6, Z_2^K symmetry < 1e-5, BFF ops)
```

[`explore.py`](explore.py) provides three interactive CLI experiments that probe individual mechanisms directly:

```bash
# 1) Evolve random 64-byte BFF tapes, then run 64-position single-byte knockout mutagenesis
#    on the winning replicator to separate its minimal copy loop from neutral passenger bytes:
python explore.py bff --tapes 4096 --epochs 3584 --seed 0
```
```text
Tape anatomy: 4/64 load-bearing core bytes | 7 neutral instruction bytes | 53 NOP bytes

  Pos 00..63: ·.········[···<···········{·······,,,,·,······,················]
  Knockout  :           ^   ^           ^                                    ^

  Single-point essential skeleton (4 bytes): [<{]
  Redundant copy cluster: 6x ',' instructions at [34, 35, 36, 37, 39, 46] (individually buffered, jointly essential)
```

```bash
# 2) Explore continuous regimes (try --sigma 0 --beta 0 for washout, or --d-coh 0 --beta 16 for pixel pinning)
#    and run a live single-droplet transplant vs. scrambled-mass control:
python explore.py phase --sigma 1.0 --beta 1.0 --d-coh 0.5 --catalytic --out rollout.gif

# 3) Challenge a 5-species hypercycle with a 2.5x faster catalytic parasite across all 3 geometries:
python explore.py parasite --alpha 2.5
```

### 3. Reproducing the Full Benchmark Suite & Figures
```bash
python run_suite.py --mode quick --out results_quick          # fast CPU smoke check
python run_suite.py --device cuda --mode full --out results   # full 512x512 CUDA suite (seeds 0-3)
python plot_figures.py --results results --out figures        # regenerate static plots
python scripts/render_animations.py                           # regenerate animations/*.gif
```

---

## Repository Structure

```text
├── src/
│   ├── substrates.py               # Batched PyTorch/CUDA implementations for Rungs 0–6
│   └── metrics.py                  # HOC compression, patch complexity, 2D FFT Bragg, & invasion assay
├── explore.py                      # Interactive CLI: BFF knockout mutagenesis, phase explorer, parasite test
├── notebooks/
│   └── interactive_playground.ipynb # Colab/Jupyter interactive widget lab
├── run_suite.py                    # Reproducible multi-seed benchmark runner (quick & full modes)
├── plot_figures.py                 # Generates figures/fig1..fig7.png from saved JSON/NPZ outputs
├── scripts/render_animations.py    # Renders real-time simulation rollouts in animations/
├── results/                        # Saved multi-seed JSON summaries & compressed field snapshots
└── tests/                          # 14 unit tests for conservation laws, symmetry, and metrics
```

---

## Benchmark Suite & Main Results

Every substrate starts from uniform random noise with rational/dyadic physics constants and is scored on four shared diagnostics ([`src/metrics.py`](src/metrics.py)):
1. **High-Order Complexity (`HOC`):** Shannon entropy minus `zstd-19` compressed bit rate on quantized snapshots (bits/byte).
2. **Local Patch Complexity ($K_{\mathrm{patch}}$):** Baseline-corrected compressed bit rate of active local patches or tapes.
3. **Spectral Structure:** Radial Fourier bandwidth and angular Bragg peak concentration (catching periodic stripes and crystals).
4. **Seeded Invasion Assay:** Transplants one $0.4\%$-area late-stage patch into fresh random noise and measures template mass growth ($\mathrm{TM}$) against both unseeded noise and a mass-matched spatially scrambled donor patch.

### Cross-Substrate Summary (`4` Seeds per Condition)

| Rung | Substrate | `HOC` (b/B) | $K_{\mathrm{patch}}$ (b/B) | Spectral BW | Bragg Peak | Seeded Invasion (Donor vs. Unseeded / Scrambled) | Regime |
|---:|---|---:|---:|---:|---:|---|---|
| **0** | `BFFSoup` (`8192` tapes, $+$) | $6.567 \pm 0.425$ | $6.998$ | $0.982$ | $0.110$ | $446.5$ (`max 1782`) vs $0.0$ / $0.0$ copies | Discrete Replicator Takeover |
| **1a** | `GrayScottSubstrate` ($-$) | $3.444 \pm 0.134$ | $3.634$ | $0.706$ | $0.825$ | $3.0$ vs $2.8$ / $2.8$ copies ($\Delta\mathrm{HOC}=-0.01$) | Periodic Turing Stripes (Control) |
| **1b** | `CahnHilliardSubstrate` ($-$) | $2.145 \pm 0.010$ | $6.696$ | $0.631$ | $0.862$ | $1.2$ vs $0.2$ / $0.2$ copies ($\Delta\mathrm{HOC}=0.00$) | Spinodal Coarsening (Control) |
| **2** | `FlowLeniaSubstrate` ($\sigma=0,\beta=0$) | $-0.059 \pm 0.002$ | $7.510$ | $0.985$ | $0.079$ | $1.0$ vs $0.0$ / $0.0$ (`Var: 0.333 -> 0.025`) | Diffusive Parameter Washout |
| **4** | `TemplateDropletDivision` (passive $\theta$) | $0.417 \pm 0.006$ | $5.024$ | $0.824$ | $0.528$ | $\Delta\mathrm{TM}=+0.0017$ (`Ent = 3.99 / 4.0`) | Dividing Droplets, Neutral Drift |
| **5** | `SelfReferentialProtocells` ($K=8$, random $J$) | $1.312 \pm 0.126$ | $2.864$ | $0.840$ | $0.487$ | `Ent: 8.00 -> 2.36`, `top3 = 74.2%`, $\Delta\mathrm{TM}=+0.0098$ | Catalytic State Selection |
| **5** | `SelfReferentialProtocells` ($K=16$, random $J$) | $1.207 \pm 0.023$ | $2.820$ | $0.842$ | $0.489$ | $\mathrm{TM} = 0.1508$ vs $0.0395$ / $0.0390$ ($\Delta=+0.1113 \pm 0.0099$) | Positive Seeded Invasion |

### Discrete Replication & Mutation Threshold (`Rung 0`)
![Eigen Error-Threshold Curve](figures/fig5_eigen_error_threshold.png)

Across $4$ seeds ($8{,}192$ tapes, $6{,}144$ epochs), `BFF` soups transition sharply from $100\%$ replicator emergence at $\mu \le 2^{-6}$ to $0\%$ at $\mu \ge 2^{-4}$, with midpoint $\mu_c = 2^{-5} = 1/32$ matching Eigen's error threshold $\mu_c \approx \ln\sigma_{\mathrm{rep}} / L_{\mathrm{eff}}$ for the $\sim 4\text{--}10$ active bytes isolated by `explore.py bff`.

### Quenched Random Catalytic Chemistry in Dividing Droplets (`Rung 5`)
![Rung 5 Self-Referential Catalytic Protocells](figures/fig6_rung5_self_referential.png)

In `Rung 5`, internal chemical vectors $\theta \in [-1, 1]^K$ interact via a random bilinear reaction tensor $J_{abc}$ drawn once per run (preserving exact $Z_2^K$ sign-flip symmetry so no state is favored in advance). Higher self-catalytic closure $A_{\mathrm{cat}}(\theta) = \frac{1}{K}\theta \cdot \tanh(J(\theta, \theta))$ accelerates monomer polymerization and boundary templating. At $K = 16$ ($65{,}536$ possible binary states—far more than the initial droplet count), random initialization samples only weak attractors, so seeding a single discovered high-$A_{\mathrm{cat}}$ droplet produces a $> 11\text{ SE}$ growth advantage over unseeded and scrambled controls.

### Spatial Hypercycles vs. Catalytic Parasites (`Rung 6`)
![Spatial Resistance to a 2x-Faster Catalytic Parasite](animations/hypercycle_parasite.gif)

A closed mass-conserving 5-species cycle ($A_0 \to A_1 \to A_2 \to A_3 \to A_4 \to A_0$) is allowed to self-organize until step `256`, when a $0.5\%$ short-circuit parasite $P$ (catalyzed by $A_0$ at rate $\alpha_{\mathrm{para}} k_{\mathrm{cyc}}$ without helping the rest of the cycle) is injected. Replicating Boerlijst & Hogeweg (1991) under closed mass conservation, well-mixed ODEs collapse for all $\alpha_{\mathrm{para}} \ge 1.5$, while 2D spiral waves and dividing compartments quarantine the parasite pocket and preserve all `5/5` cycle species through $\alpha_{\mathrm{para}} = 4.0$ ([static sweep summary](figures/fig7_rung6_hypercycle_parasites.png)).

---

## Ablations & Negative Results

Several intuitive early designs failed cleanly during development; keeping them in the benchmark clarifies what each term actually contributes:

1. **Compression metrics alone misclassify dead Turing patterns (`Rungs 1a & 1b`):** Gray–Scott reaction-diffusion stripes (`3.44 b/B`) and Cahn–Hilliard phase separation (`2.15 b/B`) compress extremely well once large domains form, scoring higher on `HOC` than dividing protocells (`1.31 b/B`). Combining `HOC` with angular Fourier peak concentration and the transplant invasion assay eliminates these false positives ([`fig1_control_separation.png`](figures/fig1_control_separation.png)).
2. **Continuous parameter advection washes out without state snapping (`Rung 2`):** In smooth Flow-Lenia, whenever two droplets with different internal parameters collide or exchange mass, diffusion averages their parameters together (`variance: 0.333 -> 0.025`). Heritable discreteness requires an explicit restoring force ($\beta > 0$) pushing internal channels toward distinct attractors.
3. **Sharp state snapping without intra-droplet smoothing freezes on pixel boundaries (`Rung 3`):** Turning up binary snapping ($\beta \ge 8$) on a raw grid makes domain walls thinner than a single pixel ($\xi = \sqrt{D_\theta / \beta} < 1$). Instead of forming clean droplets, interfaces get stuck on grid lines (`adj_corr = 0.004`, pixel static in [`fig2_rung3_phase_diagram.png`](figures/fig2_rung3_phase_diagram.png)). Smoothing chemical state *within* high-density droplet interiors ($D_{\mathrm{coh}} = 0.5$) widens interfaces just enough to move and divide cleanly (`adj_corr = 0.889`, [`fig3_rung4_droplet_division.png`](figures/fig3_rung4_droplet_division.png)).
4. **Compartment division without catalytic feedback only drifts neutrally (`Rung 4` & `passive_neutral`):** When internal states do not feed back into monomer uptake (`use_self_ref=False`), droplets still grow and divide, but state entropy remains near maximum ($7.87 / 8.0$ bits at $K=8$, $\Delta\mathrm{TM} = 0.0000$ at $K=16$). Conversely, keeping catalysis $J_{abc}$ while turning off membranes and bistability (`rung5_blending_washout`) causes active polymer mass to decay completely to `0.000`.

<details>
<summary><strong>Full Ablation & Parameter-Sweep Tables (Rungs 0, 5, and 6)</strong></summary>

<br>

**Rung 0 (`BFF` Mutation Sweep, $6{,}144$ Epochs):**

| Mutation Rate $\mu$ | Emergence Fraction (`HOC > 2`) | `HOC` (bits/byte) | $K_{\mathrm{patch}}$ (bits/byte) | Unique Tape Fraction |
|---|---:|---:|---:|---:|
| $0$ | $4/4$ ($1.00$) | $5.148 \pm 0.408$ | $7.00$ | $0.118$ |
| $2^{-12}$ | $4/4$ ($1.00$) | $6.732 \pm 0.125$ | $7.00$ | $0.137$ |
| $2^{-9}$ | $4/4$ ($1.00$) | $6.905 \pm 0.096$ | $6.99$ | $0.437$ |
| $2^{-6}$ | $4/4$ ($1.00$) | $5.237 \pm 0.353$ | $6.88$ | $0.950$ |
| $2^{-5}$ ($\mu_c$) | $1/4$ ($0.25$) | $1.109 \pm 0.793$ | $6.81$ | $0.999$ |
| $2^{-4}$ | $0/4$ ($0.00$) | $-0.001 \pm 0.000$ | $6.99$ | $1.000$ |

**Rung 5 (`SelfReferentialProtocells` Ablations):**

| Condition | $K$ ($2^K$) | `HOC` (b/B) | $K_{\mathrm{patch}}$ | Active Polymer Frac | State Entropy (bits) | Top-1 / Top-3 Share | Mean $E[A_{\mathrm{cat}}]$ | Net Invasion $\Delta\mathrm{TM}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rung5_full` | $8$ ($256$) | $1.312 \pm 0.126$ | $2.864$ | $0.632$ | $2.36$ / $8.0$ | $40.6\%$ / $74.2\%$ | $0.546$ | $+0.0098$ (`4/4` pos) |
| `rung5_no_align` ($\lambda=0$) | $8$ ($256$) | $0.853 \pm 0.031$ | $1.919$ | $0.270$ | $3.89$ / $8.0$ | $20.4\%$ / $46.6\%$ | $0.481$ | $+0.0098$ (`4/4` pos) |
| `rung5_no_fission` ($\gamma=0$) | $8$ ($256$) | $1.314 \pm 0.131$ | $2.844$ | $0.630$ | $2.38$ / $8.0$ | $40.2\%$ / $73.9\%$ | $0.545$ | $+0.0097$ (`4/4` pos) |
| `rung5_blending_washout` | $8$ ($256$) | $-0.040 \pm 0.001$ | $7.259$ | $0.000$ | $5.63$ / $8.0$ | — | $0.061$ | $0.0000$ |
| `rung5_passive_neutral` | $8$ ($256$) | $0.531 \pm 0.010$ | $4.772$ | $0.554$ | $7.87$ / $8.0$ | $1.0\%$ / $2.7\%$ | $0.494$ | $+0.0009$ |
| `k16_full` (Sparse) | $16$ ($65{,}536$) | $1.207 \pm 0.023$ | $2.820$ | $0.370$ | $7.63$ / $16.0$ | $6.1\%$ / $12.0\%$ | $0.461$ | $+0.1113 \pm 0.0099$ |
| `k16_passive_neutral` | $16$ ($65{,}536$) | $0.565 \pm 0.007$ | $4.463$ | $0.548$ | $10.73$ / $16.0$ | $0.2\%$ / $0.6\%$ | $0.494$ | $0.0000 \pm 0.0000$ |

**Rung 6 (`HypercycleProtocells` Parasite Sweep):**

| Parasite Advantage $\alpha_{\mathrm{para}}$ | Well-Mixed ODE (`Hyc` / Surviving Seeds) | 2D Spatial RD Spirals (`Hyc` / `Para` / Surviving) | 2D Dividing Compartments (`Hyc` / `Para` / Surviving) |
|---:|---:|---:|---:|
| $0.0$ | $0.817 \pm 0.005$ (`5/5`) | $0.833 \pm 0.000$ / $0.000$ (`5/5`) | $0.859 \pm 0.000$ / $0.000$ (`5/5`) |
| $1.0$ | $0.809 \pm 0.002$ (`5/5`) | $0.825 \pm 0.000$ / $0.003$ (`5/5`) | $0.855 \pm 0.001$ / $0.004$ (`5/5`) |
| $1.5$ | $0.026 \pm 0.005$ (`0/5`) | $0.802 \pm 0.002$ / $0.009$ (`5/5`) | $0.828 \pm 0.002$ / $0.015$ (`5/5`) |
| $2.0$ | $0.000 \pm 0.000$ (`0/5`) | $0.785 \pm 0.002$ / $0.015$ (`5/5`) | $0.809 \pm 0.006$ / $0.035$ (`5/5`) |
| $3.0$ | $0.000 \pm 0.000$ (`0/5`) | $0.754 \pm 0.003$ / $0.028$ (`5/5`) | $0.763 \pm 0.005$ / $0.081$ (`5/5`) |
| $4.0$ | $0.000 \pm 0.000$ (`0/5`) | $0.723 \pm 0.004$ / $0.042$ (`5/5`) | $0.716 \pm 0.007$ / $0.101$ (`5/5`) |

</details>

---

## Scope & Limitations

All models here are idealized 2D mathematical / ALife benchmarks (`512×512` periodic grids or 64-byte tapes), not literal biochemical simulations of prebiotic chemistry. In particular, `Rung 5` selects among fixed-length catalytic state vectors $\theta \in [-1, 1]^K$ rather than variable-length polymers; achieving open-ended sequence growth inside continuous dividing PDE compartments remains an open question.

---

## References

1. Agüera y Arcas, B., Alakuijala, J., Evans, J., Laurie, B., Mordvintsev, A., Niklasson, E., Randazzo, E., & Versari, L. (2024). *Computational Life: How Well-formed, Self-replicating Programs Emerge from Simple Interaction*. arXiv:2406.19108.
2. Boerlijst, M. C., & Hogeweg, P. (1991). Spiral wave structure in pre-biotic evolution: Hypercycles stable against parasites. *Physica D: Nonlinear Phenomena*, 48(1), 17–28.
3. Eigen, M. (1971). Selforganization of matter and the evolution of biological macromolecules. *Die Naturwissenschaften*, 58(10), 465–523.
4. Eigen, M., & Schuster, P. (1977). The hypercycle: A principle of natural self-organization. *Die Naturwissenschaften*, 64(11), 541–565.
5. Kauffman, S. A. (1986). Autocatalytic sets of proteins. *Journal of Theoretical Biology*, 119(1), 1–24.
6. Plantec, E., Hamon, G., Etcheverry, M., Oudeyer, P.-Y., Moulin-Frier, C., & Chan, B. W.-C. (2023). Flow-Lenia: Towards open-ended evolution in cellular automata through mass conservation and parameter localization. *ALife 2023*.
7. Zwicker, D., Seyboldt, R., Weber, C. A., Hyman, A. A., & Jülicher, F. (2017). Growth and division of active droplets provides a model for protocells. *Nature Physics*, 13(4), 408–413.

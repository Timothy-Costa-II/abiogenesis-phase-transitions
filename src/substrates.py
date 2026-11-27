"""Batched PyTorch/CUDA substrate implementations (Rungs 0-6) for discrete soups and continuous PDEs.

All substrates are batched PyTorch CUDA-ready simulations initialized strictly
from uniform random noise with zero external fitness function, zero hand-crafted
seeds, and clean powers-of-2 / exact rational physics constants:

- Rung 0 (Positive Control):  Vectorized GPU BFF discrete tape soup (`BFFSoup`)
- Rung 1 (Negative Controls): Classical Gray-Scott Turing stripes (`GrayScottSubstrate`)
                              and Cahn-Hilliard Ostwald coarsening (`CahnHilliardSubstrate`)
- Rung 2 (Blending Baseline): Pure smooth mass-conserving advected-parameter
                              Flow-Lenia (`FlowLeniaSubstrate`)
- Rung 3 (Phase Diagram):     Membrane immiscibility (sigma in {0, 0.5, 1, 2}) x
                              bistable state quantization (beta in {0, 2, 8, 32})
                              (`ImmiscibleBistableFlowLenia`)
- Rung 4 (Continuous Fission): Template-catalyzed active droplet division with
                              ambient monomer feeding, Rayleigh-instability fission,
                              and cross-boundary template alignment
                              (`TemplateDropletDivision`)

Authors: Gemini & Timothy Costa II
License: MIT
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import count_2d_matched_copies, quantize_state


# ---------------------------------------------------------------------------
# Shared math & conservation primitives
# ---------------------------------------------------------------------------


def _cpu_generator(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def _grad_periodic(field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Central-difference gradient (dy, dx) on a periodic 2D grid."""
    dy = 0.5 * (torch.roll(field, -1, dims=-2) - torch.roll(field, 1, dims=-2))
    dx = 0.5 * (torch.roll(field, -1, dims=-1) - torch.roll(field, 1, dims=-1))
    return dy, dx


def _laplacian_5pt(field: torch.Tensor) -> torch.Tensor:
    """Strictly conservative periodic 5-point discrete Laplacian (sum == 0)."""
    return (
        torch.roll(field, 1, dims=-2)
        + torch.roll(field, -1, dims=-2)
        + torch.roll(field, 1, dims=-1)
        + torch.roll(field, -1, dims=-1)
        - 4.0 * field
    )


def _make_gaussian_kernel_fft(
    height: int,
    width: int,
    radius: float,
    device: torch.device,
) -> torch.Tensor:
    """Normalized periodic 2D Gaussian kernel in rfft2 form."""
    r_eff = min(float(radius), max(1.0, 0.25 * min(height, width)))
    sigma = max(0.5, 0.5 * r_eff)
    y = torch.fft.fftfreq(height, device=device) * height
    x = torch.fft.fftfreq(width, device=device) * width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r2 = xx * xx + yy * yy
    kernel = torch.exp(-0.5 * r2 / (sigma * sigma))
    kernel = kernel / torch.clamp(kernel.sum(), min=1e-12)
    return torch.fft.rfft2(kernel)


def _make_ring_kernel_fft(
    height: int,
    width: int,
    radius: float,
    ring_width: float,
    device: torch.device,
) -> torch.Tensor:
    """Normalized smooth radial Lenia ring kernel in rfft2 form."""
    r_eff = min(float(radius), max(2.0, 0.25 * min(height, width)))
    y = torch.fft.fftfreq(height, device=device) * height
    x = torch.fft.fftfreq(width, device=device) * width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt(xx * xx + yy * yy) / r_eff
    kernel = torch.exp(-0.5 * ((r - 0.5) / ring_width) ** 2) * (r <= 1.0).to(torch.float32)
    if float(kernel.sum().item()) < 1e-8:
        kernel = torch.exp(-0.5 * (r / max(ring_width, 0.25)) ** 2)
    kernel = kernel / torch.clamp(kernel.sum(), min=1e-12)
    return torch.fft.rfft2(kernel)


def _fft_convolve(field: torch.Tensor, kernel_fft: torch.Tensor) -> torch.Tensor:
    """Periodic 2D convolution of `(..., H, W)` tensor with precomputed `rfft2` kernel."""
    h, w = field.shape[-2], field.shape[-1]
    return torch.fft.irfft2(torch.fft.rfft2(field) * kernel_fft, s=(h, w))


def _bistable_restore(theta: torch.Tensor, beta: float, dt: float) -> torch.Tensor:
    """Exact analytical flow of d(theta)/dt = beta * theta * (1 - theta^2).

    A smooth C-infinity diffeomorphism of [-1, 1] -> [-1, 1], unconditionally
    stable for arbitrarily large beta (including beta = 32), strictly odd
    (zero sign bias), and exact identity at beta = 0.
    """
    if beta <= 0.0:
        return theta
    th = torch.clamp(theta, -1.0, 1.0)
    decay = math.exp(-2.0 * float(beta) * float(dt))
    th2 = th * th
    denom = torch.sqrt(torch.clamp(th2 + (1.0 - th2) * decay, min=1e-12))
    return torch.clamp(th / denom, -1.0, 1.0)


def _reintegrate_advect(
    mass: torch.Tensor,
    vel_y: torch.Tensor,
    vel_x: torch.Tensor,
    theta: torch.Tensor | None,
    dt: float,
    max_disp: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """Strictly mass-conserving forward bilinear reintegration (Flow-Lenia).

    Each cell's mass A_c(y, x) is splatted across the four surrounding integer
    destination cells with exact nonnegative bilinear weights summing to 1.
    When `theta` is provided, parameter momentum A_c * Theta is transported
    alongside mass and combined by mass-weighted averaging.
    """
    b, c, h, w = mass.shape
    hw = h * w
    device = mass.device
    dtype = mass.dtype

    base_y = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1)
    base_x = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w)

    dy = torch.clamp(vel_y * dt, -max_disp, max_disp)
    dx = torch.clamp(vel_x * dt, -max_disp, max_disp)

    dest_y = base_y + dy
    dest_x = base_x + dx

    y_floor = torch.floor(dest_y)
    x_floor = torch.floor(dest_x)
    fy = dest_y - y_floor
    fx = dest_x - x_floor

    y0 = torch.remainder(y_floor.to(torch.int64), h)
    x0 = torch.remainder(x_floor.to(torch.int64), w)
    y1 = (y0 + 1) % h
    x1 = (x0 + 1) % w

    w00 = ((1.0 - fy) * (1.0 - fx)).reshape(b, c, hw)
    w01 = ((1.0 - fy) * fx).reshape(b, c, hw)
    w10 = (fy * (1.0 - fx)).reshape(b, c, hw)
    w11 = (fy * fx).reshape(b, c, hw)

    idx00 = (y0 * w + x0).reshape(b, c, hw)
    idx01 = (y0 * w + x1).reshape(b, c, hw)
    idx10 = (y1 * w + x0).reshape(b, c, hw)
    idx11 = (y1 * w + x1).reshape(b, c, hw)

    m_flat = mass.reshape(b, c, hw)
    new_mass_flat = torch.zeros_like(m_flat)
    new_mass_flat.scatter_add_(2, idx00, m_flat * w00)
    new_mass_flat.scatter_add_(2, idx01, m_flat * w01)
    new_mass_flat.scatter_add_(2, idx10, m_flat * w10)
    new_mass_flat.scatter_add_(2, idx11, m_flat * w11)
    new_mass = new_mass_flat.reshape(b, c, h, w)

    if theta is None:
        return new_mass, None

    p = theta.shape[1]
    theta_flat = theta.reshape(b, p, hw)
    pi_flat = torch.zeros_like(theta_flat)

    for s in range(c):
        ms = m_flat[:, s : s + 1, :]  # (B, 1, HW)
        i00 = idx00[:, s : s + 1, :].expand(b, p, hw)
        i01 = idx01[:, s : s + 1, :].expand(b, p, hw)
        i10 = idx10[:, s : s + 1, :].expand(b, p, hw)
        i11 = idx11[:, s : s + 1, :].expand(b, p, hw)
        pi_flat.scatter_add_(2, i00, (ms * w00[:, s : s + 1, :]) * theta_flat)
        pi_flat.scatter_add_(2, i01, (ms * w01[:, s : s + 1, :]) * theta_flat)
        pi_flat.scatter_add_(2, i10, (ms * w10[:, s : s + 1, :]) * theta_flat)
        pi_flat.scatter_add_(2, i11, (ms * w11[:, s : s + 1, :]) * theta_flat)

    eps = 1e-6
    new_total_mass = new_mass.sum(dim=1, keepdim=True)
    new_theta = (pi_flat.reshape(b, p, h, w) + eps * theta) / (new_total_mass + eps)
    new_theta = torch.clamp(new_theta, -1.0, 1.0)
    return new_mass, new_theta


def _flory_huggins_force(
    d_tot: torch.Tensor,
    theta: torch.Tensor,
    kernel_mem_fft: torch.Tensor,
    sigma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact microscopic pairwise Flory-Huggins chemical-mismatch repulsion.

    Derived from pairwise potential V(x, y) = (sigma / 2P) ||Theta(x) - Theta(y)||^2 K_mem(x - y):
      - Zero repulsion between identical states Theta(x) == Theta(y)
      - Strong repulsive membrane barrier between distinct states Theta(x) != Theta(y)
      - Plus mild Cahn-Hilliard like-phase cohesion scaled by sigma.
    """
    if sigma <= 0.0:
        zeros = torch.zeros_like(d_tot)
        return zeros, zeros

    p = theta.shape[1]
    j0 = _fft_convolve(d_tot, kernel_mem_fft)  # (B, 1, H, W)
    j1 = _fft_convolve(d_tot * theta, kernel_mem_fft)  # (B, P, H, W)
    j2 = _fft_convolve(d_tot * (theta * theta), kernel_mem_fft)  # (B, P, H, W)

    dj0_y, dj0_x = _grad_periodic(j0)
    dj1_y, dj1_x = _grad_periodic(j1)
    dj2_y, dj2_x = _grad_periodic(j2)

    th2 = theta * theta
    rep_y = (th2 * dj0_y - 2.0 * theta * dj1_y + dj2_y).mean(dim=1, keepdim=True)
    rep_x = (th2 * dj0_x - 2.0 * theta * dj1_x + dj2_x).mean(dim=1, keepdim=True)

    # Mild cohesive surface sharpening for same-phase droplets + pairwise mismatch repulsion.
    coh_pot = j0 - 0.5 * (d_tot * d_tot)
    dcoh_y, dcoh_x = _grad_periodic(coh_pot)

    fy = -0.5 * sigma * rep_y + 0.25 * sigma * dcoh_y
    fx = -0.5 * sigma * rep_x + 0.25 * sigma * dcoh_x
    return fy, fx


def _select_peak_patch_origin(score_map: torch.Tensor, patch_size: int) -> Tuple[int, int]:
    """Return top-left (y0, x0) of the `patch_size x patch_size` window maximizing `score_map`."""
    h, w = score_map.shape
    p = max(2, min(int(patch_size), h, w))
    # Circular average pooling over P x P windows.
    pad_b = p - 1
    pad_r = p - 1
    padded = F.pad(score_map[None, None, :, :], (0, pad_r, 0, pad_b), mode="circular")
    win_sum = F.avg_pool2d(padded, kernel_size=p, stride=1)[0, 0]
    flat_idx = int(torch.argmax(win_sum).item())
    return flat_idx // w, flat_idx % w


def _extract_periodic_patch(tensor: torch.Tensor, y0: int, x0: int, patch_size: int) -> torch.Tensor:
    """Extract a periodic `(C, P, P)` patch starting at `(y0, x0)`."""
    h, w = tensor.shape[-2], tensor.shape[-1]
    p = max(2, min(int(patch_size), h, w))
    ys = (torch.arange(p, device=tensor.device) + y0) % h
    xs = (torch.arange(p, device=tensor.device) + x0) % w
    return tensor[:, ys[:, None], xs[None, :]].clone()


def _hereditary_aux_metrics(mass: torch.Tensor, theta: torch.Tensor) -> Dict[str, float]:
    """Compute mass-weighted parameter variance, quantization score, and orthant entropy."""
    d = mass.sum(dim=0)  # (H, W)
    total_m = float(d.sum().item())
    if total_m <= 1e-12:
        return {
            "total_mass": 0.0,
            "theta_mass_variance": 0.0,
            "theta_quantization": 0.0,
            "genotype_entropy_bits": 0.0,
        }

    w = d / total_m  # (H, W)
    mean_th = torch.sum(theta * w[None, :, :], dim=(-2, -1), keepdim=True)  # (P, 1, 1)
    var_th = float(torch.sum(((theta - mean_th) ** 2) * w[None, :, :]).item() / theta.shape[0])
    quant = float(torch.sum((theta * theta).mean(dim=0) * w).item())

    # Mass distribution over the 2^P sign orthants in {-1, +1}^P.
    p = theta.shape[0]
    bits = (theta >= 0.0).to(torch.int64)
    weights = (1 << torch.arange(p, device=theta.device, dtype=torch.int64)).view(p, 1, 1)
    orthant_id = torch.sum(bits * weights, dim=0).reshape(-1)
    num_orthants = 1 << p
    hist = torch.zeros(num_orthants, device=theta.device, dtype=torch.float32)
    hist.scatter_add_(0, orthant_id, w.reshape(-1))
    probs = hist[hist > 1e-12]
    ent = float(-torch.sum(probs * torch.log2(probs)).item()) if probs.numel() > 0 else 0.0

    return {
        "total_mass": total_m,
        "theta_mass_variance": var_th,
        "theta_quantization": quant,
        "genotype_entropy_bits": ent,
    }


def _template_mass_fraction(
    mass: torch.Tensor,
    theta: torch.Tensor,
    donor_mass: torch.Tensor,
    donor_theta: torch.Tensor,
    cos_threshold: float = 0.85,
) -> float:
    """Fraction of total droplet mass whose internal state matches the donor's template."""
    d_donor = donor_mass.sum(dim=0)  # (P, P)
    dm_sum = float(d_donor.sum().item())
    if dm_sum <= 1e-12:
        return 0.0

    donor_vec = torch.sum(donor_theta * d_donor[None, :, :], dim=(-2, -1)) / dm_sum  # (P_ch,)
    donor_norm = torch.linalg.norm(donor_vec)
    if float(donor_norm.item()) < 0.125:
        return 0.0

    d_field = mass.sum(dim=0)  # (H, W)
    total_m = float(d_field.sum().item())
    if total_m <= 1e-12:
        return 0.0

    field_norm = torch.linalg.norm(theta, dim=0)  # (H, W)
    cos_sim = torch.sum(theta * donor_vec[:, None, None], dim=0) / (
        field_norm * donor_norm + 1e-12
    )
    min_mag = 0.5 * math.sqrt(float(theta.shape[0]))
    match_mask = (cos_sim >= cos_threshold) & (field_norm >= min_mag)
    return float(d_field[match_mask].sum().item() / total_m)


# ---------------------------------------------------------------------------
# Rung 0: Positive Control — Vectorized GPU BFF Discrete Tape Soup
# ---------------------------------------------------------------------------


OP_LT = ord("<")      # 60: head0 -= 1
OP_GT = ord(">")      # 62: head0 += 1
OP_LB = ord("{")      # 123: head1 -= 1
OP_RB = ord("}")      # 125: head1 += 1
OP_MINUS = ord("-")   # 45: tape[head0] -= 1
OP_PLUS = ord("+")    # 43: tape[head0] += 1
OP_DOT = ord(".")     # 46: tape[head1] = tape[head0]
OP_COMMA = ord(",")   # 44: tape[head0] = tape[head1]
OP_LBRACK = ord("[")  # 91: if tape[head0] == 0: jump past matching ']'
OP_RBRACK = ord("]")  # 93: if tape[head0] != 0: jump to matching '['


_BFF_CUDA_EXT: Any = None
_BFF_CUDA_TRIED: bool = False

_BFF_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void bff_execute_pairs_kernel(
    uint8_t* __restrict__ tapes,
    const int num_pairs,
    const int m,
    const int max_steps
) {
    const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= num_pairs) return;

    uint8_t* tape = tapes + (size_t)pair_idx * (size_t)m;
    const int half = m >> 1;
    int ip = 0;
    int head0 = 0;
    int head1 = half;

    for (int step = 0; step < max_steps; ++step) {
        if (ip < 0 || ip >= m) break;
        const uint8_t op = tape[ip];
        if (op == 60) {
            head0 = (head0 == 0) ? (m - 1) : (head0 - 1);
        } else if (op == 62) {
            head0 = (head0 + 1 == m) ? 0 : (head0 + 1);
        } else if (op == 123) {
            head1 = (head1 == 0) ? (m - 1) : (head1 - 1);
        } else if (op == 125) {
            head1 = (head1 + 1 == m) ? 0 : (head1 + 1);
        } else if (op == 43) {
            tape[head0] = (uint8_t)(tape[head0] + 1);
        } else if (op == 45) {
            tape[head0] = (uint8_t)(tape[head0] - 1);
        } else if (op == 46) {
            tape[head1] = tape[head0];
        } else if (op == 44) {
            tape[head0] = tape[head1];
        } else if (op == 91) {
            if (tape[head0] == 0) {
                int depth = 1;
                int q = ip + 1;
                while (q < m && depth > 0) {
                    uint8_t c = tape[q];
                    if (c == 91) ++depth;
                    else if (c == 93) --depth;
                    if (depth == 0) break;
                    ++q;
                }
                if (depth != 0) break;
                ip = q;
            }
        } else if (op == 93) {
            if (tape[head0] != 0) {
                int depth = 1;
                int q = ip - 1;
                while (q >= 0 && depth > 0) {
                    uint8_t c = tape[q];
                    if (c == 93) ++depth;
                    else if (c == 91) --depth;
                    if (depth == 0) break;
                    --q;
                }
                if (depth != 0) break;
                ip = q;
            }
        }
        ++ip;
    }
}

torch::Tensor bff_execute_pairs_cuda(torch::Tensor tapes, int max_steps) {
    TORCH_CHECK(tapes.is_cuda(), "tapes must be a CUDA tensor");
    TORCH_CHECK(tapes.dtype() == torch::kUInt8, "tapes must be uint8");
    TORCH_CHECK(tapes.dim() == 2, "tapes must have shape (P, 2L)");
    auto out = tapes.contiguous().clone();
    const int num_pairs = (int)out.size(0);
    const int m = (int)out.size(1);
    const int threads = 256;
    const int blocks = (num_pairs + threads - 1) / threads;
    bff_execute_pairs_kernel<<<blocks, threads>>>(
        out.data_ptr<uint8_t>(), num_pairs, m, max_steps
    );
    return out;
}
"""


def _get_bff_cuda_ext() -> Any:
    """Lazily compile the bit-exact CUDA BFF pair interpreter (graceful fallback if unavailable)."""
    global _BFF_CUDA_EXT, _BFF_CUDA_TRIED
    if _BFF_CUDA_TRIED:
        return _BFF_CUDA_EXT
    _BFF_CUDA_TRIED = True
    try:
        from torch.utils.cpp_extension import load_inline

        _BFF_CUDA_EXT = load_inline(
            name="bff_pair_cuda_ext",
            cpp_sources="torch::Tensor bff_execute_pairs_cuda(torch::Tensor tapes, int max_steps);",
            cuda_sources=_BFF_CUDA_SRC,
            functions=["bff_execute_pairs_cuda"],
            with_cuda=True,
            verbose=False,
        )
    except Exception:
        _BFF_CUDA_EXT = None
    return _BFF_CUDA_EXT


class BFFSoup:
    """Rung 0: Vectorized PyTorch/CUDA BFF primordial tape soup (Positive Control).

    Each epoch randomly pairs all `num_tapes` tapes of length `tape_len` (64 bytes)
    into `num_tapes // 2` concatenated 128-byte workspaces `[A || B]`, executes
    up to `max_steps` BFF instructions starting with `ip = 0`, `head0 = 0`,
    `head1 = tape_len`, splits the tapes back into the soup, and optionally
    applies uniform random background byte mutations at rate `mutation_rate`.
    """

    is_tape_soup: bool = True

    def __init__(
        self,
        num_tapes: int = 8192,
        tape_len: int = 64,
        max_steps: int = 2048,
        mutation_rate: float = 1.0 / 4096.0,
        device: Union[str, torch.device] = "cpu",
        use_cuda_kernel: bool = True,
    ) -> None:
        if num_tapes % 2 != 0 or num_tapes < 2:
            raise ValueError(f"num_tapes must be an even integer >= 2, got {num_tapes}")
        self.num_tapes = int(num_tapes)
        self.tape_len = int(tape_len)
        self.pair_len = 2 * self.tape_len
        self.max_steps = int(max_steps)
        self.mutation_rate = float(mutation_rate)
        self.device = torch.device(device)
        self.use_cuda_kernel = bool(use_cuda_kernel)
        self._pos = torch.arange(self.pair_len, device=self.device, dtype=torch.int64).view(1, -1)

    def init_state(self, batch_size: int = 1, seed: int = 0) -> torch.Tensor:
        """Uniform random uint8 tapes in [0, 255], shape (B, N_tapes, L)."""
        g = _cpu_generator(seed)
        tapes = torch.randint(
            0, 256, (batch_size, self.num_tapes, self.tape_len), generator=g, dtype=torch.uint8
        )
        return tapes.to(self.device)

    def execute_pairs(
        self,
        pair_tapes: torch.Tensor,
        max_steps: int | None = None,
    ) -> torch.Tensor:
        """Execute BFF on `(P, 2L)` uint8 pair workspaces (CUDA kernel if available, else PyTorch)."""
        steps = self.max_steps if max_steps is None else int(max_steps)
        if self.use_cuda_kernel and pair_tapes.is_cuda:
            ext = _get_bff_cuda_ext()
            if ext is not None:
                return ext.bff_execute_pairs_cuda(pair_tapes, steps)
        return self.execute_pairs_torch(pair_tapes, max_steps=steps)

    def execute_pairs_torch(
        self,
        pair_tapes: torch.Tensor,
        max_steps: int | None = None,
    ) -> torch.Tensor:
        """Pure vectorized PyTorch reference BFF execution on `(P, 2L)` uint8 pair workspaces.

        Supports all canonical BFF ops `<, >, {, }, +, -, ., ,, [, ]` including
        arbitrary self-modification and exact nested bracket matching via
        parallel prefix-sum (`cumsum`).
        """
        tapes = pair_tapes.clone()
        num_pairs, m = tapes.shape
        device = tapes.device
        steps = self.max_steps if max_steps is None else int(max_steps)
        half = m // 2

        pos = (
            self._pos
            if (self._pos.device == device and self._pos.shape[1] == m)
            else torch.arange(m, device=device, dtype=torch.int64).view(1, -1)
        )
        row = torch.arange(num_pairs, device=device, dtype=torch.int64)
        ip = torch.zeros(num_pairs, device=device, dtype=torch.int64)
        head0 = torch.zeros(num_pairs, device=device, dtype=torch.int64)
        head1 = torch.full((num_pairs,), half, device=device, dtype=torch.int64)
        active = torch.ones(num_pairs, device=device, dtype=torch.bool)

        for step_idx in range(steps):
            safe_ip = torch.clamp(ip, 0, m - 1)
            op = tapes[row, safe_ip]
            val_h0 = tapes[row, head0]
            val_h1 = tapes[row, head1]

            # Data writes at head0 (`+`, `-`, `,`) and head1 (`.`) BEFORE moving heads.
            # Re-reading `cur_h1` after writing head0 avoids aliasing if head0 == head1.
            is_plus = op == OP_PLUS
            is_minus = op == OP_MINUS
            is_comma = op == OP_COMMA
            is_dot = op == OP_DOT

            write_h0 = active & (is_plus | is_minus | is_comma)
            inc_val = (
                (val_h0.to(torch.int16) + is_plus.to(torch.int16) - is_minus.to(torch.int16))
                & 0xFF
            ).to(torch.uint8)
            new_h0_val = torch.where(is_comma, val_h1, inc_val)
            tapes[row, head0] = torch.where(write_h0, new_h0_val, val_h0)

            cur_h1 = tapes[row, head1]
            tapes[row, head1] = torch.where(active & is_dot, val_h0, cur_h1)

            # Head movements (periodic on [0, 2L)).
            dh0 = (op == OP_GT).to(torch.int64) - (op == OP_LT).to(torch.int64)
            dh1 = (op == OP_RB).to(torch.int64) - (op == OP_LB).to(torch.int64)
            head0 = torch.where(active, (head0 + dh0) % m, head0)
            head1 = torch.where(active, (head1 + dh1) % m, head1)

            # Conditional bracket jumps (`[` when val_h0 == 0, `]` when val_h0 != 0).
            jump_fwd = active & (op == OP_LBRACK) & (val_h0 == 0)
            jump_bwd = active & (op == OP_RBRACK) & (val_h0 != 0)
            need_jump = jump_fwd | jump_bwd

            if bool(need_jump.any().item()):
                if bool(jump_fwd.any().item()):
                    idx_f = torch.nonzero(jump_fwd, as_tuple=False).squeeze(-1)
                    sub_t = tapes[idx_f]
                    sub_ip = safe_ip[idx_f]
                    k_row = torch.arange(idx_f.shape[0], device=device, dtype=torch.int64)
                    delta = (sub_t == OP_LBRACK).to(torch.int16) - (sub_t == OP_RBRACK).to(
                        torch.int16
                    )
                    depth = torch.cumsum(delta, dim=1)
                    target_d = depth[k_row, sub_ip] - 1
                    cand = (
                        (pos > sub_ip[:, None])
                        & (depth == target_d[:, None])
                        & (sub_t == OP_RBRACK)
                    )
                    has_match = cand.any(dim=1)
                    match_pos = cand.to(torch.uint8).argmax(dim=1)
                    ip[idx_f] = torch.where(has_match, match_pos, ip[idx_f])
                    active[idx_f] = active[idx_f] & has_match

                if bool(jump_bwd.any().item()):
                    idx_b = torch.nonzero(jump_bwd, as_tuple=False).squeeze(-1)
                    sub_t = tapes[idx_b]
                    sub_ip = safe_ip[idx_b]
                    k_row = torch.arange(idx_b.shape[0], device=device, dtype=torch.int64)
                    delta = (sub_t == OP_LBRACK).to(torch.int16) - (sub_t == OP_RBRACK).to(
                        torch.int16
                    )
                    depth = torch.cumsum(delta, dim=1)
                    d_prev = depth - delta
                    target_d = depth[k_row, sub_ip]
                    cand = (
                        (pos < sub_ip[:, None])
                        & (d_prev == target_d[:, None])
                        & (sub_t == OP_LBRACK)
                    )
                    has_match = cand.any(dim=1)
                    match_pos = (m - 1) - cand.flip(dims=[1]).to(torch.uint8).argmax(dim=1)
                    ip[idx_b] = torch.where(has_match, match_pos, ip[idx_b])
                    active[idx_b] = active[idx_b] & has_match

            ip = torch.where(active, ip + 1, ip)
            active = active & (ip < m)

            if (step_idx & 63) == 63 and not bool(active.any().item()):
                break

        return tapes

    def step(
        self,
        state: torch.Tensor,
        num_steps: int = 1,
        rng_seed: int | None = None,
    ) -> torch.Tensor:
        """Run `num_steps` pairwise collision epochs across the batched soup `(B, N, L)`."""
        tapes = state.clone()
        b, n, l = tapes.shape
        n_pairs = n // 2
        device = tapes.device

        gen = None
        if rng_seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(rng_seed))

        for _ in range(int(num_steps)):
            # Independent random pairing per batch element.
            rand_keys = torch.rand((b, n), device=device, generator=gen)
            perm = torch.argsort(rand_keys, dim=1)
            batch_idx = torch.arange(b, device=device).view(b, 1)
            shuffled = tapes[batch_idx, perm]  # (B, N, L)

            pairs = shuffled.reshape(b * n_pairs, 2 * l)
            executed = self.execute_pairs(pairs)
            unpacked = executed.reshape(b, n, l)

            # Scatter back into original slot order.
            tapes = torch.empty_like(unpacked)
            tapes[batch_idx, perm] = unpacked

            if self.mutation_rate > 0.0:
                mut_mask = torch.rand(tapes.shape, device=device, generator=gen) < self.mutation_rate
                if bool(mut_mask.any().item()):
                    rand_bytes = torch.randint(
                        0, 256, tapes.shape, device=device, generator=gen, dtype=torch.uint8
                    )
                    tapes = torch.where(mut_mask, rand_bytes, tapes)

        return tapes

    def quantize_for_telemetry(self, state: torch.Tensor, batch_idx: int = 0) -> np.ndarray:
        return quantize_state(state[batch_idx])

    def raw_for_telemetry(self, state: torch.Tensor, batch_idx: int = 0) -> np.ndarray:
        return state[batch_idx].detach().cpu().numpy().astype(np.float32)

    def extra_metrics(self, state: torch.Tensor, batch_idx: int = 0) -> Dict[str, float]:
        tapes_np = state[batch_idx].detach().cpu().numpy()
        # Unique tape fraction and modal tape abundance.
        raw_rows = [tapes_np[i].tobytes() for i in range(tapes_np.shape[0])]
        counts: Dict[bytes, int] = {}
        for r in raw_rows:
            counts[r] = counts.get(r, 0) + 1
        max_count = max(counts.values()) if counts else 0
        return {
            "unique_tape_fraction": float(len(counts) / max(1, tapes_np.shape[0])),
            "modal_tape_fraction": float(max_count / max(1, tapes_np.shape[0])),
        }

    def clone_state(self, state: torch.Tensor) -> torch.Tensor:
        return state.clone()

    def stack_states(self, states: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat(list(states), dim=0)

    def slice_state(self, state: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return state[batch_idx : batch_idx + 1].clone()

    def extract_donor(self, state: torch.Tensor, batch_idx: int = 0) -> torch.Tensor:
        """Select the most abundant (modal) tape from `state[batch_idx]`."""
        tapes_np = state[batch_idx].detach().cpu().numpy()
        counts: Dict[bytes, Tuple[int, int]] = {}
        for i in range(tapes_np.shape[0]):
            key = tapes_np[i].tobytes()
            if key in counts:
                counts[key] = (counts[key][0] + 1, counts[key][1])
            else:
                counts[key] = (1, i)
        best_idx = max(counts.values(), key=lambda x: (x[0], -x[1]))[1]
        return state[batch_idx, best_idx].clone()

    def scramble_donor(self, donor: torch.Tensor, seed: int = 0) -> torch.Tensor:
        g = _cpu_generator(seed)
        perm = torch.randperm(donor.shape[0], generator=g).to(donor.device)
        return donor[perm].clone()

    def transplant_donor(
        self,
        state: torch.Tensor,
        donor: torch.Tensor,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        out = state.clone()
        out[batch_idx, 0] = donor.to(device=out.device, dtype=out.dtype)
        return out

    def measure_donor_presence(
        self,
        state: torch.Tensor,
        donor: torch.Tensor,
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        tapes = state[batch_idx]
        d = donor.to(device=tapes.device, dtype=tapes.dtype)[None, :]
        sim = (tapes == d).to(torch.float32).mean(dim=-1)
        near_copies = float((sim >= 0.75).sum().item())
        exact_copies = float((sim >= 1.0 - 1e-6).sum().item())
        return {
            "copy_count": near_copies,
            "exact_copy_count": exact_copies,
            "max_similarity": float(sim.max().item()),
        }


# ---------------------------------------------------------------------------
# Rung 1a: Negative Control — Classical Gray-Scott Reaction-Diffusion
# ---------------------------------------------------------------------------


class GrayScottSubstrate:
    """Rung 1a: Classical Gray-Scott Turing pattern formation (Negative Control).

    Uses clean dyadic rational parameters (Du=1/8, Dv=1/16, F=1/32, k=7/128,
    dt=1.0) and uniform random initial noise u ~ U(1/2, 1), v ~ U(0, 1/4)
    (zero hand-crafted seeds) to spontaneously form periodic Turing labyrinths
    that test anti-stripe falsification.
    """

    is_tape_soup: bool = False

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        d_u: float = 0.125,
        d_v: float = 0.0625,
        feed: float = 1.0 / 32.0,
        kill: float = 7.0 / 128.0,
        dt: float = 1.0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.d_u = float(d_u)
        self.d_v = float(d_v)
        self.feed = float(feed)
        self.kill = float(kill)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.patch_size = max(4, min(32, min(self.height, self.width) // 4))

    def init_state(self, batch_size: int = 1, seed: int = 0) -> torch.Tensor:
        """Uniform random u ~ U(1/2, 1), v ~ U(0, 1/4), shape (B, 2, H, W)."""
        g = _cpu_generator(seed)
        u = 0.5 + 0.5 * torch.rand(
            (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
        )
        v = 0.25 * torch.rand(
            (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
        )
        return torch.cat([u, v], dim=1).to(self.device)

    def step(self, state: torch.Tensor, num_steps: int = 1) -> torch.Tensor:
        u = state[:, 0:1].clone()
        v = state[:, 1:2].clone()
        for _ in range(int(num_steps)):
            lap_u = _laplacian_5pt(u)
            lap_v = _laplacian_5pt(v)
            uvv = u * v * v
            u = torch.clamp(u + self.dt * (self.d_u * lap_u - uvv + self.feed * (1.0 - u)), 0.0, 1.0)
            v = torch.clamp(
                v + self.dt * (self.d_v * lap_v + uvv - (self.feed + self.kill) * v), 0.0, 1.0
            )
        return torch.cat([u, v], dim=1)

    def quantize_for_telemetry(self, state: torch.Tensor, batch_idx: int = 0) -> np.ndarray:
        return quantize_state(state[batch_idx], vmin=0.0, vmax=1.0)

    def raw_for_telemetry(self, state: torch.Tensor, batch_idx: int = 0) -> np.ndarray:
        return state[batch_idx].detach().cpu().numpy()

    def extra_metrics(self, state: torch.Tensor, batch_idx: int = 0) -> Dict[str, float]:
        v = state[batch_idx, 1]
        return {
            "mean_v": float(v.mean().item()),
            "std_v": float(v.std().item()),
        }

    def clone_state(self, state: torch.Tensor) -> torch.Tensor:
        return state.clone()

    def stack_states(self, states: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat(list(states), dim=0)

    def slice_state(self, state: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return state[batch_idx : batch_idx + 1].clone()

    def extract_donor(self, state: torch.Tensor, batch_idx: int = 0) -> torch.Tensor:
        v = state[batch_idx, 1]
        score = (v - v.mean()) ** 2
        y0, x0 = _select_peak_patch_origin(score, self.patch_size)
        return _extract_periodic_patch(state[batch_idx], y0, x0, self.patch_size)

    def scramble_donor(self, donor: torch.Tensor, seed: int = 0) -> torch.Tensor:
        c, ph, pw = donor.shape
        g = _cpu_generator(seed)
        perm = torch.randperm(ph * pw, generator=g).to(donor.device)
        flat = donor.reshape(c, ph * pw)[:, perm]
        return flat.reshape(c, ph, pw).clone()

    def transplant_donor(
        self,
        state: torch.Tensor,
        donor: torch.Tensor,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        out = state.clone()
        _, ph, pw = donor.shape
        y0 = (self.height - ph) // 2
        x0 = (self.width - pw) // 2
        out[batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor.to(device=out.device, dtype=out.dtype)
        return out

    def measure_donor_presence(
        self,
        state: torch.Tensor,
        donor: torch.Tensor,
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        count, max_corr = count_2d_matched_copies(state[batch_idx], donor)
        return {"copy_count": count, "max_similarity": max_corr}


# ---------------------------------------------------------------------------
# Rung 1b: Negative Control — Classical Cahn-Hilliard Ostwald Coarsening
# ---------------------------------------------------------------------------


class CahnHilliardSubstrate:
    """Rung 1b: Strictly mass-conserving Cahn-Hilliard spinodal coarsening (Negative Control).

    Integrated with Eyre's unconditionally stable semi-implicit convex-splitting
    scheme in 2D Fourier space, guaranteeing exact order-parameter conservation
    while generating uniform Ostwald-coarsening droplets.
    """

    is_tape_soup: bool = False

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        mobility: float = 0.5,
        kappa: float = 1.0,
        dt: float = 0.5,
        stabilizer: float = 2.0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.mobility = float(mobility)
        self.kappa = float(kappa)
        self.dt = float(dt)
        self.stabilizer = float(stabilizer)
        self.device = torch.device(device)
        self.patch_size = max(4, min(32, min(self.height, self.width) // 4))

        ky = 2.0 * math.pi * torch.fft.fftfreq(self.height, device=self.device)
        kx = 2.0 * math.pi * torch.fft.rfftfreq(self.width, device=self.device)
        kyy, kxx = torch.meshgrid(ky, kx, indexing="ij")
        self._k2 = kxx * kxx + kyy * kyy
        self._denom = 1.0 + self.dt * self.mobility * self._k2 * (
            self.stabilizer + self.kappa * self._k2
        )

    def init_state(self, batch_size: int = 1, seed: int = 0) -> torch.Tensor:
        """Uniform random phi in [-1, 1], shape (B, 1, H, W)."""
        g = _cpu_generator(seed)
        phi = 2.0 * torch.rand(
            (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
        ) - 1.0
        return phi.to(self.device)

    def step(self, state: torch.Tensor, num_steps: int = 1) -> torch.Tensor:
        phi = state.clone()
        k2 = self._k2.to(device=phi.device, dtype=phi.dtype)
        denom = self._denom.to(device=phi.device, dtype=phi.dtype)
        for _ in range(int(num_steps)):
            phi_hat = torch.fft.rfft2(phi)
            nonlin = phi * phi * phi - (1.0 + self.stabilizer) * phi
            nonlin_hat = torch.fft.rfft2(nonlin)
            phi_hat_next = (phi_hat - self.dt * self.mobility * k2 * nonlin_hat) / denom
            phi = torch.fft.irfft2(phi_hat_next, s=(self.height, self.width))
        return phi

    def quantize_for_telemetry(self, state: torch.Tensor, batch_idx: int = 0) -> np.ndarray:
        return quantize_state(state[batch_idx], vmin=-1.5, vmax=1.5)

    def raw_for_telemetry(self, state: torch.Tensor, batch_idx: int = 0) -> np.ndarray:
        return state[batch_idx].detach().cpu().numpy()

    def extra_metrics(self, state: torch.Tensor, batch_idx: int = 0) -> Dict[str, float]:
        phi = state[batch_idx, 0]
        return {
            "total_mass": float(phi.sum().item()),
            "std_phi": float(phi.std().item()),
        }

    def clone_state(self, state: torch.Tensor) -> torch.Tensor:
        return state.clone()

    def stack_states(self, states: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat(list(states), dim=0)

    def slice_state(self, state: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return state[batch_idx : batch_idx + 1].clone()

    def extract_donor(self, state: torch.Tensor, batch_idx: int = 0) -> torch.Tensor:
        phi = state[batch_idx, 0]
        dy, dx = _grad_periodic(phi)
        score = dy * dy + dx * dx + 0.25 * (phi * phi)
        y0, x0 = _select_peak_patch_origin(score, self.patch_size)
        return _extract_periodic_patch(state[batch_idx], y0, x0, self.patch_size)

    def scramble_donor(self, donor: torch.Tensor, seed: int = 0) -> torch.Tensor:
        c, ph, pw = donor.shape
        g = _cpu_generator(seed)
        perm = torch.randperm(ph * pw, generator=g).to(donor.device)
        return donor.reshape(c, ph * pw)[:, perm].reshape(c, ph, pw).clone()

    def transplant_donor(
        self,
        state: torch.Tensor,
        donor: torch.Tensor,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        out = state.clone()
        _, ph, pw = donor.shape
        y0 = (self.height - ph) // 2
        x0 = (self.width - pw) // 2
        old_sum = out[batch_idx].sum()
        out[batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor.to(device=out.device, dtype=out.dtype)
        # Preserve exact total conserved order parameter by compensating outside patch.
        mask = torch.ones((1, self.height, self.width), device=out.device, dtype=torch.bool)
        mask[:, y0 : y0 + ph, x0 : x0 + pw] = False
        outside_n = int(mask.sum().item())
        if outside_n > 0:
            delta = (out[batch_idx].sum() - old_sum) / float(outside_n)
            out[batch_idx] = torch.where(mask, out[batch_idx] - delta, out[batch_idx])
        return out

    def measure_donor_presence(
        self,
        state: torch.Tensor,
        donor: torch.Tensor,
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        count, max_corr = count_2d_matched_copies(state[batch_idx], donor)
        return {"copy_count": count, "max_similarity": max_corr}


# ---------------------------------------------------------------------------
# Rungs 2 & 3: Mass-Conserving Advected-Parameter Flow-Lenia +
#              Membrane Immiscibility (sigma) x Bistable Quantization (beta)
# ---------------------------------------------------------------------------


class ImmiscibleBistableFlowLenia:
    """Rungs 2 & 3: Strictly mass-conserving multi-species Flow-Lenia with
    advected local kernel parameters, Cahn-Hilliard/Flory-Huggins membrane
    immiscibility (sigma), and exact bistable state restoration (beta).

    Setting `sigma = 0.0, beta = 0.0` yields Rung 2 (pure smooth Flow-Lenia
    exhibiting Darwin's blending-inheritance washout).
    Sweeping `sigma in {0, 0.5, 1.0, 2.0} x beta in {0, 2, 8, 32}` yields the
    4x4 Rung 3 phase diagram.
    """

    is_tape_soup: bool = False

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        num_species: int = 4,
        sigma: float = 0.0,
        beta: float = 0.0,
        dt: float = 0.25,
        kernel_radius: float = 8.0,
        membrane_radius: float = 4.0,
        growth_width: float = 0.125,
        overcrowding_scale: float = 2.0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.num_species = int(num_species)
        self.num_params = int(num_species)
        self.sigma = float(sigma)
        self.beta = float(beta)
        self.dt = float(dt)
        self.kernel_radius = float(kernel_radius)
        self.membrane_radius = float(membrane_radius)
        self.growth_width = float(growth_width)
        self.overcrowding_scale = float(overcrowding_scale)
        self.device = torch.device(device)
        self.patch_size = max(4, min(32, min(self.height, self.width) // 4))

        self._k_lenia_fft = _make_ring_kernel_fft(
            self.height, self.width, self.kernel_radius, ring_width=0.25, device=self.device
        )
        self._k_mem_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.membrane_radius, device=self.device
        )

    def init_state(self, batch_size: int = 1, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Uniform random initial mass A ~ U(0, 1/4) and parameters Theta ~ U(-1, 1)."""
        g = _cpu_generator(seed)
        mass = 0.25 * torch.rand(
            (batch_size, self.num_species, self.height, self.width),
            generator=g,
            dtype=torch.float32,
        )
        theta = 2.0 * torch.rand(
            (batch_size, self.num_params, self.height, self.width),
            generator=g,
            dtype=torch.float32,
        ) - 1.0
        return {"mass": mass.to(self.device), "theta": theta.to(self.device)}

    def step(
        self,
        state: Dict[str, torch.Tensor],
        num_steps: int = 1,
    ) -> Dict[str, torch.Tensor]:
        mass = state["mass"].clone()
        theta = state["theta"].clone()
        k_lenia = self._k_lenia_fft.to(device=mass.device)
        k_mem = self._k_mem_fft.to(device=mass.device)

        mean_species_density = 0.125  # E[U(0, 0.25)] = 1/8
        inv_2w2 = 0.5 / (self.growth_width * self.growth_width)

        for _ in range(int(num_steps)):
            d_tot = mass.sum(dim=1, keepdim=True)  # (B, 1, H, W)
            conv_m = _fft_convolve(mass, k_lenia)  # (B, C, H, W)
            # Symmetric cyclic multi-species neighborhood sensing (zero magic weights).
            sensed = 0.5 * conv_m + 0.5 * torch.roll(conv_m, shifts=-1, dims=1)
            # Local target density modulated smoothly by advected parameter theta.
            mu = mean_species_density * (1.0 + 0.5 * theta)
            affinity = 2.0 * torch.exp(-((sensed - mu) ** 2) * inv_2w2) - 1.0

            du_y, du_x = _grad_periodic(affinity)
            dd_y, dd_x = _grad_periodic(d_tot)
            alpha = torch.clamp((d_tot / self.overcrowding_scale) ** 2, 0.0, 1.0)

            vel_y = (1.0 - alpha) * du_y - alpha * dd_y
            vel_x = (1.0 - alpha) * du_x - alpha * dd_x

            if self.sigma > 0.0:
                fh_y, fh_x = _flory_huggins_force(d_tot, theta, k_mem, self.sigma)
                vel_y = vel_y + fh_y
                vel_x = vel_x + fh_x

            mass, theta = _reintegrate_advect(
                mass, vel_y, vel_x, theta=theta, dt=self.dt, max_disp=2.0
            )
            assert theta is not None
            if self.beta > 0.0:
                theta = _bistable_restore(theta, beta=self.beta, dt=self.dt)

        return {"mass": mass, "theta": theta}

    def quantize_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        combined = torch.cat([state["mass"][batch_idx], state["theta"][batch_idx]], dim=0)
        vmin = [0.0] * self.num_species + [-1.0] * self.num_params
        vmax = [1.0] * self.num_species + [1.0] * self.num_params
        return quantize_state(combined, vmin=vmin, vmax=vmax)

    def raw_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        m = state["mass"][batch_idx]
        th = state["theta"][batch_idx]
        d = m.sum(dim=0, keepdim=True)
        occ = d / (d + 0.25)
        combined = torch.cat([m, th * occ], dim=0)
        return combined.detach().cpu().numpy()

    def extra_metrics(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        return _hereditary_aux_metrics(state["mass"][batch_idx], state["theta"][batch_idx])

    def clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {"mass": state["mass"].clone(), "theta": state["theta"].clone()}

    def stack_states(self, states: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {
            "mass": torch.cat([s["mass"] for s in states], dim=0),
            "theta": torch.cat([s["theta"] for s in states], dim=0),
        }

    def slice_state(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        return {
            "mass": state["mass"][batch_idx : batch_idx + 1].clone(),
            "theta": state["theta"][batch_idx : batch_idx + 1].clone(),
        }

    def extract_donor(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        m = state["mass"][batch_idx]
        th = state["theta"][batch_idx]
        d = m.sum(dim=0)
        order = (th * th).mean(dim=0)
        score = d * (0.25 + order)
        y0, x0 = _select_peak_patch_origin(score, self.patch_size)
        return {
            "mass": _extract_periodic_patch(m, y0, x0, self.patch_size),
            "theta": _extract_periodic_patch(th, y0, x0, self.patch_size),
        }

    def scramble_donor(
        self,
        donor: Dict[str, torch.Tensor],
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        c, ph, pw = donor["mass"].shape
        p = donor["theta"].shape[0]
        g = _cpu_generator(seed)
        perm_m = torch.randperm(ph * pw, generator=g).to(donor["mass"].device)
        perm_t = torch.randperm(ph * pw, generator=g).to(donor["theta"].device)
        # Also randomly flip signs of theta to destroy specific template identity.
        signs = (2 * torch.randint(0, 2, (p, ph * pw), generator=g) - 1).to(
            device=donor["theta"].device, dtype=donor["theta"].dtype
        )
        return {
            "mass": donor["mass"].reshape(c, ph * pw)[:, perm_m].reshape(c, ph, pw).clone(),
            "theta": (donor["theta"].reshape(p, ph * pw)[:, perm_t] * signs)
            .reshape(p, ph, pw)
            .clone(),
        }

    def transplant_donor(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        out = self.clone_state(state)
        _, ph, pw = donor["mass"].shape
        y0 = (self.height - ph) // 2
        x0 = (self.width - pw) // 2

        old_species_mass = out["mass"][batch_idx].sum(dim=(-2, -1))  # (C,)
        out["mass"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["mass"].to(
            device=out["mass"].device, dtype=out["mass"].dtype
        )
        out["theta"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["theta"].to(
            device=out["theta"].device, dtype=out["theta"].dtype
        )

        # Rescale ambient mass outside patch per species to preserve exact mass budget.
        mask = torch.ones((self.height, self.width), device=out["mass"].device, dtype=torch.bool)
        mask[y0 : y0 + ph, x0 : x0 + pw] = False
        patch_mass = donor["mass"].to(out["mass"].device).sum(dim=(-2, -1))
        for s in range(self.num_species):
            ambient = out["mass"][batch_idx, s][mask]
            ambient_sum = float(ambient.sum().item())
            target_ambient = max(0.0, float(old_species_mass[s].item() - patch_mass[s].item()))
            if ambient_sum > 1e-12:
                scale = target_ambient / ambient_sum
                out["mass"][batch_idx, s] = torch.where(
                    mask, out["mass"][batch_idx, s] * scale, out["mass"][batch_idx, s]
                )
        return out

    def _template_field(self, mass: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        d = mass.sum(dim=0, keepdim=True)
        occ = d / (d + 0.25)
        return torch.cat([mass * 2.0, theta * occ], dim=0)

    def measure_donor_presence(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        m = state["mass"][batch_idx]
        th = state["theta"][batch_idx]
        dm = donor["mass"].to(device=m.device, dtype=m.dtype)
        dt = donor["theta"].to(device=th.device, dtype=th.dtype)

        field_rep = self._template_field(m, th)
        donor_rep = self._template_field(dm, dt)
        count, max_corr = count_2d_matched_copies(field_rep, donor_rep)
        tm_frac = _template_mass_fraction(m, th, dm, dt)
        return {
            "copy_count": count,
            "max_similarity": max_corr,
            "template_mass_fraction": tm_frac,
        }



class FlowLeniaSubstrate(ImmiscibleBistableFlowLenia):
    """Rung 2: Pure smooth mass-conserving advected-parameter Flow-Lenia (sigma=0, beta=0)."""

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        num_species: int = 4,
        dt: float = 0.25,
        kernel_radius: float = 8.0,
        growth_width: float = 0.125,
        overcrowding_scale: float = 2.0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        super().__init__(
            height=height,
            width=width,
            num_species=num_species,
            sigma=0.0,
            beta=0.0,
            dt=dt,
            kernel_radius=kernel_radius,
            growth_width=growth_width,
            overcrowding_scale=overcrowding_scale,
            device=device,
        )


# ---------------------------------------------------------------------------
# Rung 4: Continuous Template-Catalyzed Droplet Division
# ---------------------------------------------------------------------------


class TemplateDropletDivision:
    """Rung 4: Strictly mass-conserving continuous template-catalyzed droplet division.

    Combines four 100% continuous, fitness-free, sign-and-permutation-equivariant
    mechanisms inside a single closed mass budget `sum(mass) + sum(monomer) == const`:
      1. Ambient monomer diffusion + symmetric template-order-catalyzed polymerization
         and bulk turnover (`m <-> A_c`, strictly conservative pixel-by-pixel).
      2. Strong short-range cohesion (`2 * K_att * d`) + medium-range Rayleigh/surface-
         instability repulsion (`-0.5 * gamma_fiss * K_rep * d`) driving droplet
         condensation and binary fission past critical diameter.
      3. Flory-Huggins membrane immiscibility (`sigma`), mass-weighted Allen-Cahn
         intra-droplet coherence (`d_coh`, avoiding Peierls-Nabarro pixel pinning),
         and exact analytical bistable restoration (`beta`).
      4. Neighbor-template state alignment across phase boundaries (`lambda_align`)
         allowing ordered droplets to imprint templates onto nascent/unorganized matter.
    """

    is_tape_soup: bool = False

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        num_species: int = 4,
        sigma: float = 1.0,
        beta: float = 1.0,
        gamma_fiss: float = 1.0,
        lambda_align: float = 1.0,
        d_coh: float = 0.5,
        k_grow: float = 0.25,
        k_decay: float = 0.0625,
        d_monomer: float = 0.25,
        dt: float = 0.25,
        r_att: float = 4.0,
        r_rep: float = 8.0,
        r_cat: float = 6.0,
        r_coh: float = 2.0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.num_species = int(num_species)
        self.num_params = int(num_species)
        self.sigma = float(sigma)
        self.beta = float(beta)
        self.gamma_fiss = float(gamma_fiss)
        self.lambda_align = float(lambda_align)
        self.d_coh = float(d_coh)
        self.k_grow = float(k_grow)
        self.k_decay = float(k_decay)
        self.d_monomer = float(d_monomer)
        self.dt = float(dt)
        self.r_att = float(r_att)
        self.r_rep = float(r_rep)
        self.r_cat = float(r_cat)
        self.r_coh = float(r_coh)
        self.device = torch.device(device)
        self.patch_size = max(4, min(32, min(self.height, self.width) // 4))

        self._k_att_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_att, device=self.device
        )
        self._k_rep_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_rep, device=self.device
        )
        self._k_cat_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_cat, device=self.device
        )
        self._k_coh_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_coh, device=self.device
        )

    def init_state(self, batch_size: int = 1, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Uniform random droplet mass, ambient monomer, and internal template state."""
        g = _cpu_generator(seed)
        mass = 0.125 * torch.rand(
            (batch_size, self.num_species, self.height, self.width),
            generator=g,
            dtype=torch.float32,
        )
        monomer = 0.5 * torch.rand(
            (batch_size, 1, self.height, self.width),
            generator=g,
            dtype=torch.float32,
        )
        theta = 2.0 * torch.rand(
            (batch_size, self.num_params, self.height, self.width),
            generator=g,
            dtype=torch.float32,
        ) - 1.0
        return {
            "mass": mass.to(self.device),
            "monomer": monomer.to(self.device),
            "theta": theta.to(self.device),
        }

    def step(
        self,
        state: Dict[str, torch.Tensor],
        num_steps: int = 1,
    ) -> Dict[str, torch.Tensor]:
        mass = state["mass"].clone()
        monomer = state["monomer"].clone()
        theta = state["theta"].clone()

        k_att = self._k_att_fft.to(device=mass.device)
        k_rep = self._k_rep_fft.to(device=mass.device)
        k_cat = self._k_cat_fft.to(device=mass.device)
        k_coh = self._k_coh_fft.to(device=mass.device)

        diff_coeff = min(0.125, self.d_monomer * self.dt)
        decay_frac = min(0.5, self.k_decay * self.dt)

        for _ in range(int(num_steps)):
            # 1. Strictly conservative monomer diffusion (sum of 5-pt Laplacian == 0).
            monomer = monomer + diff_coeff * _laplacian_5pt(monomer)

            # 2. Symmetric template-order-catalyzed polymerization & bulk decay (m <-> A_c).
            #    Uses theta^2 -> 100% invariant under any sign flip or channel permutation!
            d_tot = mass.sum(dim=1, keepdim=True)
            order_c = 0.25 + 0.75 * (theta * theta)
            raw_grow = self.dt * self.k_grow * monomer * order_c * (mass / (d_tot + 0.25))
            total_raw_grow = raw_grow.sum(dim=1, keepdim=True)
            grow_scale = torch.clamp(monomer / (total_raw_grow + 1e-12), max=1.0)
            grow = raw_grow * grow_scale
            decay = decay_frac * mass

            mass = mass + grow - decay
            monomer = monomer - grow.sum(dim=1, keepdim=True) + decay.sum(dim=1, keepdim=True)

            # 3. Cohesion + Rayleigh/Ohta-Kawasaki fission + Flory-Huggins immiscibility.
            d_tot = mass.sum(dim=1, keepdim=True)
            d_att = _fft_convolve(d_tot, k_att)
            d_rep = _fft_convolve(d_tot, k_rep)
            u_fiss = 2.0 * d_att - 0.5 * self.gamma_fiss * d_rep - 0.25 * (d_tot * d_tot)
            uf_y, uf_x = _grad_periodic(u_fiss)

            vel_y = uf_y.expand(-1, self.num_species, -1, -1)
            vel_x = uf_x.expand(-1, self.num_species, -1, -1)

            if self.sigma > 0.0:
                fh_y, fh_x = _flory_huggins_force(d_tot, theta, k_att, self.sigma)
                vel_y = vel_y + fh_y
                vel_x = vel_x + fh_x

            mass, theta = _reintegrate_advect(
                mass, vel_y, vel_x, theta=theta, dt=self.dt, max_disp=2.0
            )
            assert theta is not None
            d_new = mass.sum(dim=1, keepdim=True)

            # 4. Mass-weighted intra-droplet Allen-Cahn coherence (sets domain-wall
            #    width xi ~ sqrt(d_coh / beta) while isolating separate droplets).
            if self.d_coh > 0.0:
                d_loc = _fft_convolve(d_new, k_coh)
                th_loc = _fft_convolve(d_new * theta, k_coh) / (d_loc + 1e-6)
                occ_gate = d_new / (d_new + 0.125)
                theta = torch.clamp(theta + self.d_coh * occ_gate * (th_loc - theta), -1.0, 1.0)

            # 5. Neighbor-template catalytic alignment across phase boundaries + bistability.
            if self.lambda_align > 0.0:
                w_cat = d_new * (theta * theta).mean(dim=1, keepdim=True)
                den_cat = _fft_convolve(w_cat, k_cat)
                num_cat = _fft_convolve(w_cat * theta, k_cat)
                theta_bar_cat = num_cat / (den_cat + 1e-6)
                alpha_cat = torch.clamp(
                    self.dt * self.lambda_align * (den_cat / (den_cat + w_cat + 0.0625)),
                    0.0,
                    0.5,
                )
                theta = torch.clamp(theta + alpha_cat * (theta_bar_cat - theta), -1.0, 1.0)

            if self.beta > 0.0:
                theta = _bistable_restore(theta, beta=self.beta, dt=self.dt)

        return {"mass": mass, "monomer": monomer, "theta": theta}

    def quantize_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        combined = torch.cat(
            [state["mass"][batch_idx], state["monomer"][batch_idx], state["theta"][batch_idx]],
            dim=0,
        )
        vmin = [0.0] * (self.num_species + 1) + [-1.0] * self.num_params
        vmax = [1.0] * (self.num_species + 1) + [1.0] * self.num_params
        return quantize_state(combined, vmin=vmin, vmax=vmax)

    def raw_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        m = state["mass"][batch_idx]
        mon = state["monomer"][batch_idx]
        th = state["theta"][batch_idx]
        d = m.sum(dim=0, keepdim=True)
        occ = d / (d + 0.25)
        combined = torch.cat([m, mon, th * occ], dim=0)
        return combined.detach().cpu().numpy()

    def extra_metrics(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        aux = _hereditary_aux_metrics(state["mass"][batch_idx], state["theta"][batch_idx])
        droplet_mass = aux["total_mass"]
        monomer_mass = float(state["monomer"][batch_idx].sum().item())
        th = state["theta"][batch_idx]
        d = state["mass"][batch_idx].sum(dim=0)
        aux["droplet_mass"] = droplet_mass
        aux["monomer_mass"] = monomer_mass
        aux["total_mass"] = droplet_mass + monomer_mass
        aux["droplet_mass_fraction"] = float(droplet_mass / max(droplet_mass + monomer_mass, 1e-12))
        aux["droplet_max_density"] = float(d.max().item())
        aux["theta_adj_corr"] = float((th[:, :, :-1] * th[:, :, 1:]).mean().item())
        return aux

    def clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            "mass": state["mass"].clone(),
            "monomer": state["monomer"].clone(),
            "theta": state["theta"].clone(),
        }

    def stack_states(self, states: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {
            "mass": torch.cat([s["mass"] for s in states], dim=0),
            "monomer": torch.cat([s["monomer"] for s in states], dim=0),
            "theta": torch.cat([s["theta"] for s in states], dim=0),
        }

    def slice_state(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        return {
            "mass": state["mass"][batch_idx : batch_idx + 1].clone(),
            "monomer": state["monomer"][batch_idx : batch_idx + 1].clone(),
            "theta": state["theta"][batch_idx : batch_idx + 1].clone(),
        }

    def extract_donor(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        m = state["mass"][batch_idx]
        mon = state["monomer"][batch_idx]
        th = state["theta"][batch_idx]
        d = m.sum(dim=0)
        order = (th * th).mean(dim=0)
        score = d * (0.25 + order)
        y0, x0 = _select_peak_patch_origin(score, self.patch_size)
        return {
            "mass": _extract_periodic_patch(m, y0, x0, self.patch_size),
            "monomer": _extract_periodic_patch(mon, y0, x0, self.patch_size),
            "theta": _extract_periodic_patch(th, y0, x0, self.patch_size),
        }

    def scramble_donor(
        self,
        donor: Dict[str, torch.Tensor],
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        c, ph, pw = donor["mass"].shape
        p = donor["theta"].shape[0]
        g = _cpu_generator(seed)
        perm_m = torch.randperm(ph * pw, generator=g).to(donor["mass"].device)
        perm_mon = torch.randperm(ph * pw, generator=g).to(donor["monomer"].device)
        perm_t = torch.randperm(ph * pw, generator=g).to(donor["theta"].device)
        signs = (2 * torch.randint(0, 2, (p, ph * pw), generator=g) - 1).to(
            device=donor["theta"].device, dtype=donor["theta"].dtype
        )
        return {
            "mass": donor["mass"].reshape(c, ph * pw)[:, perm_m].reshape(c, ph, pw).clone(),
            "monomer": donor["monomer"].reshape(1, ph * pw)[:, perm_mon].reshape(1, ph, pw).clone(),
            "theta": (donor["theta"].reshape(p, ph * pw)[:, perm_t] * signs)
            .reshape(p, ph, pw)
            .clone(),
        }

    def transplant_donor(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        out = self.clone_state(state)
        _, ph, pw = donor["mass"].shape
        y0 = (self.height - ph) // 2
        x0 = (self.width - pw) // 2

        old_total = float(
            (out["mass"][batch_idx].sum() + out["monomer"][batch_idx].sum()).item()
        )
        out["mass"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["mass"].to(
            device=out["mass"].device, dtype=out["mass"].dtype
        )
        out["monomer"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["monomer"].to(
            device=out["monomer"].device, dtype=out["monomer"].dtype
        )
        out["theta"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["theta"].to(
            device=out["theta"].device, dtype=out["theta"].dtype
        )

        # Uniformly rescale ambient (mass, monomer) outside patch to preserve exact total mass.
        mask = torch.ones((self.height, self.width), device=out["mass"].device, dtype=torch.bool)
        mask[y0 : y0 + ph, x0 : x0 + pw] = False
        patch_total = float((donor["mass"].sum() + donor["monomer"].sum()).item())
        ambient_total = float(
            (out["mass"][batch_idx][:, mask].sum() + out["monomer"][batch_idx][:, mask].sum()).item()
        )
        target_ambient = max(0.0, old_total - patch_total)
        if ambient_total > 1e-12:
            scale = target_ambient / ambient_total
            out["mass"][batch_idx] = torch.where(
                mask[None, :, :], out["mass"][batch_idx] * scale, out["mass"][batch_idx]
            )
            out["monomer"][batch_idx] = torch.where(
                mask[None, :, :], out["monomer"][batch_idx] * scale, out["monomer"][batch_idx]
            )
        return out

    def _template_field(self, mass: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        d = mass.sum(dim=0, keepdim=True)
        occ = d / (d + 0.25)
        return torch.cat([mass * 2.0, theta * occ], dim=0)

    def measure_donor_presence(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        m = state["mass"][batch_idx]
        th = state["theta"][batch_idx]
        dm = donor["mass"].to(device=m.device, dtype=m.dtype)
        dt = donor["theta"].to(device=th.device, dtype=th.dtype)

        field_rep = self._template_field(m, th)
        donor_rep = self._template_field(dm, dt)
        count, max_corr = count_2d_matched_copies(field_rep, donor_rep)
        tm_frac = _template_mass_fraction(m, th, dm, dt)
        return {
            "copy_count": count,
            "max_similarity": max_corr,
            "template_mass_fraction": tm_frac,
        }


# ---------------------------------------------------------------------------
# Rung 5: Self-Referential Catalytic Protocells (K=8, 256 genotypes, random J)
# ---------------------------------------------------------------------------


def _sample_quenched_bilinear_chemistry(
    batch_size: int,
    num_channels: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample quenched random bilinear reaction tensors J_{abc} with zero bias.

    Properties:
    - Strictly off-diagonal (J_{abb} = 0) so theta_b^2 does not create a constant
      genotype-independent field bias.
    - Symmetric in (b, c) with variance normalized so E_J[R_a(theta)] = 0 and
      Var_J[R_a(theta)] = 1 identically for every theta in {-1, +1}^K.
    - Exact Z_2^K equivariance in distribution: flipping any subset of channel
      signs s in {-1, +1}^K maps J_{abc} -> s_a s_b s_c J_{abc} with identical law.
    """
    k = int(num_channels)
    g = _cpu_generator(seed + 77777)
    raw = torch.randn((batch_size, k, k, k), generator=g, dtype=torch.float32)
    # Symmetrize over (b, c) and zero the diagonal b == c.
    sym = 0.5 * (raw + raw.transpose(-1, -2))
    eye = torch.eye(k, dtype=torch.bool).view(1, 1, k, k)
    sym = sym.masked_fill(eye, 0.0)
    # For off-diagonal b != c, Var(sum_{b != c} sym_{abc} theta_b theta_c) = 2 * sum_{b<c} 4 * Var(sym_{abc}).
    # Since sym_{abc} = 0.5*(z_bc + z_cb) has Var = 0.5, sum_{b<c} (2*sym_{abc})^2 has mean 2 * K*(K-1)/2 = K*(K-1).
    # Dividing by sqrt(K * (K - 1)) gives Var_J[R_a(theta)] == 1.0 exactly!
    scale = 1.0 / math.sqrt(float(max(1, k * (k - 1))))
    return (sym * scale).to(device)


class SelfReferentialProtocells:
    """Rung 5: Coherent quantized dividing protocells with endogenous self-referential
    bilinear chemistry J_{abc} (K = 8 channels -> 2^8 = 256 genotypes).

    Closes the gap between Rung 2 (endogenous state-dependent physics without membranes)
    and Rung 4 (coherent dividing membranes with passive neutral Z_2-symmetric labels):
      - Each universe seed draws a fresh quenched random bilinear reaction tensor
        J_{abc} with zero rigged target genotype.
      - Local self-catalytic closure A_cat(theta) = (1/K) sum_a theta_a tanh(R_a(theta)),
        where R_a(theta) = sum_{b != c} J_{abc} theta_b theta_c, directly controls
        monomer polymerization rate, monomer chemotaxis, and cross-boundary catalytic
        templating weight w_cat = d * max(0, A_cat)^2.
      - Strict closed mass conservation sum(mass) + sum(monomer) == const to < 1e-6.
      - Setting `use_self_ref=False` restores neutral constant catalysis (Rung 4 control).
    """

    is_tape_soup: bool = False

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        num_channels: int = 8,
        sigma: float = 1.0,
        beta: float = 1.0,
        gamma_fiss: float = 1.0,
        lambda_align: float = 1.0,
        d_coh: float = 0.5,
        chemo_strength: float = 0.5,
        k_grow: float = 1.0,
        k_decay: float = 0.0625,
        d_monomer: float = 0.25,
        dt: float = 0.25,
        r_att: float = 4.0,
        r_rep: float = 8.0,
        r_cat: float = 6.0,
        r_coh: float = 2.0,
        use_self_ref: bool = True,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.num_channels = int(num_channels)
        self.sigma = float(sigma)
        self.beta = float(beta)
        self.gamma_fiss = float(gamma_fiss)
        self.lambda_align = float(lambda_align)
        self.d_coh = float(d_coh)
        self.chemo_strength = float(chemo_strength)
        self.k_grow = float(k_grow)
        self.k_decay = float(k_decay)
        self.d_monomer = float(d_monomer)
        self.dt = float(dt)
        self.r_att = float(r_att)
        self.r_rep = float(r_rep)
        self.r_cat = float(r_cat)
        self.r_coh = float(r_coh)
        self.use_self_ref = bool(use_self_ref)
        self.device = torch.device(device)
        self.patch_size = max(4, min(32, min(self.height, self.width) // 4))

        self._k_att_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_att, device=self.device
        )
        self._k_rep_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_rep, device=self.device
        )
        self._k_cat_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_cat, device=self.device
        )
        self._k_coh_fft = _make_gaussian_kernel_fft(
            self.height, self.width, self.r_coh, device=self.device
        )

    def init_state(self, batch_size: int = 1, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Uniform random droplet mass, ambient monomer, theta in [-1, 1]^K, and quenched J."""
        g = _cpu_generator(seed)
        mass = 0.5 * torch.rand(
            (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
        )
        monomer = 0.5 * torch.rand(
            (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
        )
        theta = 2.0 * torch.rand(
            (batch_size, self.num_channels, self.height, self.width),
            generator=g,
            dtype=torch.float32,
        ) - 1.0
        j_tensor = _sample_quenched_bilinear_chemistry(
            batch_size=batch_size, num_channels=self.num_channels, seed=seed, device=self.device
        )
        return {
            "mass": mass.to(self.device),
            "monomer": monomer.to(self.device),
            "theta": theta.to(self.device),
            "J": j_tensor,
        }

    def init_fresh_for_donor(
        self,
        donor: Dict[str, torch.Tensor],
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Fresh uniform random noise soup under the donor's EXACT quenched universe chemistry J."""
        st = self.init_state(batch_size=1, seed=seed)
        st["J"] = donor["J"][None, ...].to(device=self.device, dtype=torch.float32).clone()
        return st

    def catalytic_closure(self, theta: torch.Tensor, j_tensor: torch.Tensor) -> torch.Tensor:
        """Compute local self-catalytic closure A_cat(theta) = mean_a(theta_a * tanh(J(theta, theta)_a))."""
        if not self.use_self_ref:
            # Neutral constant catalysis baseline (matches Rung 4 order-only symmetry).
            return 0.5 * (theta * theta).mean(dim=1, keepdim=True)
        b, k, h, w = theta.shape
        hw = h * w
        th_flat = theta.reshape(b, k, hw)
        j_mat = j_tensor.reshape(b, k, k * k)
        # Chunk over spatial pixels to keep peak VRAM low even for K=16 at 512x512.
        chunk_size = 65536
        if hw <= chunk_size:
            outer = (th_flat[:, :, None, :] * th_flat[:, None, :, :]).reshape(b, k * k, hw)
            rxn = torch.bmm(j_mat, outer).reshape(b, k, h, w)
        else:
            rxn_chunks = []
            for start in range(0, hw, chunk_size):
                tc = th_flat[:, :, start : start + chunk_size]
                oc = (tc[:, :, None, :] * tc[:, None, :, :]).reshape(b, k * k, -1)
                rxn_chunks.append(torch.bmm(j_mat, oc))
            rxn = torch.cat(rxn_chunks, dim=2).reshape(b, k, h, w)
        return (theta * torch.tanh(rxn)).mean(dim=1, keepdim=True)

    def step(
        self,
        state: Dict[str, torch.Tensor],
        num_steps: int = 1,
    ) -> Dict[str, torch.Tensor]:
        mass = state["mass"].clone()
        monomer = state["monomer"].clone()
        theta = state["theta"].clone()
        j_tensor = state["J"]

        k_att = self._k_att_fft.to(device=mass.device)
        k_rep = self._k_rep_fft.to(device=mass.device)
        k_cat = self._k_cat_fft.to(device=mass.device)
        k_coh = self._k_coh_fft.to(device=mass.device)

        diff_coeff = min(0.125, self.d_monomer * self.dt)
        decay_frac = min(0.5, self.k_decay * self.dt)

        for _ in range(int(num_steps)):
            # 1. Strictly conservative monomer diffusion.
            monomer = monomer + diff_coeff * _laplacian_5pt(monomer)

            # 2. Endogenous self-catalytic monomer polymerization & bulk decay (m <-> d).
            a_cat = self.catalytic_closure(theta, j_tensor)
            act = torch.clamp(a_cat, min=0.0)
            cat_rate = act * act  # Nonlinear autocatalytic closure gap (zero if A_cat <= 0)
            raw_grow = self.dt * self.k_grow * monomer * cat_rate * (mass / (mass + 0.25))
            grow = torch.minimum(raw_grow, monomer)
            decay = decay_frac * mass

            mass = mass + grow - decay
            monomer = monomer - grow + decay

            # 3. Cohesion + Rayleigh fission + monomer chemotaxis + Flory-Huggins immiscibility.
            d_att = _fft_convolve(mass, k_att)
            d_rep = _fft_convolve(mass, k_rep)
            u_pot = 2.0 * d_att - 0.5 * self.gamma_fiss * d_rep - 0.25 * (mass * mass)
            if self.chemo_strength > 0.0:
                m_att = _fft_convolve(monomer, k_att)
                u_pot = u_pot + self.chemo_strength * act * m_att
            vel_y, vel_x = _grad_periodic(u_pot)

            if self.sigma > 0.0:
                fh_y, fh_x = _flory_huggins_force(mass, theta, k_att, self.sigma)
                vel_y = vel_y + fh_y
                vel_x = vel_x + fh_x

            mass, theta = _reintegrate_advect(
                mass, vel_y, vel_x, theta=theta, dt=self.dt, max_disp=2.0
            )
            assert theta is not None

            # 4. Mass-weighted intra-droplet Allen-Cahn coherence.
            if self.d_coh > 0.0:
                d_loc = _fft_convolve(mass, k_coh)
                th_loc = _fft_convolve(mass * theta, k_coh) / (d_loc + 1e-6)
                occ_gate = mass / (mass + 0.125)
                theta = torch.clamp(theta + self.d_coh * occ_gate * (th_loc - theta), -1.0, 1.0)

            # 5. Activity-weighted cross-boundary catalytic templating + bistable quantization.
            if self.lambda_align > 0.0:
                a_new = torch.clamp(self.catalytic_closure(theta, j_tensor), min=0.0)
                w_cat = mass * (a_new * a_new)
                den_cat = _fft_convolve(w_cat, k_cat)
                num_cat = _fft_convolve(w_cat * theta, k_cat)
                theta_bar_cat = num_cat / (den_cat + 1e-6)
                # Active catalytic neighbors imprint strongly onto low-activity/nascent droplets.
                alpha_cat = torch.clamp(
                    self.dt * self.lambda_align * (den_cat / (den_cat + w_cat + 0.03125)),
                    0.0,
                    0.5,
                )
                theta = torch.clamp(theta + alpha_cat * (theta_bar_cat - theta), -1.0, 1.0)

            if self.beta > 0.0:
                theta = _bistable_restore(theta, beta=self.beta, dt=self.dt)

        return {"mass": mass, "monomer": monomer, "theta": theta, "J": j_tensor}

    def quantize_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        combined = torch.cat(
            [state["mass"][batch_idx], state["monomer"][batch_idx], state["theta"][batch_idx]],
            dim=0,
        )
        vmin = [0.0, 0.0] + [-1.0] * self.num_channels
        vmax = [2.0, 1.0] + [1.0] * self.num_channels
        return quantize_state(combined, vmin=vmin, vmax=vmax)

    def raw_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        m = state["mass"][batch_idx]
        mon = state["monomer"][batch_idx]
        th = state["theta"][batch_idx]
        occ = m / (m + 0.25)
        return torch.cat([m, mon, th * occ], dim=0).detach().cpu().numpy()

    def extra_metrics(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        m = state["mass"][batch_idx]
        mon = state["monomer"][batch_idx]
        th = state["theta"][batch_idx]
        j_one = state["J"][batch_idx : batch_idx + 1]

        aux = _hereditary_aux_metrics(m, th)
        droplet_mass = aux["total_mass"]
        monomer_mass = float(mon.sum().item())
        d = m[0]
        w = d / max(droplet_mass, 1e-12)

        a_cat = self.catalytic_closure(th[None, ...], j_one)[0, 0]
        mean_acat = float((a_cat * w).sum().item())

        # Dominant genotype mass share over all 2^K orthants.
        k = self.num_channels
        bits = (th >= 0.0).to(torch.int64)
        weights = (1 << torch.arange(k, device=th.device, dtype=torch.int64)).view(k, 1, 1)
        orth_id = torch.sum(bits * weights, dim=0).reshape(-1)
        hist = torch.zeros(1 << k, device=th.device, dtype=torch.float32)
        hist.scatter_add_(0, orth_id, w.reshape(-1))
        top1_share = float(hist.max().item())
        top3_share = float(torch.topk(hist, k=min(3, hist.numel())).values.sum().item())

        aux["droplet_mass"] = droplet_mass
        aux["monomer_mass"] = monomer_mass
        aux["total_mass"] = droplet_mass + monomer_mass
        aux["droplet_mass_fraction"] = float(droplet_mass / max(droplet_mass + monomer_mass, 1e-12))
        aux["droplet_max_density"] = float(d.max().item())
        aux["theta_adj_corr"] = float((th[:, :, :-1] * th[:, :, 1:]).mean().item())
        aux["mean_autocatalytic_closure"] = mean_acat
        aux["top1_genotype_share"] = top1_share
        aux["top3_genotype_share"] = top3_share
        return aux

    def clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in state.items()}

    def stack_states(self, states: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {k: torch.cat([s[k] for s in states], dim=0) for k in states[0].keys()}

    def slice_state(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        return {k: v[batch_idx : batch_idx + 1].clone() for k, v in state.items()}

    def extract_donor(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        m = state["mass"][batch_idx]
        mon = state["monomer"][batch_idx]
        th = state["theta"][batch_idx]
        j_one = state["J"][batch_idx : batch_idx + 1]
        a_cat = torch.clamp(self.catalytic_closure(th[None, ...], j_one)[0, 0], min=0.0)
        score = m[0] * (0.125 + a_cat * a_cat)
        y0, x0 = _select_peak_patch_origin(score, self.patch_size)
        return {
            "mass": _extract_periodic_patch(m, y0, x0, self.patch_size),
            "monomer": _extract_periodic_patch(mon, y0, x0, self.patch_size),
            "theta": _extract_periodic_patch(th, y0, x0, self.patch_size),
            "J": state["J"][batch_idx].clone(),
        }

    def scramble_donor(
        self,
        donor: Dict[str, torch.Tensor],
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        _, ph, pw = donor["mass"].shape
        k = donor["theta"].shape[0]
        g = _cpu_generator(seed)
        perm_m = torch.randperm(ph * pw, generator=g).to(donor["mass"].device)
        perm_mon = torch.randperm(ph * pw, generator=g).to(donor["monomer"].device)
        perm_t = torch.randperm(ph * pw, generator=g).to(donor["theta"].device)
        signs = (2 * torch.randint(0, 2, (k, ph * pw), generator=g) - 1).to(
            device=donor["theta"].device, dtype=donor["theta"].dtype
        )
        return {
            "mass": donor["mass"].reshape(1, ph * pw)[:, perm_m].reshape(1, ph, pw).clone(),
            "monomer": donor["monomer"].reshape(1, ph * pw)[:, perm_mon].reshape(1, ph, pw).clone(),
            "theta": (donor["theta"].reshape(k, ph * pw)[:, perm_t] * signs)
            .reshape(k, ph, pw)
            .clone(),
            "J": donor["J"].clone(),
        }

    def transplant_donor(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        out = self.clone_state(state)
        _, ph, pw = donor["mass"].shape
        y0 = (self.height - ph) // 2
        x0 = (self.width - pw) // 2

        old_total = float(
            (out["mass"][batch_idx].sum() + out["monomer"][batch_idx].sum()).item()
        )
        out["mass"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["mass"].to(
            device=out["mass"].device, dtype=out["mass"].dtype
        )
        out["monomer"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["monomer"].to(
            device=out["monomer"].device, dtype=out["monomer"].dtype
        )
        out["theta"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["theta"].to(
            device=out["theta"].device, dtype=out["theta"].dtype
        )
        out["J"][batch_idx] = donor["J"].to(device=out["J"].device, dtype=out["J"].dtype)

        mask = torch.ones((self.height, self.width), device=out["mass"].device, dtype=torch.bool)
        mask[y0 : y0 + ph, x0 : x0 + pw] = False
        patch_total = float((donor["mass"].sum() + donor["monomer"].sum()).item())
        ambient_total = float(
            (out["mass"][batch_idx][:, mask].sum() + out["monomer"][batch_idx][:, mask].sum()).item()
        )
        target_ambient = max(0.0, old_total - patch_total)
        if ambient_total > 1e-12:
            scale = target_ambient / ambient_total
            out["mass"][batch_idx] = torch.where(
                mask[None, :, :], out["mass"][batch_idx] * scale, out["mass"][batch_idx]
            )
            out["monomer"][batch_idx] = torch.where(
                mask[None, :, :], out["monomer"][batch_idx] * scale, out["monomer"][batch_idx]
            )
        return out

    def _template_field(self, mass: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        occ = mass / (mass + 0.25)
        return torch.cat([mass, theta * occ], dim=0)

    def measure_donor_presence(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        m = state["mass"][batch_idx]
        th = state["theta"][batch_idx]
        dm = donor["mass"].to(device=m.device, dtype=m.dtype)
        dt = donor["theta"].to(device=th.device, dtype=th.dtype)

        count, max_corr = count_2d_matched_copies(
            self._template_field(m, th), self._template_field(dm, dt)
        )
        tm_frac = _template_mass_fraction(m, th, dm, dt, cos_threshold=0.80)
        return {
            "copy_count": count,
            "max_similarity": max_corr,
            "template_mass_fraction": tm_frac,
        }


# ---------------------------------------------------------------------------
# Rung 6: Spiegelman's Monster vs Spatial Hypercycles & Parasite Resistance
# ---------------------------------------------------------------------------


class HypercycleProtocells:
    """Rung 6: Closed mass-conserving 5-member cyclic hypercycle + Spiegelman Parasite.

    Tests Boerlijst & Hogeweg's (1991) spatial spiral-wave parasite-resistance mechanism
    and compartmentalized protocell fission against well-mixed mass-action collapse:
      - 5 cyclic catalytic species A_0 -> A_1 -> A_2 -> A_3 -> A_4 -> A_0
        (smallest cyclic hypercycle with unstable rotating limit cycles!).
      - 1 selfish catalytic parasite P ("Spiegelman's Monster") catalyzed by A_0
        at rate `alpha_para * k_cyc` (with `alpha_para > 1` faster than A_1!) while
        catalyzing nothing in return.
      - Closed total mass budget `sum(A_0..A_4) + P + monomer == const` to < 1e-6.
      - Three exact spatial geometry modes under identical rate constants:
          1. `well_mixed`: global spatial averaging (exact mass-action collapse for alpha_para > 1)
          2. `spatial_rd`: 2D mass-conserving reaction-diffusion (spiral waves expel parasites)
          3. `spatial_protocells`: 2D immiscible Rayleigh-fission protocell compartments.
    """

    is_tape_soup: bool = False

    def __init__(
        self,
        height: int = 512,
        width: int = 512,
        num_cycle: int = 5,
        alpha_para: float = 2.0,
        mode: str = "spatial_rd",
        parasite_init: str = "ubiquitous",
        k_cyc: float = 2.0,
        k_decay: float = 0.0625,
        d_polymer: float = 0.125,
        d_monomer: float = 0.25,
        sigma: float = 1.0,
        gamma_fiss: float = 1.0,
        dt: float = 0.25,
        r_cat: float = 2.0,
        r_att: float = 4.0,
        r_rep: float = 8.0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        if mode not in ("well_mixed", "spatial_rd", "spatial_protocells"):
            raise ValueError(f"Unknown mode: {mode}")
        if parasite_init not in ("ubiquitous", "mutant"):
            raise ValueError(f"Unknown parasite_init: {parasite_init}")
        self.height = int(height)
        self.width = int(width)
        self.num_cycle = int(num_cycle)
        self.num_species = self.num_cycle + 1  # cycle species 0..M-1 + parasite M
        self.alpha_para = float(alpha_para)
        self.mode = mode
        self.parasite_init = parasite_init
        self.k_cyc = float(k_cyc)
        self.k_decay = float(k_decay)
        self.d_polymer = float(d_polymer)
        self.d_monomer = float(d_monomer)
        self.sigma = float(sigma)
        self.gamma_fiss = float(gamma_fiss)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.patch_size = max(4, min(32, min(self.height, self.width) // 4))

        self._k_cat_fft = _make_gaussian_kernel_fft(
            self.height, self.width, r_cat, device=self.device
        )
        self._k_att_fft = _make_gaussian_kernel_fft(
            self.height, self.width, r_att, device=self.device
        )
        self._k_rep_fft = _make_gaussian_kernel_fft(
            self.height, self.width, r_rep, device=self.device
        )

    def init_state(self, batch_size: int = 1, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Uniform random initial concentrations for cycle species, parasite, and monomer."""
        g = _cpu_generator(seed)
        # Expected cycle mass = 5 * 0.1 = 0.5, parasite = 0.05 (0 if alpha_para == 0), monomer = 0.5.
        cycle = 0.2 * torch.rand(
            (batch_size, self.num_cycle, self.height, self.width), generator=g, dtype=torch.float32
        )
        if self.alpha_para > 0.0 and self.parasite_init == "ubiquitous":
            para = 0.1 * torch.rand(
                (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
            )
        else:
            para = torch.zeros((batch_size, 1, self.height, self.width), dtype=torch.float32)
        species = torch.cat([cycle, para], dim=1)
        monomer = 0.25 + 0.5 * torch.rand(
            (batch_size, 1, self.height, self.width), generator=g, dtype=torch.float32
        )
        if self.mode == "well_mixed":
            species = species.mean(dim=(-2, -1), keepdim=True).expand_as(species).clone()
            monomer = monomer.mean(dim=(-2, -1), keepdim=True).expand_as(monomer).clone()
        return {"species": species.to(self.device), "monomer": monomer.to(self.device)}

    def inject_parasite_mutant(
        self,
        state: Dict[str, torch.Tensor],
        mass_fraction: float = 0.01,
    ) -> Dict[str, torch.Tensor]:
        """Strictly mass-conserving Boerlijst-Hogeweg parasite mutant inoculation.

        Converts `mass_fraction` of total closed mass into Parasite P while
        subtracting the exact same mass proportionally from the existing pool
        (uniformly in `well_mixed`, or inside a localized central mutant patch
        in 2D spatial modes) so `sum(species) + sum(monomer)` is conserved to < 1e-6.
        """
        if self.alpha_para <= 0.0 or mass_fraction <= 0.0:
            return self.clone_state(state)
        out = self.clone_state(state)
        sp = out["species"]
        mon = out["monomer"]
        m_cyc = self.num_cycle
        b, _, h, w = sp.shape

        if self.mode == "well_mixed":
            # Uniformly convert `mass_fraction` of existing polymer+monomer into P.
            scale = 1.0 - mass_fraction
            tot = sp.sum(dim=1, keepdim=True) + mon
            delta_p = mass_fraction * tot
            sp = sp * scale
            mon = mon * scale
            sp[:, m_cyc : m_cyc + 1] = sp[:, m_cyc : m_cyc + 1] + delta_p
            return {"species": sp, "monomer": mon}

        # Localized mutant patch (patch area = 1/64 of arena, e.g. 64x64 on 512x512).
        pw = max(2, min(h, w) // 8)
        y0 = (h - pw) // 2
        x0 = (w - pw) // 2
        patch_mask = torch.zeros((1, 1, h, w), device=sp.device, dtype=torch.bool)
        patch_mask[:, :, y0 : y0 + pw, x0 : x0 + pw] = True

        for bi in range(b):
            tot_m = float((sp[bi].sum() + mon[bi].sum()).item())
            target_p = mass_fraction * tot_m
            # Draw `target_p` from local patch mass first (capped at 50% of local mass),
            # or globally rescale if local mass < target_p, conserving exact total mass!
            patch_mass = float((sp[bi, :, y0 : y0 + pw, x0 : x0 + pw].sum() + mon[bi, :, y0 : y0 + pw, x0 : x0 + pw].sum()).item())
            actual_p = min(target_p, 0.5 * patch_mass)
            if patch_mass > 1e-12 and actual_p > 0.0:
                keep = 1.0 - actual_p / patch_mass
                sp[bi, :, y0 : y0 + pw, x0 : x0 + pw] *= keep
                mon[bi, :, y0 : y0 + pw, x0 : x0 + pw] *= keep
                sp[bi, m_cyc, y0 : y0 + pw, x0 : x0 + pw] += actual_p / float(pw * pw)
        return {"species": sp, "monomer": mon}

    def step(
        self,
        state: Dict[str, torch.Tensor],
        num_steps: int = 1,
    ) -> Dict[str, torch.Tensor]:
        species = state["species"].clone()
        monomer = state["monomer"].clone()
        m_cyc = self.num_cycle

        k_cat = self._k_cat_fft.to(device=species.device)
        k_att = self._k_att_fft.to(device=species.device)
        k_rep = self._k_rep_fft.to(device=species.device)

        diff_pol = min(0.125, self.d_polymer * self.dt)
        diff_mon = min(0.125, self.d_monomer * self.dt)
        decay_frac = min(0.5, self.k_decay * self.dt)

        for _ in range(int(num_steps)):
            if self.mode == "well_mixed":
                sp_mean = species.mean(dim=(-2, -1), keepdim=True)
                mon_mean = monomer.mean(dim=(-2, -1), keepdim=True)
                cyc = sp_mean[:, :m_cyc]
                para = sp_mean[:, m_cyc : m_cyc + 1]
                cat_cyc = torch.roll(cyc, shifts=1, dims=1)  # (i-1) mod M catalyzes i
                cat_para = cyc[:, 0:1]                       # A_0 catalyzes P
                raw_grow_cyc = self.dt * self.k_cyc * mon_mean * cyc * cat_cyc
                raw_grow_para = self.dt * (self.alpha_para * self.k_cyc) * mon_mean * para * cat_para
                raw_grow = torch.cat([raw_grow_cyc, raw_grow_para], dim=1)
                tot_raw = raw_grow.sum(dim=1, keepdim=True)
                scale = torch.clamp(mon_mean / (tot_raw + 1e-12), max=1.0)
                grow = raw_grow * scale
                decay = decay_frac * sp_mean
                sp_next = sp_mean + grow - decay
                mon_next = mon_mean - grow.sum(dim=1, keepdim=True) + decay.sum(dim=1, keepdim=True)
                species = sp_next.expand_as(species).clone()
                monomer = mon_next.expand_as(monomer).clone()
                continue

            # 1. Conservative monomer diffusion.
            monomer = monomer + diff_mon * _laplacian_5pt(monomer)

            # 2. Local cyclic hypercycle catalysis + parasite catalysis (exact pixel mass conservation).
            sensed = _fft_convolve(species[:, :m_cyc], k_cat)
            cyc = species[:, :m_cyc]
            para = species[:, m_cyc : m_cyc + 1]
            cat_cyc = torch.roll(sensed, shifts=1, dims=1)  # (i-1) mod M catalyzes i
            cat_para = sensed[:, 0:1]                       # A_0 catalyzes P

            raw_grow_cyc = self.dt * self.k_cyc * monomer * cyc * cat_cyc
            raw_grow_para = self.dt * (self.alpha_para * self.k_cyc) * monomer * para * cat_para
            raw_grow = torch.cat([raw_grow_cyc, raw_grow_para], dim=1)
            tot_raw = raw_grow.sum(dim=1, keepdim=True)
            scale = torch.clamp(monomer / (tot_raw + 1e-12), max=1.0)
            grow = raw_grow * scale
            decay = decay_frac * species

            species = species + grow - decay
            monomer = monomer - grow.sum(dim=1, keepdim=True) + decay.sum(dim=1, keepdim=True)

            # 3. Spatial transport: conservative diffusion (spatial_rd) or active protocell
            #    fission + composition immiscibility (spatial_protocells).
            if self.mode == "spatial_rd":
                species = species + diff_pol * _laplacian_5pt(species)
            else:
                d_tot = species.sum(dim=1, keepdim=True)
                d_att = _fft_convolve(d_tot, k_att)
                d_rep = _fft_convolve(d_tot, k_rep)
                u_fiss = 2.0 * d_att - 0.5 * self.gamma_fiss * d_rep - 0.25 * (d_tot * d_tot)
                uf_y, uf_x = _grad_periodic(u_fiss)
                vel_y = uf_y.expand(-1, self.num_species, -1, -1)
                vel_x = uf_x.expand(-1, self.num_species, -1, -1)
                if self.sigma > 0.0:
                    # Composition vector in [-1, 1] drives Flory-Huggins droplet compartmentalization.
                    comp = 2.0 * (species / (d_tot + 0.125)) - 1.0
                    fh_y, fh_x = _flory_huggins_force(d_tot, comp, k_att, self.sigma)
                    vel_y = vel_y + fh_y
                    vel_x = vel_x + fh_x
                species, _ = _reintegrate_advect(
                    species, vel_y, vel_x, theta=None, dt=self.dt, max_disp=2.0
                )
                # Mild conservative intra-domain diffusion to keep smooth interfaces.
                species = species + (0.25 * diff_pol) * _laplacian_5pt(species)

        return {"species": species, "monomer": monomer}

    def quantize_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        combined = torch.cat([state["species"][batch_idx], state["monomer"][batch_idx]], dim=0)
        return quantize_state(combined, vmin=0.0, vmax=1.5)

    def raw_for_telemetry(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> np.ndarray:
        combined = torch.cat([state["species"][batch_idx], state["monomer"][batch_idx]], dim=0)
        return combined.detach().cpu().numpy()

    def extra_metrics(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        sp = state["species"][batch_idx]  # (M+1, H, W)
        mon = state["monomer"][batch_idx]
        m_cyc = self.num_cycle

        cyc_per = sp[:m_cyc].sum(dim=(-2, -1))  # (M,)
        cyc_mass = float(cyc_per.sum().item())
        para_mass = float(sp[m_cyc].sum().item())
        mon_mass = float(mon.sum().item())
        tot_mass = cyc_mass + para_mass + mon_mass

        poly_mass = cyc_mass + para_mass
        alive_count = float((cyc_per > 0.01 * max(tot_mass, 1e-12)).sum().item())
        if cyc_mass > 1e-12:
            p = cyc_per / cyc_mass
            p_pos = p[p > 1e-12]
            cyc_ent = float(-torch.sum(p_pos * torch.log2(p_pos)).item())
        else:
            cyc_ent = 0.0

        return {
            "total_mass": tot_mass,
            "hypercycle_mass_fraction": float(cyc_mass / max(tot_mass, 1e-12)),
            "parasite_mass_fraction": float(para_mass / max(tot_mass, 1e-12)),
            "monomer_mass_fraction": float(mon_mass / max(tot_mass, 1e-12)),
            "polymer_mass_fraction": float(poly_mass / max(tot_mass, 1e-12)),
            "hypercycle_species_alive": alive_count,
            "hypercycle_shannon_bits": cyc_ent,
        }

    def clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {"species": state["species"].clone(), "monomer": state["monomer"].clone()}

    def stack_states(self, states: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {
            "species": torch.cat([s["species"] for s in states], dim=0),
            "monomer": torch.cat([s["monomer"] for s in states], dim=0),
        }

    def slice_state(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        return {
            "species": state["species"][batch_idx : batch_idx + 1].clone(),
            "monomer": state["monomer"][batch_idx : batch_idx + 1].clone(),
        }

    def extract_donor(
        self,
        state: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        sp = state["species"][batch_idx]
        mon = state["monomer"][batch_idx]
        score = sp[: self.num_cycle].sum(dim=0)
        y0, x0 = _select_peak_patch_origin(score, self.patch_size)
        return {
            "species": _extract_periodic_patch(sp, y0, x0, self.patch_size),
            "monomer": _extract_periodic_patch(mon, y0, x0, self.patch_size),
        }

    def scramble_donor(
        self,
        donor: Dict[str, torch.Tensor],
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        c, ph, pw = donor["species"].shape
        g = _cpu_generator(seed)
        perm = torch.randperm(ph * pw, generator=g).to(donor["species"].device)
        return {
            "species": donor["species"].reshape(c, ph * pw)[:, perm].reshape(c, ph, pw).clone(),
            "monomer": donor["monomer"].reshape(1, ph * pw)[:, perm].reshape(1, ph, pw).clone(),
        }

    def transplant_donor(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        out = self.clone_state(state)
        _, ph, pw = donor["species"].shape
        y0 = (self.height - ph) // 2
        x0 = (self.width - pw) // 2

        old_total = float(
            (out["species"][batch_idx].sum() + out["monomer"][batch_idx].sum()).item()
        )
        out["species"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["species"].to(
            device=out["species"].device, dtype=out["species"].dtype
        )
        out["monomer"][batch_idx, :, y0 : y0 + ph, x0 : x0 + pw] = donor["monomer"].to(
            device=out["monomer"].device, dtype=out["monomer"].dtype
        )

        mask = torch.ones((self.height, self.width), device=out["species"].device, dtype=torch.bool)
        mask[y0 : y0 + ph, x0 : x0 + pw] = False
        patch_total = float((donor["species"].sum() + donor["monomer"].sum()).item())
        ambient_total = float(
            (out["species"][batch_idx][:, mask].sum() + out["monomer"][batch_idx][:, mask].sum()).item()
        )
        target_ambient = max(0.0, old_total - patch_total)
        if ambient_total > 1e-12:
            scale = target_ambient / ambient_total
            out["species"][batch_idx] = torch.where(
                mask[None, :, :], out["species"][batch_idx] * scale, out["species"][batch_idx]
            )
            out["monomer"][batch_idx] = torch.where(
                mask[None, :, :], out["monomer"][batch_idx] * scale, out["monomer"][batch_idx]
            )
        return out

    def measure_donor_presence(
        self,
        state: Dict[str, torch.Tensor],
        donor: Dict[str, torch.Tensor],
        batch_idx: int = 0,
    ) -> Dict[str, float]:
        count, max_corr = count_2d_matched_copies(state["species"][batch_idx], donor["species"])
        return {"copy_count": count, "max_similarity": max_corr}


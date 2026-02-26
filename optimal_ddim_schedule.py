"""optimal_ddim_schedule.py

Offline DDIM timestep schedule search (post-training) + custom DDIM sampling.

You do NOT retrain the UNet.
You only run extra inference with your trained model to *search* for a good
DDIM timestep subsequence.

Method (teacher trajectory matching)
-----------------------------------
- Build a dense "teacher" timestep grid (e.g. 200 points in [0, T-1]).
- Generate deterministic DDIM trajectories on that teacher grid (eta=0).
- Define a jump cost: from teacher state at time t_i, use the model's
  epsilon prediction at t_i to predict what x should be at an earlier teacher
  time t_j (one deterministic DDIM jump). Compare to the teacher state's x(t_j).
- Use dynamic programming to select K timesteps that minimize total jump cost.

This gives a defensible "research" component: the schedule is data-driven
(model-driven), not hand-picked (linear/quadratic).

Integration summary
-------------------
- Put this file next to your project scripts.
- In sample.py / eval_scores.py:
    - import `ddim_sample_custom`, `load_tseq`
    - add a CLI arg `--tseq_path`
    - when `--select optimal`, call `ddim_sample_custom(..., tseq=load_tseq(...))`

CLI (one-time schedule search)
------------------------------
Example:
  python optimal_ddim_schedule.py \
    --moddir model --epoch 200 --T 1000 --w 2.0 --v 1.0 \
    --K 50 --teacher_steps 200 --num_batches 2 --batch_size 8 \
    --out schedules/ddim_K50_teacher200_w2.json

Then reuse:
  python sample.py --ddim True --select optimal --tseq_path schedules/ddim_K50_teacher200_w2.json ...

Notes
-----
- For stability, the search uses deterministic DDIM (eta_teacher=0).
- In CFG, each step costs 2 UNet forwards (cond+uncond). This method targets
  a better quality/compute trade-off for a fixed #steps K.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------

def save_tseq(path: str, tseq: Sequence[int]) -> None:
    """Save a timestep schedule.

    Supports:
      - .json : {"tseq": [int, ...]}
      - .npy  : numpy int64 array
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    tseq_list = list(map(int, tseq))

    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tseq": tseq_list}, f, indent=2)
    elif path.endswith(".npy"):
        np.save(path, np.array(tseq_list, dtype=np.int64))
    else:
        raise ValueError(f"Unsupported extension for '{path}'. Use .json or .npy")


def load_tseq(path: str) -> List[int]:
    """Load a timestep schedule from .json or .npy."""
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and "tseq" in obj:
            return list(map(int, obj["tseq"]))
        if isinstance(obj, list):
            return list(map(int, obj))
        raise ValueError(f"Invalid JSON format in '{path}'.")
    if path.endswith(".npy"):
        arr = np.load(path)
        return list(map(int, arr.tolist()))
    raise ValueError(f"Unsupported extension for '{path}'. Use .json or .npy")


# -----------------------------------------------------------------------------
# Timestep grid helpers
# -----------------------------------------------------------------------------

def _unique_sorted_ints(xs: Sequence[int]) -> List[int]:
    return sorted(set(int(x) for x in xs))


def sanitize_tseq(tseq: Sequence[int], T: int) -> List[int]:
    """Ensure tseq is strictly increasing, inside [0, T-1], includes endpoints."""
    tseq2 = [int(t) for t in tseq if 0 <= int(t) <= T - 1]
    tseq2 = _unique_sorted_ints(tseq2)
    if len(tseq2) < 2:
        raise ValueError("tseq must contain at least two distinct timesteps")
    if tseq2[0] != 0:
        tseq2 = [0] + tseq2
    if tseq2[-1] != T - 1:
        tseq2 = tseq2 + [T - 1]
    tseq2 = _unique_sorted_ints(tseq2)
    return tseq2


def build_teacher_tseq(T: int, teacher_steps: int, select: str = "linear") -> List[int]:
    """Build a dense teacher timestep grid in [0, T-1] (ascending)."""
    if teacher_steps < 2:
        raise ValueError("teacher_steps must be >= 2")

    if select == "linear":
        raw = np.linspace(0, T - 1, teacher_steps)
        tseq = [int(x) for x in raw]
    elif select == "quadratic":
        raw = (np.linspace(0, np.sqrt(T), teacher_steps - 1) ** 2)
        tseq = [0] + [int(x) for x in raw]
        tseq[-1] = T - 1
    else:
        raise ValueError(f"Unknown teacher select='{select}' (use 'linear' or 'quadratic')")

    tseq = _unique_sorted_ints(tseq)
    # ensure endpoints
    if tseq[0] != 0:
        tseq = [0] + tseq
    if tseq[-1] != T - 1:
        tseq = tseq + [T - 1]
    return _unique_sorted_ints(tseq)


# -----------------------------------------------------------------------------
# Custom DDIM sampler (uses your existing diffusion.ddim_p_sample)
# -----------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample_custom(
    diffusion,
    shape: Tuple[int, int, int, int],
    tseq: Sequence[int],
    eta: float = 0.0,
    **model_kwargs,
) -> torch.Tensor:
    """DDIM sampling with a user-provided timestep schedule `tseq`.

    Parameters
    ----------
    diffusion : GaussianDiffusion
    shape     : (B, C, H, W)
    tseq      : ascending list of timesteps, must include 0 and T-1
    eta       : same meaning as in diffusion.ddim_sample
    model_kwargs : usually cemb=cemb
    """
    tseq = sanitize_tseq(tseq, diffusion.T)

    device = diffusion.device
    B = shape[0]

    x_t = torch.randn(shape, device=device)
    tlist = torch.zeros([B], device=device, dtype=torch.long)

    # iterate from large t to small t
    for i in range(len(tseq)):
        t_now = int(tseq[-1 - i])
        if i != len(tseq) - 1:
            t_prev = int(tseq[-2 - i])
        else:
            t_prev = -1  # matches your diffusion.ddim_sample convention

        tlist.fill_(t_now)
        prevt = torch.full_like(tlist, t_prev)
        x_t = diffusion.ddim_p_sample(x_t, tlist, prevt, eta, **model_kwargs)

    return torch.clamp(x_t, -1, 1)


# -----------------------------------------------------------------------------
# Schedule search core
# -----------------------------------------------------------------------------

def _predict_eps_cfg(
    diffusion,
    x_t: torch.Tensor,
    t: torch.Tensor,
    model_kwargs: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """Epsilon prediction with the same CFG rule as diffusion.py."""
    if model_kwargs is None:
        model_kwargs = {}

    if "cemb" in model_kwargs and model_kwargs["cemb"] is not None:
        cemb = model_kwargs["cemb"]
        pred_eps_cond = diffusion.model(x_t, t, **model_kwargs)
        mk_uncond = dict(model_kwargs)
        mk_uncond["cemb"] = torch.zeros_like(cemb)
        pred_eps_uncond = diffusion.model(x_t, t, **mk_uncond)
        pred_eps = (1.0 + diffusion.w) * pred_eps_cond - diffusion.w * pred_eps_uncond
    else:
        pred_eps = diffusion.model(x_t, t, **model_kwargs)

    return pred_eps


@torch.no_grad()
def generate_teacher_pack(
    diffusion,
    shape: Tuple[int, int, int, int],
    teacher_tseq: Sequence[int],
    seed: Optional[int] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    eta_teacher: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """Generate a deterministic teacher trajectory on `teacher_tseq`.

    Returns:
      X_teacher : (M, B, C, H, W) teacher states
      Eps_i     : (M, B, C, H, W) eps predictions at each teacher time (index 1..M-1)
      X0_i      : (M, B, C, H, W) x0_hat at each teacher time (index 1..M-1)
      teacher_tseq_sanitized

    Notes:
    - For stability, this function is intended for eta_teacher=0.
    """
    if eta_teacher != 0.0:
        raise ValueError("For schedule search, use deterministic teacher: eta_teacher must be 0.0")

    teacher_tseq = sanitize_tseq(teacher_tseq, diffusion.T)
    device = diffusion.device

    if seed is not None:
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

    B = shape[0]
    M = len(teacher_tseq)

    x = torch.randn(shape, device=device)

    X_teacher = x.new_empty((M,) + shape)
    Eps_i = x.new_zeros((M,) + shape)
    X0_i = x.new_zeros((M,) + shape)

    # last point is x at t=T-1
    X_teacher[M - 1] = x

    tbuf = torch.empty((B,), device=device, dtype=torch.long)

    # walk backwards along teacher grid
    for idx in range(M - 1, 0, -1):
        t_now = int(teacher_tseq[idx])
        t_prev = int(teacher_tseq[idx - 1])

        tbuf.fill_(t_now)
        eps = _predict_eps_cfg(diffusion, x, tbuf, model_kwargs)
        x0_hat = diffusion._predict_x0_from_eps(x, tbuf, eps)

        Eps_i[idx] = eps
        X0_i[idx] = x0_hat

        # deterministic DDIM jump to t_prev
        tprev_buf = torch.full_like(tbuf, t_prev)
        coef1 = diffusion._extract(diffusion.sqrt_alphas_bar, tprev_buf, x.shape)
        coef2 = diffusion._extract(diffusion.sqrt_one_minus_alphas_bar, tprev_buf, x.shape)
        x = coef1 * x0_hat + coef2 * eps

        X_teacher[idx - 1] = x

    return X_teacher, Eps_i, X0_i, teacher_tseq


@torch.no_grad()
def compute_jump_cost_matrix(
    diffusion,
    X_teacher: torch.Tensor,
    Eps_i: torch.Tensor,
    X0_i: torch.Tensor,
    teacher_tseq: Sequence[int],
) -> np.ndarray:
    """Compute cost matrix C where C[i,j] is the MSE of one DDIM jump i->j.

    i,j are indices in the teacher grid (ascending), and only i>j are valid.

    Cost:
      - No model forwards here (we reuse Eps_i and X0_i from teacher generation).
      - Arithmetic: O(M^2).
    """
    teacher_tseq = list(map(int, teacher_tseq))
    M = len(teacher_tseq)
    if X_teacher.shape[0] != M:
        raise ValueError("X_teacher length mismatch")

    device = X_teacher.device

    # coefficients for each teacher time (broadcastable)
    sqrt_ab = torch.tensor(
        [float(diffusion.sqrt_alphas_bar[t].item()) for t in teacher_tseq],
        device=device,
        dtype=X_teacher.dtype,
    ).view(M, 1, 1, 1, 1)

    sqrt_1mab = torch.tensor(
        [float(diffusion.sqrt_one_minus_alphas_bar[t].item()) for t in teacher_tseq],
        device=device,
        dtype=X_teacher.dtype,
    ).view(M, 1, 1, 1, 1)

    C = np.full((M, M), np.inf, dtype=np.float64)
    np.fill_diagonal(C, 0.0)

    # for each i, compute all j<i at once (vectorized)
    for i in range(1, M):
        x0 = X0_i[i].unsqueeze(0)      # (1,B,C,H,W)
        eps = Eps_i[i].unsqueeze(0)    # (1,B,C,H,W)

        x_hat = sqrt_ab[:i] * x0 + sqrt_1mab[:i] * eps          # (i,B,C,H,W)
        diff = x_hat - X_teacher[:i]                             # (i,B,C,H,W)
        mse = diff.pow(2).mean(dim=(1, 2, 3, 4))                 # (i,)

        C[i, :i] = mse.detach().cpu().double().numpy()

    return C


def dp_select_indices(C: np.ndarray, K: int) -> List[int]:
    """Pick K indices from {0..M-1} (increasing), starting at 0 and ending at M-1.

    Minimizes sum of link costs C[i_k, i_{k-1}] with i_0=0, i_{K-1}=M-1.
    """
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must be a square matrix")

    M = C.shape[0]
    if not (2 <= K <= M):
        raise ValueError(f"K must satisfy 2 <= K <= M (got K={K}, M={M})")

    dp = np.full((K, M), np.inf, dtype=np.float64)
    parent = np.full((K, M), -1, dtype=np.int64)

    dp[0, 0] = 0.0  # first selected index is 0

    for k in range(1, K):
        # i must be at least k (need i+1 points to select k+1 distinct indices)
        for i in range(k, M):
            prev_costs = dp[k - 1, :i] + C[i, :i]
            j = int(np.argmin(prev_costs))
            dp[k, i] = float(prev_costs[j])
            parent[k, i] = j

    end = M - 1
    if not np.isfinite(dp[K - 1, end]):
        raise RuntimeError("DP failed: no finite path to end")

    idxs = [end]
    i = end
    for k in range(K - 1, 0, -1):
        i = int(parent[k, i])
        if i < 0:
            raise RuntimeError("DP backtrack failed")
        idxs.append(i)

    idxs = idxs[::-1]

    # sanity
    if idxs[0] != 0 or idxs[-1] != end or len(idxs) != K:
        raise RuntimeError("DP returned an invalid index sequence")
    if any(idxs[i] >= idxs[i + 1] for i in range(len(idxs) - 1)):
        raise RuntimeError("DP returned non-increasing indices")

    return idxs


@dataclass
class ScheduleSearchConfig:
    K: int
    teacher_steps: int = 200
    teacher_select: str = "linear"
    eta_teacher: float = 0.0  # keep at 0 for determinism
    batch_size: int = 8
    num_batches: int = 2
    seed: int = 0


@torch.no_grad()
def search_optimal_tseq(
    diffusion,
    cfg: ScheduleSearchConfig,
    shape: Tuple[int, int, int, int] = (8, 3, 32, 32),
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> List[int]:
    """Search an "optimal" timestep subsequence (length K) on a teacher grid."""
    if cfg.eta_teacher != 0.0:
        raise ValueError("Use cfg.eta_teacher=0.0 for deterministic schedule search")

    B, C, H, W = shape
    shape = (cfg.batch_size, C, H, W)

    teacher_tseq = build_teacher_tseq(diffusion.T, cfg.teacher_steps, cfg.teacher_select)
    teacher_tseq = sanitize_tseq(teacher_tseq, diffusion.T)

    M = len(teacher_tseq)
    if cfg.K > M:
        raise ValueError(f"K={cfg.K} is larger than teacher grid length M={M}. Increase teacher_steps.")

    C_accum = np.zeros((M, M), dtype=np.float64)

    for b in range(cfg.num_batches):
        seed_b = int(cfg.seed + b)
        X_teacher, Eps_i, X0_i, teacher_tseq_s = generate_teacher_pack(
            diffusion,
            shape=shape,
            teacher_tseq=teacher_tseq,
            seed=seed_b,
            model_kwargs=model_kwargs,
            eta_teacher=cfg.eta_teacher,
        )
        C_b = compute_jump_cost_matrix(diffusion, X_teacher, Eps_i, X0_i, teacher_tseq_s)
        C_accum += C_b

    C_mean = C_accum / float(cfg.num_batches)

    idxs = dp_select_indices(C_mean, cfg.K)
    tseq_opt = [int(teacher_tseq[i]) for i in idxs]
    tseq_opt = sanitize_tseq(tseq_opt, diffusion.T)

    if len(tseq_opt) != cfg.K:
        # should not happen because teacher grid includes endpoints and DP enforces them
        raise RuntimeError(f"Expected schedule length K={cfg.K}, got {len(tseq_opt)}")

    return tseq_opt


# -----------------------------------------------------------------------------
# CLI: run schedule search once and save to disk
# -----------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Search an optimal DDIM timestep schedule (post-training)")

    # checkpoint / diffusion
    parser.add_argument("--moddir", type=str, default="model_backup")
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--w", type=float, default=2.0)
    parser.add_argument("--v", type=float, default=1.0)

    # schedule search
    parser.add_argument("--K", type=int, default=50)
    parser.add_argument("--teacher_steps", type=int, default=200)
    parser.add_argument("--teacher_select", type=str, default="linear", choices=["linear", "quadratic"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)

    # conditioning for CFG (optional)
    parser.add_argument("--use_conditioning", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=True)
    parser.add_argument("--clsnum", type=int, default=10)
    parser.add_argument("--cdim", type=int, default=10)

    # Unet arch (match your project defaults)
    parser.add_argument("--inch", type=int, default=3)
    parser.add_argument("--modch", type=int, default=64)
    parser.add_argument("--outch", type=int, default=3)
    parser.add_argument("--chmul", type=int, nargs="+", default=[1, 2, 2, 2])
    parser.add_argument("--numres", type=int, default=2)
    parser.add_argument("--useconv", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=True)
    parser.add_argument("--droprate", type=float, default=0.0)

    # output
    parser.add_argument("--out", type=str, default="schedules/ddim_tseq_opt.json")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    # Local imports (project files)
    from unet import Unet
    from embedding import ConditionalEmbedding
    from utils import get_named_beta_schedule
    from diffusion import GaussianDiffusion

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    net = Unet(
        in_ch=args.inch,
        mod_ch=args.modch,
        out_ch=args.outch,
        ch_mul=list(args.chmul),
        num_res_blocks=args.numres,
        cdim=args.cdim,
        use_conv=args.useconv,
        droprate=args.droprate,
        dtype=torch.float32,
    ).to(device)

    ckpt_path = os.path.join(args.moddir, f"ckpt_{args.epoch}_checkpoint.pt")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(checkpoint["net"], strict=True)

    cemblayer = ConditionalEmbedding(args.clsnum, args.cdim, args.cdim).to(device)
    cemblayer.load_state_dict(checkpoint["cemblayer"], strict=True)

    betas = get_named_beta_schedule(num_diffusion_timesteps=args.T)
    diffusion = GaussianDiffusion(
        dtype=torch.float32,
        model=net,
        betas=betas,
        w=args.w,
        v=args.v,
        device=device,
    )

    diffusion.model.eval()
    cemblayer.eval()

    model_kwargs: Dict[str, Any] = {}
    if args.use_conditioning:
        lab = torch.randint(low=0, high=args.clsnum, size=(args.batch_size,), device=device)
        model_kwargs["cemb"] = cemblayer(lab)

    cfg = ScheduleSearchConfig(
        K=args.K,
        teacher_steps=args.teacher_steps,
        teacher_select=args.teacher_select,
        eta_teacher=0.0,
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        seed=args.seed,
    )

    tseq_opt = search_optimal_tseq(
        diffusion,
        cfg,
        shape=(args.batch_size, 3, 32, 32),
        model_kwargs=model_kwargs,
    )

    save_tseq(args.out, tseq_opt)
    print(f"Saved optimal tseq (K={args.K}) to: {args.out}")
    print(tseq_opt)


if __name__ == "__main__":
    _cli()

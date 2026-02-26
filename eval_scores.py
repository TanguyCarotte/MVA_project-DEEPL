# eval_scores.py
import os
import csv
import argparse
import subprocess
from math import ceil

import torch
from torchvision.datasets import CIFAR10
from torchvision import transforms
from PIL import Image

from unet import Unet
from diffusion import GaussianDiffusion
from embedding import ConditionalEmbedding
from utils import get_named_beta_schedule
from optimal_ddim_schedule import load_tseq, ddim_sample_custom

from torch.distributed import init_process_group, destroy_process_group, get_rank

# -------------------------
# Utils image
# -------------------------
def tensor_to_uint8(x: torch.Tensor) -> torch.Tensor:
    """
    x: (B,3,32,32) in [-1,1] or [0,1]
    returns uint8 in [0,255]
    """
    if x.min() < 0:
        x = (x + 1) / 2
    x = x.clamp(0, 1)
    return (x * 255).to(torch.uint8)

def save_batch_png_uint8(x_uint8: torch.Tensor, out_dir: str, start_idx: int):
    """
    x_uint8: (B,3,32,32) uint8
    Saves each image as PNG.
    """
    os.makedirs(out_dir, exist_ok=True)
    b = x_uint8.shape[0]
    x = x_uint8.permute(0, 2, 3, 1).cpu().numpy()  # (B,H,W,C)
    for i in range(b):
        Image.fromarray(x[i]).save(os.path.join(out_dir, f"{start_idx + i:06d}.png"))

def build_real_dir(real_dir: str, train: bool):
    """
    Save CIFAR-10 images to real_dir once.
    train=True -> 50k (recommended for FID-50K convention)
    train=False -> 10k
    """
    if os.path.isdir(real_dir) and len(os.listdir(real_dir)) > 0:
        print(f"[real] Using existing folder: {real_dir} ({len(os.listdir(real_dir))} files)")
        return

    os.makedirs(real_dir, exist_ok=True)
    ds = CIFAR10(root="./data", train=train, download=True)
    for i, (img, _) in enumerate(ds):
        # img is PIL already
        img.save(os.path.join(real_dir, f"{i:06d}.png"))
    print(f"[real] Saved {len(ds)} images to {real_dir}")

# -------------------------
# Main
# -------------------------
@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--moddir", type=str, default="model")
    parser.add_argument("--epoch", type=int, required=True)

    parser.add_argument("--outdir", type=str, default="eval_runs")
    parser.add_argument("--N", type=int, default=50000)
    parser.add_argument("--genbatch", type=int, default=1000)  # total batch per loop (per process)
    parser.add_argument("--clsnum", type=int, default=10)
    parser.add_argument("--label", type=str, default="range", choices=["range", "random"])

    # diffusion / cfg
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--v", type=float, default=0.3)
    parser.add_argument("--w_list", type=str, default="0,1,2,3,5")  # comma-separated

    # sampler choice
    parser.add_argument("--ddim", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=False)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--select", type=str, default="linear")
    parser.add_argument("--tseq_path", type=str, default="",help="path to saved timestep schedule (.json/.npy); used when --select optimal")

    # model arch (must match training)
    parser.add_argument("--inch", type=int, default=3)
    parser.add_argument("--modch", type=int, default=64)
    parser.add_argument("--outch", type=int, default=3)
    parser.add_argument("--chmul", type=int, nargs="+", default=[1,2,2,2])
    parser.add_argument("--numres", type=int, default=2)
    parser.add_argument("--cdim", type=int, default=10)
    parser.add_argument("--useconv", type=bool, default=True)
    parser.add_argument("--droprate", type=float, default=0.0)
    args = parser.parse_args()

    # IMPORTANT: your diffusion.sample() calls torch.distributed.get_rank(),
    # so we run under torchrun and init the process group even with 1 GPU.
    init_process_group(backend="nccl")
    rank = get_rank()
    device = torch.device("cuda", rank)

    # Prepare real dataset folder (rank 0 only)
    real_dir = os.path.join(args.outdir, "real_cifar10_train")
    if rank == 0:
        build_real_dir(real_dir, train=True)

    # Load checkpoint
    ckpt_path = os.path.join(args.moddir, f"ckpt_{args.epoch}_checkpoint.pt")
    checkpoint = torch.load(ckpt_path, map_location="cpu")

    net = Unet(
        in_ch=args.inch, mod_ch=args.modch, out_ch=args.outch,
        ch_mul=args.chmul, num_res_blocks=args.numres,
        cdim=args.cdim, use_conv=args.useconv, droprate=args.droprate,
        dtype=torch.float32
    ).to(device)
    net.load_state_dict(checkpoint["net"])
    net.eval()

    cemblayer = ConditionalEmbedding(args.clsnum, args.cdim, args.cdim).to(device)
    cemblayer.load_state_dict(checkpoint["cemblayer"])
    cemblayer.eval()

    betas = get_named_beta_schedule(num_diffusion_timesteps=args.T)
    diffusion = GaussianDiffusion(
        dtype=torch.float32, model=net, betas=betas, w=0.0, v=args.v, device=device
    )
    diffusion.model.eval()

    # Parse w list
    w_values = [float(x.strip()) for x in args.w_list.split(",") if len(x.strip()) > 0]

    # CSV for results (rank 0)
    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, f"results_epoch{args.epoch}_{'ddim' if args.ddim else 'ddpm'}.csv")
    if rank == 0 and not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "sampler", "T", "num_steps", "eta", "w", "N", "FID", "IS_mean", "IS_std"])

    # Generation settings
    assert args.genbatch % args.clsnum == 0, "genbatch must be divisible by clsnum (for label='range')"
    loops = ceil(args.N / args.genbatch)

    for w in w_values:
        diffusion.w = w
        fake_dir = os.path.join(
            args.outdir,
            f"fake_epoch{args.epoch}_{'ddim' if args.ddim else 'ddpm'}_w{w}".replace(".", "p")
        )

        # Skip if already generated
        if rank == 0 and os.path.isdir(fake_dir) and len(os.listdir(fake_dir)) >= args.N:
            print(f"[skip] Found existing {fake_dir}")
        else:
            if rank == 0:
                os.makedirs(fake_dir, exist_ok=True)
                print(f"[gen] Generating N={args.N} samples into {fake_dir} (w={w}, {'DDIM' if args.ddim else 'DDPM'})")

            idx = 0
            for _ in range(loops):
                cur = min(args.genbatch, args.N - idx)

                # labels
                if args.label == "range":
                    # balanced: 0,0,0..,1,1,1.. etc
                    reps = cur // args.clsnum
                    lab = torch.arange(args.clsnum, device=device).repeat_interleave(reps)
                else:
                    lab = torch.randint(low=0, high=args.clsnum, size=(cur,), device=device)

                cemb = cemblayer(lab)

                # sample
                shape = (cur, 3, 32, 32)
                if args.ddim:
                    if args.select == 'optimal':
                        if not args.tseq_path:
                            raise ValueError("--select optimal requires --tseq_path")
                        tseq = load_tseq(args.tseq_path)
                        x = ddim_sample_custom(diffusion, shape, tseq=tseq, eta=args.eta, cemb=cemb)
                    else:
                        x = diffusion.ddim_sample(shape, args.num_steps, args.eta, args.select, cemb=cemb)

                else:
                    x = diffusion.sample(shape, cemb=cemb)

                x_uint8 = tensor_to_uint8(x)
                if rank == 0:
                    save_batch_png_uint8(x_uint8, fake_dir, idx)
                idx += cur

        # Compute metrics (rank 0 only)
        # Compute metrics (rank 0 only)
        if rank == 0:
            # --- FID: compare real vs fake
            cmd_fid = [
                "fidelity", "--gpu", "0",
                "--fid",
                "--input1", real_dir,
                "--input2", fake_dir,
            ]
            print("[metrics FID]", " ".join(cmd_fid))
            out_fid = subprocess.check_output(cmd_fid, text=True)

            # --- IS: computed on the generated images only
            cmd_is = [
                "fidelity", "--gpu", "0",
                "--isc",
                "--input1", fake_dir,
            ]
            print("[metrics IS]", " ".join(cmd_is))
            out_is = subprocess.check_output(cmd_is, text=True)

            # Parse outputs
            fid_val = None
            is_mean = None
            is_std = None

            for line in out_fid.splitlines():
                if "frechet_inception_distance" in line:
                    fid_val = float(line.split()[-1])

            for line in out_is.splitlines():
                if "inception_score_mean" in line:
                    is_mean = float(line.split()[-1])
                if "inception_score_std" in line:
                    is_std = float(line.split()[-1])

            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([args.epoch, "ddim" if args.ddim else "ddpm", args.T, args.num_steps, args.eta, w, args.N, fid_val, is_mean, is_std])

            print(f"[done] w={w}  FID={fid_val}  IS={is_mean}±{is_std}")

    destroy_process_group()

if __name__ == "__main__":
    main()

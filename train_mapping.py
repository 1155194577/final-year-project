"""Train a frame-level male -> female mapping from kNN-VC pseudo-parallel pairs.

``knn_parallel.py`` produces pairs (source clip of speaker 174, kNN-VC clone of
the same sentence in speaker 84's voice). This script encodes both sides of every
pair with the frozen SpeechTokenizer (cumulative RVQ sum, i.e. code space), aligns
the frames, and fits a mapping  x_male -> x_female  on the training pairs:

  ridge   full linear map W (1024 x 1024), closed form with L2 regularisation
  diag    per-dimension gain a_d and shared bias b
  mlp     one hidden layer, trained with Adam

It then applies the learned mapping to *held-out* pairs, decodes the mapped
frames back to audio, and reports F0 and WavLM speaker similarity toward the
female speaker for three variants: the untouched male, the mapped male, and the
kNN-VC conversion itself (an upper bound on how close this pipeline can get).

    .venv/bin/python train_mapping.py
    .venv/bin/python train_mapping.py --mode mlp --epochs 2000
    .venv/bin/python train_mapping.py --mode ridge --n-q 4 --holdout 5
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from backbone import choose_device, load_model, load_audio
from speech_edit import code_space_frames, decode_sum

ROOT = Path(__file__).parent
DEFAULT_PAIRS = ROOT / "data" / "knn_parallel" / "174_to_84" / "pairs.json"
OUT = ROOT / "figs" / "mapping"
SR = 16000


def encode_pair_sides(model, path, n_q):
    device = next(model.parameters()).device
    wav = load_audio(path, model.sample_rate).to(device)
    with torch.no_grad():
        total, _ = code_space_frames(model, wav, n_q)
    return total.T.cpu()              # [T, dim] cumulative RVQ sum


def resample_frames(x, n):
    """Linearly resample [T, dim] frames to exactly n frames."""
    if len(x) == n:
        return x
    return torch.nn.functional.interpolate(
        x.T[None], size=n, mode="linear", align_corners=True)[0].T


def align(a, b):
    """Match frame counts of two encodings (re-encode can shift length by a frame)."""
    if len(a) > len(b):
        a = resample_frames(a, len(b))
    elif len(b) > len(a):
        b = resample_frames(b, len(a))
    return a, b


def fit_ridge(X, Y, lam):
    mu_x, mu_y = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu_x, Y - mu_y
    d = X.shape[1]
    W = torch.linalg.solve(
        Xc.T @ Xc + lam * torch.eye(d, dtype=X.dtype, device=X.device),
        Xc.T @ Yc,
    )
    resid = ((Xc @ W - Yc).norm() / Yc.norm()).item()
    return {"W": W, "mu_x": mu_x, "mu_y": mu_y}, resid


def fit_diag(X, Y):
    mu_x, mu_y = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu_x, Y - mu_y
    a = (Xc * Yc).sum(0) / (Xc * Xc).sum(0).clamp(min=1e-8)
    resid = ((a * Xc - Yc).norm() / Yc.norm()).item()
    return {"a": a, "mu_x": mu_x, "mu_y": mu_y}, resid


def fit_mlp(X, Y, hidden, epochs, lr, device, seed=42):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
        torch.nn.Linear(hidden, Y.shape[1]),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xd, Yd = X.to(device), Y.to(device)
    for epoch in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(Xd), Yd)
        loss.backward()
        opt.step()
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:5d}  mse {loss.item():.2f}")
    return {"net": net.eval()}, float("nan")


def apply_map(params, mode, x):
    if mode == "ridge":
        return (x - params["mu_x"]) @ params["W"] + params["mu_y"]
    if mode == "diag":
        return (x - params["mu_x"]) * params["a"] + params["mu_y"]
    with torch.no_grad():
        return params["net"](x.to(next(params["net"].parameters()).device)).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    parser.add_argument("--mode", choices=("ridge", "diag", "mlp"), default="ridge")
    parser.add_argument("--ridge-lambda", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=1000, help="mlp epochs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n-q", type=int, default=8, help="RVQ depth of the code space (1-based)")
    parser.add_argument("--holdout", type=int, default=4, help="pairs held out for evaluation")
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR"),
                        help="SpeechTokenizer checkpoint dir (defaults to $MODEL_DIR)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-eval", action="store_true", help="fit only, no decoding/SC")
    args = parser.parse_args()

    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    if args.holdout < 0 or len(pairs) <= args.holdout:
        raise SystemExit(f"only {len(pairs)} pairs; need more than --holdout {args.holdout}")
    if args.holdout == 0:
        train_pairs, eval_pairs = pairs, []
    else:
        train_pairs, eval_pairs = pairs[:-args.holdout], pairs[-args.holdout:]
    print(f"{len(pairs)} pairs: {len(train_pairs)} train / {len(eval_pairs)} eval "
          f"({pairs[0]['source_speaker']} -> {pairs[0]['target_speaker']})")

    device = choose_device(args.device)
    model = load_model(args.model_dir, device)
    n_q = args.n_q
    print("encoding pairs in code space ...")
    train_x, train_y = [], []
    for p in train_pairs:
        x = encode_pair_sides(model, p["source_file"], n_q)
        y = encode_pair_sides(model, p["converted_file"], n_q)
        x, y = align(x, y)
        train_x.append(x)
        train_y.append(y)
    X = torch.cat(train_x)
    Y = torch.cat(train_y)
    print(f"training frames: {X.shape[0]:,} x dim {X.shape[1]} (n_q prefix {n_q})")

    if args.mode == "ridge":
        params, resid = fit_ridge(X, Y, args.ridge_lambda)
        print(f"ridge (lambda {args.ridge_lambda}): relative residual {resid:.1%}")
    elif args.mode == "diag":
        params, resid = fit_diag(X, Y)
        print(f"diag: mean gain {params['a'].mean():.4f}, relative residual {resid:.1%}")
    else:
        params, resid = fit_mlp(X, Y, args.hidden, args.epochs, args.lr, device)
        print(f"mlp: hidden {args.hidden}, {args.epochs} epochs")

    with torch.no_grad():
        pred = apply_map(params, args.mode, X)
    fit_mse = torch.nn.functional.mse_loss(pred, Y).item()
    tgt_scale = (Y - Y.mean(0)).pow(2).mean().item()
    print(f"frame MSE on train pairs: {fit_mse:.2f} (target variance {tgt_scale:.2f})")

    if args.skip_eval or not eval_pairs:
        return

    from knn_vc_run import f0_estimate, load16k, load_models, speaker_similarity

    data_root = Path(pairs[0]["data_root"])
    meta = json.loads((data_root / "metadata.json").read_text(encoding="utf-8"))["files"]
    target = str(pairs[0]["target_speaker"])
    ref_entries = [e for e in meta if str(e["speaker_id"]) == target][:5]
    knnvc = load_models(str(device))
    ref_wavs = []
    for e in ref_entries:
        w = load16k(data_root / e["file"])[0].numpy()
        ref_wavs.append(w[: SR * 4] if len(w) > SR * 4 else w)

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\n{'pair':24s} {'variant':10s} {'F0 (Hz)':>8s} {'sim->' + target:>8s}")
    rows = []
    for p in eval_pairs:
        x = encode_pair_sides(model, p["source_file"], n_q)
        with torch.no_grad():
            mapped = apply_map(params, args.mode, x)
            wav_identity = decode_sum(model, x.T.to(device)).cpu().numpy()
            wav_mapped = decode_sum(model, mapped.T.to(device)).cpu().numpy()
        wav_knnvc = load16k(p["converted_file"])[0].numpy()
        clip = p["id"]
        for name, wav in (("source", wav_identity), ("mapped", wav_mapped),
                          ("knn-vc", wav_knnvc)):
            f0 = f0_estimate(wav.astype(np.float64))
            sim = float(np.mean([speaker_similarity(knnvc, wav.astype(np.float32), r)
                                 for r in ref_wavs]))
            print(f"{clip:24s} {name:10s} {f0:8.1f} {sim:8.3f}")
            rows.append({"id": clip, "variant": name, "f0": f0, "sim": sim})
        sf.write(OUT / f"{clip}_{args.mode}_mapped.wav", wav_mapped, SR)
        sf.write(OUT / f"{clip}_{args.mode}_identity.wav", wav_identity, SR)

    summary = {
        "mode": args.mode, "n_q": n_q, "ridge_lambda": args.ridge_lambda,
        "train_pairs": len(train_pairs), "eval_pairs": len(eval_pairs),
        "train_frames": int(X.shape[0]), "frame_mse": fit_mse,
        "rows": rows,
    }
    out_json = OUT / f"mapping_{args.mode}_nq{n_q}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote metrics -> {out_json} and audio -> {OUT}")


if __name__ == "__main__":
    main()

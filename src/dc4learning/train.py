"""Train the policy/score network on self-play samples (dc4learning.data build).

    python -m dc4learning.train --data data/datasets/<dataset>.npz --init data/models/best.pt --name gen1
    tensorboard --logdir runs        # watch it, http://localhost:6006

Defaults follow the earlier DC3 training (digitalcurling-deeplearning): SGD lr 0.003, momentum 0.9,
weight decay 3e-4, batch 1024, fp16 autocast, loss = policy CE * --policy-weight + score CE.

Policy targets (--policy-target): `played`, the shot the client chose (one-hot); or `winrate`, from
the search's root win rates in the dataset's search records (dc4learning.data build --records):

    target(a) ∝ prior(a) * exp(beta * (q~(a) - v)),  q~(a) = (N(a) q(a) + n0 v) / (N(a) + n0)

over the root's recorded shots, with q(a) a shot's mean win probability over its N(a) visits, v the
search's value of the position and prior the network's policy the search started from. n0 pulls
shots with few visits (forced exploration) towards v, so their noisy win rates don't decide the
target; beta is how sharply a win-rate lead shows (win-probability units: 0.05 ahead = e^(0.05 beta)).
--prior-power 0 leaves the prior out: the target is the win rates alone, softmax(beta * q~).
Samples without a record keep the played shot. Validation always scores the played shot, so runs
with either target compare on the same numbers.

Self-play that explores with temperature sampling (dc4learning.selfplay --temperature) sometimes
plays another shot than the search's best. The end's result then follows that move, so by default
(--sampled-ends drop) the positions of that end up to the sampled move lose their score target;
their policy targets, from the search, stay. --sampled-ends keep uses every result as played.

Train/validation split is by match, so positions of one game never land on both sides.
Every epoch writes to runs/<name>/: TensorBoard scalars, `checkpoint-NNN.pth` (to resume or
compare), and a model the C++ client can load as-is, named after its lineage (dc4learning.naming):
`<gen>-e<epoch>-p<parent hash>-d<dataset hash>-<hash>.pt`, with a sidecar .json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import runs_dir
from .data import sampled_score_mask
from .encoding import LEGAL_MASK, N_ACTIONS, encode_batch, mirror_actions, mirror_pixels
from .model import PolicyValueNetwork, export, load
from .naming import HASH, finalize, next_gen, parse, sha256


def parent_model(init: Path | None) -> dict:
    """{"file", "sha256"} of the model training starts from: a traced.pt (through any link), or the
    export a checkpoint was saved with; {None, None} from scratch."""
    if init is None:
        return {"file": None, "sha256": None}
    if init.suffix == ".pth":
        ckpt = torch.load(init, map_location="cpu")
        return {"file": ckpt.get("model_file"), "sha256": ckpt.get("model_sha256")}
    real = init.resolve()
    return {"file": real.name, "sha256": sha256(real)}


def winrate_targets(d, beta: float, n0: float, prior: float = 1.0) -> np.ndarray:
    """Policy targets from the search records (see the module docstring): (samples, actions)
    float16, a probability distribution per sample with a record, all 0 for one without.
    prior: the prior's exponent, 1 as in the docstring, 0 to leave it out (win rates alone)."""
    n = len(d["shot"])
    out = np.zeros((n, N_ACTIONS), dtype=np.float16)
    count = d["rec_count"].astype(np.int64)
    has = count > 0
    if not has.any():
        return out
    sample = np.repeat(np.arange(n), count)
    action = d["rec_action"].astype(np.int64)
    visits = d["rec_visits"].astype(np.float64)
    v = d["rec_value"].astype(np.float64)[sample]
    q = (visits * d["rec_mean_value"] + n0 * v) / (visits + n0)
    logit = prior * np.log(np.maximum(d["rec_prior"].astype(np.float64), 1e-12)) + beta * (q - v)
    logit[~LEGAL_MASK[action]] = -np.inf
    starts = d["rec_start"][has]
    logit -= np.repeat(np.maximum.reduceat(logit, starts), count[has])
    p = np.exp(logit)
    p /= np.repeat(np.add.reduceat(p, starts), count[has])
    np.add.at(out, (sample, action), p)  # add, in case a shot is listed twice
    return out


def mirror_targets(t: torch.Tensor) -> torch.Tensor:
    """Policy targets (samples, actions) mirrored left-right (encoding.mirror_actions); mass on a shot
    with no legal mirror is dropped and the rest renormalised."""
    src = np.arange(N_ACTIONS)
    dst = mirror_actions(src)
    ok = dst >= 0
    out = torch.zeros_like(t)
    out[:, torch.from_numpy(dst[ok]).to(t.device)] = t[:, torch.from_numpy(src[ok]).to(t.device)]
    total = out.float().sum(1, keepdim=True)
    return (out.float() / total.clamp(min=1e-12)).to(t.dtype)


def load_dataset(
    path: Path,
    device,
    policy_target: str = "played",
    beta: float = 30,
    n0: float = 16,
    prior: float = 1.0,
    sampled_ends: str = "drop",
):
    d = np.load(path)
    keys = ("pixels", "shot", "policy", "score", "match")
    out = {k: torch.from_numpy(d[k].astype(np.int64) if k != "pixels" else d[k]).to(device) for k in keys}
    if sampled_ends == "drop" and "rec_sampled" in d:
        drop = sampled_score_mask(d["match"], d["end"], d["shot"], d["rec_sampled"])
        out["score"][torch.from_numpy(drop).to(device)] = -1
        print(
            f"sampled moves: {int(d['rec_sampled'].sum())}; {int(drop.sum())} of {len(drop)} samples"
            f" before them in their end lose the score target",
            file=sys.stderr,
        )
    if policy_target == "winrate":
        if "rec_count" not in d:
            raise SystemExit(f"{path} has no search records: build it with dc4learning.data build --records")
        t = winrate_targets(d, beta, n0, prior)
        has = (d["rec_count"] > 0) & (d["policy"] >= 0)
        print(
            f"winrate targets (beta {beta:g}, n0 {n0:g}, prior^{prior:g}): {int(has.sum())} of {len(has)} samples;"
            f" the rest keep the played shot",
            file=sys.stderr,
        )
        out["target"] = torch.from_numpy(t).to(device)
        out["has_target"] = torch.from_numpy(d["rec_count"] > 0).to(device)
    out["legal"] = torch.from_numpy(LEGAL_MASK).to(device)
    illegal = (out["policy"] >= 0) & ~out["legal"][out["policy"].clamp(min=0)]
    if illegal.any():
        print(
            f"warning: {int(illegal.sum())} played shots are outside the legal mask; dropped from the policy loss",
            file=sys.stderr,
        )
        out["policy"][illegal] = -1
    return out


def split_by_match(
    match: torch.Tensor, val_frac: float, seed: int, train_matches: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """(train, validation) sample indices; whole matches go to one side.

    The validation matches depend only on the seed and val_frac, so runs with different
    `train_matches` (a subset of the remaining matches) are compared on the same games.
    """
    ids = match.unique()
    g = torch.Generator().manual_seed(seed)
    perm = ids[torch.randperm(len(ids), generator=g).to(ids.device)]
    n_val = max(1, round(len(ids) * val_frac)) if val_frac > 0 else 0
    val_ids, train_ids = perm[:n_val], perm[n_val:]
    if train_matches:
        train_ids = train_ids[:train_matches]
    return torch.isin(match, train_ids).nonzero().squeeze(1), torch.isin(match, val_ids).nonzero().squeeze(1)


def losses(model, data, idx, policy_weight: float, amp: bool, soft: bool = False):
    """Losses of a batch. soft: the policy loss is against data["target"] where a sample has one
    (winrate targets), else the played shot."""
    x = encode_batch(data["pixels"][idx], data["shot"][idx])
    policy_t, score_t = data["policy"][idx], data["score"][idx]
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
        policy, score = model(x)
    # Like the client, score only legal shots.
    policy = policy.float().masked_fill(~data["legal"], torch.finfo(torch.float32).min)
    score = score.float()
    has_policy = policy_t >= 0
    has_score = score_t >= 0  # -1: no score target (--sampled-ends drop)
    if soft and "target" in data:
        has_t = data["has_target"][idx]
        t = data["target"][idx].float()
        played = F.one_hot(policy_t.clamp(min=0), policy.shape[1]).float()
        t = torch.where(has_t[:, None], t, played)
        use = has_t | has_policy
        logp = policy.log_softmax(1)
        # 0 * log p where the target is 0, also where log p is -inf (illegal shots).
        ce = -torch.where(t > 0, t * logp, torch.zeros_like(logp)).sum(1)
        loss_policy = ce[use].mean() if use.any() else policy.sum() * 0
    else:
        loss_policy = (
            F.cross_entropy(policy[has_policy], policy_t[has_policy]) if has_policy.any() else policy.sum() * 0
        )
    loss_score = F.cross_entropy(score[has_score], score_t[has_score]) if has_score.any() else score.sum() * 0
    return loss_policy * policy_weight + loss_score, loss_policy, loss_score, policy, score, has_policy


@torch.no_grad()
def evaluate(model, data, idx, batch_size: int, policy_weight: float, amp: bool) -> dict[str, float]:
    model.eval()
    sums = {
        k: 0.0 for k in ("loss", "loss_policy", "loss_score", "policy_top1", "policy_top5", "score_acc", "score_mae")
    }
    n = n_policy = n_score = 0
    for i in range(0, len(idx), batch_size):
        b = idx[i : i + batch_size]
        loss, lp, ls, policy, score, has_policy = losses(model, data, b, policy_weight, amp)
        k = len(b)
        kp = int(has_policy.sum())
        has_score = data["score"][b] >= 0
        ks = int(has_score.sum())
        sums["loss"] += loss.item() * k
        sums["loss_policy"] += lp.item() * kp
        sums["loss_score"] += ls.item() * ks
        pt = data["policy"][b][has_policy]
        top5 = policy[has_policy].topk(5, dim=1).indices
        sums["policy_top1"] += (top5[:, 0] == pt).sum().item()
        sums["policy_top5"] += (top5 == pt[:, None]).any(dim=1).sum().item()
        st, sc = data["score"][b][has_score], score[has_score]
        sums["score_acc"] += (sc.argmax(1) == st).sum().item()
        expected = (sc.softmax(1) * torch.arange(sc.shape[1], device=sc.device)).sum(1)
        sums["score_mae"] += (expected - st).abs().sum().item()
        if "target" in data:
            has_t = data["has_target"][b]
            if has_t.any():
                t = data["target"][b][has_t].float()
                logp = policy[has_t].log_softmax(1)
                ce = -torch.where(t > 0, t * logp, torch.zeros_like(logp)).sum(1)
                sums["loss_target"] = sums.get("loss_target", 0.0) + ce.sum().item()
                n_target = sums.get("_n_target", 0) + int(has_t.sum())
                sums["_n_target"] = n_target
        n += k
        n_policy += kp
        n_score += ks
    for key in ("loss_policy", "policy_top1", "policy_top5"):
        sums[key] /= max(1, n_policy)
    for key in ("loss_score", "score_acc", "score_mae"):
        sums[key] /= max(1, n_score)
    sums["loss"] /= max(1, n)
    if "loss_target" in sums:  # policy CE against the winrate targets, where there are any
        sums["loss_target"] /= max(1, sums.pop("_n_target"))
    return sums


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help="dataset .npz from `dc4learning.data build`")
    p.add_argument("--init", type=Path, help="start from a traced.pt or checkpoint-*.pth; default: random weights")
    p.add_argument("--name", default=None, help="run name (default: timestamp)")
    p.add_argument(
        "--gen",
        default=None,
        help="generation of the exports (default: the parent's + 1 from a model, the same from a checkpoint)",
    )
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=3e-4)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    p.add_argument("--mirror", action="store_true", help="add a left-right mirrored copy of every training sample")
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument(
        "--policy-target",
        choices=["played", "winrate"],
        default="played",
        help="played: the shot chosen; winrate: from the search records' win rates (see above)",
    )
    p.add_argument("--beta", type=float, default=30.0, help="winrate targets: sharpness, per unit of win probability")
    p.add_argument("--n0", type=float, default=16.0, help="winrate targets: visits that pull a shot's win rate to v")
    p.add_argument(
        "--prior-power",
        type=float,
        default=1.0,
        help="winrate targets: exponent of the prior, 1 = prior * exp(...), 0 = win rates alone",
    )
    p.add_argument(
        "--sampled-ends",
        choices=["drop", "keep"],
        default="drop",
        help="score targets before a temperature-sampled move in its end: drop (default) or keep (see above)",
    )
    p.add_argument("--val-frac", type=float, default=0.05, help="fraction of matches held out")
    p.add_argument("--seed", type=int, default=0, help="also picks the validation matches")
    p.add_argument("--train-matches", type=int, default=0, help="train on only this many matches (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-every", type=int, default=50, help="steps between training-loss points")
    args = p.parse_args(argv)

    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(args.device)
    amp = not args.no_amp and device.type == "cuda"
    name = args.name or datetime.now().strftime("%Y%m%d-%H%M%S")
    out = runs_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    # Lineage (dc4learning.naming): every export is named after its parent model and dataset.
    parent = parent_model(args.init)
    data_file = args.data.resolve()
    data_hash = (parse(data_file.name) or {}).get("hash")
    if not data_hash:
        data_hash = sha256(data_file)[:HASH]
        print(
            f"warning: {data_file.name} is not a versioned dataset name; exports point to d{data_hash}", file=sys.stderr
        )
    data_meta_path = data_file.with_suffix(".json")
    data_meta = json.loads(data_meta_path.read_text()) if data_meta_path.exists() else {}
    # A new generation starts from an exported model; resuming a run's checkpoint keeps its generation.
    if args.gen:
        gen = args.gen
    elif args.init and args.init.suffix == ".pth" and parse(parent["file"] or ""):
        gen = parse(parent["file"])["gen"]
    else:
        gen = next_gen(parent["file"])
    run_info = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "gen": gen,
        "parent": parent,
        "dataset": {
            "file": data_file.name,
            "hash": data_hash,
            **{k: data_meta.get(k) for k in ("samples", "played_by")},
        },
    }
    (out / "args.json").write_text(json.dumps(run_info, indent=1))
    params = {k: v for k, v in vars(args).items() if k not in ("data", "init", "name", "device", "log_every")}

    data = load_dataset(args.data, device, args.policy_target, args.beta, args.n0, args.prior_power, args.sampled_ends)
    train_idx, val_idx = split_by_match(data["match"], args.val_frac, args.seed, args.train_matches)
    if args.mirror:
        # Append a left-right mirrored copy of every training sample (validation stays as played).
        n = len(data["shot"])
        tr = train_idx.cpu().numpy()
        pix = torch.from_numpy(mirror_pixels(data["pixels"][train_idx].cpu().numpy())).to(device)
        pol = torch.from_numpy(mirror_actions(data["policy"][train_idx].cpu().numpy())).to(device)
        data["pixels"] = torch.cat([data["pixels"], pix])
        data["policy"] = torch.cat([data["policy"], pol])
        for k in ("shot", "score", "match") + (("has_target",) if "target" in data else ()):
            data[k] = torch.cat([data[k], data[k][train_idx]])
        if "target" in data:
            data["target"] = torch.cat([data["target"], mirror_targets(data["target"][train_idx])])
        train_idx = torch.cat([train_idx, torch.arange(n, n + len(tr), device=device)])
        kept = int((pol >= 0).sum()) / max(1, int((data["policy"][train_idx[: len(tr)]] >= 0).sum()))
        print(f"mirror: {len(tr)} mirrored samples added ({kept:.1%} keep a policy target)", file=sys.stderr)
    print(f"{len(train_idx)} train / {len(val_idx)} validation samples", file=sys.stderr)

    model = (load(args.init) if args.init else PolicyValueNetwork()).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    # cosine: decay the learning rate to 0 over all steps (stepped per batch); constant: the DC3 recipe.
    steps_per_epoch = (len(train_idx) + args.batch_size - 1) // args.batch_size
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_epoch))
        if args.lr_schedule == "cosine"
        else None
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    writer = SummaryWriter(out)
    writer.add_text("args", json.dumps(vars(args), default=str, indent=1))

    def log_eval(epoch: int, step: int) -> dict[str, float]:
        metrics = evaluate(model, data, val_idx, args.batch_size, args.policy_weight, amp) if len(val_idx) else {}
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, step)
        if metrics:
            print(
                f"epoch {epoch:3d} step {step:6d}  val loss {metrics['loss']:.3f}"
                f"  policy {metrics['loss_policy']:.3f} top1 {metrics['policy_top1']:.3f}"
                f" top5 {metrics['policy_top5']:.3f}  score {metrics['loss_score']:.3f}"
                f" acc {metrics['score_acc']:.3f} mae {metrics['score_mae']:.2f}"
                + (f"  target {metrics['loss_target']:.3f}" if "loss_target" in metrics else ""),
                file=sys.stderr,
            )
        return metrics

    step = 0
    log_eval(0, step)  # baseline: the initial model on the held-out matches
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.monotonic()
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        run = {"loss": 0.0, "loss_policy": 0.0, "loss_score": 0.0, "n": 0}
        for i in range(0, len(perm), args.batch_size):
            b = perm[i : i + args.batch_size]
            if len(b) < 2:
                continue  # batch norm needs more than one sample
            loss, lp, ls, *_ = losses(model, data, b, args.policy_weight, amp, soft=args.policy_target == "winrate")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            step += 1
            run["loss"] += loss.item()
            run["loss_policy"] += lp.item()
            run["loss_score"] += ls.item()
            run["n"] += 1
            if step % args.log_every == 0:
                for k in ("loss", "loss_policy", "loss_score"):
                    writer.add_scalar(f"train/{k}", run[k] / run["n"], step)
                run = {"loss": 0.0, "loss_policy": 0.0, "loss_score": 0.0, "n": 0}
        writer.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
        writer.add_scalar("train/epoch_seconds", time.monotonic() - t0, step)
        metrics = log_eval(epoch, step)
        tmp = out / f".epoch-{epoch:03d}.tmp.pt"
        export(model, tmp)
        exported = finalize(
            tmp,
            f"{gen}-e{epoch:03d}-p{(parent['sha256'] or '0' * HASH)[:HASH]}-d{data_hash}",
            ".pt",
            {
                "kind": "model",
                "gen": gen,
                "epoch": epoch,
                "run": name,
                "parent": parent,
                "dataset": run_info["dataset"],
                "params": params,
                "metrics": metrics,
            },
        )
        print(f"exported {exported.name}", file=sys.stderr)
        torch.save(
            {
                "epoch": epoch,
                "step": step,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "metrics": metrics,
                "args": {k: str(v) for k, v in vars(args).items()},
                "model_file": exported.name,
                "model_sha256": sha256(exported),
            },
            out / f"checkpoint-{epoch:03d}.pth",
        )
        writer.flush()
    writer.close()
    print(f"done: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

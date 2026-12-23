"""Offline RL (IQL) on stored piece-mode transitions, saved as a MaskablePPO model.

    python -m gp8_control.tools.train_iql --data D/transitions.npz --out-dir OUT --init-model ppo.zip

IQL (Kostrikov et al. 2021) learns only from the actions in the data:
* V(s): the ``--expectile`` of Q over the data's actions, so better actions count more;
* Q(s, a) -> r + gamma^dt V(s'); two nets, the lower one is used;
* policy: the data's actions, weighted by exp(``--beta`` (Q - V)) (0: plain
  behaviour cloning).

Policy and V are the policy and value nets of a MaskablePPO whose settings come
from ``--init-model`` (its weights are not used), so ``iql.zip`` runs with
``tools/piece_twin --policy`` / ``GP8_PIECE_POLICY`` and training goes on online with
``train_ppo_smoke --model``. Writes ``iql.zip``, ``checkpoints/``, ``progress.csv``
(``val_*``: episodes held out of the training) and ``summary.json`` to OUT.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO

from gp8_control.rl.dqn import QNet


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="train_iql", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-model", required=True, help="a MaskablePPO .zip: network sizes and PPO settings")
    p.add_argument("--updates", type=int, default=100000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma-per-s", type=float, default=0.98)
    p.add_argument("--expectile", type=float, default=0.7)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--max-weight", type=float, default=100.0)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--val-share", type=float, default=0.1, help="share of the episodes held out")
    p.add_argument("--checkpoint-updates", type=int, default=20000)
    p.add_argument("--log-updates", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def episode_ids(succ: np.ndarray) -> np.ndarray:
    """Episode number of every transition (``succ``: the same episode's next one, -1 = none)."""
    ep = np.full(len(succ), -1)
    n = 0
    for i, nxt in enumerate(succ):
        if ep[i] < 0:
            ep[i], n = n, n + 1
        if nxt >= 0:
            ep[nxt] = ep[i]
    return ep


def main(argv=None) -> int:
    args = parse_args(argv)
    th.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir).expanduser().resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"command": sys.argv, "args": vars(args)}, indent=2))

    with np.load(args.data) as z:
        data = {k: z[k] for k in ("obs", "mask", "action", "reward", "done", "dt", "next_obs", "succ")}
    ep = episode_ids(data.pop("succ"))
    held_out = rng.random(ep.max() + 1) < args.val_share
    train, val = np.flatnonzero(~held_out[ep]), np.flatnonzero(held_out[ep])
    d = {k: th.as_tensor(v) for k, v in data.items()}
    disc = th.where(d["done"], 0.0, args.gamma_per_s ** d["dt"])
    print(f"[iql] {len(train)} transitions to train on, {len(val)} held out", flush=True)

    model = MaskablePPO.load(args.init_model, device="cpu", seed=args.seed)
    model.gamma = args.gamma_per_s ** float(data["dt"].mean())  # PPO discounts per step
    model.num_timesteps = 0
    policy = model.policy
    policy._build(model.lr_schedule)                            # fresh weights and optimizer
    n_obs, n_actions = data["obs"].shape[1], data["mask"].shape[1]
    q = th.nn.ModuleList(QNet(n_obs, n_actions) for _ in range(2))
    q_target = copy.deepcopy(q)
    opt = th.optim.Adam([*q.parameters(), *policy.parameters()], lr=args.lr)

    def losses(i):
        obs, action = d["obs"][i], d["action"][i]
        with th.no_grad():
            q_low = th.min(*(net(obs).gather(1, action[:, None])[:, 0] for net in q_target))
            target = d["reward"][i] + disc[i] * policy.predict_values(d["next_obs"][i])[:, 0]
        v, log_prob, _ = policy.evaluate_actions(obs, action, action_masks=d["mask"][i])
        adv = q_low - v[:, 0]
        v_loss = ((adv.detach() > 0).float() * (2 * args.expectile - 1) + 1 - args.expectile) * adv ** 2
        q_loss = sum(th.nn.functional.mse_loss(net(obs).gather(1, action[:, None])[:, 0], target) for net in q)
        weight = th.exp(args.beta * adv.detach()).clamp(max=args.max_weight)
        return dict(v_loss=v_loss.mean(), q_loss=q_loss, pi_loss=-(weight * log_prob).mean(),
                    log_prob=log_prob.mean(), v=v.mean(), adv_std=adv.std(), weight_max=weight.max())

    t0 = time.time()
    with open(out / "progress.csv", "w", newline="") as f:
        writer = None
        for k in range(1, args.updates + 1):
            ls = losses(th.as_tensor(rng.choice(train, args.batch_size)))
            opt.zero_grad()
            (ls["v_loss"] + ls["q_loss"] + ls["pi_loss"]).backward()
            opt.step()
            with th.no_grad():
                for p, tp in zip(q.parameters(), q_target.parameters()):
                    tp.lerp_(p, args.tau)
            if k % args.log_updates == 0:
                with th.no_grad():
                    lv = losses(th.as_tensor(val))
                row = dict(update=k, wall_s=round(time.time() - t0), **{a: round(b.item(), 4) for a, b in ls.items()},
                           **{"val_" + a: round(b.item(), 4) for a, b in lv.items()})
                if writer is None:
                    writer = csv.DictWriter(f, row.keys())
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print("[iql]", json.dumps(row), flush=True)
            if k % args.checkpoint_updates == 0:
                model.save(out / "checkpoints" / f"iql_{k}_updates.zip")
    model.save(out / "iql.zip")
    print(f"[iql] done: {time.time() - t0:.0f} s, {out / 'iql.zip'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

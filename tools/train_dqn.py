"""Masked Double DQN with a replay buffer on piece mode (rl/dqn.py).

    python -m gp8_control.tools.train_dqn --out-dir OUT --timesteps 300000 --n-envs 12

The envs are those of ``train_ppo_smoke --env piece --async-rollout``
(``AsyncEnvPool``: each env is stepped on its own, its clocks stand still while
it waits for its action, so updates cost no sim time). ``--remote-envs`` adds
envs that run on another machine; how to start them: rl/async_rollout.py.

Writes to OUT: ``dqn.pt`` (run it with ``tools/piece_twin --policy`` or
``GP8_PIECE_POLICY``), ``checkpoints/``, ``transitions.npz`` (the whole replay
buffer, for offline training), ``progress.csv``, ``monitor_logs/`` (episode
rewards, as PPO's), ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from gp8_control.tools.train_ppo_smoke import _make_subproc_env, _thread_env_defaults


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="train_dqn", description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--timesteps", type=int, default=300000)
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--remote-envs", type=int, default=0,
                   help="envs on another machine besides the --n-envs local ones; they connect to --remote-listen")
    p.add_argument("--remote-listen", default="127.0.0.1:47800",
                   help="HOST:PORT to listen on for remote envs (reach it with ssh -R)")
    p.add_argument("--max-episode-seconds", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gamma-per-s", type=float, default=0.98, help="discount per second (0.98: ~50 s horizon)")
    p.add_argument("--n-step", type=int, default=1,
                   help="n-step returns; > 1 learns the value of the (early random) behaviour that "
                        "filled the buffer, not of the best actions")
    p.add_argument("--tau", type=float, default=0.005, help="target network averaging per update")
    p.add_argument("--learning-starts", type=int, default=2000, help="random actions only before this step")
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-steps", type=int, default=45000, help="epsilon falls from 1 to --eps-end over these")
    p.add_argument("--checkpoint-steps", type=int, default=20000)
    p.add_argument("--log-steps", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--sim-logs", action="store_true")
    args = p.parse_args(argv)
    # What _make_subproc_env reads besides the above (the piece env's settings).
    args.env, args.max_objects = "piece", 6
    args.bbox_observation = os.environ.get("GP8_RL_BBOX_OBSERVATION", "size")
    return args


def count_events(events) -> dict:
    """Object outcomes of one step: in their bin / ridden past / anything else."""
    c = dict(in_bin=0, passed=0, failed=0)
    for e in events:
        if e["actual_bin_name"] and e["actual_bin_name"] == e["class_bin_name"]:
            c["in_bin"] += 1
        elif not (e["manipulated"] or e["collateral"]):
            c["passed"] += 1
        else:
            c["failed"] += 1
    return c


def main(argv=None) -> int:
    args = parse_args(argv)
    _thread_env_defaults()
    from gp8_control.rl.sim_profile import apply_sim_profile

    apply_sim_profile()
    os.environ["GP8_RL_SIM_TRUTH_TRACKS"] = "true"      # as train_ppo_smoke's training default
    if not args.sim_logs:
        os.environ["GP8_RL_SIM_LOG"] = "0"
        os.environ["GP8_SIM_LANDING_LOG"] = "0"

    import torch as th

    from gp8_control.rl.async_rollout import AsyncEnvPool
    from gp8_control.rl.common import SKILL_NAMES
    from gp8_control.rl.dqn import DoubleDQN, ReplayBuffer, save_qnet

    out = Path(args.out_dir).expanduser().resolve()
    for d in ("worker_logs", "monitor_logs", "checkpoints"):
        (out / d).mkdir(parents=True, exist_ok=True)
    env_vars = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("GP8_", "GT_", "RT_"))}
    summary = {"command": sys.argv, "args": vars(args), "env": env_vars}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    th.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    remote_listen, authkey = None, b""
    if args.remote_envs > 0:
        host, port = args.remote_listen.rsplit(":", 1)
        remote_listen = (host, int(port))
        authkey = os.environ["GP8_RL_REMOTE_KEY"].encode()
    pool = AsyncEnvPool([_make_subproc_env(rank, vars(args)) for rank in range(args.n_envs)],
                        start_method="fork", seed=args.seed,
                        monitor_path=out / "monitor_logs" / "vec_monitor.csv",
                        remote_env_fns=[_make_subproc_env(args.n_envs + k, vars(args))
                                        for k in range(args.remote_envs)],
                        remote_listen=remote_listen, authkey=authkey)
    n_obs = pool.vec_env.observation_space.shape[0]
    n_actions = int(pool.vec_env.action_space.n)
    first_skip = n_actions - len(SKILL_NAMES)           # the last slot = skip
    agent = DoubleDQN(n_obs, n_actions, lr=args.lr, gamma_per_s=args.gamma_per_s,
                      n_step=args.n_step, tau=args.tau, batch_size=args.batch_size, device=args.device)
    buf = ReplayBuffer(args.timesteps, n_obs, n_actions)
    ep_rewards: deque = deque(maxlen=100)
    sums = dict(in_bin=0, passed=0, failed=0, skips=0, sim_s=0.0, faults=0)
    losses, qs = [], []
    busy: dict = {}                                     # env -> (obs, mask, action) in flight
    t0 = time.time()
    pause_file = out / "PAUSE"
    progress = open(out / "progress.csv", "w", newline="")
    writer = None
    try:
        while buf.size < args.timesteps:
            busy = {i: v for i, v in busy.items() if i not in pool.dead}   # their actions are lost
            if len(pool.dead) == pool.n:
                raise RuntimeError("every env lost its connection")
            given = buf.size + len(busy)
            eps = max(args.eps_end, 1.0 - (1.0 - args.eps_end) * given / args.eps_steps)
            if buf.size < args.learning_starts:
                eps = 1.0
            # While <out-dir>/PAUSE exists no action is sent, so every env's clock stands
            # still: evaluations can have the CPU without slowing the planners in training.
            paused = pause_file.exists()
            for i in [] if paused else sorted(pool.waiting)[: args.timesteps - given]:
                obs, mask = pool.obs[i], np.asarray(pool.mask[i], bool)
                action = agent.act(obs, mask, eps, rng)
                busy[i] = (obs, mask, action)
                pool.send(i, action)
                given += 1
            if not busy:
                time.sleep(2.0)
                t0 += 2.0                               # wall_s leaves the pause out
                continue
            for i, reward, term, trunc, info, ep in pool.replies(list(busy)):
                obs, mask, action = busy.pop(i)
                done = bool(term or trunc)
                # A finished env has already reset: pool.obs[i] is the next episode's.
                next_obs = info["terminal_observation"] if done else pool.obs[i]
                # the last entry of the observation is the episode's remaining time / its length
                dt = max(0.0, float(obs[-1] - next_obs[-1])) * args.max_episode_seconds
                buf.add(i, obs, mask, action, info.get("reward_events", []), done, dt, next_obs, pool.mask[i])
                for k, v in count_events(info.get("reward_events", [])).items():
                    sums[k] += v
                sums["skips"] += int(action >= first_skip)
                sums["sim_s"] += dt
                if done and info.get("error") is not None:
                    sums["faults"] += 1
                    print(f"[dqn] env {i} fault at step {buf.size}: {str(info['error'])[:300]}", flush=True)
                if ep is not None:
                    ep_rewards.append(ep["r"])
                if buf.size >= args.learning_starts:
                    for _ in range(args.updates_per_step):
                        loss, q = agent.update(buf, rng)
                        losses.append(loss)
                        qs.append(q)
                if buf.size % args.log_steps == 0:
                    minutes = max(sums["sim_s"], 1e-9) / 60.0
                    row = dict(step=buf.size, wall_s=round(time.time() - t0), eps=round(eps, 3),
                               ep_reward_100=round(float(np.mean(ep_rewards)), 2) if ep_rewards else "",
                               in_bin_per_min=round(sums["in_bin"] / minutes, 2),
                               passed_per_min=round(sums["passed"] / minutes, 2),
                               failed_per_min=round(sums["failed"] / minutes, 2),
                               skip_frac=round(sums["skips"] / args.log_steps, 3), faults=sums["faults"],
                               loss=round(float(np.mean(losses)), 4) if losses else "",
                               q=round(float(np.mean(qs)), 3) if qs else "")
                    if writer is None:
                        writer = csv.DictWriter(progress, row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    progress.flush()
                    print("[dqn]", json.dumps(row), flush=True)
                    sums = dict.fromkeys(sums, 0)
                    losses, qs = [], []
                if buf.size % args.checkpoint_steps == 0:
                    save_qnet(agent.q, out / "checkpoints" / f"dqn_{buf.size}_steps.pt")
                    buf.save(out / "transitions.npz")
        save_qnet(agent.q, out / "dqn.pt")
        buf.save(out / "transitions.npz")
        summary["wall_s"] = round(time.time() - t0, 1)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[dqn] done: {buf.size} steps, {summary['wall_s']} s, {out / 'dqn.pt'}", flush=True)
        return 0
    finally:
        progress.close()
        pool.close()


if __name__ == "__main__":
    raise SystemExit(main())

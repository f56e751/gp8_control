"""Collect piece-mode transitions from fixed policies, for offline RL.

    python -m gp8_control.tools.collect_piece_data --out-dir OUT --steps 100000 \\
        --policy rule --policy A=ppo_A.zip --policy B=ppo_B.zip --random 0.1 0.2

Each episode runs one policy with one random share (all combinations in turn);
that share of its actions is drawn uniformly from the valid ones. Same envs and
``--remote-envs`` as tools/train_dqn.py; ``<out-dir>/PAUSE`` pauses it.

Writes to OUT:
* ``transitions.npz``: the replay buffer (rl/dqn.py ``ReplayBuffer``, rewards on
  the decision that chose the object) plus, per transition: ``env``, ``episode``,
  ``policy`` (index into ``policies``), ``random_share``, ``was_random`` and
  ``arm_free_in`` (time until the arm is free for the decision [s]; not part of
  the observation);
* ``raw.jsonl``: per step what the observation leaves out (times, arm state,
  object ids, reward events) and per episode the planner's result of every
  decision, so that other observations or rewards can be tried on this data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from gp8_control.tools.train_dqn import count_events
from gp8_control.tools.train_ppo_smoke import _make_subproc_env, _thread_env_defaults

METAL = 0                  # class id in the observation (rl/common.py CLASS_IDS)
OBJECT_WIDTH = 7           # observation values per object slot ("size" bbox); the class id is the 4th


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="collect_piece_data", description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--policy", action="append", required=True,
                   help="rule, or NAME=FILE (a policy load_policy reads); repeat for several")
    p.add_argument("--random", type=float, nargs="+", default=[0.1, 0.2])
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--remote-envs", type=int, default=0)
    p.add_argument("--remote-listen", default="127.0.0.1:47800")
    p.add_argument("--max-episode-seconds", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-steps", type=int, default=10000)
    p.add_argument("--log-steps", type=int, default=1000)
    args = p.parse_args(argv)
    # What _make_subproc_env reads besides the above (the piece env's settings).
    args.env, args.max_objects, args.bbox_observation, args.sim_logs = "piece", 6, "size", False
    return args


def rule_action(obs, mask):
    """The app's rule: the most downstream object it can take, metal pushed, else thrown."""
    for slot in range(len(mask) - 1):
        if mask[slot].any():
            return np.array([slot, int(obs[slot * OBJECT_WIDTH + 3] == METAL)])
    return np.array([len(mask) - 1, 0])


def main(argv=None) -> int:
    args = parse_args(argv)
    _thread_env_defaults()
    from gp8_control.rl.sim_profile import apply_sim_profile

    apply_sim_profile()
    os.environ["GP8_RL_SIM_TRUTH_TRACKS"] = "true"      # as in training
    os.environ["GP8_RL_SIM_LOG"] = "0"
    os.environ["GP8_SIM_LANDING_LOG"] = "0"

    from gp8_control.rl.async_rollout import AsyncEnvPool
    from gp8_control.rl.common import SKILL_NAMES
    from gp8_control.rl.dqn import ReplayBuffer
    from gp8_control.rl.piece_policy import load_policy

    out = Path(args.out_dir).expanduser().resolve()
    (out / "worker_logs").mkdir(parents=True, exist_ok=True)
    env_vars = {k: v for k, v in sorted(os.environ.items())
                if k.startswith(("GP8_", "GT_", "RT_")) and k != "GP8_RL_REMOTE_KEY"}
    (out / "summary.json").write_text(json.dumps(
        {"command": sys.argv, "args": vars(args), "env": env_vars}, indent=2))

    names = [spec.split("=", 1)[0] for spec in args.policy]
    policies = [rule_action if spec == "rule" else load_policy(spec.split("=", 1)[1], args.max_objects)
                for spec in args.policy]
    plans = [(p, share) for share in args.random for p in range(len(policies))]
    rng = np.random.default_rng(args.seed)
    remote_listen, authkey = None, b""
    if args.remote_envs > 0:
        host, port = args.remote_listen.rsplit(":", 1)
        remote_listen, authkey = (host, int(port)), os.environ["GP8_RL_REMOTE_KEY"].encode()
    pool = AsyncEnvPool([_make_subproc_env(rank, vars(args)) for rank in range(args.n_envs)],
                        start_method="fork", seed=args.seed, monitor_path=out / "vec_monitor.csv",
                        remote_env_fns=[_make_subproc_env(args.n_envs + k, vars(args))
                                        for k in range(args.remote_envs)],
                        remote_listen=remote_listen, authkey=authkey)
    n_skills = len(SKILL_NAMES)
    buf = ReplayBuffer(args.steps, pool.vec_env.observation_space.shape[0],
                       int(pool.vec_env.action_space.n))
    extra = {"env": np.zeros(args.steps, np.int16), "episode": np.zeros(args.steps, np.int32),
             "policy": np.zeros(args.steps, np.int8), "random_share": np.zeros(args.steps, np.float32),
             "was_random": np.zeros(args.steps, bool), "arm_free_in": np.zeros(args.steps, np.float32)}

    def save():
        buf.save(out / "transitions.npz.tmp.npz")
        with np.load(out / "transitions.npz.tmp.npz") as z:
            data = {k: z[k] for k in z.files}
        data.update({k: v[: buf.size] for k, v in extra.items()}, policies=np.array(names))
        np.savez_compressed(out / "transitions.npz.tmp.npz", **data)
        os.replace(out / "transitions.npz.tmp.npz", out / "transitions.npz")

    n_episodes = 0
    running: dict = {}                    # env -> (episode, policy index, random share)
    busy: dict = {}                       # env -> (obs, mask, action, was_random, info) in flight
    sums = dict(in_bin=0, passed=0, failed=0, sim_s=0.0, faults=0, decisions=0, timeouts=0)
    t0 = time.time()
    raw = open(out / "raw.jsonl", "w")
    try:
        while buf.size < args.steps:
            busy = {i: v for i, v in busy.items() if i not in pool.dead}
            if len(pool.dead) == pool.n:
                raise RuntimeError("every env lost its connection")
            room = args.steps - buf.size - len(busy)
            for i in [] if (out / "PAUSE").exists() else sorted(pool.waiting)[:room]:
                if i not in running:
                    running[i] = (n_episodes, *plans[n_episodes % len(plans)])
                    n_episodes += 1
                _, p, share = running[i]
                obs, mask = pool.obs[i], np.asarray(pool.mask[i], bool)
                was_random = bool(rng.random() < share)
                if was_random:
                    action = int(rng.choice(np.flatnonzero(mask)))
                else:
                    slot, skill = policies[p](obs, mask.reshape(-1, n_skills))
                    action = int(slot) * n_skills + int(skill)
                busy[i] = (obs, mask, action, was_random, pool.info[i])
                pool.send(i, action)
            if not busy:
                time.sleep(2.0)
                continue
            for i, reward, term, trunc, info, _ in pool.replies(list(busy)):
                obs, mask, action, was_random, asked = busy.pop(i)
                done = bool(term or trunc)
                next_obs = info["terminal_observation"] if done else pool.obs[i]
                dt = max(0.0, float(obs[-1] - next_obs[-1])) * args.max_episode_seconds
                events = info.get("reward_events", [])
                episode, p, share = running[i]
                k = buf.size
                extra["env"][k], extra["episode"][k], extra["policy"][k] = i, episode, p
                extra["random_share"][k], extra["was_random"][k] = share, was_random
                extra["arm_free_in"][k] = asked["t_from"] - asked["now"]
                buf.add(i, obs, mask, action, events, done, dt, next_obs, pool.mask[i])
                raw.write(json.dumps(dict(i=k, env=i, episode=episode, action=action,
                                          **{q: asked[q] for q in ("t_from", "now", "sim_time", "arm", "slots")},
                                          events=events), default=float) + "\n")
                for q, v in count_events(events).items():
                    sums[q] += v
                sums["sim_s"] += dt
                if done:
                    results = info.get("decisions", [])
                    raw.write(json.dumps(dict(end=episode, error=info.get("error"), stats=info.get("stats"),
                                              decisions=results), default=float) + "\n")
                    sums["decisions"] += len(results)
                    sums["timeouts"] += sum("ran out of time" in json.dumps(d, default=str) for d in results)
                    if info.get("error") is not None:
                        sums["faults"] += 1
                        print(f"[collect] env {i} fault at step {k}: {str(info['error'])[:300]}", flush=True)
                    del running[i]
                if buf.size % args.log_steps == 0:
                    minutes = max(sums["sim_s"], 1e-9) / 60.0
                    print("[collect]", json.dumps(dict(
                        step=buf.size, wall_s=round(time.time() - t0), episodes=n_episodes,
                        **{f"{q}_per_min": round(sums[q] / minutes, 2) for q in ("in_bin", "passed", "failed")},
                        planning_timeouts=round(sums["timeouts"] / max(1, sums["decisions"]), 3),
                        faults=sums["faults"])), flush=True)
                    sums = dict.fromkeys(sums, 0)
                if buf.size % args.save_steps == 0:
                    raw.flush()
                    save()
        save()
        print(f"[collect] done: {buf.size} steps, {time.time() - t0:.0f} s", flush=True)
        return 0
    finally:
        raw.close()
        pool.close()


if __name__ == "__main__":
    raise SystemExit(main())

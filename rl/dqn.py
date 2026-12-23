"""Masked Double DQN for the piece-mode decision: network, replay buffer, update.

Training: ``tools/train_dqn.py``. Running a trained ``.pt``: ``rl/piece_policy.load_policy``
(the twin and the robot), which needs only torch.

* Mask: only valid actions are explored, picked, or taken in the target's max.
* Two nets, trained alike from different starts: the target takes the lower of
  their values (clipped double Q). With one net the max over actions picked its
  errors, and Q grew to 2-3x the return actually reached.
* Discount: decisions are 0.01 s .. several s apart (a skip is asked again after
  0.2 s), so a step is discounted by the time it took, ``gamma_per_s ** dt``.
* Rewards: an object's reward is stored on the decision that chose it
  (``ReplayBuffer.add``). It arrives ~3 decisions later, when the object lands,
  and a 1-step target would give it to whatever was decided then.
* Replay: every transition is kept, and each is linked to the next one of its env
  for n-step returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch as th
from torch import nn


class QNet(nn.Module):
    def __init__(self, n_obs: int, n_actions: int, hidden: int = 256) -> None:
        super().__init__()
        self.sizes = dict(n_obs=n_obs, n_actions=n_actions, hidden=hidden)
        self.net = nn.Sequential(nn.Linear(n_obs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, obs: th.Tensor) -> th.Tensor:
        return self.net(obs)


def masked_argmax(q: th.Tensor, mask: th.Tensor) -> th.Tensor:
    return q.masked_fill(~mask, -th.inf).argmax(dim=1)


def save_qnet(net: QNet, path) -> None:
    th.save({"sizes": net.sizes, "state_dict": net.state_dict()}, path)


def load_qnet(path) -> QNet:
    d = th.load(path, map_location="cpu", weights_only=True)
    net = QNet(**d["sizes"])
    net.load_state_dict(d["state_dict"])
    return net.eval()


class ReplayBuffer:
    """All transitions of the run (``capacity`` = its length, nothing is overwritten)."""

    FIELDS = ("obs", "mask", "action", "reward", "done", "dt", "next_obs", "next_mask", "succ")

    def __init__(self, capacity: int, n_obs: int, n_actions: int) -> None:
        self.obs = np.zeros((capacity, n_obs), np.float32)
        self.mask = np.zeros((capacity, n_actions), bool)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, bool)
        self.dt = np.zeros(capacity, np.float32)            # time the step took [s]
        self.next_obs = np.zeros((capacity, n_obs), np.float32)
        self.next_mask = np.zeros((capacity, n_actions), bool)
        self.succ = np.full(capacity, -1, np.int64)         # same env's next transition, -1: none (yet)
        self.size = 0
        self._last: dict = {}                               # env -> its last transition
        self._episode: dict = {}                            # env -> its episode's transitions so far

    def add(self, env: int, obs, mask, action, events, done, dt, next_obs, next_mask) -> None:
        """One step of ``env``; ``events``: the reward events that came during it."""
        i = self.size
        steps = self._episode.setdefault(env, [])
        steps.append(i)
        self.obs[i], self.mask[i], self.action[i] = obs, mask, action
        self.done[i], self.dt[i] = done, dt
        for e in events:
            k = e["decision_step"]
            self.reward[i if k is None else steps[k]] += e["reward"]
        self.next_obs[i], self.next_mask[i] = next_obs, next_mask
        if env in self._last:
            self.succ[self._last[env]] = i
        if done:
            self._last.pop(env, None)
            self._episode.pop(env)
        else:
            self._last[env] = i
        self.size += 1

    def n_step(self, idx: np.ndarray, n: int, gamma_per_s: float):
        """Return over up to ``n`` steps from each ``idx``, the last step used, and
        the discount of the value after it (0 where the episode ended)."""
        last = idx.copy()
        ret = self.reward[idx].astype(np.float32)
        disc = gamma_per_s ** self.dt[idx]
        for _ in range(n - 1):
            nxt = self.succ[last]
            go = nxt >= 0
            ret[go] += disc[go] * self.reward[nxt[go]]
            disc[go] *= gamma_per_s ** self.dt[nxt[go]]
            last[go] = nxt[go]
        return ret, last, np.where(self.done[last], 0.0, disc).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, **{k: getattr(self, k)[: self.size] for k in self.FIELDS})


class DoubleDQN:
    def __init__(self, n_obs: int, n_actions: int, *, lr: float, gamma_per_s: float,
                 n_step: int, tau: float, batch_size: int, device: str) -> None:
        self.nets = nn.ModuleList(QNet(n_obs, n_actions) for _ in range(2)).to(device)
        self.targets = nn.ModuleList(QNet(n_obs, n_actions) for _ in range(2)).to(device)
        self.targets.load_state_dict(self.nets.state_dict())
        self.q = self.nets[0]                                   # acts, and is what gets saved
        self.opt = th.optim.Adam(self.nets.parameters(), lr=lr)
        self.gamma_per_s, self.n_step, self.tau = gamma_per_s, n_step, tau
        self.batch_size, self.device = batch_size, device

    def act(self, obs: np.ndarray, mask: np.ndarray, eps: float, rng: np.random.Generator) -> int:
        """Epsilon-greedy over the valid actions."""
        if rng.random() < eps:
            return int(rng.choice(np.flatnonzero(mask)))
        with th.no_grad():
            q = self.q(th.as_tensor(obs[None], device=self.device))
            return int(masked_argmax(q, th.as_tensor(mask[None], device=self.device)))

    def update(self, buf: ReplayBuffer, rng: np.random.Generator) -> tuple[float, float]:
        """One gradient step of both nets; returns (loss, mean Q of the batch's actions)."""
        idx = rng.integers(buf.size, size=self.batch_size)
        ret, last, disc = buf.n_step(idx, self.n_step, self.gamma_per_s)
        t = lambda a: th.as_tensor(a, device=self.device)                    # noqa: E731
        with th.no_grad():
            next_obs = t(buf.next_obs[last])
            a = masked_argmax(self.q(next_obs), t(buf.next_mask[last]))      # online net picks,
            v = th.min(*(net(next_obs).gather(1, a[:, None])[:, 0]           # the lower of the
                         for net in self.targets))                           # target nets values
            y = t(ret) + t(disc) * v
        obs, action = t(buf.obs[idx]), t(buf.action[idx])[:, None]
        q, q2 = (net(obs).gather(1, action)[:, 0] for net in self.nets)
        loss = nn.functional.smooth_l1_loss(q, y) + nn.functional.smooth_l1_loss(q2, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.nets.parameters(), 10.0)
        self.opt.step()
        with th.no_grad():
            for p, tp in zip(self.nets.parameters(), self.targets.parameters()):
                tp.lerp_(p, self.tau)
        return loss.item(), q.mean().item()

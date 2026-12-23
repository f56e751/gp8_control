"""Put the rewards of a collected dataset on the decisions that caused them.

    python -m gp8_control.tools.relabel_piece_rewards DIR [--knocked]

Reads ``DIR/transitions.npz`` and ``DIR/raw.jsonl`` (tools/collect_piece_data.py) and
writes ``DIR/transitions_request.npz`` (or ``transitions_knock.npz`` with ``--knocked``):
the same arrays, only ``reward`` differs.

* An object's reward goes to the LAST decision of the request that chose it (decisions
  asked at the same planner time are one request). A further choice in a request can
  make the whole request miss its planning deadline; with the reward on the decision
  that chose the object, that loss sits on an earlier step than its cause.
* ``--knocked``: an object knocked off the belt by another object's manipulation
  ("collateral") gets +1 when it lands in the bin of its class (the env compares it
  with an old bin name and gives -0.3), and its reward goes to the decision that chose
  the manipulated object resolved nearest in time (within 1.5 s).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

SAME_REQUEST_S = 0.05     # decisions asked within this planner time are one request
KNOCK_MATCH_S = 1.5       # a knocked object and its cause are resolved within this time


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="relabel_piece_rewards", description=__doc__.split("\n\n")[0])
    p.add_argument("dir")
    p.add_argument("--knocked", action="store_true")
    args = p.parse_args(argv)

    z = dict(np.load(os.path.join(args.dir, "transitions.npz")))
    old = z["reward"].copy()
    new = np.zeros_like(old)
    episodes: dict = {}
    for line in open(os.path.join(args.dir, "raw.jsonl")):
        r = json.loads(line)
        if "i" not in r:
            continue
        ep = episodes.setdefault(r["episode"], {"steps": [], "nows": [], "events": []})
        ep["steps"].append(r["i"])
        ep["nows"].append(r["now"])
        ep["events"] += [(r["i"], e) for e in r["events"]]

    credited = attributed = moved = 0
    for ep in episodes.values():
        steps, nows = ep["steps"], ep["nows"]
        handled = [e for _, e in ep["events"] if e["manipulated"]]
        for i, e in ep["events"]:
            reward, k = e["reward"], e["decision_step"]
            if args.knocked and e["collateral"]:
                if e["actual_bin_name"] == e["class_name"]:
                    reward = 1.0
                    credited += 1
                near = min(handled, key=lambda m: abs(m["sim_time"] - e["sim_time"]), default=None)
                if (near is not None and near["decision_step"] is not None
                        and abs(near["sim_time"] - e["sim_time"]) < KNOCK_MATCH_S):
                    k = near["decision_step"]
                    attributed += 1
            if k is None:
                new[i] += reward        # no decision in particular: stays on the step it came with
                continue
            last = k
            while last + 1 < len(steps) and abs(nows[last + 1] - nows[k]) < SAME_REQUEST_S:
                last += 1
            moved += last != k
            new[steps[last]] += reward

    z["reward"] = new
    out = os.path.join(args.dir, "transitions_knock.npz" if args.knocked else "transitions_request.npz")
    np.savez_compressed(out, **z)
    print(f"[relabel] {out}: reward sum {old.sum():.2f} -> {new.sum():.2f}; "
          f"events moved to their request's last decision {moved}; "
          f"knocked into their bin {credited}, put on their cause {attributed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

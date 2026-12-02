"""Zero-dependency evolutionary MLP trainer for RayTrophi NPCs.

Trains a compact 12 -> H -> 2 tanh MLP directly against a live RayTrophi Studio
instance via `RayTrophiNpcEnv` (`game.rl`), writes `policy.json`, and optionally
hot-attaches it to the NPC's live C++ `PolicyBrain`.

Usage:
    python scripts/ai/train_npc_policy.py --episodes 20 --steps 80 --out policy.json --attach
"""

from __future__ import annotations

import argparse
import json
import math
import random
from typing import Dict, List, Tuple

from raytrophi_gym_env import ACT_DIM, OBS_DIM, RayTrophiNpcEnv


def _make_mlp(hidden: int, rng: random.Random, scale: float = 0.35) -> Dict:
    w1 = [[rng.uniform(-scale, scale) for _ in range(OBS_DIM)] for _ in range(hidden)]
    b1 = [0.0 for _ in range(hidden)]
    w2 = [[rng.uniform(-scale, scale) for _ in range(hidden)] for _ in range(ACT_DIM)]
    b2 = [0.0 for _ in range(ACT_DIM)]
    return {
        "layers": [
            {"activation": "tanh", "weights": w1, "bias": b1},
            {"activation": "tanh", "weights": w2, "bias": b2},
        ]
    }


def _mutate(policy: Dict, sigma: float, rng: random.Random) -> Dict:
    out_layers = []
    for layer in policy["layers"]:
        w = [
            [v + rng.gauss(0.0, sigma) for v in row]
            for row in layer["weights"]
        ]
        b = [v + rng.gauss(0.0, sigma) for v in layer["bias"]]
        out_layers.append(
            {"activation": layer["activation"], "weights": w, "bias": b}
        )
    return {"layers": out_layers}


def _eval_mlp(policy: Dict, obs: List[float]) -> Tuple[float, float]:
    cur = [float(x) for x in obs]
    for layer in policy["layers"]:
        nxt = []
        act = layer["activation"]
        for row, bias in zip(layer["weights"], layer["bias"]):
            s = bias + sum(w * x for w, x in zip(row, cur))
            if act == "tanh":
                s = math.tanh(s)
            elif act == "relu":
                s = max(0.0, s)
            nxt.append(s)
        cur = nxt
    return max(-1.0, min(1.0, cur[0])), max(-1.0, min(1.0, cur[1]))


def _rollout(env: RayTrophiNpcEnv, policy: Dict, steps: int, seed: int) -> Tuple[float, float]:
    obs, info = env.reset(seed=seed)
    total_r = 0.0
    last_dist = float(info.get("distance_to_goal", 0.0))
    for _ in range(steps):
        action = _eval_mlp(policy, list(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        total_r += reward
        last_dist = float(info.get("distance_to_goal", last_dist))
        if terminated or truncated:
            break
    return total_r, last_dist


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a RayTrophi NPC PolicyBrain MLP over IPC.")
    parser.add_argument("--entity", default="", help="NPC entity name (default: first NPC)")
    parser.add_argument("--hidden", type=int, default=12, help="Hidden layer size")
    parser.add_argument("--episodes", type=int, default=20, help="Training episodes")
    parser.add_argument("--steps", type=int, default=80, help="Max steps per episode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", default="npc_policy.json", help="Output policy JSON path")
    parser.add_argument("--attach", action="store_true", help="Attach best policy live to NPC")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    env = RayTrophiNpcEnv(
        entity=args.entity,
        max_steps=args.steps,
        substeps=6,
        ensure_map=True,
    )

    best_policy = _make_mlp(args.hidden, rng)
    best_reward, best_dist = _rollout(env, best_policy, args.steps, args.seed)
    print(f"[ep 00/{args.episodes:02d}] entity={env.entity} reward={best_reward:+.2f} dist={best_dist:.2f}m (init)")

    sigma = 0.25
    for ep in range(1, args.episodes + 1):
        cand = _mutate(best_policy, sigma, rng)
        r, dist = _rollout(env, cand, args.steps, args.seed)
        improved = r > best_reward
        if improved:
            best_policy = cand
            best_reward = r
            best_dist = dist
        sigma = max(0.05, sigma * 0.96)
        tag = "IMPROVED" if improved else "keep"
        print(f"[ep {ep:02d}/{args.episodes:02d}] reward={r:+.2f} dist={dist:.2f}m best={best_reward:+.2f} ({tag})")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(best_policy, f, indent=2)
    print(f"Saved trained PolicyBrain to {args.out}")

    if args.attach:
        env.attach_policy(best_policy)
        print(f"Attached trained PolicyBrain live to '{env.entity}' (ready for Playtest).")


if __name__ == "__main__":
    main()

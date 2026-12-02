"""Gymnasium-compatible RL environment for RayTrophi Studio NPC training.

Connects to a running RayTrophi Studio instance over the external named pipe
(`scripts/test/rt_ipc.py`) and drives `game.rl` (`reset`, `step`, `observe`,
`attach_policy`, `detach_policy`).

Works with or without `gymnasium` / `numpy` installed.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_IPC_DIR = os.path.join(_REPO_ROOT, "scripts", "test")
if _IPC_DIR not in sys.path:
    sys.path.insert(0, _IPC_DIR)

from rt_ipc import RtIpc  # noqa: E402

try:
    import gymnasium as gym  # type: ignore
    from gymnasium import spaces  # type: ignore
    import numpy as np  # type: ignore

    _BaseEnv = gym.Env
except Exception:
    gym = None
    spaces = None
    np = None
    _BaseEnv = object


OBS_DIM = 12
ACT_DIM = 2


class RayTrophiNpcEnv(_BaseEnv):
    """Single-agent continuous-control NPC navigation environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        entity: str = "",
        goal: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        spawn: Optional[Tuple[float, float, float]] = None,
        random_spawn: bool = False,
        max_steps: int = 200,
        substeps: int = 6,
        ensure_map: bool = False,
        map_preset: str = "arena",
        map_seed: int = 42,
    ) -> None:
        super().__init__()
        self.ipc = RtIpc()
        self.entity = entity
        self.goal = list(goal)
        self.spawn = list(spawn) if spawn is not None else None
        self.random_spawn = random_spawn
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)

        if spaces is not None and np is not None:
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
            )
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32
            )

        if ensure_map:
            status = self.ipc.call("game.npc", operation="status")
            if status.get("count", 0) == 0:
                self.ipc.call(
                    "blueprint.generate_map",
                    preset=map_preset,
                    seed=map_seed,
                    npc_count=2,
                    apply=True,
                    bake_nav=True,
                )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        cfg: Dict[str, Any] = {
            "goal": self.goal,
            "max_steps": self.max_steps,
            "random_spawn": self.random_spawn,
        }
        if self.entity:
            cfg["entity"] = self.entity
        if self.spawn is not None:
            cfg["spawn"] = self.spawn
        if seed is not None:
            cfg["seed"] = int(seed)
        if options:
            cfg.update(options)

        res = self.ipc.call("game.rl", operation="reset", config=cfg)
        self.entity = res.get("entity", self.entity)
        obs = res["observation"]
        if np is not None:
            obs = np.asarray(obs, dtype=np.float32)
        return obs, res

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        act_list: List[float] = [float(action[0]), float(action[1])]
        res = self.ipc.call(
            "game.rl",
            operation="step",
            config={"action": act_list, "substeps": self.substeps},
        )
        obs = res["observation"]
        if np is not None:
            obs = np.asarray(obs, dtype=np.float32)
        return (
            obs,
            float(res["reward"]),
            bool(res["terminated"]),
            bool(res["truncated"]),
            res,
        )

    def attach_policy(self, policy_json: Dict[str, Any]) -> Dict[str, Any]:
        return self.ipc.call(
            "game.rl",
            operation="attach_policy",
            config={"entity": self.entity, "policy": policy_json},
        )

    def detach_policy(self) -> Dict[str, Any]:
        return self.ipc.call(
            "game.rl",
            operation="detach_policy",
            config={"entity": self.entity},
        )

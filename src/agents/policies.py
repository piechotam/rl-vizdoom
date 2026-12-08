"""Inference-time policies built on trained Q-networks (no retraining).

``QPolicyAgent`` replaces ``DQNAgent.act`` in evaluation and adds:

- ``epsilon``: share of uniformly random actions (drawn from allowed actions);
- ``masked``: actions the policy never takes (e.g. ``NOOP``, weapon switching);
- an ensemble: Q-values averaged over several checkpoints;
- ``WeaponRule``: a scripted weapon choice. When the held weapon is not the
  best owned one with ammo, the rule presses next/prev weapon once and leaves
  the network in charge of moving and shooting. The network then never
  switches weapons itself.

With one checkpoint, ``epsilon`` equal to its ``eval_epsilon`` and nothing
masked, ``QPolicyAgent`` picks the same actions as ``DQNAgent`` for the same
seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.actions import ACTION_NAMES
from src.agents.dqn import DQNAgent
from src.preprocessing import FrameStack, preprocess

NEXT_WEAPON = "SELECT_NEXT_WEAPON"
PREV_WEAPON = "SELECT_PREV_WEAPON"
WEAPON_SWITCH_ACTIONS = (NEXT_WEAPON, PREV_WEAPON)

# Named groups of actions for ``--mask``
MASK_GROUPS: dict[str, tuple[str, ...]] = {
    "noop": ("NOOP",),
    "weapon": WEAPON_SWITCH_ACTIONS,
}

NUM_WEAPON_SLOTS = 7
# Ammo pool of each weapon slot and the ammo one shot needs (slot 1 needs none)
WEAPON_AMMO: dict[int, tuple[str, int]] = {
    2: ("ammo2", 1),  # pistol: bullets
    3: ("ammo3", 1),  # shotgun / super shotgun: shells
    4: ("ammo2", 1),  # chaingun: bullets
    5: ("ammo5", 1),  # rocket launcher: rockets
    6: ("ammo6", 1),  # plasma rifle: cells
    7: ("ammo6", 40),  # BFG9000: cells
}
# Best first: plasma, chaingun, shotgun, rockets (splash hurts up close),
# pistol, BFG (slow, eats the plasma's cells), fist/chainsaw
DEFAULT_WEAPON_PRIORITY: tuple[int, ...] = (6, 4, 3, 5, 2, 7, 1)
# Agent steps to wait after a switch: at frame skip 4 the new weapon is
# reported ~3 steps after the button press.
DEFAULT_SWITCH_COOLDOWN = 4


def usable_weapons(info: dict) -> list[int]:
    """Weapon slots that are owned and have ammo for a shot, ascending.

    Needs the ``weapon1``..``weapon7`` game variables. Slot 1 (fist) is always
    usable.
    """
    usable = []
    for slot in range(1, NUM_WEAPON_SLOTS + 1):
        if slot != 1 and info.get(f"weapon{slot}", 0) <= 0:
            continue
        pool = WEAPON_AMMO.get(slot)
        if pool is not None and info[pool[0]] < pool[1]:
            continue
        usable.append(slot)
    return usable


def best_weapon(info: dict, priority: Sequence[int] = DEFAULT_WEAPON_PRIORITY) -> int:
    """Highest-priority usable weapon slot (1 if none in ``priority`` is usable)."""
    usable = set(usable_weapons(info))
    return next((slot for slot in priority if slot in usable), 1)


def switch_direction(current: int, target: int, usable: Sequence[int]) -> str:
    """``NEXT_WEAPON`` or ``PREV_WEAPON``, whichever reaches ``target`` sooner.

    Next/prev cycle through ``usable`` in slot order and wrap around.
    """
    order = sorted(set(usable) | {current, target})
    n = len(order)
    i, j = order.index(current), order.index(target)
    forward = (j - i) % n
    backward = (i - j) % n
    return NEXT_WEAPON if forward <= backward else PREV_WEAPON


class WeaponRule:
    """Presses next/prev weapon until the best usable weapon is held.

    One press, then ``cooldown`` agent steps without pressing: a held button
    counts as a single press, and the switch takes a few tics to register.
    """

    def __init__(
        self,
        priority: Sequence[int] = DEFAULT_WEAPON_PRIORITY,
        cooldown: int = DEFAULT_SWITCH_COOLDOWN,
    ) -> None:
        self.priority = tuple(priority)
        self.cooldown = cooldown
        self._wait = 0
        self.switches = 0  # presses in the current episode

    def reset(self) -> None:
        self._wait = 0
        self.switches = 0

    def override(self, info: dict) -> str | None:
        """Action name to take instead of the network's, or ``None``."""
        if self._wait > 0:
            self._wait -= 1
            return None
        if info.get("dead", 0) or info["health"] <= 0:
            return None
        current = int(info["selected_weapon"])
        target = best_weapon(info, self.priority)
        if current == target:
            return None
        self._wait = self.cooldown
        self.switches += 1
        return switch_direction(current, target, usable_weapons(info))


@dataclass(frozen=True)
class PolicyConfig:
    epsilon: float = 0.05
    masked: tuple[str, ...] = ()  # action names the policy never takes
    weapon_rule: bool = False
    weapon_priority: tuple[int, ...] = DEFAULT_WEAPON_PRIORITY

    def masked_actions(self) -> tuple[str, ...]:
        """Masked names, plus weapon switching when the rule handles it."""
        names = set(self.masked)
        if self.weapon_rule:
            names |= set(WEAPON_SWITCH_ACTIONS)
        return tuple(sorted(names))

    def slug(self, ensemble_size: int = 1) -> str:
        """Short directory-friendly name, e.g. ``eps0.01_mask-noop_wrule_ens2``."""
        parts = [f"eps{self.epsilon:g}"]
        groups = [
            g
            for g, names in MASK_GROUPS.items()
            if set(names) <= set(self.masked)
            and not (g == "weapon" and self.weapon_rule)
        ]
        if groups:
            parts.append("mask-" + "-".join(groups))
        if self.weapon_rule:
            parts.append("wrule")
            if self.weapon_priority != DEFAULT_WEAPON_PRIORITY:
                parts.append("prio" + "".join(map(str, self.weapon_priority)))
        if ensemble_size > 1:
            parts.append(f"ens{ensemble_size}")
        return "_".join(parts)


class QPolicyAgent:
    """Greedy policy over the mean Q-values of one or more DQN checkpoints."""

    def __init__(
        self,
        agents: Sequence[DQNAgent],
        config: PolicyConfig | None = None,
        seed: int = 0,
    ) -> None:
        if not agents:
            raise ValueError("at least one DQN agent is needed")
        num_actions = {a.num_actions for a in agents}
        stack_sizes = {a.config.stack_size for a in agents}
        if len(num_actions) != 1 or len(stack_sizes) != 1:
            raise ValueError("ensemble members need the same actions and stack size")
        self.agents = list(agents)
        self.config = config or PolicyConfig()
        self.num_actions = num_actions.pop()
        if self.num_actions != len(ACTION_NAMES):
            raise ValueError("checkpoint action space differs from src.actions")
        self.rng = np.random.default_rng(seed)

        masked = self.config.masked_actions()
        unknown = set(masked) - set(ACTION_NAMES)
        if unknown:
            raise ValueError(f"unknown actions: {sorted(unknown)}")
        self.mask = np.array([name in masked for name in ACTION_NAMES])
        self.allowed = np.flatnonzero(~self.mask)
        if self.allowed.size == 0:
            raise ValueError("every action is masked")

        self.weapon_rule = (
            WeaponRule(self.config.weapon_priority) if self.config.weapon_rule else None
        )
        self._stack = FrameStack(stack_sizes.pop())
        self._episode_started = False

    def reset(self) -> None:
        self._episode_started = False
        if self.weapon_rule is not None:
            self.weapon_rule.reset()

    def q_values(self, state: np.ndarray, info: dict) -> np.ndarray:
        """Mean Q-values of the ensemble, masked actions set to ``-inf``."""
        q = np.mean(
            [a.q_values(state, a.features_of(info)) for a in self.agents], axis=0
        )
        return np.where(self.mask, -np.inf, q)

    def act(self, observation: np.ndarray, info: dict) -> int:
        # keep the frame stack in sync even on steps the rule takes over
        frame = preprocess(observation)
        if self._episode_started:
            state = self._stack.push(frame)
        else:
            state = self._stack.reset(frame)
            self._episode_started = True

        if self.weapon_rule is not None:
            override = self.weapon_rule.override(info)
            if override is not None:
                return ACTION_NAMES.index(override)
        if self.rng.random() < self.config.epsilon:
            if not self.mask.any():
                # same draw as DQNAgent.select_action
                return int(self.rng.integers(self.num_actions))
            return int(self.rng.choice(self.allowed))
        return int(np.argmax(self.q_values(state, info)))

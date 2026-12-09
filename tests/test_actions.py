"""Tests for the action space definition — no game instance required."""

from __future__ import annotations

import pytest
import vizdoom as vzd

from src.actions import ACTION_NAMES, ACTIONS, build_button_vectors

BUTTONS = [vzd.Button.ATTACK, vzd.Button.SPEED, vzd.Button.TURN_LEFT]


def test_actions_are_unique():
    assert len(ACTIONS) == 31
    assert len({frozenset(a) for a in ACTIONS}) == len(ACTIONS)
    assert ACTION_NAMES[0] == "NOOP"
    assert "SPEED+MOVE_FORWARD+ATTACK" in ACTION_NAMES


def test_build_button_vectors():
    vectors = build_button_vectors(BUTTONS, [(), ("ATTACK",), ("SPEED", "TURN_LEFT")])
    assert vectors == [[0, 0, 0], [1, 0, 0], [0, 1, 1]]


def test_unknown_button_raises():
    with pytest.raises(ValueError, match="MOVE_FORWARD"):
        build_button_vectors(BUTTONS, [("MOVE_FORWARD",)])


def test_direct_weapon_actions():
    from src.actions import ACTION_SETS, DIRECT_WEAPON_ACTIONS, action_names

    assert ACTION_SETS["switch"] is ACTIONS
    assert ACTION_SETS["direct"] is DIRECT_WEAPON_ACTIONS
    assert len(DIRECT_WEAPON_ACTIONS) == 35
    assert len(set(DIRECT_WEAPON_ACTIONS)) == len(DIRECT_WEAPON_ACTIONS)
    names = action_names(DIRECT_WEAPON_ACTIONS)
    assert "SELECT_NEXT_WEAPON" not in names
    assert "SELECT_PREV_WEAPON" not in names
    assert names[-6:] == tuple(f"SELECT_WEAPON{s}" for s in range(2, 8))
    # the movement and attack actions are the same as for DQN
    assert names[:8] == ACTION_NAMES[:8]

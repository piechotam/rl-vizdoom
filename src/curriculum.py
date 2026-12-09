"""Skill curriculum: easier bots first, promotion once the agent copes.

A curriculum is a list of stages; each stage is a set of ``doom_skill``
levels, one drawn uniformly at every episode start. Written as text for
configs and ``--set``: ``"1/3/3,4,5"`` = skill 1, then skill 3, then a mix of
3, 4 and 5. ``promote_at`` gives one threshold per transition (``"15/12"``):
the mean attributed kills over the last ``window`` episodes of the current
stage needed to move on.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence


def parse_stages(text: str) -> list[list[int]]:
    stages = [
        [int(skill) for skill in stage.split(",") if skill.strip()]
        for stage in text.split("/")
    ]
    if not stages or any(not stage for stage in stages):
        raise ValueError(f"empty curriculum stage in {text!r}")
    if any(not 1 <= skill <= 5 for stage in stages for skill in stage):
        raise ValueError(f"doom_skill must be 1-5: {text!r}")
    return stages


def parse_thresholds(text: str) -> list[float]:
    return [float(part) for part in text.split("/") if part.strip()]


class Curriculum:
    def __init__(
        self,
        stages: Sequence[Sequence[int]],
        thresholds: Sequence[float] = (),
        window: int = 100,
    ) -> None:
        if len(thresholds) != len(stages) - 1:
            raise ValueError(
                f"{len(stages)} stages need {len(stages) - 1} promotion thresholds, "
                f"got {len(thresholds)}"
            )
        self.stages = [list(stage) for stage in stages]
        self.thresholds = list(thresholds)
        self.window = window
        self.stage = 0
        self._recent: deque[float] = deque(maxlen=window)

    @classmethod
    def from_text(cls, stages: str, promote_at: str, window: int) -> Curriculum:
        return cls(parse_stages(stages), parse_thresholds(promote_at), window)

    @property
    def skills(self) -> list[int]:
        return self.stages[self.stage]

    @property
    def final(self) -> bool:
        return self.stage == len(self.stages) - 1

    @property
    def recent_mean(self) -> float:
        return sum(self._recent) / len(self._recent) if self._recent else 0.0

    def record(self, skill: int, attributed_kills: float) -> bool:
        """Count a finished episode; return ``True`` on promotion.

        Episodes at skills outside the current stage (started before the last
        promotion) are ignored.
        """
        if self.final or skill not in self.skills:
            return False
        self._recent.append(attributed_kills)
        if (
            len(self._recent) >= self.window
            and self.recent_mean >= self.thresholds[self.stage]
        ):
            self.stage += 1
            self._recent.clear()
            return True
        return False

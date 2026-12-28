"""공식 영웅 소개에 없는 스킬의 이름처럼 손으로 적어 둔 자료. 패치로 바뀌면 data/skill_extra.json만 고친다."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=1)
def extra() -> dict:
    return json.loads(resources.files("owc_core").joinpath("data/skill_extra.json").read_text(encoding="utf-8"))


def wait_begins(skill: str | None, t: float, until: float | None) -> float:
    """t에 쓰고 until까지 켜져 있던 스킬의 재사용 대기시간이 돌기 시작한 때. 부스터처럼 끝나야 도는 것도 있고 가시벽처럼 쓰는 중에도 도는 것도 있다."""
    w = extra()["waits"].get(skill)
    return until or t if w in (None, "end") else t + w


def twins(skill: str | None) -> tuple[str, ...]:
    """이 스킬과 충전을 함께 쓰는 스킬들(자신을 포함한다)."""
    return next((tuple(g) for g in extra()["shared"] if skill in g), (skill,) if skill else ())

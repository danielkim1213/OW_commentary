"""영웅 자료표. 패치로 바뀌면 data/heroes.json만 고치면 된다."""

from __future__ import annotations

import json
import re
from functools import cached_property, lru_cache
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ROLE_KO = {"tank": "돌격", "damage": "공격", "support": "지원"}


class Hero(BaseModel):
    key: str
    ko: str
    role: Literal["tank", "damage", "support"]
    hp: int = Field(gt=0)
    """최대 체력. 방어구와 보호막을 포함한 5대5(역할 고정) 기준이다. 화면에서 잰 값이 있으면 그쪽을 쓴다."""
    armor: int = Field(0, ge=0)
    """hp 가운데 방어구."""
    shield: int = Field(0, ge=0)
    """hp 가운데 보호막."""
    ult: str
    aliases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _inside(self) -> "Hero":
        if self.armor + self.shield >= self.hp:
            raise ValueError(f"방어구와 보호막의 합은 최대 체력보다 작아야 합니다: {self.key}")
        return self


class HeroTable(BaseModel):
    version: str
    heroes: list[Hero]

    @model_validator(mode="after")
    def _unique(self) -> "HeroTable":
        keys = [h.key for h in self.heroes]
        twice = {k for k in keys if keys.count(k) > 1}
        if twice:
            raise ValueError(f"영웅 id가 겹칩니다: {', '.join(sorted(twice))}")
        return self

    @cached_property
    def _by_key(self) -> dict[str, Hero]:
        return {h.key: h for h in self.heroes}

    def get(self, key: str | None) -> Hero | None:
        return self._by_key.get(key) if key else None

    def name(self, key: str | None) -> str | None:
        """화면과 해설에 쓰는 한국어 이름. 표에 없는 새 영웅은 id를 그대로 보여준다."""
        h = self.get(key)
        return h.ko if h else key

    @cached_property
    def _pattern(self) -> tuple[re.Pattern[str], dict[str, str]]:
        words: dict[str, str] = {}
        for h in self.heroes:
            for w in (h.ko, *h.aliases):
                words[w.lower()] = h.key
        # 긴 이름부터 맞춰야 "솔저: 76"이 "솔저"로 먼저 끊기지 않는다
        alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
        return re.compile(alts, re.IGNORECASE), words

    def mentioned(self, text: str) -> list[str]:
        """글에 나온 영웅의 id를 나온 순서대로 돌려준다. 같은 영웅은 한 번만."""
        pat, words = self._pattern
        return list(dict.fromkeys(words[m.group(0).lower()] for m in pat.finditer(text)))

    def ults_mentioned(self, text: str) -> list[str]:
        """글에 이름이 나온 궁극기의 주인 영웅 id."""
        return [h.key for h in self.heroes if h.ult in text]


OLD_HP = {"dmon": 700, "jetpack-cat": 225, "junker-queen": 525, "kiriko": 225}
"""체력 종류를 나누기 전의 표에 있던 값 가운데 이제 바뀐 것."""


def load_table(path: Path) -> HeroTable:
    """체력 종류가 없던 때 저장한 표에는 들어 있는 표의 값을 채운다. 사용자가 고친 최대 체력은 그대로 둔다."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for h in raw.get("heroes", []):
        new = default_table().get(h.get("key"))
        if new is None or "armor" in h or "shield" in h:
            continue
        if h.get("hp") == OLD_HP.get(new.key):
            h["hp"] = new.hp
        if new.armor + new.shield < h.get("hp", 0):
            h["armor"], h["shield"] = new.armor, new.shield
    return HeroTable.model_validate(raw)


@lru_cache(maxsize=1)
def default_table() -> HeroTable:
    raw = json.loads(resources.files("owc_core").joinpath("data/heroes.json").read_text(encoding="utf-8"))
    return HeroTable.model_validate(raw)

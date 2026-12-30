"""한 장의 화면에서 HUD 값을 모두 읽는다. 여기서는 읽기만 하고, 시간에 따른 보정은 track.py가 한다."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..schema import SLOTS, Side, side_of
from .control import ControlRead, burning, read_control
from .digits import WIDE, find_digit, unframe
from .healthbar import BarReading, is_down, read_bar, underline
from .killfeed import Faces, KillRead, read_feed
from .layout import SLOT_OK, HudFit, blue_side, load_profile, portrait_crop, presence, ult_crop
from .ocr import Ocr, prepare
from .skill_icons import SkillIcons
from .skills import Tile
from .status import NOTHING, Mark, read_mark
from .numbers import HealthNumbers, health_crop
from .portrait import HeroMatcher, describe
from .text import parse_clock, parse_health, parse_objective, parse_progress
from .tint import whiten
from .ult import ACTIVE, UltReader
from .zoom import ZoomFinder

HUD_MIN_SLOTS = 3
"""여러 명이 한꺼번에 죽어도 HUD가 있다고 볼 수 있도록 세 칸만 보이면 인정한다."""
CLEAR_SLOTS = 6
"""이만큼 보이면 평소 화면이 틀림없다. 모자라면 확대된 화면인지 확인한다."""
NAME_STACK = 20
NAME_LOOKS = (
    (1, 6, dict(luma=True, gamma=0.7, trim=True)),
    (1, 4, dict(luma=True, sharpen=1.0, trim=True)),
    (2, 6, dict(gamma=0.7, trim=True)),
    (2, 6, dict(luma=True, gamma=1.4)),
)
"""(자르는 배율, 키우는 배율, 다듬는 방법). 이름은 글자가 작아 서로 다르게 다듬은 그림으로 읽어 다수결로 정한다."""
RETRY_LOOKS = (dict(gamma=1.6), dict(luma=True, gamma=0.7))
PUSHED = (830, 36, 262, 32)
"""밀기 점수판에서 두 팀의 거리와 그 사이의 남은 시간이 적히는 자리."""
HEALTH_LOOK = dict(gamma=1.6, tilt=0.04)
"""화면 아래 왼쪽 체력 숫자는 오른쪽 위로 살짝 기울어져 있어서 바로 세워야 잘 읽힌다."""


@dataclass
class SlotRead:
    present: float
    bar: BarReading
    underline: float
    down: bool = False
    """이름칸이 검게 변했는가. 죽은 선수다."""
    underline_ends: float = 0.0
    """밑줄이 칸 너비에서 딱 끝나는 정도. 배경이 우연히 겹친 선은 낮게 나온다."""
    ult: int | None = None
    ult_conf: float = 0.0
    ult_active: bool = False
    """궁극기를 쓰는 중. 이때 ult는 0이다."""
    hero: str | None = None
    hero_score: float = 1.0
    """hero의 기준 그림과 닮은 정도."""
    desc: np.ndarray | None = field(default=None, repr=False)
    mark: Mark = NOTHING
    """기절, 수면, 치유 차단 표시."""
    seen: bool = True
    """확대된 화면에서 밖으로 나간 칸은 False. 다른 값은 뜻이 없다."""


@dataclass
class FrameRead:
    t: float
    hud: bool
    slots: list[SlotRead] = field(default_factory=list)
    pov_name: str | None = None
    """화면 아래 왼쪽 이름표. 읽지 않은 화면에서는 None, 읽었는데 없으면 빈 글자."""
    pov_hp: tuple[int, int] | None = None
    """화면 아래 왼쪽 체력 숫자 (지금, 최대). 1인칭 화면에만 나온다."""
    names: list[list[str]] | None = None
    text: dict[str, str] = field(default_factory=dict)
    control: ControlRead | None = None
    score: tuple[int | None, int | None] = (None, None)
    """화물을 미는 경기의 점수. 거점을 차지하는 경기의 점수는 control에 있다."""
    late: bool | None = None
    """화물을 미는 경기에서 추가 시간인지. 점수판을 읽지 않은 화면에서는 None."""
    zoom: float = 1.0
    tiles: tuple[Tile, ...] = ()
    """보고 있는 선수의 스킬 칸."""
    kills: list[KillRead] = field(default_factory=list)
    """킬로그의 줄들. 위에서부터."""


class HudReader:
    """한 영상을 시간 순서로 읽는다. 이름표를 여러 장 모아서 읽으므로 영상이나 구간마다 새로 만든다."""

    def __init__(
        self, ult: UltReader | None = None, heroes: HeroMatcher | None = None, ocr: Ocr | None = None, zoom: ZoomFinder | None = None,
        icons: SkillIcons | None = None, health: HealthNumbers | None = None,
    ):
        self.ult = ult
        self.heroes = heroes
        self.ocr = ocr
        self.zoom = zoom
        self.icons = icons
        self.health = health
        self._faces = Faces()
        self._blue = Side.LEFT
        """파란 팀이 있는 쪽. 마지막으로 뚜렷하게 본 것."""
        self._stack: list[dict[int, list[np.ndarray]]] = [{} for _ in range(SLOTS)]
        self.fit: HudFit | None = None
        """마지막 화면을 읽은 틀. 확대된 화면이면 그만큼 옮긴 틀이고, HUD가 없었으면 None."""
        self._last: FrameRead | None = None
        self._misses = 0

    def read(self, t: float, frame: np.ndarray, fit: HudFit, center: bool = False) -> FrameRead:
        self.fit = None
        p = load_profile(fit.profile)
        present, zoom = presence(fit, frame), 1.0
        ok = sum(s >= SLOT_OK for s in present)
        if ok < CLEAR_SLOTS:
            z = self._look(frame)
            if z is not None and not z.still:
                fit, zoom = self.zoom.right_team(fit, z, frame).apply(fit), z.scale
                present = presence(fit, frame)
            elif z is None and ok < HUD_MIN_SLOTS:
                return FrameRead(t, hud=False)
        else:
            self._misses = 0

        self.fit = fit
        seen = [fit.sees(i) for i in range(SLOTS)]
        canvas = {i: fit.canvas(frame, i) for i in range(SLOTS) if seen[i]}
        self._blue = blue_side(canvas, p) or self._blue
        slots = [SlotRead(present=0.0, bar=BarReading(None, None), underline=0.0, seen=False) for _ in range(SLOTS)]
        for i, c in canvas.items():
            line, ends = underline(frame, fit, i)
            slots[i] = SlotRead(
                present=present[i], bar=read_bar(c, p), down=is_down(c, p), underline=line, underline_ends=ends,
                desc=describe(portrait_crop(c, p)), mark=read_mark(c, p),
            )
            if self.heroes:
                slots[i].hero, slots[i].hero_score = self.heroes.match(slots[i].desc)
        if self.ult and canvas:
            for i, (value, conf) in zip(canvas, self.ult.read([ult_crop(c, p) for c in canvas.values()])):
                slots[i].ult_active = value == ACTIVE
                slots[i].ult, slots[i].ult_conf = 0 if value == ACTIVE else value, conf
        for i, c in canvas.items():
            refs = [x for k, x in zip(self.heroes.keys, self.heroes.crops) if k == slots[i].hero] if self.heroes else []
            alive = not slots[i].down and bool(slots[i].bar.fill)
            self._faces.see(t, i, slots[i].hero, portrait_crop(c, p) if alive else None, refs)
        out = FrameRead(t, hud=True, slots=slots, zoom=zoom, kills=read_feed(frame, fit, self._faces, self.icons, self._blue))
        if self.health and (crop := health_crop(frame, fit)) is not None:
            out.pov_hp = self.health.read([crop])[0]
        if self.ocr:
            out.pov_name = self._text(frame, fit, "bottom_left", "pov_name")
            if self.health is None:
                out.pov_hp = parse_health(self._text(frame, fit, "bottom_left", "pov_hp", **HEALTH_LOOK) or "")
            if center:
                out.control, out.text, out.score, out.late = self.read_center(frame, fit)
            self._last = out
            for i in canvas:
                self._keep_name(frame, fit, i)
            if max(len(v) for s in self._stack for v in s.values() or [[]]) >= NAME_STACK:
                self.finish()
        return out

    def read_center(self, frame: np.ndarray, fit: HudFit) -> tuple[ControlRead | None, dict[str, str], tuple[int | None, int | None], bool | None]:
        """가운데 점수판. (거점을 차지하는 경기의 점수판, 화물을 미는 경기의 글자, 그 점수, 추가 시간인지)."""
        control = read_control(frame, fit, self.ocr, self._blue)
        if control is not None and not self._other_board(frame, fit, control):
            return control, {}, (None, None), None
        found = {k: self._text(frame, fit, "center", k, framed=k != "objective") for k in ("objective", "clock_left", "clock_right", "progress_left", "progress_right")}
        for k in ("progress_left", "progress_right"):
            # 숫자 하나를 놓치면 엉뚱한 거리가 된다. 형식에 안 맞으면 다르게 다듬어 다시 읽는다
            for look in RETRY_LOOKS:
                if not found[k] or parse_progress(found[k]):
                    break
                again = self._text(frame, fit, "center", k, framed=True, **look)
                found[k] = again if again and parse_progress(again) else found[k]
        for k, right in (("clock_left", parse_clock), ("clock_right", parse_clock), ("progress_left", parse_progress), ("progress_right", parse_progress)):
            if found[k] is not None and right(found[k]) is None and (again := self._turned_text(frame, fit, k)) and right(again) is not None:
                found[k] = again
        score = tuple(self._score(frame, fit, k) for k in ("score_left", "score_right"))
        return None, {k: s for k, s in found.items() if s is not None}, score, burning(frame, fit)

    def finish(self) -> None:
        """모아 둔 이름표를 읽어 마지막 화면의 결과에 넣는다. 구간을 다 읽은 뒤에도 부른다."""
        if self._last is None or not any(self._stack):
            return
        self._last.names = [
            [self.ocr.text(prepare(np.median(np.stack(s[k]), axis=0).astype(np.uint8), z / k, **look)) for k, z, look in NAME_LOOKS] if s else []
            for s in self._stack
        ]
        self._stack = [{} for _ in range(SLOTS)]

    def _look(self, frame: np.ndarray):
        """확대된 화면인지 찾아본다. 계속 못 찾으면 가끔만 해 본다. 중계석 화면이 길게 이어질 때 시간을 아끼기 위해서다."""
        if self.zoom is None or (self._misses >= 8 and self._misses % 3):
            self._misses += 1
            return None
        z = self.zoom.find(frame)
        self._misses = 0 if z else self._misses + 1
        return z

    def _text(self, frame: np.ndarray, fit: HudFit, group: str, box: str, framed: bool = False, **look) -> str | None:
        """상자가 화면 밖으로 나갔으면 None. framed는 글자 옆에 칸의 테두리가 함께 잘리는 상자다."""
        g, b = getattr(fit, group), getattr(load_profile(fit.profile), group)[box]
        if not fit.holds(g, b):
            return None
        img = fit.crop(frame, g, b, 3)
        return self.ocr.text(prepare(unframe(img) if framed else img, **look))

    def _turned_text(self, frame: np.ndarray, fit: HudFit, box: str) -> str | None:
        """흰 글자가 아닌 칸의 글자."""
        img = whiten(unframe(fit.crop(frame, fit.center, load_profile(fit.profile).center[box], 3)))
        return None if img is None else self.ocr.text(prepare(img))

    def _other_board(self, frame: np.ndarray, fit: HudFit, control: ControlRead) -> bool:
        """거점을 차지하는 경기의 점수판처럼 보였지만 사실은 화물이나 밀기의 점수판인가."""
        if all(self._score(frame, fit, k) is not None for k in ("score_left", "score_right")):
            return parse_objective(self._text(frame, fit, "center", "objective") or "") is not None
        if control.pct != (None, None) or not fit.holds(fit.center, PUSHED):
            return False
        img = fit.crop(frame, fit.center, PUSHED, 3)
        text = " ".join(self.ocr.text(prepare(x)) for x in (img, whiten(img, force=True)) if x is not None)
        return len(re.findall(r"\d[.,]\s?\d\d\s?m", text)) >= 1

    def _score(self, frame: np.ndarray, fit: HudFit, box: str) -> int | None:
        x, y, w, h = load_profile(fit.profile).center[box]
        b = (x - WIDE, y + 5, w + 2 * WIDE, h - 10)
        return find_digit(fit.crop(frame, fit.center, b, 2)) if fit.holds(fit.center, b) else None

    def _keep_name(self, frame: np.ndarray, fit: HudFit, slot: int) -> None:
        p = load_profile(fit.profile)
        box = (p.slot_x[slot], p.name_y[0] + 1, p.slot_w, p.name_y[1] - p.name_y[0] - 2)
        for k in {k for k, *_ in NAME_LOOKS}:
            self._stack[slot].setdefault(k, []).append(fit.crop(frame, fit.group(side_of(slot)), box, k))

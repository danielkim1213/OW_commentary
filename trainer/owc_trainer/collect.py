"""분석한 영상에서 라벨로 쓸 그림을 골라 모으고, 정답을 짐작해 둔다. 짐작은 사람에게 보여주기만 하고 학습에는 쓰지 않는다."""

from __future__ import annotations

import logging
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
from owc_core.analyze import Cancelled, Progress, grab_many
from owc_core.hud import portrait
from owc_core.hud.healthbar import is_down
from owc_core.hud.layout import SLOT_OK, load_profile, portrait_crop, presence, ult_crop
from owc_core.hud.portrait import MARGIN, SAME, describe
from owc_core.hud.ult import UltReader
from owc_core.schema import SLOTS, AnalysisResult, FrameState, ReviewStatus

from . import labels, parts
from .labels import HeroLabel, Reading, UltLabel, different, pack, unpack
from .library import fit_at, spans_of
from .store import Store, VideoItem

log = logging.getLogger("owc")

FRAMES = 90
"""영상 하나에서 한 번에 꺼내 볼 화면 수."""
STRANGE = 12
"""모르는 영웅이 나온 화면은 드물어도 이만큼 더 꺼내 본다."""
PER_VIDEO = 150
KEEP = 6
"""초상화 묶음 하나에 남기는 그림 수."""
ALIKE = 0.97
"""궁극기 칸이 이만큼 닮으면 같은 값으로 짐작한다. 실제 영상 620장에서 잘못 묶인 것은 200장에 하나쯤이었다."""
SURE = 0.975
"""승인한 라벨이 틀렸는지 의심할 때는 더 닮은 것끼리만 견준다."""
CONFIRMED = "다시 확인함"


def look(crop: np.ndarray) -> np.ndarray:
    """궁극기 칸을 숫자 묶음으로 바꾼다. 흰 글자는 세 채널이 모두 밝으므로 가장 어두운 채널만 보면 팀 색이 사라진다."""
    g = cv2.GaussianBlur(crop.min(axis=2).astype(np.float32), (0, 0), 0.7)
    g = cv2.resize(g[10:66, 6:70], (32, 28), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(g, 40), np.percentile(g, 97)
    g = np.clip((g - lo) / max(hi - lo, 20), 0, 1)
    g -= g.mean()
    return (g / (np.linalg.norm(g) + 1e-6)).ravel()


# ---------------------------------------------------------------- 정답 짐작하기


def read_all(reader: UltReader | None, crops: list[np.ndarray]) -> list[tuple[Reading | None, float]]:
    """인식기가 읽은 (값, 확신). 인식기가 없으면 모두 모르는 값이다."""
    if reader is None or not crops:
        return [(None, 0.0)] * len(crops)
    return [((state, value), c) for state, value, c in reader.guess(crops)]


class Guesser:
    """라벨의 값을 짐작한다. 인식기가 있으면 인식기로, 없으면 이미 승인한 그림 가운데 가장 닮은 것으로."""

    def __init__(self, store: Store):
        self.store = store
        self._looks: dict[str, np.ndarray] = {}
        self._reader: tuple[str, UltReader] | None = None

    def reader(self) -> tuple[str, UltReader | None]:
        """(인식기 번호, 가장 최근 인식기)"""
        part = next(iter(parts.list_parts("ult_reader")), None)
        if part is None:
            return "", None
        if self._reader is None or self._reader[0] != part.id:
            try:
                self._reader = part.id, UltReader(part.path)
            except Exception:  # noqa: BLE001 - 깨진 인식기는 없는 것으로 친다
                log.exception("인식기를 열지 못함: %s", part.path)
                return "", None
        return self._reader

    def _crop(self, x: UltLabel) -> np.ndarray:
        return unpack(self.store.docs.blob(UltLabel.KIND, x.id))

    def looks(self, items: list[UltLabel]) -> np.ndarray:
        for x in items:
            if x.id not in self._looks:
                self._looks[x.id] = look(self._crop(x))
        return np.stack([self._looks[x.id] for x in items]) if items else np.zeros((0, 896), np.float32)

    def update(self, items: list[UltLabel]) -> list[UltLabel]:
        """검수 전인 라벨 가운데 짐작이 달라진 것을 저장하고 돌려준다."""
        id, reader = self.reader()
        waiting = [x for x in items if x.status is ReviewStatus.PENDING]
        if reader is not None:
            old = [x for x in waiting if x.reader != id]
            got = read_all(reader, [self._crop(x) for x in old])
        else:
            known = [x for x in items if x.status is ReviewStatus.APPROVED]
            old, got = waiting, [(None, 0.0)] * len(waiting)
            if known and waiting:
                s = self.looks(waiting) @ self.looks(known).T
                best = s.argmax(axis=1)
                got = [(known[k].reading, float(s[i, k])) if s[i, k] >= ALIKE else (None, 0.0) for i, k in enumerate(best)]
        out = [
            x.model_copy(update={"guess": g, "conf": round(c, 4), "reader": id})
            for x, (g, c) in zip(old, got)
            # 인식기를 지웠거나 못 열 때, 전에 읽어 둔 값까지 지우지는 않는다
            if not (g is None and x.reader and reader is None) and ((g, id) != (x.guess, x.reader) or abs(c - x.conf) > 0.01)
        ]
        with labels.saving:
            # 읽는 동안 사용자가 승인하거나 버린 것은 건드리지 않는다
            now = {x.id: x.status for x in labels.load(self.store, UltLabel)} if out else {}
            out = [x for x in out if now.get(x.id) is ReviewStatus.PENDING]
            labels.save(self.store, out)
        return out

    def leaders(self, items: list[UltLabel]) -> list[UltLabel]:
        """값을 모르는 라벨을 늘어놓는 순서. 하나만 값을 넣으면 닮은 것이 많이 풀리는 그림부터, 닮은 것끼리는 떨어뜨려 놓는다."""
        if len(items) < 3:
            return items
        d = self.looks(items)
        near = d @ d.T >= ALIKE
        left, first = np.ones(len(items), bool), []
        while left.any():
            n = np.where(left, (near & left).sum(axis=1), -1)
            i = int(n.argmax())
            first.append(i)
            left &= ~near[i]
        seen = set(first)
        return [items[i] for i in first] + [x for i, x in enumerate(items) if i not in seen]

    def odd(self, items: list[UltLabel]) -> list[str]:
        """승인했지만 쌍둥이처럼 닮은 그림들과 값이 다른 라벨. 잘못 넣었을 가능성이 크다."""
        known = [x for x in items if x.status is ReviewStatus.APPROVED]
        if len(known) < 3:
            return []
        d, out = self.looks(known), []
        for a in range(0, len(known), 500):
            s = d[a : a + 500] @ d.T
            s[np.arange(len(s)), a + np.arange(len(s))] = -1
            top = np.argpartition(-s, min(5, s.shape[1] - 1), axis=1)[:, :5]
            for i, near in enumerate(top):
                x = known[a + i]
                votes = Counter(known[k].reading for k in near if s[i, k] >= SURE)
                if votes and x.approval.note != CONFIRMED and votes[x.reading] * 2 < votes.total() and votes.total() >= 2:
                    out.append(x.id)
        return out


# ---------------------------------------------------------------- 모으기


@dataclass
class _Seen:
    """화면에서 잘라 낸 그림과 그 자리."""

    t: list[float] = field(default_factory=list)
    slot: list[int] = field(default_factory=list)
    crop: list[np.ndarray] = field(default_factory=list)
    strange: list[bool] = field(default_factory=list)
    """다른 영웅은 알아보면서 이 칸의 영웅은 몰랐던 그림."""

    def add(self, t: float, slot: int, crop: np.ndarray, strange: bool = False) -> None:
        self.strange.append(strange)
        self.t.append(t)
        self.slot.append(slot)
        self.crop.append(crop.copy())


def _strangers(f: FrameState | None) -> list[int]:
    """다른 영웅은 알아보는데 누구인지 모르는 칸."""
    if f is None or not f.slots or not any(x.hero for x in f.slots):
        return []
    return [i for i, x in enumerate(f.slots) if x.seen and x.alive and x.hero is None]


def _moments(r: AnalysisResult, used: set[float]) -> list[float]:
    """그림을 꺼낼 시각. 확대된 화면과, 멈춰 있어 똑같은 그림만 나오는 화면은 뺀다."""
    before: list[FrameState | None] = [None, *r.frames[:-1]]
    moving = [f for f, b in zip(r.frames, before) if not (f.paused and b and b.paused)]
    good = [f for f in moving if f.hud and f.zoom == 1.0 and round(f.t, 2) not in used]

    def spread(v: list[FrameState], k: int) -> set[float]:
        n = min(k, len(v))
        return {v[int((i + 0.5) * len(v) / n)].t for i in range(n)}

    return sorted(spread(good, FRAMES) | spread([f for f in good if _strangers(f)], STRANGE))


def collect(
    store: Store, v: VideoItem, guesser: Guesser, say: Progress | None = None, cancel: threading.Event | None = None
) -> tuple[int, int]:
    """영상 하나에서 그림을 모아 저장한다. (궁극기 칸 수, 초상화 수)를 돌려준다."""
    r = store.analysis(v.id)
    spans = spans_of(r) if r else []
    if not spans:
        return 0, 0
    ults = labels.load(store, UltLabel)
    times = _moments(r, {round(x.t, 2) for x in ults if x.video == v.id})
    ult, hero = _Seen(), _Seen()
    for a in range(0, len(times), 6):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if say:
            say(0.95 * a / len(times), "그림을 모으는 중")
        part = times[a : a + 6]
        for t, frame in zip(part, grab_many(v.path, part, 3)):
            fit = fit_at(spans, t)
            p = load_profile(fit.profile)
            seen = presence(fit, frame)
            if sum(s >= SLOT_OK for s in seen) < SLOTS // 2:
                continue
            strange = _strangers(r.frame_at(t))
            for i in range(SLOTS):
                c = fit.canvas(frame, i)
                down = is_down(c, p)
                if down or seen[i] >= SLOT_OK:
                    ult.add(t, i, ult_crop(c, p))
                if not down and seen[i] >= SLOT_OK:
                    hero.add(t, i, portrait_crop(c, p), i in strange)
    if say:
        say(0.96, "검수할 그림을 고르는 중")
    return _keep_ults(store, v, guesser, ult, ults), _keep_heroes(store, v, hero)


def _id(v: VideoItem, t: float, slot: int) -> str:
    return f"{v.id}-{round(t * 1000):08d}-{slot}"


def _keep_ults(store: Store, v: VideoItem, guesser: Guesser, seen: _Seen, old: list[UltLabel]) -> int:
    if not seen.crop:
        return 0
    reader_id, reader = guesser.reader()
    guess = read_all(reader, seen.crop)
    have = {x.id for x in old}
    near = guesser.looks([x for x in old if x.video == v.id])
    count = Counter(x.reading or x.guess for x in old)
    rows = []
    for i in choose(np.stack([look(c) for c in seen.crop]), guess, count, PER_VIDEO, near):
        t, slot, (g, c) = seen.t[i], seen.slot[i], guess[i]
        x = UltLabel(id=_id(v, t, slot), video=v.id, t=t, slot=slot, guess=g, conf=round(c, 4), reader=reader_id)
        if x.id not in have:  # 이미 승인한 라벨을 덮어쓰지 않는다
            rows.append((x.id, x, v.id, pack(seen.crop[i])))
    store.docs.put_many(UltLabel.KIND, rows)
    return len(rows)


def choose(looks: np.ndarray, guess: list[tuple[Reading | None, float]], count: Counter, k: int, near: np.ndarray) -> list[int]:
    """확신이 낮은 것과 드문 값부터 고르고, 이미 고른 것과 똑같이 생긴 것은 뒤로 미룬다."""
    count, out = Counter(count), []
    unsure = 1 - np.array([c for _, c in guess])
    close = (looks @ near.T).max(axis=1) if len(near) else np.zeros(len(looks))
    left = np.ones(len(looks), bool)
    while left.any() and len(out) < k:
        rare = np.array([1 / (1 + count[g]) for g, _ in guess])
        i = int(np.where(left, unsure + rare - np.clip((close - 0.95) / 0.05, 0, 1), -9).argmax())
        out.append(i)
        left[i] = False
        count[guess[i][0]] += 1
        close = np.maximum(close, looks @ looks[i])
    return out


def _keep_heroes(store: Store, v: VideoItem, seen: _Seen) -> int:
    """비슷한 초상화끼리 묶고, 묶음마다 서로 다르게 생긴 몇 장만 남긴다."""
    if not seen.crop:
        return 0
    old = labels.load(store, HeroLabel)
    desc: dict[str, list[np.ndarray]] = defaultdict(list)
    done: Counter = Counter()
    for x in old:
        desc[x.group].append(describe(unpack(store.docs.blob(HeroLabel.KIND, x.id))))
        done[x.group] += x.status is not ReviewStatus.PENDING
    new: dict[str, list[int]] = defaultdict(list)
    d = [describe(c) for c in seen.crop]
    for i, x in enumerate(d):
        best, g = max(((float((np.stack(ys) @ x).max()), g) for g, ys in desc.items()), default=(0.0, ""))
        # 기준 그림이 없는 영웅이 닮은 영웅의 묶음에 섞이면 물어보지 않고 지나치게 된다
        if best < (portrait.SURE if seen.strange[i] else SAME):
            g = _id(v, seen.t[i], seen.slot[i])
        if len(desc[g]) < 24:  # 묶음마다 견줄 본보기는 이만큼이면 넉넉하다
            desc[g].append(x)
        new[g].append(i)
    count, have, rows = Counter(x.group for x in old), {x.id for x in old}, []
    for g, idx in new.items():
        # 이미 사람이 고른 묶음에는 더 보태지 않는다. 같은 것을 또 묻지 않기 위해서다
        room = 0 if done[g] else KEEP - count[g]
        if room <= 0:
            continue
        for k in different(np.stack([d[i] for i in idx]), room):
            i = idx[k]
            x = HeroLabel(id=_id(v, seen.t[i], seen.slot[i]), video=v.id, t=seen.t[i], slot=seen.slot[i], group=g)
            if x.id not in have:
                rows.append((x.id, x, v.id, pack(seen.crop[i])))
    store.docs.put_many(HeroLabel.KIND, rows)
    return len(rows)


def suggest(desc: np.ndarray, known: list[tuple[str, np.ndarray]]) -> str | None:
    """같다고 하기에는 모자라지만 가장 닮은 영웅."""
    best, hero = max(((float((d @ desc).max()), h) for h, d in known), default=(0.0, None))
    return hero if best >= SAME - MARGIN else None

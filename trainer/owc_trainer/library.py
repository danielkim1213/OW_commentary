"""영상과 자막을 목록에 넣고, 화면을 분석하고, 선수 이름을 고치는 일. 화면(UI) 없이 돌아가며 모두 다른 스레드에서 불러도 된다."""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
from owc_core.analyze import Cancelled, FitSpan, HudNotFound, Progress, Readers, analyze
from owc_core.barlag import BarLag
from owc_core.hud.layout import HudFit, load_profile
from owc_core.hud.numbers import ChargeNumbers, HealthNumbers
from owc_core.hud.portrait import HeroMatcher
from owc_core.hud.ult import UltReader
from owc_core.package import ROLE_LABEL
from owc_core.paths import sub
from owc_core.schema import TEAM_SIZE, AnalysisResult, ReviewStatus, Roster, Side
from owc_core.video import MIN_HEIGHT, FrameGrabber, VideoError, probe
from pydantic import BaseModel, Field

from . import parts
from .store import Store, VideoItem

log = logging.getLogger("owc")

VIDEO_EXT = frozenset((".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv"))
SUBTITLE_EXT = frozenset((".srt", ".vtt", ".ass", ".smi"))
SETUP = "hud_fit"
THUMB_W = 256
ALIKE, CLEAR = 0.75, 0.05
"""자막 이름이 이만큼 비슷하고, 두 번째로 비슷한 영상과 이만큼 차이 날 때만 자동으로 붙인다."""

_saving = threading.Lock()
"""분석 결과 파일을 읽고 고쳐 쓰는 동안 다른 스레드가 끼어들지 못하게 한다."""


class NameFix(BaseModel):
    """한 경기의 이름을 고친 기록. 프로그램이 읽은 이름도 남겨 두어, 다시 분석해도 사용자가 고친 칸만 지킨다."""

    read: Roster
    fixed: Roster


class Setup(BaseModel):
    """영상 하나에 사용자가 정해 준 것. 다시 분석해도 그대로 쓴다."""

    video: str
    spans: list[FitSpan] = Field(default_factory=list)
    """직접 맞춘 HUD 틀. 비어 있으면 자동으로 찾는다."""
    names: list[NameFix] = Field(default_factory=list)
    hud_missing: bool = False
    """마지막 분석에서 HUD를 찾지 못했는가."""


def setup_of(store: Store, id: str) -> Setup:
    return store.docs.get(SETUP, id, Setup) or Setup(video=id)


def save_setup(store: Store, s: Setup) -> None:
    store.docs.put(SETUP, s.video, s, video=s.video)


# ---------------------------------------------------------------- 넣기


@dataclass
class Added:
    """한 번에 넣은 결과."""

    new: list[VideoItem] = field(default_factory=list)
    again: list[VideoItem] = field(default_factory=list)
    """이미 목록에 있던 영상."""
    found: list[VideoItem] = field(default_factory=list)
    """파일이 없어졌다가 이번에 다시 이어진 영상."""
    attached: int = 0
    loose: list[Path] = field(default_factory=list)
    """어느 영상의 것인지 모르는 자막."""
    failed: list[tuple[str, str]] = field(default_factory=list)
    """(파일 이름, 넣지 못한 이유)"""


def add_files(store: Store, paths: Iterable[Path], say: Progress | None = None, cancel: threading.Event | None = None) -> Added:
    """영상은 목록에 넣고 자막은 이름이 맞는 영상에 붙인다. 파일은 복사하거나 옮기지 않는다."""
    out, files = Added(), list(_files(paths))
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXT]
    subs = [p for p in files if p.suffix.lower() in SUBTITLE_EXT]
    out.failed += [(p.name, "영상이나 자막 파일이 아닙니다") for p in files if p.suffix.lower() not in VIDEO_EXT | SUBTITLE_EXT]
    touched: dict[str, VideoItem] = {}
    for i, p in enumerate(videos):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if say:
            say(i / len(videos), p.name)
        try:
            info = probe(p)
        except (VideoError, OSError) as e:
            out.failed.append((p.name, reason(e)))
            continue
        old = store.video(info.fingerprint)
        if old is None:
            v = VideoItem(id=info.fingerprint, info=info, title=p.stem, season=store.setting("season") or None)
            store.save_video(v)
            out.new.append(v)
        elif not old.path.is_file():
            v = relink(store, old.id, p)
            out.found.append(v)
        else:
            v = old
            if v.id not in touched:
                out.again.append(v)
        touched[v.id] = v
        subs += [s for s in _beside(p) if s not in subs]
    everyone = store.videos()
    for s in subs:
        # 방금 함께 넣은 영상부터 찾고, 없으면 전체에서 찾는다
        v = _same_name(s, list(touched.values())) or _same_name(s, everyone) or match_subtitle(s, list(touched.values())) or match_subtitle(s, everyone)
        if v is None:
            out.loose.append(s)
        else:
            out.attached += attach(store, v.id, [s])
    return out


def _files(paths: Iterable[Path]) -> Iterable[Path]:
    """폴더를 넣으면 그 안의 영상과 자막만 꺼낸다."""
    for p in dict.fromkeys(Path(x) for x in paths):
        if p.is_dir():
            yield from (f for f in sorted(p.iterdir()) if f.is_file() and f.suffix.lower() in VIDEO_EXT | SUBTITLE_EXT)
        else:
            yield p


def _beside(video: Path) -> list[Path]:
    """영상과 같은 폴더에 있는, 이름이 똑같은 자막."""
    name = _plain(video.stem)
    return [f for f in sorted(video.parent.iterdir()) if f.suffix.lower() in SUBTITLE_EXT and _plain(f.stem) == name]


def attach(store: Store, id: str, subs: Iterable[Path]) -> int:
    """자막을 붙이고 새로 붙은 수를 돌려준다."""
    v = store.video(id)
    have = {s.casefold() for s in v.subtitles}
    new = [str(s) for s in subs if str(s).casefold() not in have]
    if new:
        store.save_video(v.model_copy(update={"subtitles": v.subtitles + new}))
    return len(new)


def relink(store: Store, id: str, path: Path) -> VideoItem:
    """없어진 영상 파일을 다시 잇는다. 앞뒤 내용과 크기로 같은 영상인지 확인한다."""
    info, v = probe(path), store.video(id)
    if info.fingerprint != id:
        raise VideoError(f"다른 영상입니다: {info.name}. 목록에 넣었던 것과 같은 파일을 골라 주세요")
    v = v.model_copy(update={"info": info})
    store.save_video(v)
    with _saving:
        r = store.analysis(id)
        if r is not None:
            store.save_analysis(id, r.model_copy(update={"video": info}))
    return v


def reason(e: Exception) -> str:
    """화면에 보여줄 이유. ffmpeg가 붙인 영어 설명은 뗀다."""
    if isinstance(e, VideoError):
        return re.sub(r" \(\[?Errno.*", "", str(e), flags=re.S)
    if isinstance(e, PermissionError):
        return "다른 프로그램이 쓰고 있거나 열 권한이 없는 파일입니다"
    return "파일을 읽을 수 없습니다"


# ---------------------------------------------------------------- 자막 짝 찾기

_LANGUAGE = re.compile(
    r"(?:[\s._\-\[(]+(?:ko(?:-kr)?|kr|kor|korean|en(?:-us)?|eng|english|auto|cc|subs?|subtitles?)|[\s._\-\[(]*(?:한국어|한글|영어|자막|자동))[\])]*$"
)


def _plain(name: str) -> str:
    """파일 이름에서 언어 표시와 기호를 뗀 것. 맥에서 온 파일은 한글이 풀려 있어 먼저 합친다."""
    s = unicodedata.normalize("NFC", name).casefold()
    while (m := _LANGUAGE.search(s)) and m.start() > 0:
        s = s[: m.start()]
    return re.sub(r"[\W_]+", " ", s).strip()


def _alike(a: str, b: str) -> float:
    if a == b:
        return 1.0
    x, y = ({int(n) for n in re.findall(r"\d+", s)} for s in (a, b))
    if not (x <= y or y <= x):
        return 0.0  # "1편"과 "2편"처럼 숫자만 다른 이름은 다른 영상이다
    short, long = sorted((a, b), key=len)
    if len(short) >= 4 and short in long:
        return 0.9 + 0.1 * len(short) / len(long)
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _same_name(sub: Path, videos: list[VideoItem]) -> VideoItem | None:
    """이름이 똑같은 영상. 여럿이면 같은 폴더에 있는 것, 그래도 여럿이면 None. 비슷하기만 한 영상보다 먼저 찾는다."""
    name = _plain(sub.stem)
    same = [v for v in videos if name and name == _plain(Path(v.info.name).stem)]
    if len(same) > 1:
        same = [v for v in same if v.path.parent == sub.parent]
    return same[0] if len(same) == 1 else None


def match_subtitle(sub: Path, videos: list[VideoItem]) -> VideoItem | None:
    """이름으로 자막의 영상을 찾는다. 둘 이상과 비슷해 헷갈리면 None."""
    name = _plain(sub.stem)
    score = lambda v: max(_alike(name, _plain(Path(v.info.name).stem)), _alike(name, _plain(v.title)))  # noqa: E731
    order = sorted(((score(v), v) for v in videos), key=lambda x: -x[0])
    if not name or not order or order[0][0] < ALIKE:
        return None
    return order[0][1] if len(order) == 1 or order[0][0] - order[1][0] >= CLEAR else None


# ---------------------------------------------------------------- 분석


def can_analyze(v: VideoItem) -> bool:
    return min(v.info.width, v.info.height) >= MIN_HEIGHT


def _version(ult: parts.Part | None, hero: parts.Part | None) -> str | None:
    return " ".join(f"{k}:{p.id}" for k, p in (("ult", ult), ("hero", hero)) if p) or None


def newest_readers() -> str | None:
    """지금 쓸 인식기의 이름. 분석 결과의 model_version과 다르면 다시 분석해 볼 만하다."""
    return _version(*(next(iter(parts.list_parts(k)), None) for k in ("ult_reader", "hero_refs")))


def open_readers() -> tuple[Readers, list[str]]:
    """보관함에서 가장 최근의 인식기를 연다. 열리지 않으면 빼고, 그 사실을 알린다."""
    out, used, notes = Readers(), {}, []
    for role, name, load in (
        ("ult_reader", "ult", UltReader), ("hero_refs", "heroes", HeroMatcher.load),
        ("health_number", "health", HealthNumbers), ("charge_number", "charge", ChargeNumbers), ("bar_lag", "lag", BarLag.load),
    ):
        part = next(iter(parts.list_parts(role)), None)
        if part is None:
            continue
        try:
            setattr(out, name, load(part.path))
            used[role] = part
        except Exception:  # noqa: BLE001 - 인식기 하나가 깨져도 나머지 분석은 할 수 있다
            log.exception("인식기를 열지 못함: %s", part.path)
            notes.append(f"'{ROLE_LABEL[role]}' 파일이 깨져 빼고 읽었습니다. 화면 인식에서 다시 만들어 주세요")
    out.version = _version(used.get("ult_reader"), used.get("hero_refs"))
    return out, notes


def run_analysis(store: Store, id: str, say: Progress | None = None, cancel: threading.Event | None = None) -> AnalysisResult:
    """영상을 분석해 저장한다. 직접 맞춘 틀이 있으면 그것을 쓰고, 고친 이름은 지킨다."""
    v = store.video(id)
    readers, notes = open_readers()
    try:
        r = analyze(v.path, readers, fits=setup_of(store, id).spans or None, progress=say, cancel=cancel)
    except HudNotFound:
        save_setup(store, setup_of(store, id).model_copy(update={"hud_missing": True}))
        raise
    with _saving:
        s = setup_of(store, id)
        rosters, names = keep_names(r.rosters, s.names)
        r = r.model_copy(update={"rosters": rosters, "notes": notes + r.notes})
        store.save_analysis(id, r)
        save_setup(store, s.model_copy(update={"names": names, "hud_missing": False}))
    return r


# ---------------------------------------------------------------- 선수 이름


def keep_names(rosters: list[Roster], fixes: list[NameFix]) -> tuple[list[Roster], list[NameFix]]:
    """새로 읽은 이름에 예전에 고친 것을 옮긴다. 경기의 순서는 바뀔 수 있어 시간이 가장 많이 겹치는 경기를 찾는다."""
    out, kept, used = [], [], []
    for r in rosters:
        lap = lambda f: min(f.read.end, r.end) - max(f.read.start, r.start)  # noqa: B023, E731
        f = max(fixes, key=lap, default=None)
        if f is None or lap(f) < 0.5 * min(f.read.end - f.read.start, r.end - r.start):
            out.append(r)
            continue
        pick = lambda old, mine, now: mine if mine != old else now  # noqa: E731
        fixed = r.model_copy(update={
            "names": [pick(*x) for x in zip(f.read.names, f.fixed.names, r.names)],
            "team_left": pick(f.read.team_left, f.fixed.team_left, r.team_left),
            "team_right": pick(f.read.team_right, f.fixed.team_right, r.team_right),
        })
        out.append(fixed)
        kept.append(NameFix(read=r, fixed=fixed))
        used.append(f)
    # 이번 분석에서 찾지 못한 경기의 것도 남긴다. 틀을 다시 맞춰 그 경기를 찾으면 되살아난다
    return out, kept + [f for f in fixes if not any(f is u for u in used)]


def rename(store: Store, id: str, index: int, names: list[str | None], left: str | None, right: str | None) -> None:
    """index번째 경기의 이름을 바꿔 저장한다."""
    with _saving:
        r, s = store.analysis(id), setup_of(store, id)
        now = r.rosters[index]
        new = now.model_copy(update={"names": names, "team_left": left, "team_right": right})
        old = next((f for f in s.names if f.fixed.start == now.start and f.fixed.end == now.end), None)
        fix = NameFix(read=old.read if old else now, fixed=new)
        save_setup(store, s.model_copy(update={"names": [f for f in s.names if f is not old] + [fix]}))
        store.save_analysis(id, r.model_copy(update={"rosters": [*r.rosters[:index], new, *r.rosters[index + 1 :]]}))


def read_names(store: Store, id: str, roster: Roster) -> Roster:
    """고치기 전에 프로그램이 읽은 이름."""
    return next((f.read for f in setup_of(store, id).names if f.fixed.start == roster.start and f.fixed.end == roster.end), roster)


def spans_of(r: AnalysisResult) -> list[FitSpan]:
    """분석에 쓴 HUD 틀."""
    return [FitSpan.model_validate(x) for x in (r.hud_fit or {}).get("spans", [])]


def fit_at(spans: list[FitSpan], t: float) -> HudFit | None:
    return next((s.fit for s in spans if s.start <= t < s.end), spans[-1].fit if spans else None)


def put_span(spans: list[FitSpan], new: FitSpan) -> list[FitSpan]:
    """new가 차지하는 시간만 바꾸고 나머지 시간의 틀은 그대로 둔다."""
    out = [new]
    for s in spans:
        around = (s.start, min(s.end, new.start)), (max(s.start, new.end), s.end)
        out += [s.model_copy(update={"start": a, "end": b}) for a, b in around if b - a > 0.5]
    return sorted(out, key=lambda s: s.start)


def save_spans(store: Store, id: str, spans: list[FitSpan]) -> None:
    save_setup(store, setup_of(store, id).model_copy(update={"spans": spans, "hud_missing": False}))


def name_plates(v: VideoItem, r: AnalysisResult, roster: Roster) -> dict[Side, np.ndarray] | None:
    """이름을 고칠 때 보고 비교할 팀별 HUD 그림. 살아 있는 선수가 많은 평소 화면을 고른다."""
    good = [f for f in r.frames if f.hud and f.zoom == 1.0 and roster.start <= f.t < roster.end]
    if not good:
        return None
    best = max(good, key=lambda f: ((f.alive_left or 0) + (f.alive_right or 0), -abs(f.t - (roster.start + roster.end) / 2)))
    fit = fit_at(spans_of(r), best.t)
    with FrameGrabber(v.path) as g:
        frame = g.at(best.t)
    p = load_profile(fit.profile)
    y0, y1 = p.tile_y[0], p.name_y[1]
    x = {Side.LEFT: p.slot_x[0], Side.RIGHT: p.slot_x[TEAM_SIZE]}
    width = p.slot_x[TEAM_SIZE - 1] + p.slot_w - p.slot_x[0]
    return {side: fit.crop(frame, fit.group(side), (x[side], y0, width, y1 - y0), 2.0) for side in Side}


def thumbnail(v: VideoItem) -> bytes | None:
    """목록에 보여줄 작은 그림(JPEG). 한 번 만들면 비공개 자료 폴더의 cache에 남겨 두고 다시 쓴다."""
    f = sub("cache", "thumbs") / f"{v.id}.jpg"
    if f.is_file():
        return f.read_bytes()
    if not v.path.is_file():
        return None
    with FrameGrabber(v.path) as g:
        img = g.at(v.info.duration * 0.25)
    h, w = img.shape[:2]
    ok, out = cv2.imencode(".jpg", cv2.resize(img, (THUMB_W, max(round(THUMB_W * h / w), 1)), interpolation=cv2.INTER_AREA))
    if not ok:
        return None
    f.write_bytes(out.tobytes())
    return out.tobytes()


def count_examples(store: Store) -> dict[str, tuple[int, int]]:
    """영상마다 (문장 수, 승인 수)."""
    out: dict[str, tuple[int, int]] = {}
    for e in store.examples():
        n, ok = out.get(e.source_video, (0, 0))
        out[e.source_video] = n + 1, ok + (e.approval.status is ReviewStatus.APPROVED and e.trainable())
    return out

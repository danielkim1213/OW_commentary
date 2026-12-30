"""오래 걸리는 일. 모두 다른 스레드에서 돌고, 오류는 화면에 그대로 보여줄 수 있는 말로 바꿔 던진다."""

from __future__ import annotations

import re
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

from owc_core.analyze import Cancelled, HudNotFound, Progress, analyze
from owc_core.commentary.engine import Scenes, generate
from owc_core.commentary.server import LlmError
from owc_core.covers import find_covers
from owc_core.heroes import HeroTable
from owc_core.match import Match, NotOneMatch, analyze_match
from owc_core.package import MANIFEST, Package, PackageError, import_package
from owc_core.paths import sub
from owc_core.schema import AnalysisResult, CommentaryItem, SchemaError, VideoInfo
from owc_core.video import VideoError, probe

from .library import Library
from .llm import LlmManager, LlmState, explain_llm
from .models import RULES, Writer

Job = Callable[[Progress, threading.Event], object]


class UserError(RuntimeError):
    """화면에 그대로 보여줘도 되는 오류."""


def guard(job: Job) -> Job:
    def run(progress: Progress, cancel: threading.Event):
        try:
            return job(progress, cancel)
        except (Cancelled, UserError):
            raise
        except Exception as e:  # noqa: BLE001 - 어떤 오류든 쉬운 말로 바꾼다
            raise UserError(explain(e)) from e

    return run


def explain(e: Exception) -> str:
    """무엇이 잘못됐고 어떻게 하면 되는지."""
    text = str(e)
    if isinstance(e, HudNotFound):
        return (
            "영상에서 화면 위쪽의 10명 상태 표시를 찾지 못했습니다.\n"
            "게임 안 관전이나 리플레이 화면을 녹화한 영상인지, 위쪽이 잘리거나 가려지지 않았는지 확인해 주세요."
        )
    if isinstance(e, NotOneMatch):
        return f"{text}.\n한 경기를 선수마다 1인칭으로 녹화한 영상들을 한 폴더에 넣어 주세요."
    if isinstance(e, VideoError):
        if "해상도" in text:
            return f"{text}.\n더 높은 해상도로 녹화한 영상을 써 주세요."
        if "찾을 수 없습니다" in text:
            return "영상 파일을 찾을 수 없습니다. 옮기거나 이름을 바꿨다면 파일을 다시 골라 주세요."
        return "영상을 읽을 수 없습니다. 파일이 깨졌거나 지원하지 않는 형식입니다.\n다른 재생기에서 열리는지 확인하고, 안 되면 다시 녹화하거나 변환해 주세요."
    if isinstance(e, PackageError):
        return f"{text}.\n학습 프로그램이 발행한 폴더({MANIFEST}이 들어 있는 폴더)를 골라 주세요." if MANIFEST in text else text
    if isinstance(e, LlmError):
        return explain_llm(text)
    if isinstance(e, SchemaError):
        return f"{text}. 다시 분석하면 됩니다."
    if isinstance(e, (MemoryError, BrokenProcessPool)):
        return "메모리가 모자라 멈췄습니다. 다른 프로그램을 닫고 다시 해 주세요."
    if isinstance(e, OSError):
        return "파일을 읽거나 쓰지 못했습니다. 디스크 여유 공간과 폴더 권한을 확인해 주세요."
    return "예상하지 못한 문제로 멈췄습니다. 다시 해 보고, 계속되면 자료 폴더의 cache/logs/client.log를 확인해 주세요."


class Eta:
    """진행률로 남은 시간을 어림한다. 단계가 바뀌면 속도도 달라지므로 처음부터 다시 잰다."""

    SPAN = 40.0

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._step = ""
        self._points: list[tuple[float, float]] = []

    def update(self, x: float, step: str) -> float | None:
        """남은 초. 아직 알 수 없으면 None."""
        now, step = self._clock(), re.sub(r"\d+", "", step)
        if step != self._step:
            self._step, self._points = step, []
        self._points.append((now, x))
        while len(self._points) > 2 and now - self._points[1][0] > self.SPAN:
            self._points.pop(0)
        t0, x0 = self._points[0]
        if now - t0 < 2.0 or x - x0 < 0.005:
            return None
        return (now - t0) / (x - x0) * (1 - x)


def left_text(sec: float | None) -> str:
    if sec is None:
        return "남은 시간 계산 중"
    if sec < 5:
        return "곧 끝납니다"
    if sec < 60:
        return f"약 {int(sec // 10 + 1) * 10}초 남음"
    m = int(sec / 60 + 0.5)
    return f"약 {m}분 남음" if m < 60 else f"약 {m // 60}시간 {m % 60}분 남음"


# ---------------------------------------------------------------- 영상 열기와 분석


@dataclass
class Opened:
    """영상을 확인한 결과."""

    info: VideoInfo
    result: AnalysisResult | None = None
    """이미 분석한 영상이면 그 결과."""
    problem: str | None = None
    """저장된 결과가 있지만 열 수 없는 이유."""


def open_video(path: Path, library: Library) -> Job:
    def run(progress: Progress, _cancel: threading.Event) -> Opened:
        progress(0.0, "영상을 확인하는 중")
        info = probe(path)
        try:
            r = library.load(info.fingerprint)
        except SchemaError as e:
            return Opened(info, problem=str(e))
        if r:
            r.video.path, r.video.name = info.path, info.name
        return Opened(info, r)

    return run


def load_saved(fingerprint: str, library: Library) -> Job:
    """영상 파일 없이 저장된 결과만 연다."""

    def run(_progress: Progress, _cancel: threading.Event) -> AnalysisResult:
        r = library.load(fingerprint)
        if r is None:
            raise UserError("저장된 분석 결과가 없습니다. 영상 파일을 찾아 다시 분석해 주세요.")
        return r

    return run


def analyze_video(path: Path, pkg: Package | None, workers: int | None = None) -> Job:
    def run(progress: Progress, cancel: threading.Event) -> AnalysisResult:
        progress(0.0, "모델을 여는 중")
        try:
            readers = pkg.readers() if pkg else None
        except Exception as e:  # noqa: BLE001 - 깨진 인식 모델은 여러 종류의 오류를 낸다
            raise UserError(
                f"모델 패키지({pkg.version})를 열지 못했습니다. 모델 화면에서 '파일 확인'을 눌러 보고, 깨졌으면 다른 버전을 골라 주세요."
            ) from e
        r = analyze(path, readers, progress=progress, cancel=cancel, workers=workers)
        if not any(f.hud for f in r.frames):
            raise HudNotFound()
        return r

    return run


def open_views(paths: list[Path], library: Library) -> Job:
    """여러 시점의 영상들을 확인한다. 이미 합친 결과가 모두 있으면 그것을 함께 준다."""

    def run(progress: Progress, cancel: threading.Event) -> list[Opened]:
        out = []
        for i, p in enumerate(paths):
            if cancel.is_set():
                raise Cancelled()
            progress(i / len(paths), "영상을 확인하는 중")
            info = probe(p)
            try:
                r = library.load(info.fingerprint)
            except SchemaError:
                r = None
            if r:
                r.video.path, r.video.name = info.path, info.name
            out.append(Opened(info, r if r and r.povs else None))
        return out

    return run


def analyze_views(paths: list[Path], pkg: Package | None, skill_number: Path | None, workers: int | None = None) -> Job:
    """여러 시점을 한 경기로 합친다. 도중에 그만두면 읽은 데까지 남겨 두었다가 다음에 이어서 한다."""

    def run(progress: Progress, cancel: threading.Event) -> Match:
        progress(0.0, "모델을 여는 중")
        if pkg is None or skill_number is None:
            raise UserError("여러 시점을 합치려면 스킬 칸 숫자를 읽는 모델이 필요합니다. 모델 화면에서 최근 모델 패키지를 가져와 주세요.")
        try:
            readers = pkg.readers()
        except Exception as e:  # noqa: BLE001 - 깨진 인식 모델은 여러 종류의 오류를 낸다
            raise UserError(f"모델 패키지({pkg.version})를 열지 못했습니다. 모델 화면에서 '파일 확인'을 눌러 보고, 깨졌으면 다른 버전을 골라 주세요.") from e
        keep = sub("cache", "match") / pkg.version
        got = analyze_match(paths, readers, skill_number, progress=progress, cancel=cancel, workers=workers, cache=keep)
        shutil.rmtree(keep, ignore_errors=True)
        return got

    return run


# ---------------------------------------------------------------- 해설


def write_commentary(
    r: AnalysisResult, video: Path | None, table: HeroTable, writer: Writer, preset: str | None, manager: LlmManager,
    on_item: Callable[[CommentaryItem], None],
) -> Job:
    """모델을 켜고 해설을 만든 뒤 끈다. 그래픽 메모리를 게임에 돌려주려고 끝나면 바로 끈다."""

    def run(progress: Progress, cancel: threading.Event) -> list[CommentaryItem]:
        if writer.id == RULES:
            return generate(r, table, None, None, progress=progress, cancel=cancel, on_item=on_item)
        look = writer.mmproj and video and video.is_file()
        # 새겨진 자막이 보이면 모델이 그 말을 베낀다. 학습할 때와 똑같이 가린다
        covers = find_covers(video, lambda x, _: progress(0.0, f"장면에서 가릴 자막을 찾는 중 ({x:.0%})"), cancel) if look else None
        progress(0.0, "해설 모델을 켜는 중")
        scenes = None
        manager.writing = True
        try:
            llm = manager.start(writer, preset, cancel)
            if look:
                scenes = Scenes(video, covers)
            return generate(r, table, llm, scenes, progress=progress, cancel=cancel, on_item=on_item)
        finally:
            manager.writing = False
            if scenes:
                scenes.close()
            if manager.state is not LlmState.FAILED:
                manager.stop()

    return run


# ---------------------------------------------------------------- 모델 패키지


def bring_package(src: Path) -> Job:
    def run(progress: Progress, cancel: threading.Event) -> Package:
        def step(x: float, s: str) -> None:
            # 큰 모델은 복사에 몇 분이 걸린다. 여기서 멈추면 만들던 폴더는 core가 지운다
            if cancel.is_set():
                raise Cancelled()
            progress(x, s)

        return import_package(src, progress=step)

    return run


def try_model(writer: Writer, preset: str | None, manager: LlmManager) -> Job:
    """해설 모델이 이 컴퓨터에서 켜지는지 본다. 켜진 채로 두고 끄는 것은 사용자가 한다."""

    def run(progress: Progress, cancel: threading.Event) -> None:
        progress(0.0, "해설 모델을 켜는 중")
        manager.start(writer, preset, cancel)

    return run


def check_package(pkg: Package) -> Job:
    def run(progress: Progress, cancel: threading.Event) -> Package:
        def step(x: float, s: str) -> None:
            if cancel.is_set():
                raise Cancelled()
            progress(x, s)

        pkg.verify(step)
        return pkg

    return run

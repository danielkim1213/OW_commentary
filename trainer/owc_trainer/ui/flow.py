"""전체 작업이 어디까지 왔는지 세고, 다음에 할 일을 알려 준다."""

from __future__ import annotations

from dataclasses import dataclass

from owc_core.package import PackageError, list_packages
from owc_core.ui import icons, theme
from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .. import library, parts
from ..labels import HeroLabel, UltLabel
from ..speech.model import KIND as TRANSCRIPT
from ..speech.progress import GOALS
from ..store import Store


@dataclass(frozen=True)
class Step:
    """작업 단계 하나. 화면 하나와 짝이 된다."""

    page: str
    done: bool
    state: str
    """지금 상태 한마디. 예: 남은 그림 12장"""
    todo: int = 0
    """남은 일의 수. 옆 목록에 작게 보여준다."""
    hint: str = ""
    """이 단계가 다음 차례일 때 할 일."""
    to: str = ""
    """할 일이 다른 화면에 있을 때 그 화면."""
    first: bool = False
    """앞 단계가 남아 있어도 먼저 하면 좋은 짧은 일."""

    @property
    def target(self) -> str:
        return self.to or self.page


@dataclass(frozen=True)
class Flow:
    steps: tuple[Step, ...]

    @property
    def next(self) -> Step | None:
        left = [s for s in self.steps if not s.done]
        return next((s for s in left if s.first), left[0] if left else None)

    def of(self, page: str) -> Step | None:
        return next((s for s in self.steps if s.page == page), None)


def gather(store: Store) -> Flow:
    """저장소와 결과물 폴더를 세어 본다. 디스크를 읽으므로 다른 스레드에서 부른다."""
    videos = store.videos()
    able = [v for v in videos if library.can_analyze(v)]
    analyzed = sum(store.analysis_path(v.id).is_file() for v in able)
    left = ok = 0
    made, stale = {}, []
    for kind, role, name in ((UltLabel.KIND, "ult_reader", "궁극기 % 인식"), (HeroLabel.KIND, "hero_refs", "영웅 기준 이미지")):
        n = store.docs.tally(kind)
        left, ok = left + n.get("pending", 0), ok + n.get("approved", 0)
        made[role] = next(iter(parts.list_parts(role)), None)
        if n.get("approved") and (made[role] is None or store.docs.newest(kind) > made[role].created_at):
            stale.append(name)
    written = store.docs.filled(TRANSCRIPT, "/draft", "lines")
    drafts = sum(v.id in written for v in videos)
    # 받아쓰기만 하고 문장을 만들지 않으면 해설 검수가 비어 있다
    sent = store.docs.videos_with("example")
    unmade = sum(v.id in written and v.id not in sent for v in videos)
    sentences = store.docs.tally("example")
    good, waiting = sentences.get("approved", 0), sentences.get("pending", 0)
    models = parts.list_parts("llm")
    trained = len(models)
    try:
        published = list_packages()[0]
    except (PackageError, OSError):
        published = []
    packages = len(published)
    last = max((p.manifest.created_at for p in published), default="")
    fresh = [x for x in (*made.values(), *models[:1]) if x and x.created_at > last] if packages else []
    n, (trial, goal) = len(videos), GOALS
    # 검증용으로 떼어 두는 몫이 있어 학습에 쓴 수는 승인한 수보다 적다
    main = any(m.llm and m.llm.examples >= goal * 0.7 for m in models)
    seen_ok = ok > 0 and not left and not stale
    if waiting:
        aim = trial if good < trial else goal
        review = f"{aim - good:,}건을 더 승인하면 {'시험 학습' if aim == trial else '본 학습'}을 할 수 있습니다" if good < goal else ""
        where = ""
    elif drafts:
        review, where = "검수할 문장이 없습니다. 받아쓰기에서 문장을 만들거나 영상을 더 넣으세요", "받아쓰기"
    else:
        review, where = "검수할 문장이 없습니다. 먼저 받아쓰기를 하세요", "받아쓰기"
    if good >= goal and trained and not main:
        learn = f"승인 {goal:,}건을 채웠습니다. 본 학습을 하세요"
    else:
        learn = f"승인 {trial:,}건을 넘었습니다. 시험 학습을 해 보세요" if trial <= good < goal else "해설 모델을 학습하세요"
    return Flow((
        Step("영상", bool(n) and analyzed == len(able), f"분석 {analyzed} / {len(able)}개" if n else "아직 없음", len(able) - analyzed,
             "분석하지 않은 영상을 분석하세요" if n else "영상을 넣으세요"),
        Step("화면 인식", seen_ok, f"남은 그림 {left:,}장" if left else f"승인 {ok:,}장" if ok else "그림 모으기 전", left,
             "읽은 값이 맞는지 확인하세요" if left else f"승인한 그림을 아직 쓰지 않았습니다. {', '.join(stale)}을 새로 만드세요" if stale else "그림을 모으세요"),
        Step("받아쓰기", bool(n) and drafts == n and not unmade,
             f"문장 만들기 남음 {unmade}개" if unmade else f"{drafts} / {n}개" if n else "아직 없음", n - drafts + unmade,
             "받아쓰기 화면에서 '문장 만들기'를 누르세요" if unmade else "말을 글로 옮기고 틀린 곳을 고치세요"),
        Step("해설 검수", good >= goal or (good >= trial and not trained), f"승인 {good:,} / {goal:,}건", waiting,
             review, where),
        Step("학습", trained > 0 and (main or good < goal), f"학습한 모델 {trained}개" if trained else "아직 없음", 0, learn),
        Step("비교와 발행", packages > 0 and not fresh, f"발행 {packages}개" if packages else "아직 없음", 0,
             "마지막 발행 뒤에 새로 만든 것이 있습니다. 다시 발행하세요" if fresh else "모델을 묶어 발행하세요", first=bool(fresh) and seen_ok),
    ))


class FlowStrip(QWidget):
    """여섯 단계를 한 줄로 보여준다. 누르면 그 화면으로 간다."""

    picked = Signal(str)
    TALL = 58

    def __init__(self) -> None:
        super().__init__()
        self.flow: Flow | None = None
        self._hover = -1
        self.setFixedHeight(self.TALL)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("작업 순서")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(700, self.TALL)

    def show_flow(self, flow: Flow) -> None:
        if flow != self.flow:
            self.flow = flow
            now = flow.next
            self.setAccessibleDescription(", ".join(f"{s.page} {s.state}" for s in flow.steps) + (f". 다음 할 일: {now.page}" if now else ""))
            self.update()

    def _at(self, x: float) -> int:
        n = len(self.flow.steps) if self.flow else 0
        return min(int(x / max(self.width() / n, 1)), n - 1) if n and 0 <= x < self.width() else -1

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        i = self._at(e.position().x())
        if i != self._hover:
            self._hover = i
            if i >= 0:
                s = self.flow.steps[i]
                self.setToolTip(f"{s.page}: {s.state}" + ("" if s.done else f"\n{s.hint}"))
            self.update()

    def leaveEvent(self, e) -> None:  # noqa: N802
        self._hover = -1
        self.update()
        super().leaveEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        i = self._at(e.position().x())
        if i >= 0 and self.rect().contains(e.position().toPoint()):
            self.picked.emit(self.flow.steps[i].page)

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.FontChange:
            self.update()
        return super().event(e)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.setBrush(QColor(theme.PANEL))
        p.drawRoundedRect(box, 10, 10)
        if self.flow is None:
            return
        now, n = self.flow.next, len(self.flow.steps)
        w, mid = self.width() / n, self.height() / 2
        A = Qt.AlignmentFlag
        for i, s in enumerate(self.flow.steps):
            x, on = i * w, s is now
            cell = QRectF(x + 4, 4, w - 8, self.height() - 8)
            if on or i == self._hover:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.ACCENT_SOFT if on else theme.HOVER))
                p.drawRoundedRect(cell, 7, 7)
            dot = QRectF(cell.left() + 9, mid - 10, 20, 20)
            p.setPen(Qt.PenStyle.NoPen)
            if s.done:
                p.setBrush(QColor(theme.GOOD_SOFT))
                p.drawEllipse(dot)
                icons.draw(p, "check", dot.adjusted(4, 4, -4, -4), "GOOD", 3)
            else:
                p.setBrush(QColor(theme.ACCENT if on else theme.RAISED))
                p.drawEllipse(dot)
                p.setFont(theme.font(11, 700))
                p.setPen(QColor(theme.ON_ACCENT if on else theme.MUTED))
                p.drawText(dot, int(A.AlignCenter), str(i + 1))
            left = dot.right() + 9
            room = cell.right() - left - 4
            for y, text, f, color in (
                (mid - 18, s.page, theme.font(13, 700 if on else 500), theme.ACCENT if on else theme.TEXT), (mid, s.state, theme.font(11), theme.MUTED),
            ):
                p.setFont(f)
                p.setPen(QColor(color))
                p.drawText(QRectF(left, y, room, 18), int(A.AlignVCenter | A.AlignLeft), QFontMetricsF(f).elidedText(text, Qt.TextElideMode.ElideRight, room))

"""첫 화면. 영상을 열고 분석하며, 최근 영상을 다시 연다."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from owc_core.match import Match, videos_in
from owc_core.schema import AnalysisResult
from owc_core.ui import theme
from owc_core.ui.icons import wear
from owc_core.ui.player import format_time
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QMenu, QProgressBar, QStackedWidget, QVBoxLayout, QWidget

from ..describe import pretty
from ..jobs import Eta, Opened, analyze_video, analyze_views, left_text, load_saved, open_video, open_views
from ..library import Entry, Library
from ..models import METRIC_LABEL, Models, few_heroes, holds
from ..thumbs import Thumbs
from .cards import GAP, CardRow, Cards
from .common import Elided, Glyph, ask, button, label, panel, run

VIDEOS = "영상 파일 (*.mp4 *.mkv *.mov *.webm *.avi *.ts *.m4v *.flv *.wmv);;모든 파일 (*)"
HERO = 168
"""위쪽 묶음의 높이."""


class DropZone(QFrame):
    """영상을 끌어다 놓는 자리. 실제로 놓는 일은 창 전체에서 받는다."""

    clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hot = False

    def show_hot(self, on: bool) -> None:
        """영상을 창 위로 끌고 왔을 때 여기에 놓으면 된다고 알려 준다."""
        if on != self._hot:
            self._hot = on
            self.update()

    def enterEvent(self, e) -> None:  # noqa: N802
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(theme.POV if self._hot else theme.MUTED if self.underMouse() else theme.FAINT), 2 if self._hot else 1.4)
        pen.setDashPattern([5, 4])
        p.setPen(pen)
        p.setBrush(QColor(theme.PANEL))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), 14, 14)


class HomePage(QWidget):
    opened = Signal(object, object, bool)
    """(결과, 영상 경로 또는 None, 방금 분석했는가)"""
    message = Signal(str)
    models_wanted = Signal()
    changed = Signal()
    """분석을 시작했거나 끝났다."""

    def __init__(self, library: Library, models: Models):
        super().__init__()
        self.library, self.models = library, models
        self.opening = None
        self.analysis = None
        self.progress = 0.0
        self._videos: list[Path] = []
        self._eta = Eta()
        self.thumbs = Thumbs(self)
        self.thumbs.ready.connect(lambda _fp: self.recent.viewport().update())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._drop_zone())
        self.stack.addWidget(self._working())
        self.stack.addWidget(self._failed())
        self.stack.setFixedHeight(HERO)
        self.recent = Cards(self._picture)
        self.recent.setAccessibleName("최근 영상")
        self.recent.itemClicked.connect(lambda it: self.open_entry(self.recent.key(it)))
        self.recent.itemActivated.connect(lambda it: self.open_entry(self.recent.key(it)))
        self.recent.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.recent.customContextMenuRequested.connect(self._menu)
        self.count = label("", "pill")

        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(self.stack, 1)
        top.addWidget(self._model_card())
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label("최근 영상", "title"))
        head.addWidget(self.count)
        head.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 8, 20, 4)
        lay.setSpacing(12)
        lay.addLayout(top)
        lay.addSpacing(6)
        lay.addLayout(head)
        lay.addWidget(self._nothing(), 1)
        grid = QHBoxLayout()
        grid.setContentsMargins(0, 0, -GAP, 0)  # 마지막 카드의 오른쪽 끝이 위 묶음과 맞게 한다
        grid.addWidget(self.recent)
        lay.addLayout(grid, 1)
        self.refresh()
        self.scan = run(self, lambda _p, _c: library.scan(), done=self._found, failed=lambda _why: self._found([]))

    # ------------------------------------------------------------ 모양

    def _drop_zone(self) -> QWidget:
        w = self.drop = DropZone()
        w.clicked.connect(self.pick)
        lay = QHBoxLayout(w)
        lay.setContentsMargins(28, 16, 28, 16)
        lay.setSpacing(20)
        words = QVBoxLayout()
        words.setSpacing(5)
        self.pick_button = button("영상 고르기…", "primary", icon="folder-open")
        self.pick_button.clicked.connect(self.pick)
        words.addStretch(1)
        words.addWidget(label("녹화 영상을 여기에 끌어다 놓으세요", "big", wrap=True))
        words.addWidget(label("한 경기를 선수마다 녹화한 영상들은 폴더째 놓으면 저절로 하나로 합칩니다. 세로 720 이상이어야 합니다.", "muted", wrap=True))
        words.addSpacing(8)
        self.folder_button = button("여러 시점 폴더…", "quiet")
        self.folder_button.clicked.connect(self.pick_folder)
        picks = QHBoxLayout()
        picks.setSpacing(8)
        picks.addWidget(self.pick_button)
        picks.addWidget(self.folder_button)
        picks.addStretch(1)
        words.addLayout(picks)
        words.addStretch(1)
        lay.addWidget(Glyph("clapperboard", 72))
        lay.addLayout(words, 1)
        return w

    def _working(self) -> QWidget:
        w = panel()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 18, 24, 16)
        lay.setSpacing(6)
        self.name = Elided(role="title")
        self.part = label("0%", "big")
        self.step = label(role="muted")
        self.left = label(role="muted")
        self.bar = QProgressBar(maximum=1000, textVisible=False)
        self.bar.setAccessibleName("분석 진행률")
        self.about = label(role="small", wrap=True)
        self.cancel_button = button("그만두기")
        self.cancel_button.clicked.connect(self.cancel)
        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(self.name, 1)
        top.addWidget(self.part)
        row = QHBoxLayout()
        row.addWidget(self.step)
        row.addStretch(1)
        row.addWidget(self.left)
        low = QHBoxLayout()
        low.addWidget(self.about, 1)
        low.addWidget(self.cancel_button)
        lay.addLayout(top)
        lay.addStretch(1)
        lay.addWidget(self.bar)
        lay.addLayout(row)
        lay.addStretch(1)
        lay.addLayout(low)
        return w

    def _failed(self) -> QWidget:
        w = panel()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(24, 18, 24, 16)
        lay.setSpacing(18)
        self.bad_name = Elided(role="title")
        self.why = label(wrap=True)
        self.why.setAlignment(Qt.AlignmentFlag.AlignTop)
        retry, shut = button("다시 해 보기", icon="rotate-cw"), button("닫기", "quiet")
        retry.clicked.connect(lambda: self.open_paths(self._videos))
        shut.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        row = QHBoxLayout()
        row.addWidget(retry)
        row.addWidget(shut)
        row.addStretch(1)
        words = QVBoxLayout()
        words.setSpacing(6)
        words.addWidget(self.bad_name)
        words.addWidget(self.why, 1)
        words.addLayout(row)
        lay.addWidget(Glyph("circle-alert", 48, "BAD", "BAD_SOFT"), 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(words, 1)
        return w

    def _model_card(self) -> QWidget:
        w = panel()
        w.setFixedSize(300, HERO)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(18, 14, 12, 10)
        lay.setSpacing(8)
        self.model_glyph = Glyph("package-check", 38, "GOOD", "GOOD_SOFT")
        self.model_name = Elided(role="title")
        self.model_about = label(role="small", wrap=True)
        self.model_about.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.model_button = button("모델 화면 열기", "quiet", icon="chevron-right", last=True)
        self.model_button.clicked.connect(self.models_wanted)
        words = QVBoxLayout()
        words.setSpacing(0)
        words.addWidget(label("지금 쓰는 모델", "small"))
        words.addWidget(self.model_name)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(self.model_glyph)
        head.addLayout(words, 1)
        lay.addLayout(head)
        lay.addWidget(self.model_about, 1)
        lay.addWidget(self.model_button, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignAbsolute)
        return w

    def _nothing(self) -> QWidget:
        self.nothing = w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(6)
        title = label("아직 연 영상이 없습니다", "title")
        about = label("영상을 한 번 분석하면 여기에 모이고, 다음부터는 바로 열립니다.", "muted", wrap=True)
        lay.addStretch(2)
        lay.addWidget(Glyph("film", 56, "MUTED", "LINE"), 0, Qt.AlignmentFlag.AlignCenter)
        lay.addSpacing(8)
        for x in (title, about):
            x.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(x)
        lay.addStretch(3)
        return w

    # ------------------------------------------------------------ 내용

    def refresh(self) -> None:
        """목록이나 모델이 바뀐 뒤에 부른다."""
        rows = [(e.fingerprint, self._row(e)) for e in self.library.recent()]
        self.recent.fill(rows)
        for i, e in enumerate(self.library.recent()):
            self.recent.item(i).setToolTip(f"{e.name}\n{rows[i][1].meta}")
        self.recent.setVisible(bool(rows))
        self.nothing.setVisible(not rows)
        self.count.setText(str(len(rows)))
        self.count.setVisible(bool(rows))
        m = self.models
        look = "package-check", "GOOD", "GOOD_SOFT"
        if p := m.current:
            lack = holds(p)[1]
            lines = ["해설 모델이 없어 규칙 해설만 됩니다"] if lack == ["해설 모델"] else [f"없는 것: {', '.join(lack)}"] if lack else []
            if m.newer:
                lines.append(f"더 새로운 {m.newer.version}이 있습니다")
            if few_heroes(p, m):
                lines.append(f"영웅 {p.manifest.metrics['hero_count']:.0f}명만 알아봅니다")
            lines += [f"{METRIC_LABEL[k]} {v:.1%}" for k, v in p.manifest.metrics.items() if k in METRIC_LABEL][: max(2 - len(lines), 0)]
            if "영웅" in lack or m.newer:
                look = "circle-alert", "WARN", "WARN_SOFT"
            name, about = p.version, "\n".join(lines or [f"{p.manifest.created_at[:10]} 발행"])
        elif m.lost:
            name, about = f"{m.lost} (쓸 수 없음)", f"{m.bad.get(m.lost, '패키지 폴더가 없어졌습니다')}. 다른 버전을 골라 주세요."
            look = "circle-alert", "BAD", "BAD_SOFT"
        else:
            name, about = "아직 없음", "없어도 이름, 체력, 생존, 시점은 읽습니다. 영웅과 궁극기는 모름으로 둡니다."
            look = "package", "MUTED", "RAISED"
        self.model_glyph.show_icon(*look)
        self.model_name.setText(name)
        self.model_about.setText(about)

    def _picture(self, fingerprint: str) -> QPixmap | None:
        e = self.library.get(fingerprint)
        return self.thumbs.get(e) if e else None

    def _row(self, e: Entry) -> CardRow:
        bits, day, badges = [format_time(e.duration)], "", []
        done = self.library.analyzed(e)
        if done:
            try:
                when = datetime.fromisoformat(e.analyzed_at)
                day = f"{when.month}월 {when.day}일"
            except ValueError:
                day = ""  # 날짜 하나가 깨졌다고 첫 화면이 안 열리면 안 된다
            bits += [f"{day} 분석".strip(), f"모델 {e.model_version}" if e.model_version else "모델 없이 분석"]
            bits.append(f"해설 {e.commentary}개" if e.commentary else "해설 없음")
            badges.append(("분석됨", "GOOD"))
            badges.append((bits[-1], "TEXT" if e.commentary else "MUTED"))
        else:
            bits.append("아직 분석하지 않음")
            badges.append(("분석 전", "MUTED"))
        now = self.models.current
        tag, tone = "", "MUTED"
        if e.missing:
            tag, tone = "영상 파일 없음", "WARN"
            badges = [(tag, tone), *badges[1:]]
        elif done and now and now.version != e.model_version:
            tag = "다른 모델로 분석됨"
            bits.append(tag)
        return CardRow(pretty(e.name), " · ".join(bits), tag, tone, format_time(e.duration), day, tuple(badges))

    def _found(self, entries: list[Entry]) -> None:
        self.scan = None
        self.library.add(entries)
        if entries:
            self.refresh()

    def _menu(self, at: QPoint) -> None:
        key = self.recent.key(self.recent.itemAt(at)) if self.recent.itemAt(at) else None
        e = self.library.get(key) if key else None
        if e is None:
            return
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def add(icon: str, text: str, fn) -> QAction:
            return wear(m.addAction(text, fn), icon, size=16)

        add("play", "열기", lambda: self.open_entry(e.fingerprint))
        add("refresh-cw", "다시 분석", lambda: self.analyze(Path(e.path))).setEnabled(not e.missing and self.analysis is None)
        m.addSeparator()
        add("trash-2", "목록에서 지우기…", lambda: self.forget(e))
        m.popup(self.recent.viewport().mapToGlobal(at))

    def forget(self, e: Entry) -> None:
        if ask(self, "목록에서 지우기", f"{e.name}의 분석 결과와 해설을 지울까요?\n영상 파일은 그대로 둡니다.", "지우기", danger=True):
            self.library.forget(e.fingerprint)
            self.thumbs.forget(e.fingerprint)
            self.refresh()

    # ------------------------------------------------------------ 열기

    def pick(self) -> None:
        s = self.models.settings
        got, _ = QFileDialog.getOpenFileNames(self, "영상 고르기", s.folder("video"), VIDEOS)
        if got:
            self.open_paths([Path(x) for x in got])

    def pick_folder(self) -> None:
        got = QFileDialog.getExistingDirectory(self, "한 경기의 여러 시점이 든 폴더 고르기", self.models.settings.folder("video"))
        if got and (found := videos_in(Path(got))):
            self.open_paths(found)
        elif got:
            self.message.emit(f"{Path(got).name} 폴더에 영상이 없습니다")

    def open_paths(self, paths: list[Path]) -> None:
        """하나면 그 영상을 열고, 여럿이면 한 경기의 여러 시점으로 보고 합친다."""
        if len(paths) == 1:
            self.open_path(paths[0])
        elif paths and not self.opening:
            self.models.settings.remember("video", paths[0].parent)
            self.message.emit(f"영상 {len(paths)}개를 확인하는 중")
            self.opening = run(
                self, open_views(paths, self.library), done=lambda got: self._views_ready(paths, got), failed=lambda why: self._fail(paths[0], why, paths),
            )

    def _views_ready(self, paths: list[Path], got: list[Opened]) -> None:
        self.opening = None
        done = [x.result for x in got if x.result]
        # 다른 경기거나 겹쳐서 빠지는 영상이 있을 수 있다. 결과에 적힌 시점의 수만큼 있으면 이미 합친 것이다
        if done and len(done) >= max(2, *(r.povs for r in done)):
            for x in got:
                if x.result:
                    self.library.touch(x.info)
            self._show(done[0], Path(done[0].video.path))
        else:
            self.join(paths)

    def open_path(self, path: Path) -> None:
        """영상을 연다. 이미 분석했으면 바로 보여주고, 아니면 분석을 시작한다."""
        if self.opening:
            return
        self.models.settings.remember("video", path.parent)
        self.message.emit(f"{path.name} 여는 중")
        self.opening = run(
            self, open_video(path, self.library), done=lambda got: self._ready(path, got), failed=lambda why: self._fail(path, why),
        )

    def open_entry(self, fingerprint: str) -> None:
        e = self.library.get(fingerprint)
        if e is None or self.opening:
            return
        if not e.missing:
            self.open_path(Path(e.path))
        elif self.library.analyzed(e):
            self.opening = run(
                self, load_saved(fingerprint, self.library),
                done=lambda r: self._show(r, None), failed=lambda why: self._fail(Path(e.path), why),
            )
        else:
            self.locate(fingerprint)

    def locate(self, fingerprint: str) -> None:
        """옮겨진 영상을 찾는다. 파일 이름이 아니라 내용으로 같은 영상인지 확인한다."""
        e = self.library.get(fingerprint)
        s = self.models.settings
        got, _ = QFileDialog.getOpenFileName(self, f"{e.name if e else '영상'} 찾기", s.folder("video"), VIDEOS)
        if got:
            self.relocate(fingerprint, Path(got))

    def relocate(self, fingerprint: str, path: Path) -> None:
        def done(got: Opened) -> None:
            same = got.info.fingerprint == fingerprint
            if same or ask(self, "다른 영상입니다", f"{path.name}은 찾던 영상과 내용이 다릅니다. 이 영상을 새로 열까요?", "열기"):
                self._ready(path, got)
            else:
                self.opening = None

        if self.opening is None:
            self.opening = run(self, open_video(path, self.library), done=done, failed=lambda why: self._fail(path, why))

    def _ready(self, path: Path, got: Opened) -> None:
        self.opening = None
        self.library.touch(got.info)
        if got.result:
            self._show(got.result, path)
        elif got.problem and not ask(self, "저장된 결과를 열 수 없습니다", f"{got.problem}.\n영상을 다시 분석할까요?", "다시 분석"):
            self.refresh()
        else:
            self.analyze(path)

    def _show(self, r: AnalysisResult, video: Path | None, fresh: bool = False) -> None:
        self.opening = None
        self.message.emit("")
        self.refresh()
        self.opened.emit(r, video, fresh)

    def _fail(self, path: Path, why: str, paths: list[Path] | None = None) -> None:
        self.opening = None
        self.message.emit("")
        self.refresh()
        if self.analysis:
            self.message.emit(why.replace("\n", " "))  # 진행 화면을 가리지 않는다
            return
        self._videos = paths or [path]
        self.bad_name.setText(path.name if len(self._videos) == 1 else f"{path.parent.name} (영상 {len(self._videos)}개)")
        self.why.setText(why)
        self.stack.setCurrentIndex(2)

    # ------------------------------------------------------------ 분석

    def analyze(self, path: Path) -> None:
        if self.analysis:
            self.message.emit("지금 분석하고 있는 영상이 있습니다. 끝나면 다시 열어 주세요")
            return
        if self.models.lost:
            self._fail(path, f"고른 모델 {self.models.lost}을 쓸 수 없습니다. 모델 화면에서 다른 버전을 고른 뒤 다시 해 주세요.")
            return
        pkg = self.models.current
        self._videos, self._eta, self.progress = [path], Eta(), 0.0
        self.name.setText(f"{pretty(path.name)} 분석 중")
        self.about.setText((
            "분석하는 동안 다른 영상을 봐도 됩니다." if pkg.path("hero_refs") else "이 모델에는 영웅 인식 자료가 없어 영웅 이름이 비게 됩니다."
        ) if pkg else "모델 없이 분석합니다. 영웅과 궁극기는 모름으로 남습니다.")
        self.cancel_button.setEnabled(True)
        self._progress(0.0, "준비하는 중")
        self.stack.setCurrentIndex(1)
        self.analysis = run(
            self, analyze_video(path, pkg), done=lambda r: self._analyzed(r, path), failed=lambda why: self._ended(path, why),
            cancelled=lambda: self._ended(path, ""), progress=self._progress,
        )
        self.message.emit("")
        self.changed.emit()

    def join(self, paths: list[Path]) -> None:
        """여러 시점을 한 경기로 합친다."""
        if self.analysis:
            self.message.emit("지금 분석하고 있는 영상이 있습니다. 끝나면 다시 열어 주세요")
            return
        if self.models.lost:
            self._fail(paths[0], f"고른 모델 {self.models.lost}을 쓸 수 없습니다. 모델 화면에서 다른 버전을 고른 뒤 다시 해 주세요.", paths)
            return
        self._videos, self._eta, self.progress = paths, Eta(), 0.0
        self.name.setText(f"{paths[0].parent.name} · 영상 {len(paths)}개 합치는 중")
        self.about.setText("누구의 시점인지와 시간 차이는 저절로 맞춥니다. 오래 걸리지만 그만둬도 다음에 이어서 합니다.")
        self.cancel_button.setEnabled(True)
        self._progress(0.0, "준비하는 중")
        self.stack.setCurrentIndex(1)
        self.analysis = run(
            self, analyze_views(paths, self.models.current, self.models.part("skill_number")), done=lambda m: self._joined(m, paths),
            failed=lambda why: self._ended(paths[0], why, paths), cancelled=lambda: self._ended(paths[0], ""), progress=self._progress,
        )
        self.message.emit("")
        self.changed.emit()

    def _joined(self, m: Match, paths: list[Path]) -> None:
        results = [m.results[str(p)] for p in paths if str(p) in m.results]
        first = results[0]
        first.notes += [f"{Path(p).name}: 뺐습니다. {why}" for p, why in m.left_out.items()]
        try:
            for r in reversed(results):
                self.library.save_new(r)
        except OSError:
            self._ended(paths[0], "분석은 끝났지만 결과를 저장하지 못했습니다. 디스크 여유 공간과 자료 폴더의 권한을 확인해 주세요.", paths)
            return
        self._ended(paths[0], "")
        self._show(first, Path(first.video.path), fresh=True)
        self.message.emit(f"{len(results)}명의 시점을 합쳤습니다" + (f". 영상 {len(m.left_out)}개는 뺐습니다" if m.left_out else ""))

    def _progress(self, x: float, step: str) -> None:
        self.progress = x
        self.bar.setValue(round(x * 1000))
        self.part.setText(f"{x:.0%}")
        self.step.setText(step)
        self.left.setText(left_text(self._eta.update(x, step)))
        self.changed.emit()

    def _analyzed(self, r: AnalysisResult, path: Path) -> None:
        try:
            self.library.save_new(r)
        except OSError:
            self._ended(path, "분석은 끝났지만 결과를 저장하지 못했습니다. 디스크 여유 공간과 자료 폴더의 권한을 확인해 주세요.")
            return
        self._ended(path, "")
        self._show(r, path, fresh=True)

    def _ended(self, path: Path, why: str, paths: list[Path] | None = None) -> None:
        self.analysis = None
        self.stack.setCurrentIndex(0)
        self.refresh()
        if why:
            self._fail(path, why, paths)
        self.changed.emit()

    def cancel(self) -> None:
        if self.analysis:
            self.analysis.cancel()
            self.cancel_button.setEnabled(False)
            self.step.setText("멈추는 중")

    # ------------------------------------------------------------ 끝내기

    def busy(self) -> str | None:
        return "영상 분석" if self.analysis else None

    def shut(self) -> None:
        self.thumbs.stop()
        for t in (self.analysis, self.opening, self.scan):
            if t:
                t.cancel()
                t.wait(60000)  # 화면 틀을 맞추는 동안에는 바로 멈추지 못한다

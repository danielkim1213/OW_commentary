"""받아쓰기 화면. 여러 자료를 맞춘 초안을 영상과 함께 보며 한 줄씩 고친다."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from owc_core.analyze import Cancelled, Progress
from owc_core.ui import theme
from owc_core.ui.player import VideoPlayer, format_time
from owc_core.ui.tasks import Task
from owc_core.video import VideoError
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QInputDialog, QListView, QMenu, QSizePolicy, QSplitter, QToolButton, QWidget,
)

from ..speech import asr
from ..speech.burned import read_burned
from ..speech.draft import build, merge, reasons, split, spoken, use_glossary
from ..speech.examples import remake, save_result
from ..speech.glossary import Glossary, Term, load_terms, save_term, suggest
from ..speech.korean import josa_for
from ..speech.model import SOURCE_KO, Draft, Line, Source, Track, load_draft, load_made, load_tracks, save_draft, save_made, save_track
from ..speech.subtitles import SUFFIXES, SubtitleError, read_subtitles
from ..store import Store, VideoItem
from .common import Banner, Chip, ask, column, label, panel, row, soft_list, thin_bar, tool
from .keys import KeyBar
from .look import EDGE, SPACE
from .pages import Page, header
from .speech_glossary import GlossaryDialog
from .speech_lines import LineDelegate, LineModel
from .speech_region import RegionDialog
from .speech_widgets import LineEditor, bind, button, combo, diff_html, fill_videos, pieces

AROUND = 0.15
"""줄의 앞뒤로 이만큼 더 들려준다(초)."""
KEYS = [
    ("줄 넘기기", [
        ("Enter", "맞음. 다음 확인할 줄로"), ("↑ ↓", "줄 이동"), ("F8", "다음 확인할 줄로"), ("Shift+F8", "앞의 확인할 줄로"), ("Ctrl+Space", "재생, 멈춤"),
    ]),
    ("시각 맞추기", [("Alt+← Alt+→", "시작 시각"), ("Alt+Shift+← Alt+Shift+→", "끝 시각")]),
    ("고치기", [
        ("Ctrl+Enter", "커서에서 나누기"), ("Ctrl+J", "다음 줄과 합치기"), ("Alt+1 Alt+2", "다른 자료의 글로 바꾸기"), ("Ctrl+B", "사전에 넣기"),
        ("Ctrl+E", "편집자 말로 표시"), ("Ctrl+Delete", "줄 지우기"), ("Ctrl+Z", "되돌리기"),
    ]),
]
OFTEN = [("Enter", "맞음"), ("↑ ↓", "줄 이동"), ("F8", "확인할 줄로"), ("Ctrl+Space", "재생"), ("Ctrl+Enter", "나누기"), ("Ctrl+J", "합치기"), ("Ctrl+Z", "되돌리기")]
ICONS = {Source.ASR: "mic", Source.FILE: "file-text", Source.BURNED: "captions"}


def rebuild(store: Store, video: str, change: Callable[[Draft, list[Track]], tuple[Draft, list[Track]]]) -> Draft:
    """저장된 초안과 자료를 바꾼 뒤 줄을 다시 맞춘다. 다른 스레드에서 불러도 된다."""
    d = load_draft(store, video)
    d, tracks = change(d, load_tracks(store, d))
    d = build(d, tracks, Glossary(load_terms(store), store.hero_table()))
    for t in tracks:
        save_track(store, video, t)
    save_draft(store, d)
    return d


def with_track(new: list[Track]) -> Callable[[Draft, list[Track]], tuple[Draft, list[Track]]]:
    ids = {t.id for t in new}
    return lambda d, tracks: (d, [*(t for t in tracks if t.id not in ids), *new])


class TranscriptPage(Page):
    KEYS = KEYS

    def __init__(self, store: Store, parent: QWidget | None = None):
        super().__init__(store, parent)
        self.video: VideoItem | None = None
        self.draft: Draft | None = None
        self.tracks: list[Track] = []
        self.row = -1
        self.undo_list: list[tuple[Draft, int]] = []
        self.task: Task | None = None
        """오래 걸리는 일 하나. 끝나기 전에는 다른 것을 시작하지 않는다."""
        self.work = ""
        self.offer: list[Term] = []
        self._before = ""
        """지금 줄을 고르기 전의 글. 사전에 넣을 말을 찾을 때 견준다."""
        self._save = QTimer(self, interval=500, singleShot=True)
        self._save.timeout.connect(self.flush)

        self.videos = combo("영상", 220)
        self.videos.currentIndexChanged.connect(lambda _i: self.open(self.videos.currentData()))
        self.base = combo("바탕 자료", 130)
        self.base.currentIndexChanged.connect(lambda _i: self._change_base())
        self.dictionary = button("용어 사전", self.edit_glossary, icon="book-a")
        self.make = button("문장 만들기", self.make_sentences, "받아쓴 줄들을 문장으로 묶어 해설 검수로 넘깁니다", "primary", icon="sparkles")
        self.sources = {
            Source.ASR: self._source(SOURCE_KO[Source.ASR], "받아쓰기", self.start_asr),
            Source.FILE: self._source(SOURCE_KO[Source.FILE], "추가", self.add_files),
            Source.BURNED: self._source(SOURCE_KO[Source.BURNED], "읽기", self.start_burned),
        }
        region = tool("scan", self.choose_region, "자막이 나오는 자리를 상자로 맞춥니다")
        self.sources[Source.BURNED][0].layout().insertWidget(4, region)
        self.notice = Banner()
        self.bar, self.doing = thin_bar(), label(role="title")
        self.stop_button = button("멈추기", self.cancel)
        self.running = panel(row(self.doing, self.bar, self.stop_button, spacing=14), pad=8)
        self.running.layout().setContentsMargins(14, 6, 7, 6)
        self.running.layout().itemAt(0).layout().setStretch(1, 1)
        self.running.hide()
        self.videos.setMaximumWidth(360)
        top = header("받아쓰기", "말을 글로 옮기고 틀린 곳을 고칩니다", self.videos, self.dictionary, self.make)
        top.setStretchFactor(self.videos, 3)
        strip = row(*(box for box, _s, _m in self.sources.values()), spacing=10)
        for i in range(3):
            strip.setStretch(i, 1)

        self.player = VideoPlayer()
        self.player.failed.connect(lambda s: self.notice.show_text(f"영상을 재생할 수 없습니다. {s}"))
        self.model = LineModel()
        self.list = soft_list(QListView(), "plain")
        self.list.setMouseTracking(True)
        self.list.setModel(self.model)
        self.list.setItemDelegate(LineDelegate(self.list))
        self.list.setUniformItemSizes(True)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list.setMinimumWidth(320)
        self.list.clicked.connect(lambda i: self.select(i.row()))
        self.count = label(role="title")
        left = QWidget()
        left.setLayout(column(self.player, self._panel(), spacing=10))
        left.layout().setStretch(0, 1)
        head = row(self.count, 1, label("바탕", "small"), self.base)
        head.setContentsMargins(8, 2, 2, 2)
        right = panel(head, self.list, pad=8)
        right.layout().setStretch(1, 1)
        body = QSplitter(childrenCollapsible=False)
        body.setHandleWidth(SPACE)
        body.addWidget(left)
        body.addWidget(right)
        body.setStretchFactor(0, 5)
        body.setStretchFactor(1, 4)
        self.body = body
        self.setLayout(column(top, strip, self.running, self.notice, body, KeyBar(OFTEN, lambda: self.window().show_keys()), spacing=10))
        self.layout().setContentsMargins(EDGE, 14, EDGE, 10)
        self.layout().setStretchFactor(body, 1)
        theme.watch.changed.connect(self._show_line)

        for keys, fn in (
            ("F8", lambda: self.jump(1)), ("Shift+F8", lambda: self.jump(-1)), ("Ctrl+Space", self.player.toggle),
            ("Ctrl+Return Ctrl+Enter", self.split_line), ("Ctrl+J", self.merge_line), ("Ctrl+Delete", self.delete_line),
            ("Ctrl+E", self.toggle_note),
            ("Alt+Left", lambda: self.nudge(-0.1, 0)), ("Alt+Right", lambda: self.nudge(0.1, 0)), ("Ctrl+Z", self.undo),
            ("Alt+Shift+Left", lambda: self.nudge(0, -0.1)), ("Alt+Shift+Right", lambda: self.nudge(0, 0.1)), ("Ctrl+B", self.accept_offer),
            ("Alt+1", lambda: self.take(0)), ("Alt+2", lambda: self.take(1)),
        ):
            # 자료를 맞추는 동안에는 단축키로도 고칠 수 없다. 그때 고친 것은 새로 맞춘 줄에 덮여 사라진다
            bind(self, keys, lambda fn=fn: fn() if self.body.isEnabled() else self.message.emit("자료를 맞추는 중입니다. 잠시 뒤에 고쳐 주세요"))

    def _source(self, name: str, action: str, fn: Callable[[], None]) -> tuple[QFrame, Chip, QToolButton]:
        """자료 하나를 얻는 상자. 이름, 상태, 더 보기, 실행 단추."""
        from .common import Icon

        state = Chip()
        more = tool("ellipsis", None, "시각 옮기기, 빼기")
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more.setMenu(QMenu(more))
        kind = next(k for k, v in SOURCE_KO.items() if v == name)
        line = row(Icon(ICONS[kind], "MUTED", 17), label(name, "title"), state, 1, more, button(action, fn))
        line.setContentsMargins(13, 6, 7, 6)
        box = QFrame()
        box.setProperty("role", "panel")
        box.setLayout(line)
        return box, state, more

    def _panel(self) -> QFrame:
        self.when = label(role="title")
        self.why = Chip(tone="warn")
        self.editor = LineEditor("들리는 대로 적어 주세요")
        self.editor.setFixedHeight(66)
        self.editor.textChanged.connect(self._typed)
        self.editor.entered.connect(self.confirm)
        self.editor.moved.connect(lambda d: self.select(self.row + d))
        self.others = label(wrap=True, rich=True)
        self.others.linkActivated.connect(lambda n: self.take(int(n)))
        self.tip = label(wrap=True, rich=True)
        self.tip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.tip_button = button("사전에 넣기", self.accept_offer, key="Ctrl+B")
        self.note_button = button("편집자 말", self.toggle_note, "말이 아니라 편집자가 덧붙인 글 (Ctrl+E)", "ghost", check=True)
        tools = (
            button("나누기", self.split_line, "커서 자리에서 나눕니다 (Ctrl+Enter)", "ghost", icon="scissors"),
            button("합치기", self.merge_line, "다음 줄과 합칩니다 (Ctrl+J)", "ghost", icon="combine"), self.note_button,
            tool("trash-2", self.delete_line, "이 줄을 지웁니다 (Ctrl+Delete)", "BAD", 17),
        )
        head = row(self.when, self.why, 1, *tools, spacing=4)
        head.insertSpacing(1, 6)
        done = button("맞음, 다음", self.confirm, "이 줄이 맞다고 표시하고 다음 확인할 줄로 갑니다", "primary", key="Enter")
        self.panel = panel(head, self.editor, self.others, row(self.tip, self.tip_button, done), pad=12)
        return self.panel

    # ------------------------------------------------------------ 화면 전환

    def enter(self, video: str | None = None) -> None:
        videos = self.store.videos()
        want = video or (self.video.id if self.video else None)
        fill_videos(self.videos, videos, want)
        self.videos.setEnabled(bool(videos))
        if not videos:
            self._close()
            self.notice.show_text("아직 넣은 영상이 없습니다.", "영상 넣으러 가기", lambda: self.go.emit("영상", ""))
            return
        self.open(self.videos.currentData())

    def leave(self) -> bool:
        self.flush()
        self.player.pause()
        return True

    def busy(self) -> str | None:
        return self.work if self.task else None

    def progress(self) -> float | None:
        return self.bar.value() / self.bar.maximum() if self.task and self.bar.maximum() else None

    def stop(self) -> None:
        self.flush()
        if self.task:
            self.task.cancel()
            self.task.wait()
        self.player.unload()

    def _close(self) -> None:
        self.video, self.draft, self.tracks, self.row = None, None, [], -1
        self.player.unload()
        self._refresh()

    def open(self, id: str | None) -> None:
        self.flush()
        v = self.store.video(id) if id else None
        if v is None:
            self._close()
            return
        same = self.video is not None and self.video.id == v.id
        self.video = v
        self.notice.hide()
        if not same:
            self.undo_list.clear()
            self.row = -1
            self.player.load(v.path, v.info.fps)
        self.reload()
        known = set(self.draft.tracks)
        new, bad = [], []
        for p in v.subtitles:
            try:
                t = read_subtitles(Path(p))
                new += [t] if t.id not in known else []
            except SubtitleError as e:
                bad.append(str(e))
        if new:
            self._rebuild(with_track(new))
        if bad:
            self.notice.show_text(" / ".join(bad))

    def reload(self) -> None:
        """저장된 초안을 다시 읽는다."""
        self.draft = load_draft(self.store, self.video.id)
        self.tracks = load_tracks(self.store, self.draft)
        self._refresh()

    # ------------------------------------------------------------ 보여주기

    def _refresh(self) -> None:
        d = self.draft
        self.model.names = {t.id: SOURCE_KO[t.source] for t in self.tracks}
        self.model.reset(list(d.lines) if d else [])
        self.base.blockSignals(True)
        self.base.clear()
        for t in self.tracks:
            self.base.addItem(SOURCE_KO[t.source] if t.source is not Source.FILE else t.name, t.id)
        self.base.setCurrentIndex(self.base.findData(d.base) if d else -1)
        self.base.setEnabled(len(self.tracks) > 1)
        self.base.blockSignals(False)
        for s, (_box, state, more) in self.sources.items():
            mine = [t for t in self.tracks if t.source is s]
            moved = next((f", {t.shift:+.1f}초 맞춤" for t in mine if t.shift), "")
            have = f"{len(mine)}개" if len(mine) > 1 else "있음" if mine else "없음"
            state.show_state(f"{have}{moved}", "good" if mine else "")
            state.setToolTip("\n".join(t.name for t in mine))
            more.setVisible(bool(mine))
            menu = more.menu()
            menu.clear()
            for t in mine:
                menu.addAction(f"{t.name}: 시각 옮기기…").triggered.connect(lambda _c=False, t=t: self.ask_shift(t))
                menu.addAction(f"{t.name}: 빼기").triggered.connect(lambda _c=False, t=t: self.drop_track(t.id))
        self.make.setToolTip("받아쓴 줄들을 문장으로 묶어 해설 검수로 넘깁니다" if d and d.lines else "받아쓴 줄이 없습니다. 먼저 받아쓰기를 하거나 자막 파일을 넣어 주세요")
        for w in (self.make, self.panel):
            w.setEnabled(bool(d and d.lines))
        if d and d.lines:
            self.select(min(max(self.row, 0), len(d.lines) - 1), play=False)
        else:
            self.row = -1
            self.editor.load("")
            self._show_line()
        self._show_count()

    def _show_count(self) -> None:
        lines = self.model.lines
        left = sum(bool(reasons(x)) for x in lines)
        if not lines:
            self.count.setText("위에서 받아쓰기를 시작하거나 자막 파일을 넣어 주세요." if self.video else "")
        else:
            self.count.setText(f"{len(lines)}줄 · " + (f"확인할 줄 {left}개" if left else "확인할 줄이 없습니다"))

    @property
    def line(self) -> Line | None:
        return self.model.lines[self.row] if 0 <= self.row < len(self.model.lines) else None

    def select(self, row: int, play: bool = True) -> None:
        if not 0 <= row < len(self.model.lines):
            return
        self._settle()
        self.row = row
        x = self.line
        self._before = x.text
        self.list.setCurrentIndex(self.model.index(row))
        self.list.scrollTo(self.model.index(row), QListView.ScrollHint.EnsureVisible)
        self.editor.load(x.text)
        self._show_line()
        self._loop(play)
        if self.isVisible():
            self.editor.setFocus()

    def _loop(self, play: bool = True) -> None:
        x = self.line
        self.player.set_range(max(x.start - AROUND, 0.0), max(x.end, x.start + 0.2) + AROUND)
        if play:
            self.player.play()

    def _show_line(self) -> None:
        x = self.line
        self.note_button.setChecked(bool(x and x.note))
        if x is None:
            for w in (self.when, self.why, self.others, self.tip):
                w.clear()
            for w in (self.why, self.others):
                w.hide()
            self.tip_button.hide()
            return
        self.when.setText(f"{format_time(x.start)}.{int(x.start * 10) % 10} – {format_time(x.end)}.{int(x.end * 10) % 10}")
        self.why.show_state("편집자가 덧붙인 말" if x.note else " · ".join(reasons(x)), "" if x.note else "warn")
        rows = [
            f"<span style='color:{theme.MUTED}'>{self.model.names.get(k, '')} "
            f"<a style='color:{theme.BLUE}' href='{n}'>이걸로 Alt+{n + 1}</a></span> {diff_html(x.text, h)}"
            for n, (k, h) in enumerate(self._heard(x))
        ]
        self.others.setText("<br>".join(rows))
        self.others.setVisible(bool(rows))
        bad = {} if x.checked else {w: theme.WARN for w in x.weak}
        for _k, h in [] if x.checked else self._heard(x):
            bad |= {w: theme.WARN for p in pieces(x.text, h) if p.matters for w in p.a.split()}
        self.editor.marker.show(bad)
        self._show_offer()

    def _heard(self, x: Line) -> list[tuple[str, str]]:
        return [(k, h) for k, h in x.heard.items() if h and k in self.model.names]

    def _show_offer(self) -> None:
        x = self.line
        if self.offer:
            t = self.offer[0]
            self.tip.setText(f"<b>{t.wrong} → {t.right}</b> 앞으로 자동으로 고칠까요?")
        elif x and x.fixes:
            self.tip.setText(f"<span style='color:{theme.MUTED}'>사전이 고침: {', '.join(f'{f.before} → {f.after}' for f in x.fixes)}</span>")
        else:
            self.tip.clear()
        self.tip_button.setVisible(bool(self.offer))

    # ------------------------------------------------------------ 고치기

    def _remember(self) -> None:
        self.undo_list.append((self.draft.model_copy(update={"lines": list(self.model.lines)}), self.row))
        del self.undo_list[:-200]

    def _put(self, x: Line, row: int | None = None) -> None:
        self.model.put(self.row if row is None else row, x)
        self._save.start()

    def _set_lines(self, lines: list[Line], row: int) -> None:
        self.model.reset(lines)
        self.row = -1
        self._save.start()
        if lines:
            self.select(min(row, len(lines) - 1))
        else:
            self.flush()
            self._refresh()
        self._show_count()

    def _typed(self) -> None:
        x, text = self.line, self.editor.text()
        if x is None or text == x.text:
            return
        if x.text == self._before:
            self._remember()
        self._put(x.model_copy(update={"text": text, "checked": True}))
        self.offer = suggest(self._before, text, self.store.hero_table())
        self._show_line()

    def _settle(self) -> None:
        """줄을 떠날 때 띄어쓰기를 정리한다."""
        x = self.line
        if x and x.text != " ".join(x.text.split()):
            self._put(x.model_copy(update={"text": " ".join(x.text.split())}))
        self._show_count()

    def confirm(self) -> None:
        """맞다고 표시하고 다음 확인할 줄로 간다. 남은 것이 없으면 바로 다음 줄."""
        x = self.line
        if x is None:
            return
        if not x.checked:
            self._remember()
            self._put(x.model_copy(update={"checked": True}))
        self.jump(1) or self.select(self.row + 1)

    def jump(self, way: int) -> bool:
        n = len(self.model.lines)
        rows = range(self.row + 1, n) if way > 0 else range(self.row - 1, -1, -1)
        hit = next((i for i in rows if reasons(self.model.lines[i])), None)
        if hit is None:
            left = any(reasons(x) for x in self.model.lines)
            self.message.emit("이쪽에는 확인할 줄이 없습니다" if left or not n else "모두 확인했습니다. 이제 '문장 만들기'를 누르세요")
            return False
        self.select(hit)
        return True

    def split_line(self) -> None:
        if not (x := self.line):
            return
        words = next((spoken(t) for t in self.tracks if t.source is Source.ASR), [])
        got = split(x, self.editor.textCursor().position(), {y.id for y in self.model.lines}, words)
        if got is None:
            self.message.emit("커서를 나눌 자리에 놓아 주세요")
            return
        self._remember()
        self._set_lines([*self.model.lines[: self.row], *got, *self.model.lines[self.row + 1 :]], self.row)

    def merge_line(self) -> None:
        if self.row < 0 or self.row + 1 >= len(self.model.lines):
            return
        self._remember()
        a, b = self.model.lines[self.row : self.row + 2]
        self._set_lines([*self.model.lines[: self.row], merge(a, b), *self.model.lines[self.row + 2 :]], self.row)

    def delete_line(self) -> None:
        if x := self.line:
            self._remember()
            self.draft = self.draft.model_copy(update={"dropped": [*self.draft.dropped, x]})
            self._set_lines([*self.model.lines[: self.row], *self.model.lines[self.row + 1 :]], self.row)

    def toggle_note(self) -> None:
        if x := self.line:
            self._remember()
            self._put(x.model_copy(update={"note": not x.note, "checked": True}))
            self._show_line()

    def nudge(self, start: float, end: float) -> None:
        if x := self.line:
            a = max(round(x.start + start, 2), 0.0)
            b = min(round(x.end + end, 2), self.video.info.duration)
            if b - a >= 0.2:
                self._remember()
                self._put(x.model_copy(update={"start": a, "end": b, "shaped": True}))
                self._show_line()
                self._loop(self.player.playing)

    def take(self, n: int) -> None:
        """다른 자료의 글로 바꾼다."""
        x = self.line
        rows = self._heard(x) if x else []
        if n < len(rows):
            self._remember()
            self._put(x.model_copy(update={"text": rows[n][1], "checked": True}))
            self.editor.load(rows[n][1])
            self._show_line()

    def undo(self) -> None:
        if not self.undo_list:
            self.message.emit("되돌릴 것이 없습니다")
            return
        d, row = self.undo_list.pop()
        # 줄은 바꾸지 않고 둬야 flush가 저장된 것과 달라졌음을 안다
        self.draft = self.draft.model_copy(update={"dropped": d.dropped})
        self.offer = []
        self.row = -1
        if not self.model.lines:
            self.draft = self.draft.model_copy(update={"lines": list(d.lines)})
            save_draft(self.store, self.draft)
            self._refresh()
        self._set_lines(list(d.lines), max(row, 0))

    def flush(self) -> None:
        """고친 것을 바로 저장한다."""
        self._save.stop()
        if self.draft is not None and self.draft.lines != self.model.lines:
            self.draft = self.draft.model_copy(update={"lines": list(self.model.lines)})
            save_draft(self.store, self.draft)

    # ------------------------------------------------------------ 용어 사전

    def accept_offer(self) -> None:
        if not self.offer:
            return
        t = self.offer.pop(0)
        save_term(self.store, t.wrong, t.right)
        g = Glossary([t], self.store.hero_table())
        lines, n = use_glossary(self.model.lines, g, only_heard=True)
        self.model.reset(lines)
        self.list.setCurrentIndex(self.model.index(self.row))
        self._save.start()
        self._show_line()
        self._show_count()
        self.message.emit(f"앞으로 '{t.wrong}'{josa_for(t.wrong, '를')} '{t.right}'{josa_for(t.right, '로')} 고칩니다")
        if n:
            self.notice.show_text(f"이 영상에 '{t.wrong}'{josa_for(t.wrong, '가')} {n}줄 더 있습니다.", f"{n}줄 모두 고치기", lambda: self._fix_all(g))

    def _fix_all(self, g: Glossary) -> None:
        self._remember()
        self._set_lines(use_glossary(self.model.lines, g)[0], self.row)
        self.notice.hide()

    def edit_glossary(self) -> None:
        GlossaryDialog(self.store, self).exec()

    # ------------------------------------------------------------ 자료

    def _run(
        self, name: str, fn: Callable[[Progress, threading.Event], object], done: Callable[[object], None], lock: bool = False
    ) -> None:
        """작업 하나를 돌린다. lock이면 끝날 때까지 줄을 고칠 수 없다."""
        if self.task:
            self.message.emit(f"{self.work}{josa_for(self.work, '가')} 끝난 뒤에 할 수 있습니다")
            return
        self.work = name
        t = self.task = Task(fn, self)
        self.bar.setRange(0, 0 if lock else 1000)
        self.doing.setText(name)

        def say(x: float, s: str) -> None:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(x * 1000))
            self.doing.setText(f"{s or name} {x:.0%}")

        t.progress.connect(say)
        t.failed.connect(lambda s: self.notice.show_text(s))
        t.cancelled.connect(lambda: self.message.emit("멈췄습니다"))
        result: list[object] = []
        t.done.connect(result.append)

        def end() -> None:
            self.task, self.work = None, ""
            self.running.hide()
            self.body.setEnabled(True)
            if result:
                done(result[0])

        t.finished.connect(end)
        self.body.setEnabled(not lock)
        self.running.show()
        t.start()

    def cancel(self) -> None:
        if self.task:
            self.task.cancel()

    def _rebuild(self, change: Callable, said: str = "") -> None:
        self.flush()
        id = self.video.id

        def done(d: object) -> None:
            if self.video and self.video.id == id:
                self.undo_list.clear()
                self.offer = []
                self.reload()
                fixed = sum(len(x.fixes) for x in d.lines)
                self.message.emit(said or f"{len(d.lines)}줄로 정리했습니다" + (f" · 사전이 {fixed}곳을 고쳤습니다" if fixed else ""))

        self._run("자료 맞추기", lambda _p, _c: rebuild(self.store, id, change), done, lock=True)

    def _collect(self, name: str, fn: Callable[[Progress, threading.Event], Track]) -> None:
        """자료 하나를 만든다. 그동안 다른 영상으로 옮겨도 원래 영상에 저장된다."""
        id = self.video.id

        def done(t: object) -> None:
            if self.video and self.video.id == id:
                self._rebuild(with_track([t]))
            else:
                self._run("자료 맞추기", lambda _p, _c: rebuild(self.store, id, with_track([t])), lambda _d: self.message.emit(f"{name}이 끝났습니다"))

        self._run(name, fn, done)

    def start_asr(self) -> None:
        if not self.video or self.task:
            return
        ready = asr.ready()
        if not ready and not ask(
            self, "음성 인식 모델을 받을까요?", f"처음 한 번 {asr.SIZE_TEXT}를 내려받아야 합니다. 받다가 끊겨도 다음에 이어서 받습니다.", "내려받기"):
            return
        if any(t.source is Source.ASR for t in self.tracks) and not ask(self, "음성 인식을 다시 할까요?", "확인한 줄은 그대로 남습니다.", "다시 하기"):
            return
        v = self.video
        words = asr.hints(self.store.hero_table(), load_terms(self.store), self.store.analysis(v.id))

        def fn(progress: Progress, cancel: threading.Event) -> Track:
            if not ready:
                asr.download(progress, cancel)
            return asr.transcribe(v.path, words, progress, cancel)

        self._collect("받아쓰기", fn)

    def start_burned(self) -> None:
        if self.video and not self.task:
            v, region = self.video, self.draft.region
            self._collect("영상 속 자막 읽기", lambda p, c: read_burned(v.path, region, p, c))

    def choose_region(self) -> None:
        if not self.video:
            return
        try:
            box = RegionDialog(self.video.path, self.video.info.duration, self.draft.region, self.player.position, self)
        except VideoError as e:
            self.notice.show_text(str(e))
            return
        if box.exec():
            self.set_region(box.box.region())

    def set_region(self, region: tuple[float, float, float, float]) -> None:
        self.flush()
        self.draft = self.draft.model_copy(update={"region": region})
        save_draft(self.store, self.draft)
        self.message.emit("범위를 바꿨습니다. '읽기'를 누르면 이 범위에서 자막을 찾습니다")

    def add_files(self) -> None:
        if not self.video or self.task:
            return
        kinds = " ".join(f"*{s}" for s in SUFFIXES)
        found, _ = QFileDialog.getOpenFileNames(self, "자막 파일 고르기", str(self.video.path.parent), f"자막 ({kinds})")
        if found:
            self.load_files(found)

    def load_files(self, paths: list[str]) -> None:
        try:
            new = [read_subtitles(Path(p)) for p in paths]
        except SubtitleError as e:
            self.notice.show_text(str(e))
            return
        v = self.store.video(self.video.id)
        v.subtitles = list(dict.fromkeys([*v.subtitles, *paths]))
        self.store.save_video(v)
        self.video = v
        self._rebuild(with_track(new))

    def drop_track(self, id: str) -> None:
        name = next(t.name for t in self.tracks if t.id == id)
        if not ask(self, "자료를 뺄까요?", f"'{name}' 자료를 뺍니다. 확인한 줄은 그대로 남습니다.", "빼기", danger=True):
            return
        v = self.store.video(self.video.id)
        left = [p for p in v.subtitles if Path(p).name != name]
        if left != v.subtitles:
            v.subtitles = left
            self.store.save_video(v)
            self.video = v
        self._rebuild(lambda d, tracks: (d, [t for t in tracks if t.id != id]))

    def ask_shift(self, t: Track) -> None:
        x, ok = QInputDialog.getDouble(self, "시각 옮기기", "이 자료의 시각에 더할 시간(초). 말보다 늦게 나오면 빼기로 적습니다.", t.shift, -600, 600, 1)
        if ok:
            self.shift_track(t.id, x)

    def shift_track(self, id: str, seconds: float) -> None:
        def change(d: Draft, tracks: list[Track]) -> tuple[Draft, list[Track]]:
            return d, [t.model_copy(update={"shift": seconds, "shift_fixed": True}) if t.id == id else t for t in tracks]

        self._rebuild(change)

    def _change_base(self) -> None:
        id = self.base.currentData()
        if self.draft and id and id != self.draft.base:
            if self.task:
                self.base.blockSignals(True)
                self.base.setCurrentIndex(self.base.findData(self.draft.base))
                self.base.blockSignals(False)
            self._rebuild(
                lambda d, tracks: (d.model_copy(update={"base": id, "base_fixed": True}), tracks), "바탕을 바꿨습니다. 확인한 줄은 그대로 뒀습니다"
            )

    # ------------------------------------------------------------ 문장 만들기

    def make_sentences(self) -> None:
        if not self.draft or not self.draft.lines:
            return
        v = self.video
        r = self.store.analysis(v.id)
        if r is None:
            self.notice.show_text("문장에 상황을 붙이려면 영상 분석이 먼저 필요합니다.", "분석하러 가기", lambda: self.go.emit("영상", v.id))
            return
        self.flush()
        lines, store = list(self.draft.lines), self.store

        def fn(_p: Progress, cancel: threading.Event) -> tuple[int, int]:
            result, made = remake(v, lines, r, store.examples(v.id), load_made(store, v.id))
            if cancel.is_set():
                raise Cancelled()
            save_result(store, result)
            save_made(store, made)
            return len(result.added), result.kept

        def done(n: object) -> None:
            added, kept = n
            self.message.emit(f"문장 {added}개를 만들었습니다" + (f". 이미 검수하거나 고친 {kept}개는 그대로 뒀습니다" if kept else ""))
            self.go.emit("해설 검수", v.id)

        self._run("문장 만들기", fn, done, lock=True)

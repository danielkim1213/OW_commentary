"""재생 화면에서 여는 작은 창들."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from owc_core.commentary.server import PRESETS
from owc_core.paths import sub
from owc_core.schema import CommentaryKind
from owc_core.ui import theme
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLineEdit, QRadioButton, QVBoxLayout, QWidget,
)

from ..models import RULES, Writer
from ..settings import Settings
from .common import Elided, Sheet, button, label


class Form(Sheet):
    """내용을 고르거나 적고, 하기와 취소 가운데 하나를 누르는 창."""

    def __init__(self, parent: QWidget | None, title: str, yes: str, icon: str):
        super().__init__(parent, title, icon)
        self.ok = button(yes, "primary")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        back = button("취소")
        back.clicked.connect(self.reject)
        self.foot.addWidget(back)
        self.foot.addWidget(self.ok)


class Choice(QFrame):
    """고를 것 하나와 그 설명. 상자의 아무 곳이나 눌러도 골라진다."""

    def __init__(self, mark: QRadioButton | QCheckBox, note: str, side: QWidget | None = None):
        super().__init__()
        self.setProperty("role", "choice")
        self.mark = mark
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        top = QHBoxLayout()
        top.addWidget(mark, 1)
        if side:
            top.addWidget(side)
        about = label(note, "small", wrap=True)
        about.setContentsMargins(26, 0, 0, 0)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 11, 14, 12)
        lay.setSpacing(4)
        lay.addLayout(top)
        lay.addWidget(about)
        mark.toggled.connect(self._sync)
        self._sync(mark.isChecked())

    def _sync(self, on: bool) -> None:
        self.setProperty("on", "true" if on else "false")
        theme.set_role(self, "choice")

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self.mark.isEnabled() and self.rect().contains(e.position().toPoint()):
            self.mark.click()


def preset_box(current: str | None) -> QComboBox:
    """해설 모델 실행 방식."""
    w = QComboBox()
    w.setAccessibleName("해설 모델 실행 방식")
    w.addItem("자동 (권장)", None)
    for p in PRESETS:
        w.addItem(p.label, p.id)
    w.setCurrentIndex(max(w.findData(current), 0) if current else 0)
    return w


class WriterDialog(Form):
    """해설을 무엇으로 만들지 고른다."""

    def __init__(self, parent: QWidget | None, options: list[Writer], chosen: Writer, preset: str | None, cues: int, again: bool):
        super().__init__(parent, "해설 만들기", "만들기", "sparkles")
        self._options = options
        self.body.addWidget(label(f"말할 곳을 {cues}군데 찾았습니다. 무엇으로 문장을 만들까요?" + ("\n지금 있는 해설은 새 해설로 바뀝니다." if again else ""), wrap=True))
        self.group = QButtonGroup(self)
        for i, w in enumerate(options):
            r = QRadioButton(w.label)
            r.setChecked(w.id == chosen.id)
            self.group.addButton(r, i)
            self.body.addWidget(Choice(r, w.note))
        self.preset = preset_box(preset)
        self.way = QWidget()
        row = QHBoxLayout(self.way)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(label("실행 방식"))
        row.addWidget(self.preset, 1)
        self.body.addWidget(self.way)
        self.slow = label("한 문장에 몇 초씩 걸립니다. 만드는 동안에도 영상을 볼 수 있고, 다 만들면 모델은 저절로 꺼집니다.", "muted", wrap=True)
        self.body.addWidget(self.slow)
        self.group.idToggled.connect(lambda *_: self._sync())
        self._sync()

    @property
    def writer(self) -> Writer:
        return self._options[max(self.group.checkedId(), 0)]

    def _sync(self) -> None:
        for w in (self.way, self.slow):
            w.setVisible(self.writer.id != RULES)
        self.adjustSize()


class RenameDialog(Form):
    """선수 이름 하나를 고친다. preview는 새 이름을 받아 바뀔 문장들을 돌려준다."""

    def __init__(self, parent: QWidget | None, who: str, old: str | None, taken: list[str], preview: Callable[[str], list[str]]):
        super().__init__(parent, "이름 고치기", "고치기", "user-pen")
        self._old, self._taken, self._preview = old, taken, preview
        self.body.addWidget(label(f"{who}의 이름을 화면에 나온 그대로 적어 주세요.", wrap=True))
        self.name = QLineEdit(old or "")
        self.name.setAccessibleName("선수 이름")
        self.name.setMaxLength(40)
        self.name.selectAll()
        self.body.addWidget(self.name)
        self.warn = label(role="warn", wrap=True)
        self.body.addWidget(self.warn)
        n = len(preview("\u200b")) if old else 0
        self.sentences = QCheckBox(f"이미 만든 해설 속의 이름도 바꾸기 (문장 {n}개)")
        self.sentences.setChecked(n > 0)
        self.sentences.setVisible(n > 0)
        self.body.addWidget(self.sentences)
        self.sample = label(role="muted", wrap=True)
        self.sample.setVisible(n > 0)
        self.body.addWidget(self.sample)
        self.name.textChanged.connect(self._sync)
        self.sentences.toggled.connect(self._sync)
        self._sync()

    @property
    def text(self) -> str:
        return " ".join(self.name.text().split())

    def _sync(self) -> None:
        new = self.text
        self.ok.setEnabled(bool(new) and new != self._old)
        same = new in self._taken and new != self._old
        self.warn.setText("같은 이름의 선수가 이미 있습니다. 두 선수의 해설이 섞일 수 있습니다." if same else "")
        self.warn.setVisible(same)
        lines = self._preview(new) if new and self.sentences.isChecked() else []
        self.sample.setText(f"예: {lines[0]}" if lines else "")


class ExportDialog(Form):
    """무엇을 어디에 저장할지 고른다."""

    KINDS = [("해설과 코칭", list(CommentaryKind)), ("해설만", [CommentaryKind.CALL]), ("코칭만", [CommentaryKind.COACH])]

    def __init__(self, parent: QWidget | None, settings: Settings, has_commentary: bool):
        super().__init__(parent, "내보내기", "저장", "download")
        self._settings = settings
        self.report = QCheckBox("경기 리포트 (HTML)")
        self.report.setChecked(True)
        self.body.addWidget(Choice(self.report, "교전별 요약, 주요 사건, 코칭 모음. 인터넷 브라우저로 열 수 있습니다."))
        self.srt = QCheckBox("자막 파일 (SRT)")
        self.srt.setChecked(has_commentary)
        self.srt.setEnabled(has_commentary)
        self.kinds = QComboBox()
        self.kinds.setAccessibleName("자막에 넣을 내용")
        for text, kinds in self.KINDS:
            self.kinds.addItem(text, kinds)
        about = "다른 재생기에서 영상과 함께 볼 수 있습니다." if has_commentary else "해설을 만든 뒤에 저장할 수 있습니다."
        self.body.addWidget(Choice(self.srt, about, self.kinds))
        self.folder = Path(settings.folder("export") or sub("exports"))
        self.where = Elided(str(self.folder), mode=Qt.TextElideMode.ElideMiddle)
        change = button("바꾸기…")
        change.clicked.connect(self._choose)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(label("저장 위치", "muted"))
        row.addWidget(self.where, 1)
        row.addWidget(change)
        self.body.addLayout(row)
        for w in (self.report, self.srt):
            w.toggled.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        self.kinds.setEnabled(self.srt.isChecked())
        self.ok.setEnabled(self.report.isChecked() or self.srt.isChecked())

    def _choose(self) -> None:
        if got := QFileDialog.getExistingDirectory(self, "저장할 폴더", str(self.folder)):
            self.folder = Path(got)
            self.where.setText(got)
            self._settings.remember("export", self.folder)


class NotesDialog(Sheet):
    """분석하면서 남긴 알아둘 점."""

    def __init__(self, parent: QWidget | None, notes: list[str]):
        super().__init__(parent, "알아둘 점", "lightbulb")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        for n in notes:
            row = QHBoxLayout()
            row.setSpacing(10)
            row.addWidget(label("•", "muted"), 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label(n, wrap=True), 1)
            self.body.addLayout(row)
        shut = button("닫기", "primary")
        shut.clicked.connect(self.accept)
        self.foot.addWidget(shut)

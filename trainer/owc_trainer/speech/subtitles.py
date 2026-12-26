"""자막 파일(srt, vtt, ass, smi) 읽기."""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from pathlib import Path

from .korean import tidy
from .model import Cue, Source, Track, Word

SUFFIXES = (".srt", ".vtt", ".ass", ".ssa", ".smi")
_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})"
_SPAN = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}")
_CUT_TIME = re.compile(r"^\s*\d{1,2}:\d{2}:[\d:,.\s>-]*$")
"""쓰다가 끊겨 뒷부분이 없는 시각."""
_SYNC = re.compile(r"<SYNC\s+Start\s*=\s*[\"']?(\d+)[^>]*>", re.IGNORECASE)
_STAMP = re.compile(rf"<{_TIME}>")
_TAG = re.compile(r"</?[A-Za-z][^<>]*>|\{\\[^}]*\}")
_SOUND = re.compile(r"[\[(](?:음악|박수|웃음|환호|박수 및 환호|한숨|기침)[\])]")
_NOTE = re.compile(r"^(?:\[.+\]|\(.+\)|\*.+\*|♪.*)$")


class SubtitleError(ValueError):
    """자막 파일을 읽을 수 없을 때. 글을 그대로 화면에 보여준다."""


@dataclass
class _Block:
    """파일에 적힌 자막 한 덩어리."""

    start: float
    end: float
    lines: list[str] = field(default_factory=list)


def read_subtitles(path: Path) -> Track:
    path = Path(path)
    try:
        text = decode(path.read_bytes())
    except OSError as e:
        raise SubtitleError(f"자막 파일을 열 수 없습니다: {path.name}") from e
    except UnicodeError as e:
        raise SubtitleError(f"글자를 알아볼 수 없는 자막 파일입니다. 메모장에서 열어 UTF-8로 다시 저장해 주세요: {path.name}") from e
    blocks = _smi(text) if _SYNC.search(text) else _ass(text) if re.search(r"^Dialogue:", text, re.MULTILINE) else _srt_vtt(text)
    cues, human = _cues(blocks)
    if not cues:
        raise SubtitleError(f"자막을 찾지 못했습니다. srt, vtt, ass, smi 파일인지 확인해 주세요: {path.name}")
    mark = hashlib.sha256(str(path.resolve()).lower().encode()).hexdigest()[:8]
    return Track(id=f"file-{mark}", source=Source.FILE, name=path.name, human=human, cues=cues)


def decode(raw: bytes) -> str:
    """utf-8과 cp949 중 덜 깨지는 쪽으로 읽는다. 몇 글자만 깨졌으면 그 글자만 버린다."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace").replace("\ufffd", "")
    text = min((raw.decode(e, errors="replace") for e in ("utf-8-sig", "cp949")), key=lambda s: s.count("\ufffd"))
    if text.count("\ufffd") > max(len(text) * 0.02, 3):
        raise UnicodeError("글자 인코딩을 알 수 없음")
    return text.replace("\ufffd", "")


def _seconds(h: str | None, m: str, s: str, frac: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(frac.ljust(3, "0")) / 1000


def _srt_vtt(text: str) -> list[_Block]:
    """시각이 적힌 줄을 기준으로 나눈다. 번호나 빈 줄이 빠진 파일도 읽을 수 있다."""
    vtt = text.lstrip().startswith("WEBVTT")
    out: list[_Block] = []
    done = True
    for line in text.splitlines():
        if m := _SPAN.match(line):
            g = m.groups()
            if out and out[-1].lines and re.fullmatch(r"\s*\d+\s*", out[-1].lines[-1]) and not done:
                out[-1].lines.pop()  # 다음 자막의 번호
            out.append(_Block(_seconds(*g[:4]), _seconds(*g[4:])))
            done = False
        elif vtt and not line:
            done = True  # vtt는 빈 줄에서 자막이 끝나고, 그 뒤에는 설명이나 꾸밈 정보가 올 수 있다
        elif out and not done and not _CUT_TIME.match(line):
            out[-1].lines.append(line)
    return out


def _smi(text: str) -> list[_Block]:
    """다음 SYNC가 나올 때까지 보인다. 빈칸(&nbsp;)만 있는 SYNC는 앞 자막을 지우는 표시다. 여러 언어가 있으면 한국어만 읽는다."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    parts = _SYNC.split(re.split(r"</BODY>", text, flags=re.IGNORECASE)[0])
    korean = bool(re.search(r"<P\s[^>]*Class\s*=\s*[\"']?KR", text, re.IGNORECASE))
    out: list[_Block] = []
    for at, body in zip(parts[1::2], parts[2::2]):
        t = int(at) / 1000
        told = re.search(r"<P\s[^>]*Class\s*=\s*[\"']?(\w+)", body, re.IGNORECASE)
        if korean and told and not told[1].upper().startswith("KR"):
            continue
        if out and out[-1].end == 0:
            out[-1].end = t
        lines = [" ".join(x.split()) for x in re.split(r"<br\s*/?>", body, flags=re.IGNORECASE)]
        if any(_clean(x) for x in lines):
            out.append(_Block(t, 0, lines))
    return out


def _ass(text: str) -> list[_Block]:
    out: list[_Block] = []
    order = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
    events = False
    for line in text.splitlines():
        if line.startswith("["):
            events = line.strip().lower() == "[events]"
        elif events and line.startswith("Format:"):
            order = [x.strip().lower() for x in line[7:].split(",")]
        elif line.startswith("Dialogue:"):
            row = dict(zip(order, line[9:].split(",", len(order) - 1)))
            a, b = (re.fullmatch(_TIME, row.get(k, "").strip()) for k in ("start", "end"))
            body = row.get("text", "")
            if a and b and not re.search(r"\\p[1-9]", body):  # \p는 글이 아니라 그림
                lines = re.split(r"\\[Nn]", body.replace(r"\h", " "))
                out.append(_Block(_seconds(*a.groups()), _seconds(*b.groups()), lines))
    return out


def _cues(blocks: list[_Block]) -> tuple[list[Cue], bool]:
    """겹쳐 나온 줄을 걷어 낸다. 사람이 쓴 자막인지도 함께 돌려준다."""
    out: list[Cue] = []
    stamped = rolled = overlapped = 0
    shown: list[str] = []
    until = -1.0
    for b in sorted(blocks, key=lambda b: b.start):
        end = b.end if b.end > b.start else b.start + 2.0
        raw = [x for x in b.lines if _clean(x)]
        lines = [_clean(x) for x in raw]
        if not lines:
            continue
        same = 0
        if b.start <= until + 0.05:
            # 유튜브 자동 자막은 앞 줄을 위에 그대로 남긴 채 새 줄을 아래에 붙인다
            same = next((n for n in range(min(len(shown), len(lines)), 0, -1) if shown[-n:] == lines[:n]), 0)
        stamped += any(_STAMP.search(x) for x in raw)
        rolled += 0 < same < len(lines)
        overlapped += b.start < until - 0.5
        if same == len(lines) and out:
            out[-1].end = max(out[-1].end, end)
        fresh = [(x, y) for x, y in zip(raw, lines)][same:]
        for note in (False, True):
            part = [(x, y) for x, y in fresh if bool(_NOTE.match(y)) is note]
            if part:
                words = [w for x, _ in part for w in _words(x, b.start, end)]
                said = tidy(" ".join(y for _, y in part)).strip("*♪ " if note else " ")
                if said:
                    out.append(Cue(start=round(b.start, 3), end=round(end, 3), text=said, note=note, words=words))
        shown, until = lines, max(until, end)
    said = [c for c in out if not c.note]
    for a, b in zip(said, said[1:]):
        if a.start < b.start < a.end:
            a.end = b.start
            a.words = [w for w in a.words if w.start < a.end]
    n = max(len(blocks), 1)
    return out, not (stamped > n * 0.3 or rolled > n * 0.2 or overlapped > n * 0.5)


def _clean(line: str) -> str:
    line = html.unescape(_TAG.sub("", _STAMP.sub("", line)))
    return re.sub(r"^(?:>>+|-) *", "", tidy(_SOUND.sub(" ", line)))


def _words(line: str, start: float, end: float) -> list[Word]:
    """유튜브 자동 자막에 들어 있는 낱말별 시각. 없으면 빈 목록."""
    if not _STAMP.search(line):
        return []
    parts = _STAMP.split(line)
    times = [start] + [_seconds(*parts[i : i + 4]) for i in range(1, len(parts), 5)]
    texts = [_clean(parts[i]) for i in range(0, len(parts), 5)]
    out = []
    for n, (t, s) in enumerate(zip(times, texts)):
        stop = times[n + 1] if n + 1 < len(times) else end
        out += [Word(start=t, end=max(stop, t), text=w) for w in s.split()]
    return out

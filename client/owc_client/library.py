"""분석한 영상의 목록과 결과 파일. 영상 자체는 옮기거나 지우지 않는다."""

from __future__ import annotations

import json
from pathlib import Path

from owc_core.paths import sub
from owc_core.schema import AnalysisResult, SchemaError, VideoInfo, write_text_atomic
from pydantic import BaseModel, Field, TypeAdapter

from .names import Rename, reapply


class Entry(BaseModel):
    """목록의 한 줄. 결과 파일을 모두 열지 않고 목록을 그리려고 따로 적어 둔다."""

    fingerprint: str
    name: str
    path: str
    duration: float = 0.0
    analyzed_at: str | None = None
    model_version: str | None = None
    commentary: int = 0
    renames: list[Rename] = Field(default_factory=list)

    @property
    def missing(self) -> bool:
        return not Path(self.path).is_file()


_ENTRIES = TypeAdapter(list[Entry])


class Library:
    def __init__(self) -> None:
        self.folder = sub("analysis")
        self._index = sub("client") / "videos.json"
        rows = self._read()
        self._rows: dict[str, Entry] = {e.fingerprint: e for e in rows}

    def _read(self) -> list[Entry]:
        """깨진 줄만 빼고 읽는다. 통째로 못 읽으면 결과 파일에서 다시 만든다 (scan)."""
        try:
            raw = json.loads(self._index.read_bytes())
        except (OSError, ValueError):
            return []
        rows = []
        for x in raw if isinstance(raw, list) else []:
            try:
                rows.append(Entry.model_validate(x))
            except ValueError:
                continue
        return rows

    def file(self, fingerprint: str) -> Path:
        return self.folder / f"{fingerprint}.json"

    def recent(self) -> list[Entry]:
        """최근에 연 것부터."""
        return list(reversed(self._rows.values()))

    def get(self, fingerprint: str) -> Entry | None:
        return self._rows.get(fingerprint)

    def analyzed(self, e: Entry) -> bool:
        return e.analyzed_at is not None and self.file(e.fingerprint).is_file()

    def touch(self, info: VideoInfo) -> Entry:
        """영상을 연 것을 적는다. 파일이 옮겨졌으면 새 위치로 바뀐다."""
        e = self._rows.pop(info.fingerprint, None) or Entry(fingerprint=info.fingerprint, name=info.name, path=info.path)
        e.name, e.path, e.duration = info.name, info.path, info.duration
        self._rows[info.fingerprint] = e
        self._write()
        return e

    def load(self, fingerprint: str) -> AnalysisResult | None:
        """저장된 결과. 없으면 None이고, 있지만 열 수 없으면 SchemaError."""
        p = self.file(fingerprint)
        if not p.is_file():
            return None
        try:
            return AnalysisResult.load(p)
        except SchemaError:
            raise
        except (ValueError, AttributeError) as e:
            raise SchemaError("저장된 분석 결과가 깨져 있습니다") from e

    def save(self, r: AnalysisResult) -> None:
        r.save(self.file(r.video.fingerprint))
        e = self._rows.get(r.video.fingerprint) or self.touch(r.video)
        e.analyzed_at, e.model_version, e.commentary = r.created_at, r.model_version, len(r.commentary)
        self._write()

    def save_new(self, r: AnalysisResult) -> None:
        """새로 분석한 결과를 저장한다. 전에 고친 선수 이름은 그대로 이어진다."""
        if e := self._rows.get(r.video.fingerprint):
            reapply(r, e.renames)
        self.save(r)

    def add_renames(self, fingerprint: str, renames: list[Rename]) -> None:
        if e := self._rows.get(fingerprint):
            fixed = {(round(x.t, 1), x.slot): x for x in [*e.renames, *renames]}
            e.renames = list(fixed.values())
            self._write()

    def forget(self, fingerprint: str) -> None:
        """목록에서 빼고 분석 결과 파일을 지운다. 영상은 그대로 둔다."""
        self._rows.pop(fingerprint, None)
        self.file(fingerprint).unlink(missing_ok=True)
        self._write()

    def scan(self) -> list[Entry]:
        """목록에 빠진 결과 파일을 찾는다. 파일을 모두 읽으므로 다른 스레드에서 부른다."""
        out = []
        for p in sorted(self.folder.glob("*.json"), key=lambda x: x.stat().st_mtime):
            if p.stem in self._rows:
                continue
            try:
                r = AnalysisResult.load(p)
            except (ValueError, AttributeError, OSError):
                continue
            if r.video.fingerprint == p.stem:
                out.append(
                    Entry(
                        fingerprint=p.stem, name=r.video.name, path=r.video.path, duration=r.video.duration,
                        analyzed_at=r.created_at, model_version=r.model_version, commentary=len(r.commentary),
                    )
                )
        return out

    def add(self, found: list[Entry]) -> None:
        new = {e.fingerprint: e for e in found if e.fingerprint not in self._rows}
        if new:
            # 언제 열었는지 알 수 없으므로 목록의 맨 아래로 보낸다
            self._rows = {**new, **self._rows}
            self._write()

    def _write(self) -> None:
        write_text_atomic(self._index, _ENTRIES.dump_json(list(self._rows.values()), indent=1).decode())

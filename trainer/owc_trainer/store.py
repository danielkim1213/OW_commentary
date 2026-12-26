"""학습 프로그램의 저장소. 영상 목록, 받아쓴 글, 라벨, 검수한 문장을 한 파일(SQLite)에 모은다.

검수한 기록은 사용자가 몇 시간씩 들여 만든 것이라 가장 귀하다. 그래서 모든 저장은 한 번에 끝나거나
아예 되지 않게 하고, 프로그램을 켤 때마다 하루에 한 번 사본을 남긴다.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

from owc_core.heroes import HeroTable, default_table, load_table
from owc_core.paths import sub
from owc_core.schema import AnalysisResult, SourceKind, TrainingExample, VideoInfo, now_iso, write_text_atomic
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)
KEEP_BACKUPS = 14


class VideoItem(BaseModel):
    """등록한 영상 하나. 영상 파일은 옮기거나 복사하지 않고 자리만 기억한다."""

    id: str
    """owc_core.video.fingerprint. 파일 이름이 바뀌어도 같다."""
    info: VideoInfo
    title: str
    kind: SourceKind = SourceKind.COACHING
    season: str | None = None
    subtitles: list[str] = Field(default_factory=list)
    """함께 넣은 자막 파일들의 자리."""
    note: str = ""
    added_at: str = Field(default_factory=now_iso)

    @property
    def path(self) -> Path:
        return Path(self.info.path)


class Docs:
    """규격이 있는 자료(pydantic 모델)를 종류와 id로 넣고 꺼낸다. 여러 스레드에서 함께 써도 된다.

    종류(kind) 이름은 쓰는 쪽에서 정한다. 그림처럼 큰 자료는 blob에 따로 넣고 필요할 때만 꺼낸다.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._all: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        with self._db as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS docs (kind TEXT NOT NULL, id TEXT NOT NULL, video TEXT, body TEXT NOT NULL, "
                "blob BLOB, updated_at TEXT NOT NULL, PRIMARY KEY (kind, id))"
            )
            db.execute("CREATE INDEX IF NOT EXISTS docs_video ON docs (kind, video)")

    @property
    def _db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(self.path, timeout=20, check_same_thread=False)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            self._local.db = db
            with self._lock:
                self._all.append(db)
        return db

    def put(self, kind: str, id: str, item: BaseModel, *, video: str | None = None, blob: bytes | None = None) -> None:
        self.put_many(kind, [(id, item, video, blob)])

    def put_many(self, kind: str, rows: Iterable[tuple[str, BaseModel, str | None, bytes | None]]) -> None:
        """한꺼번에 저장한다. 하나라도 실패하면 모두 되돌린다. blob이 None이면 이미 있던 blob을 그대로 둔다."""
        now = now_iso()
        with self._db as db:
            db.executemany(
                "INSERT INTO docs (kind, id, video, body, blob, updated_at) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (kind, id) DO UPDATE SET video = excluded.video, body = excluded.body, "
                "blob = COALESCE(excluded.blob, docs.blob), updated_at = excluded.updated_at",
                [(kind, i, v, m.model_dump_json(), b, now) for i, m, v, b in rows],
            )

    def get(self, kind: str, id: str, cls: type[T]) -> T | None:
        row = self._db.execute("SELECT body FROM docs WHERE kind = ? AND id = ?", (kind, id)).fetchone()
        return cls.model_validate_json(row[0]) if row else None

    def all(self, kind: str, cls: type[T], video: str | None = None) -> list[T]:
        """id 순서로 돌려준다."""
        q, a = "SELECT body FROM docs WHERE kind = ?", [kind]
        if video is not None:
            q, a = q + " AND video = ?", [kind, video]
        return [cls.model_validate_json(r[0]) for r in self._db.execute(q + " ORDER BY id", a)]

    def blob(self, kind: str, id: str) -> bytes | None:
        row = self._db.execute("SELECT blob FROM docs WHERE kind = ? AND id = ?", (kind, id)).fetchone()
        return row[0] if row else None

    def count(self, kind: str, video: str | None = None) -> int:
        q, a = "SELECT COUNT(*) FROM docs WHERE kind = ?", [kind]
        if video is not None:
            q, a = q + " AND video = ?", [kind, video]
        return self._db.execute(q, a).fetchone()[0]

    def tally(self, kind: str) -> dict[str, int]:
        """검수 상태마다 몇 개인지. 내용을 하나씩 읽어 들이지 않고 저장소가 바로 센다."""
        q = "SELECT json_extract(body, '$.approval.status'), COUNT(*) FROM docs WHERE kind = ? GROUP BY 1"
        return {k: n for k, n in self._db.execute(q, (kind,)) if k}

    def newest(self, kind: str) -> str:
        """가장 최근에 승인한 때. 없으면 빈 글."""
        q = "SELECT MAX(json_extract(body, '$.approval.decided_at')) FROM docs WHERE kind = ? AND json_extract(body, '$.approval.status') = 'approved'"
        return self._db.execute(q, (kind,)).fetchone()[0] or ""

    def videos_with(self, kind: str) -> set[str]:
        """이 종류의 자료가 하나라도 있는 영상들."""
        return {r[0] for r in self._db.execute("SELECT DISTINCT video FROM docs WHERE kind = ?", (kind,)) if r[0]}

    def filled(self, kind: str, ending: str, field: str) -> set[str]:
        """id가 ending으로 끝나는 자료 가운데 field 목록이 비어 있지 않은 영상들."""
        q = "SELECT video FROM docs WHERE kind = ? AND id LIKE ? AND json_array_length(body, '$.' || ?) > 0"
        return {r[0] for r in self._db.execute(q, (kind, "%" + ending, field))}

    def remove(self, kind: str, ids: Iterable[str]) -> None:
        with self._db as db:
            db.executemany("DELETE FROM docs WHERE kind = ? AND id = ?", [(kind, i) for i in ids])

    def backup(self, dst: Path) -> None:
        """쓰는 중에도 온전한 사본을 만든다."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.unlink(missing_ok=True)
        out = sqlite3.connect(tmp)
        try:
            self._db.backup(out)
        finally:
            out.close()
        tmp.replace(dst)

    def close(self) -> None:
        with self._lock:
            for db in self._all:
                db.close()
            self._all.clear()
        self._local = threading.local()


class Store:
    """모든 화면이 함께 쓰는 저장소 하나."""

    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder) if folder else sub("trainer")
        self.docs = Docs(self.folder / "trainer.sqlite")
        self._read = lru_cache(maxsize=4)(self._load_analysis)

    def close(self) -> None:
        self.docs.close()

    def daily_backup(self) -> Path | None:
        """오늘 사본이 아직 없으면 만든다. 오래된 사본은 KEEP_BACKUPS개만 남긴다."""
        box = self.folder / "backup"
        dst = box / f"trainer-{date.today():%Y%m%d}.sqlite"
        if dst.exists():
            return None
        self.docs.backup(dst)
        for old in sorted(box.glob("trainer-*.sqlite"))[:-KEEP_BACKUPS]:
            old.unlink()
        return dst

    # ---------------------------------------------------------------- 영상

    def videos(self) -> list[VideoItem]:
        """최근에 넣은 것부터."""
        return sorted(self.docs.all("video", VideoItem), key=lambda v: v.added_at, reverse=True)

    def video(self, id: str) -> VideoItem | None:
        return self.docs.get("video", id, VideoItem)

    def save_video(self, v: VideoItem) -> None:
        self.docs.put("video", v.id, v, video=v.id)

    def remove_video(self, id: str) -> None:
        """목록에서만 뺀다. 영상 파일과, 이 영상에서 승인한 자료는 남는다."""
        self.docs.remove("video", [id])

    # ---------------------------------------------------------------- 분석 결과

    def analysis_path(self, id: str) -> Path:
        return self.folder / "analysis" / f"{id}.json"

    def analysis(self, id: str) -> AnalysisResult | None:
        """분석 결과. 같은 결과를 여러 화면이 함께 보므로, 고칠 때는 model_copy(deep=True)로 베껴서 고친 뒤 save_analysis를 부른다."""
        p = self.analysis_path(id)
        return self._read(p, p.stat().st_mtime_ns) if p.is_file() else None

    @staticmethod
    def _load_analysis(path: Path, _stamp: int) -> AnalysisResult:
        return AnalysisResult.load(path)

    def save_analysis(self, id: str, r: AnalysisResult) -> None:
        r.save(self.analysis_path(id))

    # ---------------------------------------------------------------- 문장

    def examples(self, video: str | None = None) -> list[TrainingExample]:
        """검수 상태와 상관없이 모두, 영상과 시간 순서로. 학습에 넣기 전에는 반드시 schema.require_trainable을 거친다."""
        out = self.docs.all("example", TrainingExample, video)
        return sorted(out, key=lambda e: (e.source_video, e.start, e.id))

    def example(self, id: str) -> TrainingExample | None:
        return self.docs.get("example", id, TrainingExample)

    def save_examples(self, items: Iterable[TrainingExample]) -> None:
        self.docs.put_many("example", [(e.id, e, e.source_video, None) for e in items])

    def save_example(self, e: TrainingExample) -> None:
        self.save_examples([e])

    def remove_examples(self, ids: Iterable[str]) -> None:
        self.docs.remove("example", ids)

    # ---------------------------------------------------------------- 영웅 자료표와 설정

    @property
    def hero_table_path(self) -> Path:
        return self.folder / "heroes.json"

    def hero_table(self) -> HeroTable:
        """사용자가 고친 표가 있으면 그것, 없으면 프로그램에 들어 있는 표."""
        return load_table(self.hero_table_path) if self.hero_table_path.is_file() else default_table()

    def save_hero_table(self, t: HeroTable) -> None:
        write_text_atomic(self.hero_table_path, t.model_dump_json(indent=1))

    def setting(self, key: str, default: Any = None) -> Any:
        return self._settings().get(key, default)

    def set_setting(self, key: str, value: Any) -> None:
        write_text_atomic(self.folder / "settings.json", json.dumps(self._settings() | {key: value}, ensure_ascii=False, indent=1))

    def _settings(self) -> dict[str, Any]:
        try:
            return json.loads((self.folder / "settings.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

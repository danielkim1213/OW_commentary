from __future__ import annotations

import hashlib
import inspect
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from owc_core.analyze import Cancelled
from owc_core.fixtures.demo import demo_analysis
from owc_core.heroes import default_table
from owc_core.schema import CommentaryKind
from owc_trainer.speech import asr
from owc_trainer.speech.align import assign, compare, cut_like, differs, find_shift, timed
from owc_trainer.speech.asr import listen
from owc_trainer.speech.draft import best_base, build, merge, reasons, split
from owc_trainer.speech.glossary import Glossary, Term
from owc_trainer.speech.model import Cue, Draft, Line, Source, Track, Word
from owc_trainer.speech.sentences import ends_sentence, group, guess_kind, skip_reason
from owc_trainer.speech.subtitles import SubtitleError, read_subtitles

TABLE = default_table()
TALK = [
    (5.0, 8.0, "지금 겐지가 뒤로 돌아서 들어왔습니다"),
    (8.2, 11.0, "이럴 때는 뭉치지 말고 흩어져야 합니다"),
    (14.0, 17.0, "키리코가 먼저 잡혔습니다"),
    (18.5, 22.0, "여기서 욕심내지 말고 거점으로 빠지는 게 좋습니다"),
    (24.0, 27.0, "시그마 궁극기가 거의 다 찼습니다"),
    (30.0, 33.5, "라인하르트가 앞에 서 줘야 우리 팀이 들어갈 수 있습니다"),
]


def cues(rows=TALK, shift: float = 0.0) -> list[Cue]:
    return [Cue(start=a + shift, end=b + shift, text=s) for a, b, s in rows]


def heard(rows=TALK, p: float = 0.9, **swaps: str) -> Track:
    """가짜 음성 인식. 낱말마다 시각이 있고, swaps에 적은 낱말은 잘못 듣는다."""
    words = [
        w.model_copy(update={"text": swaps.get(w.text, w.text), "p": 0.2 if w.text in swaps else p}) for w in timed(cues(rows))
    ]
    return Track(id="asr", source=Source.ASR, name="음성 인식", human=False,
        cues=[Cue(start=5, end=34, text=" ".join(w.text for w in words), words=words)])


def file(rows=TALK, shift: float = 0.0, id: str = "file-1") -> Track:
    return Track(id=id, source=Source.FILE, name="자막.srt", cues=cues(rows, shift))


def make(*tracks: Track, terms=(), d: Draft | None = None) -> Draft:
    return build(d or Draft(video="v"), list(tracks), Glossary([Term(wrong=a, right=b) for a, b in terms], TABLE))


# ---------------------------------------------------------------- 자막 파일

SRT = "1\n00:00:05,000 --> 00:00:08,000\n<i>지금 겐지가</i>\n뒤로 돌아요\n\n2\n00:00:09.5 --> 00:00:11,000\n{\\an8}(편집자 말)\n\n"
AUTO = """WEBVTT
Kind: captions
Language: ko

00:00:01.000 --> 00:00:03.000 align:start position:0%
 
자<00:00:01.500><c> 지금은</c><00:00:02.000><c> 들어가면</c>

00:00:03.000 --> 00:00:03.010 align:start position:0%
자 지금은 들어가면
 

00:00:03.010 --> 00:00:05.000 align:start position:0%
자 지금은 들어가면
안<00:00:03.600><c> 됩니다</c>

00:00:05.000 --> 00:00:05.010 align:start position:0%
안 됩니다
 

00:00:05.010 --> 00:00:07.000 align:start position:0%
안 됩니다
[음악]
"""
ASS = """[Script Info]
Title: 시험
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,설명
Dialogue: 0,0:00:05.00,0:00:08.50,Default,,0,0,0,,{\\fad(100,100)}지금, 겐지가\\N뒤로 돌아요
Dialogue: 0,0:00:09.00,0:00:10.00,Default,,0,0,0,,{\\p1}m 0 0 l 100 0{\\p0}
"""


def read(tmp_path, text: str | bytes, name: str = "a.srt", encoding: str = "utf-8") -> Track:
    (tmp_path / name).write_bytes(text if isinstance(text, bytes) else text.encode(encoding))
    return read_subtitles(tmp_path / name)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949", "utf-16"])
def test_srt_in_every_encoding(tmp_path, encoding):
    t = read(tmp_path, SRT, encoding=encoding)
    assert [(c.start, c.end, c.text, c.note) for c in t.cues] == [(5.0, 8.0, "지금 겐지가 뒤로 돌아요", False), (9.5, 11.0, "(편집자 말)", True)]
    assert t.human


def test_rolling_auto_captions_are_not_repeated(tmp_path):
    t = read(tmp_path, AUTO, "a.vtt")
    assert [c.text for c in t.cues] == ["자 지금은 들어가면", "안 됩니다"] and not t.human
    assert [(w.text, w.start) for w in t.cues[1].words] == [("안", 3.01), ("됩니다", 3.6)]


def test_overlapping_srt_lines_are_cut(tmp_path):
    rows = [f"{n + 1}\n00:00:{n * 2:02d},000 --> 00:00:{n * 2 + 4:02d},000\n말 {n}번째\n" for n in range(6)]
    t = read(tmp_path, "\n".join(rows))
    assert [(c.start, c.end) for c in t.cues][:3] == [(0, 2), (2, 4), (4, 6)] and not t.human


def test_ass(tmp_path):
    assert [(c.start, c.end, c.text) for c in read(tmp_path, ASS, "a.ass").cues] == [(5.0, 8.5, "지금, 겐지가 뒤로 돌아요")]


def test_broken_files(tmp_path):
    # 번호와 빈 줄이 빠지고, 글자가 하나 깨지고, 끝이 잘린 파일
    raw = "00:00:01,000 --> 00:00:02,000\n앞으로 가요\n00:00:03,000 --> 00:00:01,000\n뒤로 가요\n00:00:0".encode()
    t = read(tmp_path, raw.replace("앞".encode(), "앞".encode() + b"\xff"))
    assert [(c.text, c.start < c.end) for c in t.cues] == [("앞으로 가요", True), ("뒤로 가요", True)]
    for bad in (b"", b"no subtitles here", bytes(range(128, 256)) * 20):
        with pytest.raises(SubtitleError):
            read(tmp_path, bad)
    with pytest.raises(SubtitleError):
        read_subtitles(tmp_path / "없는 파일.srt")


# ---------------------------------------------------------------- 견주기


def test_compare_by_word():
    p = compare("지금 켄지가 들어 가면 안 됩니다.", "지금 겐지가 들어가면 어 안 됩니다")
    assert [(x.a, x.b) for x in p if not x.same] == [("켄지가", "겐지가"), ("", "어")]
    assert [x.matters for x in p if not x.same] == [True, False]
    assert " ".join(x.a for x in p if x.a) == "지금 켄지가 들어 가면 안 됩니다."


@pytest.mark.parametrize("a,b,want", [
    ("두 명 남았습니다", "2명 남았습니다", False), ("5대 4", "5 대 4", False), ("왼쪽으로", "오른쪽으로", True), ("", "들어가", True),
    ("그 이제 갑니다", "갑니다", False), ("가면 안 됩니다", "가면 됩니다", True),
])
def test_what_counts_as_different(a, b, want):
    assert differs(a, b) is want


def test_cut_like():
    b = "지금 켄지가 뒤로 들어왔습니다"
    assert b[: cut_like("지금 겐지가 뒤로 들어왔습니다", b, 6)] == "지금 켄지가 "
    assert cut_like("가나 다라", "", 2) == 0


@pytest.mark.parametrize("shift", [0.0, 1.4, -2.0])
def test_shifted_subtitles_are_found(shift):
    got = find_shift(timed(cues(shift=shift)), timed(cues()))
    assert got == pytest.approx(-shift, abs=0.11)
    assert find_shift(timed(cues()), timed([Cue(start=5, end=9, text="전혀 다른 이야기를 하는 글")])) is None


def test_words_go_to_the_right_line():
    rows = [(0, 2, "들어가세요"), (2, 4, "들어가세요"), (10, 12, "빠지세요")]
    words = timed(cues([(0.3, 2, "들어가세요"), (2.4, 4, "들어가세오"), (6, 7, "이 말은 자막에 없습니다"), (10, 12, "빠지세요")]))
    got, lost = assign(cues(rows), words)
    assert [" ".join(w.text for w in ws) for ws in got] == ["들어가세요", "들어가세오", "빠지세요"]
    assert " ".join(w.text for w in lost) == "이 말은 자막에 없습니다"


def test_an_hour_of_talk_is_matched_quickly():
    rows = [(n * 4.0, n * 4 + 3.5, f"{n}번 {TALK[n % 6][2]}") for n in range(900)]
    t0 = time.perf_counter()
    d = make(file(rows, 1.0), heard(rows, 겐지가="켄지가"))
    assert time.perf_counter() - t0 < 20
    assert len(d.lines) == 900 and sum("자료끼리 다름" in reasons(x) for x in d.lines) == 150


# ---------------------------------------------------------------- 초안


def test_human_subtitles_are_the_base_and_speech_is_the_check():
    f = file(shift=1.4)
    d = make(heard(겐지가="켄지가"), f)
    assert d.base == "file-1" and f.shift == pytest.approx(-1.4, abs=0.11)
    assert [x.text for x in d.lines] == [s for _, _, s in TALK] and d.lines[0].start == pytest.approx(5.0, abs=0.11)
    assert d.lines[0].heard["asr"].startswith("지금 켄지가") and [bool(reasons(x)) for x in d.lines] == [True] + [False] * 5


def test_glossary_is_applied_and_reported():
    d = make(heard(겐지가="켄지가"), file(), terms=[("켄지", "겐지")])
    assert not any(reasons(x) for x in d.lines)
    d = make(heard(겐지가="켄지가"), terms=[("켄지", "겐지")])
    assert d.lines[0].text.startswith("지금 겐지가") and d.lines[0].raw.startswith("지금 켄지가") and d.lines[0].fixes[0].after == "겐지가"


def test_low_confidence_and_missing_speech():
    d = make(heard(시그마="식마"))
    assert [x.text for x in d.lines if "확신 낮음" in reasons(x)] == ["식마 궁극기가 거의 다 찼습니다"]
    d = make(heard(), file([r for r in TALK if r[0] != 14.0]))
    extra = [x for x in d.lines if x.extra]
    assert [x.text for x in extra] == ["키리코가 먼저 잡혔습니다"] and reasons(extra[0]) == ["빠진 말"] and not extra[0].used


def test_partial_subtitles_do_not_replace_speech():
    assert best_base([heard(), file(TALK[:1])]).id == "asr"
    assert best_base([heard(), file()]).id == "file-1"
    burned = Track(id="burned", source=Source.BURNED, name="영상 속 자막", cues=cues())
    assert best_base([heard(), burned]).id == "burned" and best_base([burned, file()]).id == "file-1"


def test_captions_in_the_picture_are_read_through_core(monkeypatch):
    import owc_core.captions as captions
    from owc_trainer.speech.burned import BurnedError, read_burned

    box = (0.1, 0.8, 0.5, 0.1)
    said = [captions.Caption(start=5, end=8, text="-` 겐지가 옵니다", confidence=0.7, box=box),
        captions.Caption(start=6, end=8, text="*좋은 자리*", kind="note", box=box)]
    monkeypatch.setattr(captions, "read_captions", lambda path, *, region, progress, cancel: said if region is None else [])
    t = read_burned("a.mp4", None, lambda x, s: None, threading.Event())
    d = make(t)
    assert [(x.text, x.note, reasons(x)) for x in d.lines] == [("겐지가 옵니다", False, ["확신 낮음"]), ("*좋은 자리*", True, [])]
    with pytest.raises(BurnedError, match="범위"):
        read_burned("a.mp4", box, lambda x, s: None, threading.Event())


def test_notes_stay_apart():
    burned = Track(id="burned", source=Source.BURNED, name="", cues=[*cues(), Cue(start=6, end=9, text="이건 편집자 생각", note=True)])
    d = make(heard(), burned)
    note = [x for x in d.lines if x.note]
    assert [x.text for x in note] == ["이건 편집자 생각"] and len(d.lines) == 7 and not note[0].used
    assert not any("편집자" in u.text for u in group(d.lines))


def test_checked_lines_survive_a_new_source_and_a_new_base():
    d = make(heard())
    first = d.lines[0].model_copy(update={"text": "내가 고친 말", "checked": True})
    d = make(heard(), file(), d=d.model_copy(update={"lines": [first, *d.lines[1:]]}))
    assert d.base == "file-1" and d.lines[0].text == "내가 고친 말" and d.lines[0].checked and len(d.lines) == 6
    d = make(heard(), file(), d=d.model_copy(update={"base": "asr", "base_fixed": True}))
    assert d.base == "asr" and [x.text for x in d.lines][0] == "내가 고친 말" and len(d.lines) == 6
    assert set(d.lines[0].heard) == {"file-1"}


def test_split_and_merge():
    d = make(heard(겐지가="켄지가"), file())
    x = d.lines[0]
    a, b = split(x, x.text.index("뒤로"), {x.id for x in d.lines}, heard().cues[0].words)
    assert (a.text, b.text) == ("지금 겐지가", "뒤로 돌아서 들어왔습니다") and a.end == b.start and a.id != b.id
    assert (a.heard["asr"], b.heard["asr"]) == ("지금 켄지가", "뒤로 돌아서 들어왔습니다")
    m = merge(a, b)
    assert (m.text, m.raw, m.heard, m.start, m.end) == (x.text, x.raw, x.heard, x.start, x.end)
    assert split(x, 0, set()) is None and split(x, len(x.text), set()) is None


# ---------------------------------------------------------------- 문장


def line(a: float, b: float, text: str, **more) -> Line:
    return Line(id=str(a), start=a, end=b, text=text, raw=text, **more)


@pytest.mark.parametrize("word,want", [
    ("합니다", True), ("됩니까", True), ("들어오니까", False), ("빠지세요", True), ("필요", False), ("하죠", True), ("3.", False), ("B.O.B.", False),
    ("빠져.", True), ("그래서", False), ("좋아요?", True), ("니다", False),
])
def test_sentence_endings(word, want):
    assert ends_sentence(word) is want


def test_sentences_are_cut_inside_lines():
    got = group([line(0, 2, "지금 겐지가 뒤로 돌아서"), line(2, 5, "들어왔습니다 이럴 때는"), line(5, 8, "바로 뒤로 빠지셔야 합니다"), line(10, 12, "다음 장면입니다")])
    assert [u.text for u in got] == ["지금 겐지가 뒤로 돌아서 들어왔습니다 이럴 때는 바로 뒤로 빠지셔야 합니다", "다음 장면입니다"]
    got = group([line(0, 6, "여기서 욕심을 내다가 혼자서 앞으로 나가서 상대 다섯 명에게 둘러싸여 잡혔습니다 이런 장면이 정말 많이 나옵니다 기다렸다가 팀과 함께"), line(6, 8, "들어가야 합니다")])
    assert [u.text.split()[-1] for u in got] == ["나옵니다", "합니다"]


def test_reason_stays_with_its_sentence_and_long_pauses_split():
    got = group([line(0, 2, "들어가면 안 됩니다"), line(3, 6, "왜냐하면 상대 궁이 다 있습니다"), line(10, 12, "그리고 여기는")])
    assert [u.text for u in got] == ["들어가면 안 됩니다 왜냐하면 상대 궁이 다 있습니다", "그리고 여기는"]


def test_no_unit_is_too_long():
    got = group([line(n * 2, n * 2 + 2, "쉬지 않고 계속 이어서 말하는 사람의 아주 긴 이야기가") for n in range(40)])
    assert all(len(u.text) <= 150 and u.end - u.start <= 20 for u in got) and sum(len(u.lines) for u in got) == 40


@pytest.mark.parametrize("text,why", [
    ("안녕하세요 여러분 오늘도 반갑습니다", "인사말"), ("구독과 좋아요 부탁드립니다", "구독·홍보"), ("네.", "너무 짧음"),
    ("오늘 날씨가 참 따뜻하네요 커피 한 잔 했습니다", "경기 이야기가 아닌 듯함"), ("이 타이밍은 정말 좋아요 상대 궁이 없습니다", None),
    ("겐지가 용검을 들었습니다", None), ("너무 급하게 하지 마세요", None),
])
def test_skip_advice(text, why):
    assert skip_reason(text, TABLE) == why


@pytest.mark.parametrize("text,kind", [
    ("여기서는 빠져야 합니다", "coach"), ("뒤로 갔어야죠", "coach"), ("혼자 가지 말고 기다리세요", "coach"), ("이건 기다리는 게 좋았을 것 같아요", "coach"),
    ("겐지가 뒤로 들어갑니다", "call"), ("이게 뭐야 갑자기 잡혔습니다", "call"), ("안녕하세요 해설입니다", "call"), ("들어가면 안 돼요", "coach"),
])
def test_kind_from_tone(text, kind):
    assert guess_kind(text, True) == (CommentaryKind(kind), True)
    assert guess_kind("거리 조절이 핵심입니다", False) == (CommentaryKind.CALL, False)


def test_word_model_defaults():
    assert Word(start=0, end=1, text="가").p == 1.0


# ---------------------------------------------------------------- 음성 인식 (모델 없이)


def _child_ok(out, folder, device, compute, path, words) -> None:
    if device == "cuda":
        os._exit(3)  # 그래픽카드 라이브러리가 프로세스째 죽는 경우
    for m in listen(FakeWhisper(), path, words):
        out.put(m)
    out.put(("끝", None))


def _child_bad(out, folder, device, compute, path, words) -> None:
    out.put(("오류", f"RuntimeError: {device}"))


def _child_slow(out, *_a) -> None:
    time.sleep(60)


class FakeWhisper:
    """faster-whisper와 같은 모양으로 답하는 가짜."""

    class hf_tokenizer:  # noqa: N801
        @staticmethod
        def encode(s, add_special_tokens=True):
            return SimpleNamespace(ids=list(s))

    def transcribe(self, audio, **kw):
        self.asked = kw
        inspect.signature(whisper().transcribe).bind(None, audio, **kw)

        def say():
            for a, b, s in TALK[:2]:
                ws = [SimpleNamespace(start=w.start, end=w.end, word=" " + w.text, probability=0.8)
                    for w in timed([Cue(start=a, end=b, text=s)])]
                yield SimpleNamespace(start=a, end=b, text=" " + s, words=ws)

        return say(), SimpleNamespace(duration=20.0)


def whisper():
    return pytest.importorskip("faster_whisper").WhisperModel


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    from owc_core.fixtures.synth import stretched, write_video

    return write_video(tmp_path_factory.mktemp("clip") / "clip.mp4", start=4, end=6, fps=4, place=stretched(320, 180), tone=True)


def test_whisper_is_called_the_way_the_installed_version_expects():
    m = FakeWhisper()
    got = list(listen(m, "a.mp4", ["겐지", "가" * 200, "아나"]))
    assert got[0] == ("길이", 20.0) and got[1][1].words[1].text == "겐지가" and got[1][1].words[1].p == 0.8
    assert m.asked["hotwords"] == "겐지" and m.asked["word_timestamps"]
    inspect.signature(whisper().__init__).bind(None, "folder", device="cpu", compute_type="int8", cpu_threads=4)
    VadOptions = pytest.importorskip("faster_whisper.vad").VadOptions
    VadOptions(**asr.options("")["vad_parameters"])


def test_gpu_failure_falls_back_to_cpu(clip):
    said = []
    t = asr.transcribe(clip, ["겐지"], lambda x, s: said.append((x, s)), threading.Event(), child=_child_ok)
    assert [c.text for c in t.cues] == [s for _, _, s in TALK[:2]] and not t.human
    assert "CPU" in said[-1][1] and said[-1][0] == pytest.approx(11 / 20)


def test_asr_reports_failure_and_can_be_stopped(clip, tmp_path):
    with pytest.raises(asr.AsrError, match="실행하지 못했습니다"):
        asr.transcribe(clip, [], lambda x, s: None, threading.Event(), child=_child_bad)
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    t0 = time.perf_counter()
    with pytest.raises(Cancelled):
        asr.transcribe(clip, [], lambda x, s: None, stop, child=_child_slow)
    assert time.perf_counter() - t0 < 6
    (tmp_path / "bad.mp4").write_bytes(b"x")
    with pytest.raises(asr.AsrError):
        asr.transcribe(tmp_path / "bad.mp4", [], lambda x, s: None, stop)


def test_hints_start_with_heroes_in_this_video():
    got = asr.hints(TABLE, [Term(wrong="켄지", right="겐지"), Term(wrong="화몰", right="화물칸")], demo_analysis())
    assert got.index("겐지") < got.index("화물칸") < got.index("트레이서") and len(got) == len(set(got))


@pytest.fixture
def files(tmp_path):
    """끊기고, 이어 받을 수 있는 작은 파일 서버."""
    body = {"/model.bin": os.urandom(700_000), **{f"/{n}": b"{}" for n in asr.SMALL}}
    calls: list[tuple[str, str | None]] = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            data, want = body[self.path], self.headers.get("Range")
            calls.append((self.path, want))
            start = int(want[6:-1]) if want else 0
            self.send_response(206 if want else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            cut = 300_000 if self.path == "/model.bin" and len([c for c in calls if c[0] == self.path]) < 3 else len(data)
            self.wfile.write(data[start : start + cut])

        def log_message(self, *_a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", body["/model.bin"], calls
    s.shutdown()


def test_download_resumes_and_checks_the_file(files, tmp_path, monkeypatch):
    url, data, calls = files
    monkeypatch.setattr(asr, "WAIT", 0.01)
    folder, go = tmp_path / "asr", threading.Event()
    with pytest.raises(asr.AsrError, match="깨졌습니다"):
        asr.download(lambda x, s: None, go, folder, url, len(data), "0" * 64)
    assert not asr.ready(folder) and not (folder / "model.bin.part").exists()
    asked = [c[1] for c in calls if c[0] == "/model.bin"]
    assert asked[0] is None and len(asked) == 3 and all(a.startswith("bytes=") for a in asked[1:])
    seen = []
    asr.download(lambda x, s: seen.append(x), go, folder, url, len(data), hashlib.sha256(data).hexdigest())
    assert asr.ready(folder) and (folder / "model.bin").read_bytes() == data and seen[-1] == 1.0
    go.set()
    with pytest.raises(Cancelled):
        asr.download(lambda x, s: None, go, tmp_path / "other", url, len(data), "")


def test_smi_in_korean_encoding(tmp_path):
    raw = """<SAMI><HEAD></HEAD><BODY>
<SYNC Start=5000><P Class=KRCC>지금 겐지가<br>뒤로 돌아요
<SYNC Start=5000><P Class=ENCC>Genji flanks
<SYNC Start=8000><P Class=KRCC>&nbsp;
<SYNC Start=9500><P Class=KRCC>빠지세요
</BODY></SAMI>"""
    t = read(tmp_path, raw, "a.smi", "cp949")
    assert [(c.start, c.end, c.text) for c in t.cues] == [(5.0, 8.0, "지금 겐지가 뒤로 돌아요"), (9.5, 11.5, "빠지세요")]

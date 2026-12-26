"""자막 파일과 경기 리포트."""

import re
from html.parser import HTMLParser

from fakes import long_result, rich_result

from owc_client.describe import unread, why_no_coaching
from owc_client.export import free_path
from owc_client.export.report import build_report
from owc_client.export.srt import build_srt
from owc_core.heroes import default_table
from owc_core.schema import CommentaryKind

T = default_table()
BAD = "<script>alert('x')</script>"


def test_srt_times_and_kinds():
    r = rich_result()
    text = build_srt(r, [CommentaryKind.COACH])
    assert text.startswith("1\n00:00:07,000 --> 00:00:13,000\n[COPPER] 지금은 거리를 벌리고")
    assert text.count("-->") == 5
    both = build_srt(r, list(CommentaryKind))
    assert both.count("-->") == len(r.commentary)
    starts = re.findall(r"^(\S+) -->", both, re.M)
    assert starts == sorted(starts)
    r.commentary[0].text = "줄\n바꿈 <i>"
    assert "줄 바꿈 ‹i›" in build_srt(r, list(CommentaryKind))


class Tags(HTMLParser):
    """열고 닫은 짝이 맞는지 본다."""

    VOID = {"meta", "rect", "br"}

    def __init__(self):
        super().__init__()
        self.open, self.seen, self.text = [], set(), []

    def handle_starttag(self, tag, attrs):
        self.seen.add(tag)
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.seen.add(tag)

    def handle_endtag(self, tag):
        if tag not in self.VOID:
            assert self.open.pop() == tag, tag

    def handle_data(self, data):
        self.text.append(data)


def parse(page: str) -> Tags:
    t = Tags()
    t.feed(page)
    t.close()
    assert t.open == []
    return t


def test_report_has_every_part():
    r = rich_result()
    page = build_report(r, T)
    text = " ".join(parse(page).text)
    for word in ("교전별 요약", "주요 사건", "코칭 모음", "분석하지 못한 구간", "교전 2", "레드 승", "LANTERN", "경기 화면이 아님", "상태 표시가 안 보임", "끊김"):
        assert word in text, word
    assert "http" not in page  # 인터넷 없이 열려야 한다
    assert "모델의 답이 사실과 달라" in text and r.notes[0] in text


def test_report_names_the_first_death_of_each_fight():
    page = build_report(rich_result(), T)
    assert "교전 첫 사망" in page and "PEBBLE(키리코)" in page.split("첫 사망 ")[1][:80]


def test_report_escapes_everything_it_did_not_write():
    r = rich_result()
    r.video.name = r.model_version = r.rosters[0].names[0] = r.rosters[0].team_left = BAD
    r.notes = [BAD]
    for c in r.commentary:
        c.text = BAD
    for e in r.events:
        e.data = {k: BAD if isinstance(v, str) else v for k, v in e.data.items()}
    r.frames[-1].slots[0].hero = BAD
    page = build_report(r, T)
    assert "script" not in parse(page).seen and "<script" not in page and "&lt;script&gt;" in page


def test_report_does_not_invent_unread_values():
    r = rich_result()
    for f in r.frames:
        f.slots = [s.model_copy(update={"ult": None, "hero": None}) for s in f.slots]
    r.events = [e for e in r.events if e.slot is None]
    r.commentary = []
    text = " ".join(parse(build_report(r, T)).text)
    assert text.count("모름") > 20 and "해설을 아직 만들지 않았습니다" in text
    r.frames, r.segments, r.events, r.views, r.rosters = [], [], [], [], []
    parse(build_report(r, T))


def test_long_report_is_complete():
    r = long_result()
    page = build_report(r, T)
    parse(page)
    assert page.count("<article>") >= 30


def test_unread_parts():
    assert [(a, b) for a, b, _ in unread(rich_result())] == [(0.0, 4.0), (34.0, 37.0)]


def test_reason_for_no_coaching():
    r = rich_result()
    assert "아직 해설을" in why_no_coaching(r, [], [(0, 60, 0)])
    assert "시점이 나오지 않습니다" in why_no_coaching(r, r.commentary, [(0, 60, 8)])
    assert "4초도 이어지지" in why_no_coaching(r, r.commentary, [(0, 60, 7)])


def test_saving_twice_keeps_both(tmp_path):
    a = free_path(tmp_path, "내 경기: 1/2.리포트.html")
    a.write_text("x")
    b = free_path(tmp_path, "내 경기: 1/2.리포트.html")
    assert a.name == "내 경기_ 1_2.리포트.html" and b.name == "내 경기_ 1_2.리포트 (2).html"

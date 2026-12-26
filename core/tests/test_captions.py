"""가짜 자막을 새긴 영상을 읽어 정답과 비교한다."""

import threading

import cv2
import numpy as np
import pytest

from owc_core import captions
from owc_core.analyze import Cancelled
from owc_core.captions import DEFAULT_REGION, Caption, CaptionKind, read_captions
from owc_core.fixtures.captions import SUBS, WHITE, YELLOW, Look, Sub, write_captioned
from owc_core.fixtures.synth import FONTS
from owc_core.hud.ocr import OcrUnavailable, shared_ocr
from owc_core.hud.text import similarity
from owc_core.schema import CommentaryItem
from owc_core.video import VideoError

pytestmark = pytest.mark.xdist_group("captions")
TWO = (
    Sub(5.0, 6.6, "탱커가 앞을 막아 주는 동안\n옆을 노려야 합니다."), Sub(6.6, 8.0, "조금만 기다렸다가 들어가죠."),
    Sub(8.4, 10.0, "궁극기를 아껴 두었다가\n다음 교전에 씁시다."),
)


@pytest.fixture(scope="module", autouse=True)
def ocr():
    try:
        return shared_ocr()
    except OcrUnavailable as e:
        pytest.skip(str(e))


def check(got: list[Caption], want: list[Sub], alike: float = 0.9, late: float = 0.11) -> None:
    assert [c.text for c in got if c.box[2] <= 0 or not 0 <= c.confidence <= 1] == []
    assert len(got) == len(want), [c.text for c in got]
    for s in want:
        text = " ".join(s.text.split())
        c = max(got, key=lambda c: similarity(c.text, text))
        assert similarity(c.text, text) >= alike, (c.text, text)
        assert abs(c.start - s.start) <= late and abs(c.end - s.end) <= late, (text, c.start, c.end)
        assert c.kind is (CaptionKind.NOTE if s.color != WHITE or text[0] == "*" else CaptionKind.SPEECH), text
        x, y, w, h = c.box
        assert abs(x + w / 2 - 0.5) < 0.02 and y - 0.02 < s.y < y + h + 0.02


@pytest.mark.parametrize("name,size,look", [
    ("보통", (1920, 1080), Look()),
    ("720p", (1280, 720), Look()),
    ("1440p", (2560, 1440), Look()),
    ("작은 글자", (1920, 1080), Look(size=36, border=3)),
    ("굵은 고딕, 얇은 테두리", (1920, 1080), Look("H2GTRE.TTF", 60, 2)),
    ("얇은 굴림", (1920, 1080), Look("gulim.ttc", 52, 4)),
    ("테두리 없이 검은 띠", (1920, 1080), Look(size=46, border=0, band=150)),
])
def test_every_look_reads_the_same(tmp_path, name, size, look):
    if not (FONTS / look.font).is_file():
        pytest.skip(f"{look.font} 글꼴이 없습니다")
    # 숫자와 부호가 나오는 뒷부분은 두 모양에서만 본다. 나머지는 시간을 아낀다
    end = 13.9 if name in ("보통", "얇은 굴림") else 9.7
    want = write_captioned(tmp_path / "v.mp4", end=end, look=look, w=size[0], h=size[1])
    got = read_captions(tmp_path / "v.mp4", workers=1)
    check(got, want)
    assert got == sorted(got, key=lambda c: c.start)
    spaces = np.mean([c.text.count(" ") == s.text.count(" ") for c, s in zip(got, want)])
    assert spaces >= 0.7


def test_main_color_is_speech_and_two_lines_are_one(tmp_path):
    """가장 많이 쓴 색이 말 자막이다. 흰색이 아니어도 된다."""
    cyan = tuple(Sub(s.start, s.end, s.text, (120, 255, 255), 0.85) for s in TWO)
    want = write_captioned(tmp_path / "v.mp4", 4.5, 10.4, subs=cyan)
    got = read_captions(tmp_path / "v.mp4", workers=1)
    assert [c.kind for c in got] == [CaptionKind.SPEECH] * 3
    check(got, [Sub(s.start, s.end, s.text, WHITE, s.y) for s in want])


def test_growing_caption_is_one(tmp_path):
    """글자가 차례로 나타나는 자막은 다 나온 글 하나로 남고, 시작은 첫 글자가 나온 때다."""
    text = "끝까지 포기하지 않았네요."
    parts = [Sub(5.0 + i * 0.4, 5.4 + i * 0.4, text[: 4 + 5 * i]) for i in range(2)] + [Sub(5.8, 7.6, text)]
    write_captioned(tmp_path / "v.mp4", 4.6, 9.4, subs=(*parts, Sub(7.6, 9.0, "다음 교전에 씁시다.")))
    got = read_captions(tmp_path / "v.mp4", workers=1)
    assert similarity(got[-2].text, text) >= 0.9 and got[-2].end == pytest.approx(3.0, abs=0.11)


def test_parts_are_joined(tmp_path, monkeypatch):
    """구간을 나눠 읽어도 경계에 걸친 자막은 하나다."""
    want = write_captioned(tmp_path / "v.mp4", 4.5, 9.7)
    monkeypatch.setattr(captions, "PART", 1.5)
    steps = []
    check(read_captions(tmp_path / "v.mp4", workers=2, progress=lambda x, s: steps.append(x)), want)
    assert steps == sorted(steps) and steps[-1] == 1.0


def test_no_captions(tmp_path, sample):
    write_captioned(tmp_path / "v.mp4", subs=())
    assert read_captions(tmp_path / "v.mp4", workers=1) == []
    assert read_captions(sample[0], workers=1) == []


def test_region_and_ocr_off(tmp_path):
    subs = (*SUBS[:2], Sub(5.5, 7.5, "*점수판을 보세요*", YELLOW, 0.3))
    write_captioned(tmp_path / "v.mp4", 4.5, 8.6, subs=subs)
    v = tmp_path / "v.mp4"
    assert len(read_captions(v, workers=1)) == 3
    assert len(read_captions(v, region=(0.08, 0.6, 0.84, 0.36), workers=1)) == 2
    top = read_captions(v, region=(0.1, 0.2, 0.8, 0.2), workers=1)
    assert [c.kind for c in top] == [CaptionKind.NOTE] and top[0].box[1] == pytest.approx(0.28, abs=0.02)
    assert read_captions(v, ocr=False) == []


def test_cancel_and_broken_file(tmp_path):
    write_captioned(tmp_path / "v.mp4", 4.5, 8.0)
    stop = threading.Event()
    with pytest.raises(Cancelled):
        read_captions(tmp_path / "v.mp4", workers=1, cancel=stop, progress=lambda x, _s: stop.set() if x > 0.2 else None)
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(VideoError):
        read_captions(tmp_path / "bad.mp4")


def test_strokes_touching_the_next_letter(tmp_path):
    """옆 글자와 붙은 글자도 나눠 읽는다."""
    glyphs = captions._glyphs()
    if glyphs is None:
        pytest.skip("한글 글꼴이 모자랍니다")
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(FONTS / "malgunbd.ttf"), 60)

    def write(closer: int) -> np.ndarray:
        ink, x = np.zeros((90, 500), np.uint8), 5
        for s in "하겠지만요":
            img = Image.new("L", (500, 90))
            ImageDraw.Draw(img).text((x, 0), s, font=font, fill=255)
            ink = np.maximum(ink, np.asarray(img))
            x += int(font.getlength(s)) - closer
        ys, xs = np.nonzero(ink > 127)
        return ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    pieces = [cv2.connectedComponents((write(k) > 100).astype(np.uint8))[0] for k in (0, 9)]
    assert pieces[1] < pieces[0]
    ink = write(9)
    cells = [c for c in captions._cells(ink, glyphs) if c.z is not None]
    read = "".join(captions.SYLLABLES[int(k)] for k in glyphs.away(np.stack([c.z for c in cells])).argmin(axis=1))
    assert similarity(read, "하겠지만요") >= 0.8


def test_caption_after_the_written_length_is_dropped(tmp_path, monkeypatch):
    """파일에 적힌 길이보다 뒤에 나온 글자 때문에 자막 읽기 전체가 실패하지 않는다."""
    write_captioned(tmp_path / "v.mp4", 4.5, 5.5, subs=())
    length = captions.probe(tmp_path / "v.mp4").duration
    ink = np.full((40, 200), 255, np.uint8)
    lines = [captions._Found(a, b, 50, 150, ink, np.full(3, 255.0), text=x, sure=1.0) for a, b, x in ((0.2, length + 0.3, "앞"), (length + 0.1, length + 0.4, "뒤"))]
    monkeypatch.setattr(captions, "_scan_all", lambda *_: [])
    monkeypatch.setattr(captions, "_choose", lambda *_: [(CaptionKind.SPEECH, f) for f in lines])
    got = read_captions(tmp_path / "v.mp4", ocr=object(), workers=1)
    assert [(c.text, c.end) for c in got] == [("앞", length)]


def test_caption_is_a_span():
    c = Caption(start=1, end=2.5, text="가", box=DEFAULT_REGION)
    assert c.duration == 1.5 and c.contains(1.2) and c.kind == "speech" and not isinstance(c, CommentaryItem)
    assert Caption.model_validate_json(c.model_dump_json()) == c


def test_two_readings_at_once_do_not_crash():
    """글꼴 계산이 다른 스레드의 행렬 계산과 겹쳐도 프로그램이 죽지 않는다. 죽으면 시험도 함께 죽으므로 따로 띄운다."""
    import subprocess
    import sys

    code = (
        "import threading, numpy as np\n"
        "from owc_core import captions\n"
        "made = []\n"
        "ts = [threading.Thread(target=lambda: made.append(captions._Glyphs())) for _ in range(2)]\n"
        "[t.start() for t in ts]\n"
        "b = np.ones((40000, 288), np.float32)\n"
        "while any(t.is_alive() for t in ts): b.T @ b\n"
        "assert len(made) == 2 and captions._glyphs() is captions._glyphs()\n"
    )
    assert subprocess.run([sys.executable, "-X", "utf8", "-c", code], timeout=120).returncode == 0

"""모델에 보여줄 장면에서 새겨진 자막이 지워지는지."""

import base64

import cv2
import numpy as np
import pytest

from owc_core import covers
from owc_core.commentary.engine import Scenes
from owc_core.covers import Covers, find_covers
from owc_core.fixtures.captions import Sub, write_captioned
from owc_core.hud.ocr import OcrUnavailable, shared_ocr
from owc_core.hud.text import similarity
from owc_core.video import FrameGrabber

pytestmark = pytest.mark.xdist_group("captions")


def picture(uri: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8), 1)


def test_scene_does_not_show_the_answer(tmp_path, monkeypatch):
    try:
        ocr = shared_ocr()
    except OcrUnavailable as e:
        pytest.skip(str(e))
    monkeypatch.setenv("OWC_DATA_DIR", str(tmp_path / "data"))
    text = "왼쪽으로 돌아가야 합니다"
    subs = (Sub(5.0, 6.6, text), Sub(7.0, 8.0, "지금은 물러나야 합니다"), Sub(8.4, 9.6, "궁극기를 아껴 두세요"))
    v = tmp_path / "v.mp4"
    said = write_captioned(v, end=11.0, subs=subs)
    found = find_covers(v)
    assert len(found.items) == 3

    t = (said[0].start + said[0].end) / 2
    x, y, w, h = found.items[0][2]
    grab = FrameGrabber(v)
    raw = grab.at(t)
    H, W = raw.shape[:2]
    area = np.s_[int((y - h) * H) : int((y + 2 * h) * H), int(max(x - 0.05, 0) * W) : int((x + w + 0.05) * W)]

    def read(img: np.ndarray) -> float:
        return similarity(ocr.text(img[area].copy()), text)

    hidden = found.apply(raw, t)
    assert read(raw) > 0.6 and read(hidden) < 0.2
    # 다른 자리는 그대로고, 자막이 없는 때에는 아무것도 바꾸지 않는다
    assert np.array_equal(hidden[: H // 2], raw[: H // 2])
    assert found.apply(raw, 0.05) is raw
    grab.close()

    with_covers, without = Scenes(v, found), Scenes(v)
    a, b = picture(with_covers([t])[0]), picture(without([t])[0])
    assert a.shape == b.shape and np.abs(a.astype(int) - b).max() > 60
    with_covers.close(), without.close()

    # 두 번째에는 저장해 둔 것을 쓴다
    monkeypatch.setattr(covers, "read_captions", lambda *a, **k: pytest.fail("다시 찾았다"))
    assert find_covers(v).items == found.items


def test_box_at_the_edge_and_empty_box():
    img = np.random.default_rng(0).integers(0, 255, (90, 160, 3), np.uint8)
    out = Covers([(0, 1, (0.9, 0.95, 0.3, 0.2)), (0, 1, (1.5, 0.5, 0.1, 0.1)), (0, 1, (0.0, 0.0, 0.05, 0.05))]).apply(img, 0.5)
    assert out.shape == img.shape and not np.array_equal(out, img)

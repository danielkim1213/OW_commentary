"""소리 듣기: 시각이 맞는지, 소리가 없는 영상에서도 멀쩡한지."""

import json

import av
import numpy as np
import pytest

from owc_core import hearing
from owc_core.hearing import Ear, pick, present, sound, spectrogram
from owc_core.schema import FrameState, Heard, SlotState
from owc_core.video import VideoError


def video(path, seconds=12.0, tone=None, audio=True, late=0.0):
    """tone 초에 0.1초 동안 3kHz 소리가 나는 영상."""
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=10)
        v.width, v.height, v.pix_fmt = 64, 48, "yuv420p"
        a = c.add_stream("aac", rate=44100, layout="stereo") if audio else None
        for i in range(int(seconds * 10)):
            f = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format="bgr24")
            for p in v.encode(f):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        if a:
            t = np.arange(int((seconds - late) * 44100)) / 44100 + late
            x = np.where((t >= (tone or 1e9)) & (t < (tone or 0) + 0.1), 0.6 * np.sin(2 * np.pi * 3000 * t), 0).astype(np.float32)
            for i in range(0, len(x) - 1024, 1024):
                f = av.AudioFrame.from_ndarray(np.stack([x[i : i + 1024]] * 2), format="fltp", layout="stereo")
                f.sample_rate, f.pts = 44100, i + int(late * 44100)
                for p in a.encode(f):
                    c.mux(p)
            for p in a.encode():
                c.mux(p)
    return path


def ear(path):
    """전체 소리가 크면 '썼다'고 하는 모델."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    n = (hearing.CHUNK + 2 * hearing.PAD) * hearing.PER
    c = lambda name, v: numpy_helper.from_array(np.array(v), name)  # noqa: E731
    g = helper.make_graph(
        [
            helper.make_node("ReduceMax", ["mel", "ax"], ["loud"], keepdims=1),
            helper.make_node("MaxPool", ["loud"], ["few"], kernel_shape=[1, hearing.PER], strides=[1, hearing.PER]),
            helper.make_node("Mul", ["few", "k"], ["a"]), helper.make_node("Sub", ["a", "b"], ["z"]), helper.make_node("Sigmoid", ["z"], ["s"]),
            helper.make_node("Expand", ["s", "shape"], ["p"]),
        ],
        "ear", [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 1, hearing.MELS, n])],
        [helper.make_tensor_value_info("p", TensorProto.FLOAT, [1, 3, 1, n // hearing.PER])],
        [c("ax", np.array([2], np.int64)), c("k", np.float32(8)), c("b", np.float32(4)), c("shape", np.array([1, 3, 1, n // hearing.PER], np.int64))],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    helper.set_model_props(m, {"skills": json.dumps(["tracer__1"])})
    onnx.save(m, str(path))
    return Ear(path)


@pytest.mark.parametrize("late", [0.0, 1.5])
def test_hears_at_the_right_time(tmp_path, late):
    e = ear(tmp_path / "e.onnx")
    got = [h for h in e.listen(video(tmp_path / "v.mp4", tone=9.0, late=late)) if h.other > 0.5]
    assert len(got) == 1 and got[0].skill == "tracer__1"
    assert got[0].t == pytest.approx(9.0 + hearing.LATE, abs=0.12)


def test_silent_and_broken_files(tmp_path):
    e = ear(tmp_path / "e.onnx")
    assert e.listen(video(tmp_path / "mute.mp4", seconds=2, audio=False)) is None
    (tmp_path / "x.mp4").write_bytes(b"nothing")
    with pytest.raises(VideoError):
        sound(tmp_path / "x.mp4")


def test_chunks_join_without_seams(tmp_path):
    e = ear(tmp_path / "e.onnx")
    mel = np.random.default_rng(0).random((hearing.MELS, 2500), np.float32)
    whole = 1 / (1 + np.exp(4 - 8 * mel.max(0).reshape(-1, hearing.PER).max(1)))
    assert np.allclose(e.chances(mel)[1, 0], whole, atol=1e-5)


def test_stops_when_told(tmp_path):
    calls = []
    ear(tmp_path / "e.onnx").chances(np.zeros((hearing.MELS, 4000), np.float32), lambda x: calls.append(x) or len(calls) < 2)
    assert len(calls) == 2


def test_spectrogram_finds_the_pitch():
    t = np.arange(32000) / 32000
    m = spectrogram(np.stack([0.5 * np.sin(2 * np.pi * 3000 * t)] * 2, 1))
    top = int(m[:, 50].argmax())
    assert m.shape == (128, 100) and top == pytest.approx(hearing._mel(3000) / hearing._mel(15000) * 129 - 1, abs=1)


def test_one_sound_one_entry():
    p = np.zeros((3, 1, 200), np.float32)
    p[1, 0, 100:103], p[2, 0, 101] = (0.3, 0.8, 0.4), 0.6
    p[1, 0, 150] = 0.01
    (h,) = pick(p, ["ana__1"])
    assert (h.t, h.other, h.enemy) == (round(101 * 0.04 + hearing.LATE, 2), 0.8, 0.6)


def test_absent_heroes_are_not_heard():
    frames = [FrameState(t=t, hud=True, slots=[SlotState(hero="ana" if t < 20 else "lucio")] * 10) for t in range(40)]
    at = [Heard(t=t, skill="ana__1", other=0.5, enemy=0.5) for t in (10, 22, 30)]
    assert [h.t for h in present(at, frames)] == [10, 22]
    assert present(at, []) == at

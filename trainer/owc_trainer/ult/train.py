"""궁극기 인식기 학습. 승인된 라벨이 없으면 그린 그림만으로, 있으면 둘을 섞어 가르친다.

그린 그림으로 숫자 읽는 법을 배우는 데 몇 분이 걸리므로, 거기까지 배운 바탕을 한 번만 만들어 저장해 둔다. 라벨은 늘 그 바탕에서
이어서 가르친다. 지난번 인식기에서 잇지 않는 것은, 예전에 배운 영상이 나중에 시험용이 되면 점수가 실제보다 높게 나오기 때문이다.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from owc_core.analyze import Cancelled, Progress
from owc_core.hud.ult import ACTIVE, BLANK, STATES, UltReader, decode, encode
from owc_core.package import NAMES
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ..contract import UltSample
from .draw import make_bank
from .model import UltNet, export
from .synth import Batch, Painter

HEATS, WRONG_COST = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5), 20
"""확신을 낮춰 내보내면 틀림은 줄고 모름이 는다. 틀림 하나를 모름 스무 개만큼 나쁘게 쳐서 손해가 가장 작은 낮춤을 고른다."""
SHARE_MAX, SHARE_HALF = 0.5, 400
"""한 묶음에서 승인 라벨이 차지하는 몫의 상한과, 그 절반에 이르는 라벨 수. 라벨이 적을 때 몇 장만 되풀이해 외우지 않게 한다."""
TEST_PART = 0.2
MIN_TEST = 30
"""시험용 라벨이 이보다 적으면 정확도를 숫자로 내세우지 않는다."""
SEED = 20260101
BASE_VERSION = 1
"""그리는 방법이나 신경망의 모양을 바꾸면 올린다. 그러면 바탕을 새로 만든다."""

log = logging.getLogger("owc")


@dataclass
class Plan:
    """학습의 크기."""

    steps: int
    batch: int = 256
    bank: float = 1.0
    check: int = 4096
    """마지막에 그린 그림으로 확인할 장 수."""
    rate: float = 4e-3


GPU_PLAN = Plan(steps=2000, batch=512)
CPU_PLAN = Plan(steps=2500, batch=128, bank=0.6, check=2048)
GPU_MORE = Plan(steps=300, batch=512, bank=0.5, rate=1e-3)
CPU_MORE = Plan(steps=400, batch=128, bank=0.4, check=2048, rate=1e-3)
"""바탕에서 이어서 배울 때."""


@dataclass
class UltReport:
    onnx: Path
    metrics: dict[str, float]
    samples: int
    """학습에 쓴 승인 라벨 수."""
    notes: list[str] = field(default_factory=list)


def train_ult(
    samples: list[UltSample], out_dir: Path, *,
    progress: Progress | None = None, cancel: threading.Event | None = None, device: str | None = None, base: Path | None = None,
) -> UltReport:
    """samples가 비어 있으면 그린 그림만으로 학습한다. out_dir/ult.onnx를 만든다. 취소하면 analyze.Cancelled.

    base는 바탕을 넣어 두는 폴더다. 바탕이 없으면 먼저 만들어 저장한다. base를 주지 않으면 라벨까지 섞어 처음부터 배운다.
    """
    say = progress or (lambda *_: None)

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.startswith("cuda")
    plan = GPU_PLAN if cuda else CPU_PLAN
    notes = [] if cuda else ["그래픽 카드를 쓰지 못해 학습량을 줄였습니다. 정확도가 조금 낮을 수 있습니다."]
    train, test = split(samples)

    say(0.0, "연습할 그림의 조각을 그리는 중")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    start = _load_base(base, device) if base else None
    if base:
        more = GPU_MORE if cuda else CPU_MORE
        painter = Painter(make_bank(rng, (more if start else plan).bank, check), device, SEED)
        done = 0.08
        if start is None:
            done = 0.80
            start = _fit(painter, None, plan, lambda x: say(0.08 + 0.72 * x, "숫자 읽는 법을 배우는 중 (처음 한 번만)"), check)
            _save_base(start, base)
        net = start.eval()
        if train:
            text = "승인한 라벨을 배우는 중"
            net = _fit(painter, _Pool(train, painter), more, lambda x: say(done + (0.85 - done) * x, text), check, start)
    else:
        painter = Painter(make_bank(rng, plan.bank, check), device, SEED)
        net = _fit(painter, _Pool(train, painter) if train else None, plan, lambda x: say(0.08 + 0.77 * x, "숫자 읽는 법을 배우는 중"), check)

    say(0.86, "인식기를 저장하는 중")
    # 배울 때 쓰지 않은 모양으로 확인한다
    exam = Painter(make_bank(np.random.default_rng(SEED + 1), 0.3 * plan.bank, check), device, SEED + 1)
    heat = _heat(net, exam, 3 * plan.check)
    path = out_dir / NAMES["ult_reader"]
    export(net, path, heat)
    say(0.93, "인식기를 확인하는 중")
    try:
        check()
        reader = UltReader(path)
        drawn = _score(reader, *_exam(exam, plan.check))
        metrics = {"ult_synthetic": drawn.right, "ult_synthetic_wrong": drawn.wrong, "ult_synthetic_unknown": drawn.unknown}
        if len(test) >= MIN_TEST:
            real = _score(reader, [s.crop for s in test], [{"ready": 100, "active": ACTIVE}.get(s.state, s.value) for s in test])
            metrics |= {"ult_accuracy": real.right, "ult_wrong": real.wrong, "ult_unknown": real.unknown}
        check()
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    say(1.0, "끝")
    return UltReport(path, metrics, len(train), notes + _explain(samples, train, test, metrics))


# ---------------------------------------------------------------- 바탕


def _base_file(folder: Path, device: str) -> Path:
    """그래픽 카드 없이 만든 바탕은 덜 배운 것이라 따로 둔다."""
    return Path(folder) / f"base-{BASE_VERSION}-{'gpu' if device.startswith('cuda') else 'cpu'}.pt"


def _load_base(folder: Path, device: str) -> UltNet | None:
    """저장해 둔 바탕. 없거나 깨졌으면 None이고, 그러면 새로 만든다."""
    for f in dict.fromkeys((_base_file(folder, "cuda"), _base_file(folder, device))):
        if not f.is_file():
            continue
        try:
            net = UltNet()
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            return net.to(device)
        except Exception:  # noqa: BLE001 - 다시 만들면 되므로 멈추지 않는다
            log.exception("바탕 인식기를 열지 못해 다시 만듦: %s", f)
    return None


def _save_base(net: UltNet, folder: Path) -> None:
    f = _base_file(folder, next(net.parameters()).device.type)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    try:
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        os.replace(tmp, f)
    except OSError:
        log.exception("바탕 인식기를 저장하지 못함: %s", f)  # 이번 학습은 그대로 이어 간다
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- 승인된 라벨


def split(samples: list[UltSample]) -> tuple[list[UltSample], list[UltSample]]:
    """학습용과 시험용으로 나눈다. 같은 영상의 그림은 서로 닮아서 영상 단위로 나눠야 처음 보는 영상에서의 실력을 알 수 있다.

    영상 이름으로 순서를 정하므로 라벨이 늘어도 시험용 영상이 거의 바뀌지 않아 예전 결과와 견줄 수 있다.
    라벨이 한 영상에 몰려 있으면 그 영상은 학습에 쓴다.
    """
    order = lambda x: hashlib.sha256(x.encode()).digest()  # noqa: E731
    count = Counter(s.video for s in samples)
    videos = sorted(count, key=order)
    if len(videos) >= 2:
        held: set[str] = set()
        for v in videos:
            size = sum(count[x] for x in held)
            if size < TEST_PART * len(samples) and size + count[v] <= len(samples) / 2:
                held.add(v)
        return [s for s in samples if s.video not in held], [s for s in samples if s.video in held]
    # 영상이 하나뿐이면 어쩔 수 없이 그림 단위로 나눈다
    cut = int(TEST_PART * len(samples))
    ranked = sorted(samples, key=lambda s: hashlib.sha256(s.crop.tobytes()).digest())
    return ranked[cut:], ranked[:cut]


class _Pool:
    """승인된 그림 모음. 흔한 값에 치우치지 않게 드문 값을 더 자주 뽑고, 뽑을 때마다 조금씩 흔든다."""

    def __init__(self, samples: list[UltSample], painter: Painter):
        self.painter, device = painter, painter.device
        self.image = torch.from_numpy(np.stack([s.crop for s in samples])).to(device).permute(0, 3, 1, 2)
        value = [s.value if s.value is not None else 0 for s in samples]
        self.tens = torch.tensor([v // 10 if v >= 10 else BLANK for v in value], device=device)
        self.ones = torch.tensor([v % 10 for v in value], device=device)
        self.state = F.one_hot(torch.tensor([STATES.index(s.state) for s in samples], device=device), len(STATES)).float()
        same = Counter((s.state, s.value) for s in samples)
        self.weight = torch.tensor([same[s.state, s.value] ** -0.5 for s in samples], device=device)
        self.share = SHARE_MAX * len(samples) / (len(samples) + SHARE_HALF)

    def batch(self, n: int) -> Batch:
        i = torch.multinomial(self.weight, n, replacement=True, generator=self.painter.g)
        return Batch(self.painter.shake(self.image[i].float() / 255) - 0.5, self.tens[i], self.ones[i], self.state[i])


# ---------------------------------------------------------------- 학습


def _fit(
    painter: Painter, pool: _Pool | None, plan: Plan, say: Callable[[float], None], check: Callable[[], None], start: UltNet | None = None
) -> UltNet:
    """start를 주면 거기서부터 이어서 배운다."""
    cuda = painter.device.type == "cuda"
    net = (start or UltNet()).to(painter.device).train()
    # 마지막 4%쯤을 평균 낸다. 이보다 길면 덜 배운 때의 가중치가 섞여 상태를 못 가린다
    mean = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(max(1 - 25 / plan.steps, 0.0)), use_buffers=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02, fused=cuda)
    rate = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=plan.rate, total_steps=plan.steps, pct_start=0.15)
    scale = torch.amp.GradScaler(painter.device.type, enabled=cuda)
    real = round(plan.batch * pool.share) if pool else 0
    if pool:
        real = max(real, 1)
    for step in range(plan.steps):
        check()
        with torch.no_grad():
            b = painter.batch(plan.batch - real)
            if real:
                r = pool.batch(real)
                b = Batch(*(torch.cat([getattr(b, k), getattr(r, k)]) for k in ("image", "tens", "ones", "state")))
        with torch.autocast(painter.device.type, torch.float16, enabled=cuda):
            tens, ones, state = net(b.image)
        loss = _loss(tens.float(), ones.float(), state.float(), b)
        opt.zero_grad(set_to_none=True)
        scale.scale(loss).backward()
        scale.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scale.step(opt)
        scale.update()
        rate.step()
        mean.update_parameters(net)
        if step % 20 == 0:
            say(step / plan.steps)
    return mean.module.eval()


def _loss(tens: torch.Tensor, ones: torch.Tensor, state: torch.Tensor, b: Batch) -> torch.Tensor:
    w = b.state[:, 0]
    digits = F.cross_entropy(tens, b.tens, reduction="none") + F.cross_entropy(ones, b.ones, reduction="none")
    return F.cross_entropy(state, b.state) + (digits * w).sum() / w.sum().clamp(min=1)


# ---------------------------------------------------------------- 확인


def _heat(net: UltNet, painter: Painter, n: int) -> float:
    """그린 그림에서 손해가 가장 작은 낮춤."""
    crops, want = _exam(painter, n)
    with torch.no_grad():
        parts = [net(torch.from_numpy(encode(crops[i : i + 256])).to(painter.device)) for i in range(0, n, 256)]
    logits = [torch.cat(x).float().cpu().numpy() for x in zip(*parts)]

    def cost(h: float) -> int:
        got = [v for v, _ in decode(*(x / h for x in logits))]
        return sum(b is not None if a is None else WRONG_COST * (a != b) for a, b in zip(got, want))

    return min(HEATS, key=cost)


@dataclass
class _Score:
    right: float
    wrong: float
    unknown: float


def _score(reader: UltReader, crops: list[np.ndarray], want: list[int | None]) -> _Score:
    """right는 정답과 똑같은 비율, wrong은 틀린 값을 낸 비율, unknown은 읽을 수 있는데 모른다고 한 비율."""
    got = [v for i in range(0, len(crops), 64) for v, _ in reader.read(crops[i : i + 64])]
    n = max(len(want), 1)
    right = sum(a == b for a, b in zip(got, want)) / n
    unknown = sum(a is None and b is not None for a, b in zip(got, want)) / n
    return _Score(round(right, 4), round(1 - right - unknown, 4), round(unknown, 4))


def _exam(painter: Painter, n: int) -> tuple[list[np.ndarray], list[int | None]]:
    crops, want = [], []
    while len(crops) < n:
        b = painter.batch(256)
        img = ((b.image + 0.5) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for x, t, o, s in zip(img, b.tens.tolist(), b.ones.tolist(), b.state.tolist()):
            if max(s) < 1:
                continue  # 사람도 헷갈리게 그린 것은 정답이 없다
            crops.append(x)
            want.append((o if t == BLANK else t * 10 + o) if s[0] else 100 if s[1] else ACTIVE if s[STATES.index("active")] else None)
    return crops[:n], want[:n]


def _explain(samples: list[UltSample], train: list[UltSample], test: list[UltSample], m: dict[str, float]) -> list[str]:
    if not samples:
        return ["승인한 라벨이 없어 직접 그린 그림만으로 학습했습니다. 표시된 정확도도 그린 그림으로 잰 값이라 실제 영상에서는 다를 수 있습니다."]
    out = [f"승인한 라벨 {len(train)}개를 그린 그림과 섞어 학습했습니다."]
    one = len({s.video for s in samples}) == 1
    if "ult_accuracy" in m:
        where = "같은 영상에서 따로 남긴" if one else "학습에 쓰지 않은 영상의"
        out.append(f"{where} 라벨 {len(test)}개로 재니 {m['ult_accuracy']:.1%}가 맞고 {m['ult_wrong']:.1%}가 틀렸습니다. 나머지는 모름으로 남겼습니다.")
        if one:
            out.append("영상이 하나뿐이라 실제보다 높게 나왔을 수 있습니다. 다른 영상의 라벨도 승인해 주세요.")
    else:
        out.append(f"시험에 쓸 라벨이 {len(test)}개뿐이라 정확도를 재지 않았습니다. 영상 두 개 이상에서 150개쯤 승인하면 잴 수 있습니다.")
    ready = sum(s.state == "ready" for s in samples)
    values = len({s.value for s in samples if s.state == "number"})
    if values < 40 or ready < 10:
        out.append(f"승인한 라벨에 나온 숫자가 {values}가지, 준비 완료가 {ready}개입니다. 빠진 값은 그린 그림에 기대고 있습니다.")
    return out

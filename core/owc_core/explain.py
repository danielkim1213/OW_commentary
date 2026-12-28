"""한 칸을 본 것 전체를 가장 잘 설명하는 상태의 순서를 찾는다.

규칙으로 하나씩 이어 붙이면 짧은 재사용, 궁극기로 초기화된 것, 가려진 구간이 겹칠 때 놓친다. 여기서는 매 순간 칸이
쓸 수 있음(R), 켜짐(L), 대기 중이며 언제 끝남(D) 가운데 무엇이었는지를 처음부터 끝까지 한꺼번에 정한다(동적 계획법).
본 것과 어긋나거나 상태가 바뀔 때마다 값을 치르고, 값의 합이 가장 작은 순서를 고른다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from .hud.abilities import TileState

if TYPE_CHECKING:
    from .abilities import Look

Q = 0.1
"""남은 시간을 나누는 눈금(초)."""
FAR = 1e6
PRESS, HOLD_PRESS, HOLD_END = 2.0, 0.5, 0.2
"""쓰는 값. 방패처럼 자주 켰다 끄는 칸은 싸다."""
CUT, RESET, GONE = 1.3, 4.0, 2.5
"""끝나는 때가 앞당겨지는 값, 대기 중에 갑자기 쓸 수 있게 되는 값(궁극기), 이만큼 못 봤으면 그 사이에 돌아왔을 수 있는 시간."""
SLOW = 0.15
READY_, LIT_, WAIT_ = 0, 1, 2

Step = tuple[float, str, float | None]
"""(본 때, R/L/D, 대기 중이면 끝나는 때)."""


def _told(x: Look, left: np.ndarray, most: float, again: bool, glow: float, red: bool) -> np.ndarray:
    """본 것이 상태마다 얼마나 안 맞는가. 밝은 배경에 속는 것은 몇 장씩 이어지므로, 바로 앞과 같은 모습(again)이면 덜 쳐준다."""
    bad = np.zeros(WAIT_ + len(left))
    wait = bad[WAIT_:]
    n, s = x.number, x.state
    if n and n > np.ceil(most - 0.3) + 0.9:
        return bad  # 이 스킬에는 없는 초다. 그림과 겹친 숫자를 잘못 읽었다
    if n:
        off = np.maximum(np.maximum(left - n, n - 1 - left), 0)
        wait[:] = np.where(off <= 0.12, 0, np.where(off <= 0.3, 0.6, 4))
        bad[READY_], bad[LIT_] = 4, 3
    elif s is TileState.READY:
        bad[LIT_] = 0.6 if again else 2
        wait[:] = np.where(left < 0.15, 0.3, 0.9 if again else 3)
    elif s is TileState.ACTIVE:
        bad[READY_] = 0.3 if red else 1.2  # 막힌 칸이 노란 배경 앞에서는 켜진 칸처럼 보인다
        wait[:] = np.where(left < 0.3, 0.2, 0.8 if again else 2.2)  # 다 차면 한 번 번쩍인다
        if glow:
            # 쓰는 중에도 대기시간이 도는 스킬은 켜진 칸도 대기 중이다
            bad[LIT_] = 0.15
            wait[left > most - glow - 0.3] = 0
    elif s is TileState.COOLING:
        bad[READY_], bad[LIT_] = 2, 1
        wait[:] = 0 if x.fill is not None and x.fill > 0.03 else 0.3
    elif s is TileState.BLOCKED:
        bad[READY_], bad[LIT_] = 0.2, 0.5
        wait[:] = np.where(left < 0.2, 0.3, 2.5) if n == 0 else 0.2
    elif n == 0:
        bad[READY_], bad[LIT_] = 0.2, 0.4
        wait[:] = np.where(left < 0.3, 0.2, 1.5)
    else:
        # 쓰는 순간에는 칸이 흐려져 못 읽는다. 못 읽기 시작한 때를 쓴 때로 본다
        bad[READY_], bad[LIT_] = 0.05, 0.03
        wait[:] = 0.03
    return bad


def _shut(looks: Sequence[Look], i: int) -> bool:
    """바로 앞이나 뒤에서 막혀 있던 칸인가."""
    return any(x.state is TileState.BLOCKED and not x.number for x in looks[max(i - 3, 0) : i]) and not any(x.state is TileState.READY for x in looks[max(i - 3, 0) : i])


def explain(looks: Sequence[Look], lengths: Callable[[float], Sequence[float]], hold: bool = False, glow: float = 0.0) -> list[Step]:
    """lengths는 그 무렵 이 칸의 대기시간으로 알려진 값들. hold는 대기시간 없이 켰다 끄는 칸. glow는 쓰는 중에도 대기시간이 도는 스킬이 켜져 있는 시간."""
    if not looks:
        return []
    known = [np.array(lengths(x.t), float) for x in looks]
    size = int((max(float(c.max()) for c in known) + 1.5) / Q) + 2
    left = np.arange(size) * Q
    press, end = (HOLD_PRESS, HOLD_END) if hold else (PRESS, 1.0)
    cost = np.full(WAIT_ + size, 3.0)
    cost[READY_], cost[LIT_] = 0, 1
    came = np.zeros((len(looks), WAIT_ + size), np.int32)
    tick = round(looks[0].t / Q)
    last = looks[0].t
    for i, x in enumerate(looks):
        now = round(x.t / Q)
        s, gap = now - tick, x.t - last > GONE
        tick, last = now, x.t
        new, src = np.full(WAIT_ + size, FAR), np.zeros(WAIT_ + size, np.int32)
        new[WAIT_ : WAIT_ + max(size - s, 0)] = cost[WAIT_ + s :]
        src[WAIT_ : WAIT_ + max(size - s, 0)] = np.arange(WAIT_ + s, WAIT_ + size)
        done = WAIT_ + int(cost[WAIT_ : WAIT_ + min(s + 1, size)].argmin())
        over = cost[done]
        ready = [(cost[READY_], READY_), (over, done), (cost[LIT_] + (0.2 if gap else end), LIT_)]
        lit = [(cost[LIT_], LIT_), (cost[READY_] + press, READY_), (over + press + 0.2, done)]
        if size > s + 1:
            mid = WAIT_ + s + 1 + int(cost[WAIT_ + s + 1 :].argmin())
            ready.append((cost[mid] + (0.5 if gap else RESET), mid))
            lit.append((cost[mid] + RESET + press, mid))
        new[READY_], src[READY_] = min(ready)
        new[LIT_], src[LIT_] = min(lit)
        c = known[i]
        off = np.abs(left[None] - c[:, None]).min(axis=0)
        wrong = np.where(left > c.max() + 0.4, 6, 0)
        fresh = np.where(off <= 0.35, 0, 1.2 if gap or i < 3 else 3) + wrong + np.where(left < 0.8, 3, 0)
        after = np.where(off <= 0.45, 0, 0.7) + wrong
        for frm, base, more in ((READY_, cost[READY_] + PRESS, fresh), (LIT_, cost[LIT_] + 0.1, after), (done, over + PRESS + 0.2, fresh)):
            w = base + more
            m = w < new[WAIT_:]
            new[WAIT_:][m], src[WAIT_:][m] = w[m], frm
        # 라운드가 끝나 화면이 느려지면 초가 천천히 준다
        for less in range(1, min(s, 2) + 1):
            k = s - less
            slow = np.r_[cost[WAIT_ + k :], np.full(k, FAR)][:size] + SLOW * less
            m = (slow < new[WAIT_:]) & (left >= 1)
            new[WAIT_:][m], src[WAIT_:][m] = slow[m], (np.arange(size) + WAIT_ + k)[m]
        # 끝나는 때가 앞당겨짐: 더 많이 남은 것 가운데 가장 싼 데서 온다
        wait = new[WAIT_:]
        turn = wait[::-1]
        low = np.minimum.accumulate(turn)
        at = np.maximum.accumulate(np.where(turn <= low, np.arange(size), 0))
        low, at = low[::-1], size - 1 - at[::-1]
        w = np.r_[low[4:], np.full(4, FAR)] + CUT
        at = np.r_[at[4:], np.full(4, size - 1)]
        w += np.where((left < 0.5) & ((at - np.arange(size)) * Q > 1.2), RESET - CUT, 0)  # 갑자기 거의 다 돈 것은 초기화된 것과 같다
        m = w < wait
        cuts = src[WAIT_ + at]
        wait[m], src[WAIT_:][m] = w[m], cuts[m]
        cost = new + _told(x, left, float(c.max()), i > 0 and looks[i - 1].state is x.state, glow, _shut(looks, i))
        cost -= cost.min()
        came[i] = src
    st, out = int(cost.argmin()), []
    for i in range(len(looks) - 1, -1, -1):
        t = looks[i].t
        out.append((t, "RLD"[min(st, WAIT_)], None if st < WAIT_ else round(round(t / Q) * Q + (st - WAIT_) * Q, 2)))
        st = int(came[i][st])
    return out[::-1]

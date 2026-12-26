"""확대 편집된 화면에서 HUD를 다시 찾는다.

편집자가 화면을 확대하면 HUD도 함께 커지고 일부는 화면 밖으로 나간다. 선수 이름, 팀 이름, 칸 모양은
영상 내내 같으므로, 평소 화면의 HUD와 특징점을 맞춰 보면 몇 배로 커져 어디로 옮겨졌는지 알 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..schema import SLOTS, TEAM_SIZE, side_of
from .layout import SLOT_OK, HudFit, load_profile, presence

MIN_MATCHES = 14
MAX_TILT = 0.01
"""편집으로 확대할 때는 화면을 돌리지 않는다. 기울어진 결과는 잘못 맞춘 것이다."""
SCALES = (0.35, 5.0)
TEAMS_APART = 60
"""두 팀의 바탕색이 이만큼은 달라야 색으로 팀을 가린다."""
LOOK = 0.62
"""HUD를 찾아볼 범위. 확대해도 HUD는 화면 위쪽에 남는다."""


@dataclass(frozen=True)
class Zoom:
    """평소 화면의 점 (x, y)가 (scale * x + dx, scale * y + dy)로 옮겨졌다."""

    scale: float
    dx: float
    dy: float
    matches: int

    @property
    def still(self) -> bool:
        """확대하지 않은 평소 화면인지."""
        return abs(self.scale - 1) < 0.01 and abs(self.dx) < 6 and abs(self.dy) < 4

    def apply(self, f: HudFit) -> HudFit:
        def move(g):
            return g.model_copy(
                update=dict(ox=self.scale * g.ox + self.dx, oy=self.scale * g.oy + self.dy, sx=self.scale * g.sx, sy=self.scale * g.sy)
            )

        x, y, w, h = f.rect
        rect = tuple(int(round(v)) for v in (self.scale * x + self.dx, self.scale * y + self.dy, self.scale * w, self.scale * h))
        return f.model_copy(update=dict(left=move(f.left), right=move(f.right), rect=rect))


def hud_strip(fit: HudFit, frames: list[np.ndarray]) -> np.ndarray | None:
    """평소 화면 여러 장에서 HUD만 남긴 그림. 배경은 계속 바뀌므로 중앙값을 내면 흐려진다."""
    bottom = int(np.ceil(fit.left.oy + fit.left.sy * (load_profile(fit.profile).bar_y[1] + 14)))
    good = [f[: max(bottom, 1)] for f in frames if sum(s >= SLOT_OK for s in presence(fit, f)) >= 6]
    return np.median(np.stack(good), axis=0).astype(np.uint8) if len(good) >= 3 else None


def _colour(fit: HudFit, frame: np.ndarray, slot: int) -> np.ndarray:
    """칸 바탕의 팀 색. 궁극기 숫자는 자리의 절반이 안 되므로 가운데 값에 드러나지 않는다."""
    p = load_profile(fit.profile)
    y0, y1 = p.tile_y
    tile = fit.crop(frame, fit.group(side_of(slot)), (p.slot_x[slot] + 2, y0 + 2, p.ult_x[1] - 4, y1 - y0 - 4))
    return np.median(tile.reshape(-1, 3), axis=0)


class ZoomFinder:
    """strip은 hud_strip으로 만든 기준 그림."""

    def __init__(self, strip: np.ndarray):
        self._sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)
        self._strip = strip
        k, self._desc = self._sift.detectAndCompute(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), None)
        self._pts = np.array([q.pt for q in k], np.float32).reshape(-1, 2)
        self._sq = None if self._desc is None else (self._desc * self._desc).sum(axis=1)

    def _pairs(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """뚜렷하게 하나와만 닮은 특징점의 (화면 번호, 기준 번호). SIFT 값은 0~255 정수라 행렬 곱으로 재도 거리가 정확하다."""
        gap = (d * d).sum(axis=1)[:, None] + self._sq - 2 * (d @ self._desc.T)
        rows = np.arange(len(d))
        best = gap.argmin(axis=1)
        first = np.sqrt(gap[rows, best]).astype(float)
        gap[rows, best] = np.inf
        on = np.flatnonzero(first < 0.72 * np.sqrt(gap.min(axis=1)).astype(float))
        return on, best[on]

    def right_team(self, base: HudFit, z: Zoom, frame: np.ndarray) -> Zoom:
        """상대 팀 자리에 맞춘 것을 바로잡는다. base는 평소 화면의 틀이다.

        라운드가 바뀌면 두 팀의 이름이 자리를 바꾼다. 한 팀만 확대한 화면에서는 이름이 같은 반대쪽 칸에 맞춰질 수 있다.
        팀 색은 설정으로 바꿀 수 있으므로 평소 화면의 색과 견준다.
        """
        h = self._strip.shape[0]
        normal = np.zeros((base.frame_h, *self._strip.shape[1:]), np.uint8)
        normal[:h] = self._strip
        own = [_colour(base, normal, i) for i in range(SLOTS)]
        teams = np.median(own[:TEAM_SIZE], axis=0), np.median(own[TEAM_SIZE:], axis=0)
        if np.linalg.norm(teams[0] - teams[1]) < TEAMS_APART:
            return z

        def score(x: Zoom) -> tuple[int, int]:
            """보이는 칸 가운데 (제 팀 색인 것, 아닌 것)의 수."""
            fit, good, bad = x.apply(base), 0, 0
            here = presence(fit, frame)
            for i in range(SLOTS):
                if fit.sees(i):
                    c, k = _colour(fit, frame, i), i // TEAM_SIZE
                    fine = here[i] >= SLOT_OK and np.linalg.norm(c - teams[k]) < np.linalg.norm(c - teams[1 - k])
                    good, bad = good + fine, bad + (not fine)
            return good, bad

        now = score(z)
        if now[0] >= now[1]:
            return z
        at = [base.slot_box(i)[0] for i in range(SLOTS)]
        moves = {round(at[i] - at[j], 1) for i in range(TEAM_SIZE) for j in range(TEAM_SIZE, SLOTS)}
        tries = [replace(z, dx=z.dx + sign * z.scale * m) for m in moves for sign in (1, -1)]
        best = max(tries, key=lambda x: np.subtract(*score(x)))
        good, bad = score(best)
        return best if good >= 2 and good > bad and good > now[0] else z

    def find(self, frame: np.ndarray) -> Zoom | None:
        if self._desc is None or len(self._pts) < MIN_MATCHES:
            return None
        g = cv2.cvtColor(frame[: int(frame.shape[0] * LOOK)], cv2.COLOR_BGR2GRAY)
        k, d = self._sift.detectAndCompute(g, None)
        if d is None or len(k) < MIN_MATCHES:
            return None
        seen, base = self._pairs(d)
        if len(seen) < MIN_MATCHES:
            return None
        src = self._pts[base]
        dst = np.array([k[i].pt for i in seen], np.float32)
        m, ok = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=4000, confidence=0.999)
        if m is None:
            return None
        ok = ok.ravel().astype(bool)
        scale = float(np.hypot(m[0, 0], m[1, 0]))
        # 한 글자 안에서만 맞은 것은 우연일 수 있다. 서로 떨어진 곳에서 맞아야 한다
        if ok.sum() < MIN_MATCHES or abs(m[1, 0]) > MAX_TILT * scale or not SCALES[0] <= scale <= SCALES[1]:
            return None
        if np.ptp(src[ok, 0]) < 0.08 * frame.shape[1]:
            return None
        # 기울기를 0으로 두고 배율과 이동만 다시 맞춘다
        a, b = src[ok], dst[ok]
        ca, cb = a.mean(axis=0), b.mean(axis=0)
        scale = float(((a - ca) * (b - cb)).sum() / ((a - ca) ** 2).sum())
        dx, dy = cb - scale * ca
        return Zoom(scale, float(dx), float(dy), int(ok.sum()))

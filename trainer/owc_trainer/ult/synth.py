"""그림 조각을 겹쳐 궁극기 칸을 한꺼번에 많이 만든다. GPU가 있으면 GPU에서, 없으면 CPU에서 같은 코드로 돈다.

실제 칸이 만들어지는 순서를 그대로 따른다: 반투명 칸 → 초상화 → 숫자나 준비 완료 그림 → 효과 → 영상 크기로 줄이고
압축 → layout.ult_crop처럼 다시 늘려서 잘라 내기.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from owc_core.hud.ult import BLANK, SIZE, STATES

from .draw import EDGE, INK, PERCENT, SCENE, TILE, Bank

H, W = SCENE
NUMBER, READY, UNREADABLE, ACTIVE = range(len(STATES))
CAMERAS = 4
"""한 묶음을 몇 가지 영상 크기로 나눠 찍을지."""


@dataclass
class Batch:
    image: torch.Tensor
    """(n, 3, 76, 96). encode를 거친 것과 같은 값 (-0.5~0.5)."""
    tens: torch.Tensor
    ones: torch.Tensor
    state: torch.Tensor
    """(n, 상태 수). 흐려서 사람도 헷갈리는 그림은 숫자와 읽을 수 없음에 나눠 담는다."""


Part = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class Painter:
    """판 하나는 기준 화면 1화소를 2화소로 그린 (H, W) 그림이다. 칸의 왼쪽 위 끝은 (EDGE, EDGE)에 있다."""

    def __init__(self, bank: Bank, device: str | torch.device, seed: int):
        self.device = torch.device(device)
        self.g = torch.Generator(self.device).manual_seed(seed)
        self.r = random.Random(seed)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        """그림의 정밀도. GPU에서는 반으로 줄여 두 배 가까이 빨리 그린다."""
        put = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        self.glyphs, self.widths = put(bank.glyphs), put(bank.widths)
        self.check, self.icons = put(bank.check), torch.cat([put(bank.icons), put(bank.icons).flip(2)])
        self.effects = torch.cat([put(bank.effects), put(bank.effects).flip(2)])
        self.portraits = put(bank.portraits).permute(0, 3, 1, 2)
        s = put(bank.scenes).permute(0, 3, 1, 2)
        self.scenes, self.captions = torch.cat([s, s.flip(2), s.flip(3), s.flip((2, 3))]), put(bank.captions).permute(0, 3, 1, 2)
        self.yy = torch.arange(H, device=self.device).view(1, H, 1) + 0.5
        self.xx = torch.arange(W, device=self.device).view(1, 1, W) + 0.5
        k = torch.arange(8, device=self.device, dtype=torch.float32)
        d = torch.cos(math.pi * (2 * k[None] + 1) * k[:, None] / 16) / 2
        d[0] /= math.sqrt(2)
        self.dct = d.to(self.dtype)

    def batch(self, n: int) -> Batch:
        a, b = round(n * 0.68), round(n * 0.18)
        parts = [f(k) for f, k in ((self._numbers, a), (self._ready, b), (self._others, n - a - b)) if k]
        img, tens, ones, state = (torch.cat(x) for x in zip(*parts))
        order = torch.randperm(n, generator=self.g, device=self.device)
        # 영상 크기는 묶음마다 하나로 정해야 한꺼번에 계산할 수 있다
        img = torch.cat([self._camera(x) for x in img[order].chunk(CAMERAS)])
        return Batch(img.float() - 0.5, tens[order], ones[order], state[order])

    # ------------------------------------------------------------ 무작위 값

    def _kind(self, shape: tuple[int, ...]) -> torch.dtype:
        """그림에 바로 곱하는 값(3차원 이상)은 그림과 같은 정밀도로, 자리와 크기는 언제나 float32로 만든다."""
        return self.dtype if len(shape) > 2 else torch.float32

    def _u(self, lo: float, hi: float, *shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=self.g, device=self.device, dtype=self._kind(shape)) * (hi - lo) + lo

    def _n(self, mean: float, std: float, *shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=self.g, device=self.device, dtype=self._kind(shape)) * std + mean

    def _p(self, p: float, *shape: int) -> torch.Tensor:
        """p의 확률로 1, 아니면 0."""
        return (torch.rand(shape, generator=self.g, device=self.device) < p).to(self._kind(shape))

    def _i(self, hi: int, n: int) -> torch.Tensor:
        return torch.randint(hi, (n,), generator=self.g, device=self.device)

    def _some(self, n: int, p: float) -> slice:
        """n장 가운데 p만큼을 이어서 고른다. 나머지에는 계산을 하지 않아 빠르다. 나중에 섞으므로 이어져 있어도 괜찮다."""
        k = max(min(int(n * p + self.r.random()), n), 1)
        a = self.r.randint(0, n - k)
        return slice(a, a + k)

    # ------------------------------------------------------------ 겹치기

    def _put(
        self, tiles: torch.Tensor, cx: torch.Tensor, cy: torch.Tensor, h: torch.Tensor, slant: torch.Tensor | None = None
    ) -> torch.Tensor:
        """조각을 글자 높이 h로 판 위 (cx, cy)에 놓은 불투명도 (n, H, W)."""
        cx, cy, h = (v.view(-1, 1, 1) for v in (cx, cy, h))
        y = ((self.yy - cy) / h).expand(len(tiles), H, W)
        x = (self.xx - cx) / h + (y * slant.view(-1, 1, 1) if slant is not None else 0)
        grid = torch.stack([x.expand_as(y), y], -1) * (2 * INK / TILE)
        return F.grid_sample(tiles.to(self.dtype).unsqueeze(1) / 255, grid.to(self.dtype), align_corners=False)[:, 0]

    @staticmethod
    def _over(img: torch.Tensor, alpha: torch.Tensor, color: torch.Tensor) -> torch.Tensor:
        """alpha (n, H, W)만큼 color (n, 3) 또는 (n, 3, H, W)를 덮는다."""
        color = color if color.dim() == 4 else color[:, :, None, None]
        return torch.lerp(img, color.to(img.dtype), alpha.unsqueeze(1).to(img.dtype))

    @staticmethod
    def _blur(a: torch.Tensor, sigma: float) -> torch.Tensor:
        """(n, c, h, w)를 흐리게 한다."""
        r = max(int(sigma * 2.5), 1)
        x = torch.arange(-r, r + 1, device=a.device, dtype=torch.float32)
        k = torch.exp(-(x**2) / (2 * sigma**2))
        k = (k / k.sum()).to(a.dtype).view(1, 1, 1, -1).expand(a.shape[1], 1, 1, -1)
        a = F.conv2d(F.pad(a, (r, r, 0, 0), mode="replicate"), k, groups=a.shape[1])
        return F.conv2d(F.pad(a, (0, 0, r, r), mode="replicate"), k.transpose(2, 3), groups=a.shape[1])

    def _disk(self, cx: torch.Tensor, cy: torch.Tensor, r: torch.Tensor, soft: float = 1.0) -> torch.Tensor:
        d = torch.sqrt((self.xx - cx.view(-1, 1, 1)) ** 2 + (self.yy - cy.view(-1, 1, 1)) ** 2)
        return ((r.view(-1, 1, 1) - d) / soft + 0.5).clamp(0, 1).to(self.dtype)

    # ------------------------------------------------------------ 칸

    def _scenery(self, n: int, bank: torch.Tensor | None = None) -> torch.Tensor:
        """경기 장면 조각 (n, 3, H, W)."""
        bank = self.scenes if bank is None else bank
        s = bank[self._i(len(bank), n)].to(self.dtype)
        return (s * (self._u(0.6, 1.25, n, 1, 1, 1) / 255) + self._n(0, 0.06, n, 3, 1, 1)).clamp(0, 1)

    def _team(self, n: int) -> torch.Tensor:
        """팀 색 (n, 3) BGR. 파랑과 빨강이 대부분이고, 색을 바꿔 쓰는 사람을 위해 다른 색도 섞는다."""
        kind = self._u(0, 1, n)
        usual = kind < 0.86
        hue = torch.where(kind < 0.43, self._n(200, 7, n), torch.where(usual, self._n(349, 9, n), self._u(0, 360, n))) % 360
        sat = torch.where(usual, self._u(0.62, 1.0, n), self._u(0.0, 1.0, n))
        val = torch.where(usual, self._u(0.55, 1.0, n), self._u(0.3, 1.0, n))
        k = [(m + hue / 60) % 6 for m in (1, 3, 5)]
        return torch.stack([val * (1 - sat * torch.minimum(x, 4 - x).clamp(0, 1)) for x in k], 1)

    def _tile(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """숫자를 쓰기 전의 칸 (n, 3, H, W)과 팀 색."""
        team, scene = self._team(n), self._scenery(n)
        img = torch.lerp(scene, team[:, :, None, None].to(self.dtype), 1 - self._u(0.02, 0.5, n, 1, 1, 1) * self._p(0.85, n, 1, 1, 1))
        # 죽은 선수의 칸은 다시 살아날 때까지 왼쪽부터 밝아진다
        s = self._some(n, 0.2)
        k = s.stop - s.start
        dark = (self.xx > self._u(EDGE, W + 30, k, 1, 1)) * self._u(0.2, 0.75, k, 1, 1)
        dull = torch.lerp(img[s], img[s].mean(1, keepdim=True), 0.55) * self._u(0.2, 1.0, k, 1, 1, 1)
        img[s] = self._over(img[s], dark.expand(k, H, W), dull)
        s = self._some(n, 0.9)
        img[s] = self._over(img[s], *self._face(s.stop - s.start))
        # 칸 밖: 왼쪽은 빈틈, 위는 장면이나 흰 띠, 아래는 어두운 이름표
        e = EDGE
        img[:, :, e:, :e] = scene[:, :, e:, -e:]
        img[:, :, :e] = scene[:, :, -e:]
        s = self._some(n, 0.3)
        img[s, :, :e] = scene[s, :, :e] * 0.1 + 0.88
        img[:, :, -e:] = (team * self._u(0.1, 0.6, n, 1))[:, :, None, None].to(self.dtype)
        return img, team

    def _face(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """오른쪽에 걸친 초상화의 (불투명도, 색)."""
        p = self.portraits[self._i(len(self.portraits), n)].to(self.dtype) / 255
        x0 = self._u(EDGE + 66, EDGE + 100, n).round().view(n, 1, 1)
        grid = torch.stack([((self.xx - x0) / TILE * 2 - 1).expand(n, H, W), (self.yy / H * 2 - 1).expand(n, H, W)], -1)
        p = F.grid_sample(p, grid.to(self.dtype), align_corners=False)
        return p[:, 3] * (1 - self._p(0.2, n, 1, 1) * self._u(0.1, 0.7, n, 1, 1)), p[:, :3] * self._u(0.35, 1.0, n, 1, 1, 1)

    def _spark(self, img: torch.Tensor, team: torch.Tensor, chance: float, lo: float, hi: float) -> None:
        """번개나 번쩍임을 덮는다. img를 바로 고친다."""
        s = self._some(len(img), chance)
        n = s.stop - s.start
        e = self.effects[self._i(len(self.effects), n)].to(self.dtype)
        white = self._u(0.3, 1.0, n, 1)
        img[s] = self._over(img[s], e * (self._u(lo, hi, n, 1, 1) / 255), team[s] * (1 - white) + white)

    def _ink_color(self, team: torch.Tensor) -> torch.Tensor:
        """흰 글자도 조금 비쳐서 팀 색이 살짝 돈다."""
        n = len(team)
        return (1 - (1 - team) * self._u(0, 0.22, n, 1)) * self._u(0.9, 1.0, n, 1)

    def _shadow(self, img: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """글자 둘레의 옅은 그늘."""
        s = self._blur(F.max_pool2d(alpha.unsqueeze(1), 3, 1, 1), 1.6)
        return img * (1 - s * self._u(0, 0.75, len(img), 1, 1, 1))

    def _text(self, value: torch.Tensor, far: float = 0.12) -> torch.Tensor:
        """숫자와 %의 불투명도 (n, H, W). far는 자리와 크기가 보통과 많이 다른 것의 비율이다."""
        n = len(value)
        style = self._i(len(self.glyphs), n)
        two, a, b = value >= 10, torch.div(value, 10, rounding_mode="floor"), value % 10
        odd = self._p(far, n) > 0
        h = torch.where(odd, self._u(34, 58, n), self._n(45, 2.2, n).clamp(39, 51))
        cx = EDGE + torch.where(odd, self._u(42, 60, n), self._n(51.5, 1.6, n))
        cy = EDGE + torch.where(odd, self._u(28, 41, n), self._n(33.6, 1.1, n))
        slant = torch.where(self._p(0.88, n) > 0, self._n(0.225, 0.03, n), self._u(0, 0.33, n))
        w = self.widths[style]
        wa, wb = (w.gather(1, d[:, None])[:, 0] * h for d in (a, b))
        hp = h * self._u(0.52, 0.70, n)
        wp, gap, gap2 = w[:, PERCENT] * hp, h * self._u(0.05, 0.16, n), h * self._u(0.08, 0.30, n)
        first = torch.where(two, wa + gap, 0 * wa)
        left = cx - (first + wb + gap2 + wp) / 2
        xb, yp = left + first + wb / 2, cy + (h - hp) / 2 + h * self._u(-0.03, 0.08, n)
        out = self._put(self.glyphs[style, b], xb, cy, h, slant)
        i = two.nonzero()[:, 0]
        out[i] = torch.maximum(out[i], self._put(self.glyphs[style[i], a[i]], (left + wa / 2)[i], cy[i], h[i], slant[i]))
        p = self._put(self.glyphs[style, PERCENT], xb + wb / 2 + gap2 + wp / 2 - slant * (yp - cy), yp, hp, slant)
        return torch.maximum(out, p * self._p(0.97, n, 1, 1) * self._u(0.75, 1.0, n, 1, 1))

    # ------------------------------------------------------------ 상태별 그림

    def _numbers(self, n: int) -> Part:
        value = torch.where(self._p(0.28, n) > 0, self._i(10, n), self._i(90, n) + 10)
        img, team = self._tile(n)
        self._spark(img, team, 0.25, 0.1, 0.8)
        # 막 쓴 뒤의 숫자는 팀 색으로 빛나면서 서서히 나타난다
        fade = self._p(0.12, n) > 0
        seen = torch.where(fade, self._u(0.08, 1.0, n), 1.0)
        glow, color = (team * 0.6 + 0.5).clamp(0, 1), self._ink_color(team)
        color = torch.where(fade[:, None], torch.lerp(glow, color, seen[:, None] ** 2), color)
        text = self._text(value)
        a = text * seen.view(-1, 1, 1).to(self.dtype)
        back, img = img, self._over(self._shadow(img, a), a, color)
        # 흐린 숫자는 바탕과 구별되는 만큼만 숫자로 친다
        far = ((img - back).abs().mean(1) * text).float().sum((1, 2)) / text.float().sum((1, 2))
        clear = ((far - 0.05) / 0.05).clamp(0, 1)
        self._spark(img, team, 0.10, 0.1, 0.45)
        tens = torch.where(value >= 10, torch.div(value, 10, rounding_mode="floor"), BLANK)
        return img, tens, value % 10, torch.stack([clear, 0 * clear, 1 - clear, 0 * clear], 1)

    def _same(self, img: torch.Tensor, state: int) -> Part:
        zero = torch.zeros(len(img), dtype=torch.long, device=self.device)
        return img, zero, zero, F.one_hot(zero + state, len(STATES)).float()

    def _ready(self, n: int) -> Part:
        img, team = self._tile(n)
        self._spark(img, team, 0.5, 0.2, 1.0)
        m = round(n * 0.6)
        img = torch.cat([self._checked(img[:m], team[:m]), self._using(img[m:], team[m:])])
        self._spark(img, team, 0.35, 0.1, 0.7)
        out = self._same(img, READY)
        out[3][m:] = F.one_hot(torch.tensor(ACTIVE, device=self.device), len(STATES)).float()
        return out

    def _checked(self, img: torch.Tensor, team: torch.Tensor) -> torch.Tensor:
        """흰 원과 체크 표시. 막 준비된 순간에는 테두리가 없고 더 크다."""
        n = len(img)
        cx, cy, white = EDGE + self._n(51.5, 1.6, n), EDGE + self._n(37, 1.2, n), self._ink_color(team)
        flash = self._p(0.2, n)
        r = torch.where(flash > 0, self._u(22, 36, n), self._n(26, 1.2, n))
        ring, gap = r * self._u(0.10, 0.20, n), r * self._u(0.08, 0.17, n)
        img = self._over(img, self._disk(cx, cy, r + 7, 14) * self._u(0, 0.6, n, 1, 1), white)
        img = self._over(img, self._disk(cx, cy, r), white)
        hole = self._disk(cx, cy, r - ring) * (1 - self._disk(cx, cy, r - ring - gap)) * (1 - flash).view(-1, 1, 1).to(self.dtype)
        gray = (team * 0.35 + self._u(0.15, 0.45, n, 1)).clamp(0, 1)
        img = self._over(img, hole * self._u(0.6, 1.0, n, 1, 1), gray)
        mark = self._put(self.check[self._i(len(self.check), n)], cx + self._n(0, 1, n), cy + self._n(0, 1, n), r * self._u(0.42, 0.62, n))
        return self._over(img, mark * self._u(0.7, 1.0, n, 1, 1), gray)

    def _using(self, img: torch.Tensor, team: torch.Tensor) -> torch.Tensor:
        """어두운 원 위의 흰 궁극기 그림. 남은 시간을 흰 부채꼴로 보여주는 영웅도 있다."""
        n = len(img)
        cx, cy, r, white = EDGE + self._n(45, 3, n), EDGE + self._n(37, 1.5, n), self._n(30, 1.6, n), self._ink_color(team)
        img = self._over(img, self._disk(cx, cy, r, 6) * self._u(0.1, 0.75, n, 1, 1), team * self._u(0.2, 0.75, n, 1))
        a = self._put(self.icons[self._i(len(self.icons), n)], cx, cy, self._u(42, 58, n), self._n(0, 0.05, n))
        img = self._over(self._shadow(img, a), a * (1 - self._p(0.1, n, 1, 1) * self._u(0, 0.55, n, 1, 1)), white)
        s = self._some(n, 0.3)
        k, x, y = s.stop - s.start, cx[s].view(-1, 1, 1), cy[s].view(-1, 1, 1)
        turn = (torch.atan2(self.xx - x, y - self.yy) / (2 * math.pi)) % 1.0
        pie = self._disk(cx[s], cy[s], r[s]) * (turn < self._u(0.05, 1.0, k, 1, 1)) * self._u(0.2, 0.75, k, 1, 1)
        img[s] = self._over(img[s], pie, white[s])
        return img

    def _others(self, n: int) -> Part:
        """읽을 수 없는 것: 빈 칸, 효과로 덮인 칸, 잘린 숫자, HUD가 없는 화면."""
        a, b, c = round(n * 0.30), round(n * 0.18), round(n * 0.16)
        img, team = self._tile(a + b + c)
        self._spark(img[:a], team[:a], 0.6, 0.1, 1.0)
        img[a : a + b] = self._burst(img[a : a + b], team[a : a + b])
        # 틀이 크게 어긋나 잘린 숫자
        cut = self._over(img[a + b :], self._text(self._i(90, c) + 10, far=0), self._ink_color(team[a + b :]))
        across, sign = self._p(0.5, c), self._p(0.5, c) * 2 - 1
        dx, dy = self._u(26, 46, c) * sign * across, self._u(24, 44, c) * sign * (1 - across)
        x, y = (self.xx - dx.view(-1, 1, 1)) / W * 2 - 1, (self.yy - dy.view(-1, 1, 1)) / H * 2 - 1
        grid = torch.stack([x.expand(c, H, W), y.expand(c, H, W)], -1)
        img[a + b :] = F.grid_sample(cut, grid.to(self.dtype), padding_mode="reflection", align_corners=False)
        plain, words = round(n * 0.05), round(n * 0.14)
        flat = (self._u(0, 1, plain, 3, 1, 1) + self._n(0, 0.02, plain, 3, H, W)).clamp(0, 1)
        rest = self._scenery(n - a - b - c - plain - words)
        return self._same(torch.cat([img, flat, self._scenery(words, self.captions), rest]), UNREADABLE)

    def _burst(self, img: torch.Tensor, team: torch.Tensor) -> torch.Tensor:
        """준비되는 순간의 번쩍임. 칸 전체가 밝아지고 가운데에 어두운 원만 보인다."""
        n = len(img)
        white = self._ink_color(team)
        img = self._over(img, self._text(self._i(100, n)) * self._u(0, 0.12, n, 1, 1), white)
        flash = (team * self._u(0.9, 1.6, n, 1) + self._u(0, 0.5, n, 1)).clamp(0, 1)
        img = self._over(img, (self._u(0, 0.95, n, 1, 1) * self._p(0.7, n, 1, 1)).expand(n, H, W), flash)
        k = n // 2
        cx, cy, r = EDGE + self._n(51, 2, k), EDGE + self._n(37, 1.5, k), self._u(18, 30, k)
        ball = self._disk(cx, cy, r)
        img[:k] = self._over(img[:k], ball, (self._u(0, 0.7, k, 3) + team[:k] * 0.4).clamp(0, 1))
        img[:k] = self._over(img[:k], (ball - self._disk(cx, cy, r - self._u(1.5, 5, k))).clamp(0, 1), white[:k])
        return img

    # ------------------------------------------------------------ 영상으로 찍고 다시 자르기

    def _camera(self, img: torch.Tensor) -> torch.Tensor:
        """판 그림 (n, 3, H, W)을 영상 크기로 줄여 압축한 뒤 (n, 3, 76, 96)으로 잘라 낸다."""
        n, r = len(img), self.r
        fit = lambda x, h, w: F.interpolate(x, (h, w), mode="bilinear", antialias=True, align_corners=False)  # noqa: E731
        # 기준 화면 1화소가 영상에서 몇 화소인지. 720p는 0.66, 1080p는 0.99, 4K는 1.98이다
        k = r.uniform(0.93, 1.07) if r.random() < 0.45 else math.exp(r.uniform(math.log(0.60), math.log(2.05)))
        ax = r.uniform(0.74, 1.35) if r.random() < 0.2 else 1.0
        h, w = round(H / 2 * k), round(W / 2 * k * ax)
        img = fit(img.clamp(0, 1), h, w)
        if r.random() < 0.15:
            # 편집으로 확대한 영상은 원래 화소가 적다
            z = r.uniform(1.2, 2.0)
            img = F.interpolate(fit(img, round(h / z), round(w / z)), (h, w), mode="bicubic", align_corners=False)
        if r.random() < 0.5:
            img = torch.lerp(img, self._blur(img, r.uniform(0.4, 0.9)), self._u(-0.9, 1.0, n, 1, 1, 1))
        img = self._tone(img)
        if r.random() < 0.9:
            img = self._compress(img)
        img = img + self._n(0, 1, n, 3, h, w) * self._u(0, 0.02, n, 1, 1, 1)
        # 틀이 1~2화소 어긋나는 것까지 흉내 내며 늘린다
        far = self._p(0.2, n) > 0
        dx, dy = (torch.where(far, self._u(-7, 7, n), self._n(0, 1.3, n)) for _ in range(2))
        sx, sy = (1 + torch.where(far, self._u(-0.07, 0.07, n), self._n(0, 0.012, n)) for _ in range(2))
        t = torch.zeros(n, 2, 3, device=self.device)
        t[:, 0, 0], t[:, 1, 1], t[:, 0, 2], t[:, 1, 2] = sx * SIZE[0] / W, sy * SIZE[1] / H, dx * 2 / W, dy * 2 / H
        grid = F.affine_grid(t, [n, 3, SIZE[1], SIZE[0]], align_corners=False)
        return F.grid_sample(img, grid.to(img.dtype), padding_mode="border", align_corners=False).clamp(0, 1)

    def shake(self, img: torch.Tensor) -> torch.Tensor:
        """승인된 실제 그림 (n, 3, 76, 96)을 조금 흔든다. 적은 그림을 통째로 외우지 않게 한다."""
        n, _, h, w = img.shape
        img = img.to(self.dtype)
        if self.r.random() < 0.3:
            k = self.r.uniform(0.4, 0.8)
            small = F.interpolate(img, (round(h * k), round(w * k)), mode="bilinear", antialias=True, align_corners=False)
            img = F.interpolate(small, (h, w), mode="bilinear", align_corners=False)
        t = torch.zeros(n, 2, 3, device=self.device)
        t[:, 0, 0], t[:, 1, 1] = self._n(1, 0.02, n), self._n(1, 0.02, n)
        t[:, 0, 2], t[:, 1, 2] = self._n(0, 3 / w, n), self._n(0, 3 / h, n)
        grid = F.affine_grid(t, list(img.shape), align_corners=False).to(img.dtype)
        img = F.grid_sample(self._tone(img), grid, padding_mode="border", align_corners=False)
        return (img + self._n(0, 1, *img.shape) * self._u(0, 0.02, n, 1, 1, 1)).clamp(0, 1).float()

    def _tone(self, img: torch.Tensor) -> torch.Tensor:
        """밝기, 대비, 진하기를 흔든다. 시작할 때 화면이 서서히 밝아지는 것도 넣는다."""
        n = len(img)
        img = img.clamp(0, 1) ** self._u(0.8, 1.25, n, 1, 1, 1)
        img = torch.lerp(img.mean(1, keepdim=True), img, self._u(0.65, 1.3, n, 1, 1, 1))
        dim = 1 - self._p(0.05, n, 1, 1, 1) * self._u(0.1, 0.75, n, 1, 1, 1)
        return (((img - 0.5) * self._u(0.8, 1.15, n, 1, 1, 1) + 0.5 + self._n(0, 0.035, n, 1, 1, 1)) * dim).clamp(0, 1)

    def _compress(self, img: torch.Tensor) -> torch.Tensor:
        """영상 압축. 색은 절반 크기로 줄이고, 8x8 조각마다 약한 무늬를 버린다."""
        n, _, h, w = img.shape
        b, g, r = img.unbind(1)
        y = 0.114 * b + 0.587 * g + 0.299 * r
        color = F.avg_pool2d(torch.stack([(b - y) * 0.564, (r - y) * 0.713], 1), 2, ceil_mode=True)
        step = (torch.exp(self._u(math.log(3), math.log(48), n)) / 255).view(-1, 1, 1, 1, 1, 1).to(img.dtype)
        y = self._quantize(y.unsqueeze(1), step)[:, 0]
        cb, cr = F.interpolate(self._quantize(color, step * 0.8), (h, w), mode="bilinear", align_corners=False).unbind(1)
        cb, cr = cb / 0.564, cr / 0.713
        return torch.stack([y + cb, y - 0.194 * cb - 0.509 * cr, y + cr], 1)

    def _quantize(self, a: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        n, c, h, w = a.shape
        # 조각의 경계가 칸 위 어디에나 올 수 있게 앞쪽 여백을 무작위로 둔다
        t, l = self.r.randrange(8), self.r.randrange(8)
        a = F.pad(a, (l, -(w + l) % 8, t, -(h + t) % 8), mode="replicate")
        x = a.view(n, c, a.shape[2] // 8, 8, a.shape[3] // 8, 8).transpose(3, 4)
        f = self.dct @ x @ self.dct.T / step
        f = torch.sign(f) * torch.floor(f.abs() + 0.36) * step
        x = (self.dct.T @ f @ self.dct).transpose(3, 4)
        return x.reshape(a.shape)[:, :, t : t + h, l : l + w]

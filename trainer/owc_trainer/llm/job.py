"""학습 앞뒤의 일: 모델 받기, 자료 검사, GGUF로 바꾸기, 조각내기. 이 PC와 Modal에서 같은 코드가 돈다.

Modal 컨테이너에서도 열리므로 owc_core와 modal을 import하지 않는다.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .gguf import metadata, quant

Say = Callable[[str, float | None], None]

LLAMA_TAG, LLAMA_COMMIT = "b13678", "8fc66207115f6d567061819b19b01c632b1d4de9"
"""이 PC에서 모델을 돌리는 llama.cpp와 같은 버전. 변환 도구가 이보다 새것이면 이 PC에서 열리지 않을 수 있다."""
SOURCE_URL = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_COMMIT}"
SOURCE_SHA = "6ebdbd44336c29495c170b17558a2780463d32d06626fa4b247041b20cb8cfb8"
"""변환 도구 파일들의 (경로, git 해시) 목록을 다시 해시한 값. 압축 파일 자체의 해시는 GitHub가 바꿀 수 있어 내용으로 확인한다."""
LINUX_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
LINUX_SHA = "8b2d4ac1c4d03bf7b31e847bc091919c155cc63f5ec5f1d0d744651b6c680316"
CONVERTER = "convert_hf_to_gguf.py"
QUANT = "Q4_K_M"
MODEL, MMPROJ = "commentary.gguf", "mmproj.gguf"
CONFIGS = ("*.json", "*.jinja", "*.txt", "*.safetensors")


class JobError(RuntimeError):
    """다시 해도 똑같이 실패할 문제. 메시지는 사용자에게 그대로 보여줘도 된다."""


class OutOfTime(JobError):
    """정해 둔 시간이나 횟수를 다 썼을 때."""


def quiet(_text: str, _x: float | None = None) -> None:
    pass


def sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ---------------------------------------------------------------- 시간 재기


class Meter:
    """이 단계가 쓴 시간을 파일에 적어 둔다. 컨테이너가 중간에 바뀌어 처음부터 다시 켜져도 이어서 센다.

    Modal의 시간 제한은 컨테이너가 다시 켜질 때마다 새로 시작하므로 그것만으로는 최악의 경우를 지킬 수 없다.
    """

    START_S, STARTS = 60, 6
    """켜질 때마다 켜지는 데 걸린 시간으로 더하는 값과, 다시 켜질 수 있는 횟수."""

    def __init__(self, path: Path, limit_s: float, deadline: float = math.inf, every: float = 5.0, die: Callable[[int], None] = os._exit):
        self.path, self.limit, self.deadline, self._die = Path(path), limit_s, deadline, die
        old = _read(self.path)
        self.before = float(old.get("used", 0)) + self.START_S
        self.state = {"starts": int(old.get("starts", 0)) + 1, "used": self.before}
        self._t0, self._lock, self._end = time.monotonic(), threading.Lock(), threading.Event()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.note()
        if self.state["starts"] > self.STARTS or self.left <= 0:
            raise OutOfTime("이 단계에 정해 둔 시간이나 횟수를 다 썼습니다.")
        self._thread = threading.Thread(target=self._watch, args=(every,), daemon=True)
        self._thread.start()

    @property
    def used(self) -> float:
        return self.before + time.monotonic() - self._t0

    @property
    def left(self) -> float:
        # 다시 켜지는 데 오래 걸리는 일이 되풀이돼도, 보낸 때부터 정한 시각을 넘기지 않는다
        return min(self.limit - self.used, self.deadline - time.time())

    def note(self, **more) -> None:
        """진행 상황을 함께 적는다. 프로그램이 이 파일을 읽어 화면에 보여준다."""
        with self._lock:
            self.state |= {**more, "used": round(self.used, 1), "at": time.time()}
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def say(self, text: str, x: float | None = None) -> None:
        self.note(text=text, x=x)

    def _watch(self, every: float) -> None:
        while not self._end.wait(every):
            self.note()
            if self.left <= 0:
                self._die(3)  # 스스로 끝내지 못했으면 컨테이너째 끈다
                return

    def close(self) -> None:
        self._end.set()
        self._thread.join(10)
        self.note()


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- 준비


def fetch_base(base: dict, root: Path, say: Say = quiet) -> Path:
    """공개 모델의 정해 둔 버전을 받고 가중치의 해시를 확인한다. 이미 확인한 것이 있으면 그대로 쓴다."""
    out = Path(root) / base["key"]
    mark = {"revision": base["revision"], "weights": base["weights"]}
    if _read(out / "checked.json") == mark and all((out / n).is_file() for n in base["weights"]):
        return out
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    say(f"{base['name']} 모델을 받는 중 (약 {base['size_gb']}GB)", None)
    # token=False: 이 PC에 저장된 로그인 정보가 있어도 보내지 않는다
    snapshot_download(base["repo"], revision=base["revision"], local_dir=out, allow_patterns=list(CONFIGS), token=False)
    say("받은 모델을 확인하는 중", None)
    for name, sha in base["weights"].items():
        if not (out / name).is_file() or sha256(out / name) != sha:
            (out / name).unlink(missing_ok=True)
            raise JobError(f"받은 모델 파일이 원본과 다릅니다: {name}")
    (out / "checked.json").write_text(json.dumps(mark), encoding="utf-8")
    return out


def check_data(base: Path, data: Path, say: Say = quiet) -> dict:
    """GPU를 켜기 전에 모든 문장을 실제로 토큰으로 바꿔 본다. 하나라도 들어가지 않으면 여기서 멈춘다."""
    from .encode import Encoder

    enc, longest, n = Encoder(base), 0, {}
    for split in ("train", "val"):
        rows = [json.loads(x) for x in (Path(data) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        n[split] = len(rows)
        for i, r in enumerate(rows):
            try:
                longest = max(longest, len(enc(r["messages"], data, images=False)))
            except (ValueError, OSError) as e:
                raise JobError(f"학습할 수 없는 문장이 있습니다 ({r['id']}): {e}") from e
            if i % 50 == 0:
                say(f"자료를 확인하는 중 ({i + 1}/{len(rows)})", None)
    if not all(n.values()):
        raise JobError("학습용이나 검증용 문장이 없습니다.")
    return {**n, "longest": longest}


# ---------------------------------------------------------------- GGUF


def source_digest(files: dict[str, bytes]) -> str:
    def blob(b: bytes) -> str:
        return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()  # noqa: S324 - git이 쓰는 해시

    return hashlib.sha256("\n".join(f"{k} {blob(v)}" for k, v in sorted(files.items())).encode()).hexdigest()


def unpack_source(archive: bytes, out: Path) -> Path:
    """llama.cpp 소스에서 변환 도구만 꺼낸다. 내용이 정해 둔 것과 다르면 아무것도 남기지 않는다."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as t:
        for m in t:
            name = m.name.partition("/")[2]
            if m.isfile() and (name == CONVERTER or name.startswith(("conversion/", "gguf-py/gguf/"))):
                files[name] = t.extractfile(m).read()
    return _write_source(files, out)


def _write_source(files: dict[str, bytes], out: Path) -> Path:
    if source_digest(files) != SOURCE_SHA:
        raise JobError("변환 도구의 내용이 정해 둔 것과 다릅니다. 쓰지 않습니다.")
    out, tmp = Path(out), Path(out).with_name(Path(out).name + ".making")
    shutil.rmtree(tmp, ignore_errors=True)
    for name, b in files.items():
        p = tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    tmp.rename(out)
    return out


def source_ok(folder: Path) -> bool:
    folder = Path(folder)
    if not (folder / CONVERTER).is_file():
        return False
    names = [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return source_digest({n: (folder / n).read_bytes() for n in names}) == SOURCE_SHA


def fetch_source(tools: Path, say: Say = quiet) -> Path:
    """변환 도구를 tools 아래 새 폴더에 받아 둔다. 이미 있으면 내용만 확인한다."""
    import httpx

    out = Path(tools) / f"llama-convert-{LLAMA_TAG}"
    if source_ok(out):
        return out
    if out.exists():
        raise JobError(f"변환 도구 폴더의 내용이 정해 둔 것과 다릅니다. 폴더를 지우고 다시 해 주세요: {out}")
    say("변환 도구를 받는 중 (약 40MB)", None)
    r = httpx.get(SOURCE_URL, timeout=120, follow_redirects=True)
    r.raise_for_status()
    return unpack_source(r.content, out)


def _run(cmd: list[str], what: str, timeout: float) -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"}
    try:
        r = subprocess.run(
            cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=max(timeout, 1),
            text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as e:
        raise OutOfTime(f"{what} 단계가 시간 안에 끝나지 않았습니다.") from e
    if r.returncode:
        raise JobError(f"{what} 단계가 실패했습니다 (코드 {r.returncode}).\n" + "\n".join(r.stdout.splitlines()[-8:]))


def to_gguf(
    merged: Path, out: Path, *, source: Path, quantize: Path, temp: Path, mmproj: bool = False, timeout: float = 1800, say: Say = quiet
) -> dict:
    """합친 모델을 Q4_K_M GGUF로 바꾸고, 실행할 때 필요한 정보가 제대로 들어갔는지 확인한다."""
    merged, out, temp = Path(merged), Path(out), Path(temp)
    out.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=True)
    big, end = temp / "bf16.gguf", time.monotonic() + timeout
    tool = [sys.executable, str(Path(source) / CONVERTER), str(merged)]
    try:
        say("GGUF로 바꾸는 중", None)
        _run([*tool, "--outfile", str(big), "--outtype", "bf16", "--no-mtp"], "GGUF 변환", end - time.monotonic())
        say(f"{QUANT}로 압축하는 중", None)
        _run([str(quantize), str(big), str(out / MODEL), QUANT], "압축", end - time.monotonic())
        if mmproj:
            say("이미지 입력 파일을 만드는 중", None)
            _run([*tool, "--mmproj", "--outfile", str(out / MMPROJ), "--outtype", "f16"], "이미지 입력 변환", end - time.monotonic())
    finally:
        big.unlink(missing_ok=True)
    m = metadata(out / MODEL)
    template = merged / "chat_template.jinja"
    if quant(m) != QUANT:
        raise JobError(f"압축 방식이 {QUANT}가 아닙니다: {quant(m)}")
    if template.is_file() and m.get("tokenizer.chat_template", "").strip() != template.read_text(encoding="utf-8").strip():
        raise JobError("변환한 모델의 대화 틀이 학습할 때와 다릅니다.")
    return {"arch": m.get("general.architecture"), "quant": quant(m)}


# ---------------------------------------------------------------- 조각내기

PIECE = 128 * 2**20


def cut(file: Path, folder: Path, size: int = PIECE) -> dict:
    """큰 파일을 조각내고 조각마다 해시를 적는다. 받다가 끊겨도 다 받은 조각은 다시 받지 않는다."""
    shutil.rmtree(folder, ignore_errors=True)
    Path(folder).mkdir(parents=True)
    whole, pieces = hashlib.sha256(), []
    with Path(file).open("rb") as f:
        while b := f.read(size):
            name = f"{len(pieces):04d}"
            (Path(folder) / name).write_bytes(b)
            whole.update(b)
            pieces.append({"name": name, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()})
    return {"name": Path(file).name, "size": Path(file).stat().st_size, "sha256": whole.hexdigest(), "pieces": pieces}


def join(info: dict, folder: Path, out: Path) -> None:
    """받은 조각을 이어 붙이고 전체 해시를 확인한다."""
    tmp, whole = Path(out).with_suffix(".part"), hashlib.sha256()
    with tmp.open("wb") as f:
        for p in info["pieces"]:
            b = (Path(folder) / p["name"]).read_bytes()
            whole.update(b)
            f.write(b)
    if whole.hexdigest() != info["sha256"]:
        tmp.unlink()
        raise JobError("받은 모델 파일이 Modal에서 만든 것과 다릅니다.")
    tmp.replace(out)

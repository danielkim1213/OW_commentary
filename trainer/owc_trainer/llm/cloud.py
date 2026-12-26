"""Modal과 이야기하는 유일한 파일.

컨테이너를 켜는 곳은 Cloud.start 하나뿐이고, 그 안에서 문지기의 허락을 쓰지 않으면 아무것도 보내지 않는다.
배포(deploy)는 쓰지 않는다. 배포한 앱은 컨테이너가 죽으면 끝없이 다시 켜질 수 있기 때문이다.
로그인 정보는 Modal이 관리하는 파일(~/.modal.toml)에만 있고, 여기서는 있는지만 확인한다.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from owc_core.paths import tools_dir
from owc_core.schema import now_iso

from . import job
from .cost import CostError, Gate, Launch, Stage

if TYPE_CHECKING:
    import modal

CODE = (
    "__init__.py", "llm/__init__.py", "llm/encode.py", "llm/gguf.py", "llm/job.py", "llm/merge.py", "llm/remote.py",
    "llm/settings.py", "llm/training.py",
)
"""컨테이너에 올리는 우리 코드. 이것 말고는 아무 파일도 저절로 올라가지 않는다."""
PINS = ("torch", "transformers", "peft", "safetensors", "tokenizers", "pillow", "numpy", "huggingface-hub", "sentencepiece", "httpx")
APP = "owc"
GONE_S = 180
"""시간 제한이 지난 뒤 이만큼 더 기다려도 소식이 없으면 끈다."""


class CloudError(RuntimeError):
    """Modal에 닿지 못했을 때. 잠시 뒤에 다시 하면 될 수 있다."""


@dataclass(frozen=True)
class Poll:
    state: Literal["running", "done", "lost"]
    """lost: 결과 없이 끝났다 (시간 초과, 컨테이너가 죽음, 앱이 멈춤)."""
    result: dict | None = None
    error: str = ""


def app_name(id: str, key: str) -> str:
    return f"{APP}-{id}-{key}"


def limits(stage: Stage, x: Launch) -> dict[str, Any]:
    """컨테이너 하나의 크기와 시간. 켜지는 시간과 도는 시간을 더해도 장부에 적은 시간(max_s)을 넘지 않는다."""
    startup = min(600, x.max_s // 3)
    mem = int(stage.memory_gib * 1024)
    return {
        "gpu": stage.gpu, "cpu": (stage.cores, stage.cores), "memory": (mem, mem), "startup_timeout": startup, "timeout": x.max_s - startup,
        "retries": 0, "min_containers": 0, "max_containers": 1, "buffer_containers": 0, "scaledown_window": 2,
        "single_use_containers": True, "allow_pickle": False, "include_source": False,
    }


class Cloud:
    """실제 Modal. 시험에서는 같은 함수를 가진 가짜로 바꾼다."""

    def problem(self) -> str | None:
        """Modal을 쓸 준비가 안 됐으면 그 이유. 인터넷에 접속하지 않는다."""
        if importlib.util.find_spec("modal") is None:
            return "Modal 프로그램이 설치되어 있지 않습니다."
        path = Path(os.environ.get("MODAL_CONFIG_PATH") or Path.home() / ".modal.toml")
        if not path.is_file() and not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")):
            return "아직 Modal에 로그인하지 않았습니다."
        return None

    # ------------------------------------------------------------ 켜기

    def start(self, gate: Gate, id: str, key: str, volume: str, spec: dict) -> Launch:
        """허락 하나를 써서 컨테이너 하나를 켠다. 돈이 드는 일은 여기서만 시작된다."""
        import modal

        from . import remote

        if why := self.problem():
            raise CloudError(why)
        try:
            files = None if spec.get("ping") else job.fetch_source(tools_dir())
        except httpx.HTTPError as e:
            raise CloudError(f"변환 도구를 받지 못했습니다. {_text(e)}") from e
        stage, x = gate.redeem(id, key)
        kind = limits(stage, x)
        app = modal.App(app_name(id, key), include_source=False)
        if stage.name != "ping":
            kind["volumes"] = {str(remote.VOL.as_posix()): modal.Volume.from_name(volume, version=2)}
        fn = app.function(image=self._image(modal, files), **kind)(getattr(remote, stage.name))
        try:
            with app.run(detach=True):
                gate.update(id, key, app_id=app.app_id, at=now_iso())  # 환경을 만드는 시간은 컨테이너 시간이 아니다
                more = {"key": key, "volume": volume, "limit_s": kind["timeout"], "deadline": time.time() + kind["timeout"]}
                call = fn.spawn(json.dumps({**spec, **more}, ensure_ascii=False))
                return gate.update(id, key, call_id=call.object_id, state="running")
        except CostError:
            raise
        except Exception as e:  # noqa: BLE001 - 어디까지 갔는지 모르므로 부른 쪽이 앱을 찾아 멈춘다
            raise CloudError(f"Modal에서 작업을 시작하지 못했습니다. {_text(e)}") from e

    def _image(self, modal: Any, files: Path | None) -> "modal.Image":
        root = Path(__file__).resolve().parents[1]
        img = modal.Image.debian_slim(python_version="3.11")
        names = CODE
        if files is None:
            names = ("__init__.py", "llm/__init__.py", "llm/gguf.py", "llm/job.py", "llm/remote.py")
        else:
            pins = [f"{p}=={metadata.version(p).split('+')[0]}" for p in PINS if _installed(p)]
            get = (
                f"curl -fsSL {job.LINUX_URL} -o /opt/l.tgz && echo '{job.LINUX_SHA}  /opt/l.tgz' | sha256sum -c && mkdir -p /opt/llama"
                " && tar xzf /opt/l.tgz -C /opt/llama --strip-components=1 && rm /opt/l.tgz"
            )
            img = (
                img.apt_install("curl", "ca-certificates", "libssl3", "libgomp1").run_commands(get).pip_install(*pins)
                .env({"LD_LIBRARY_PATH": "/opt/llama", "USE_HUB_KERNELS": "NO", "HF_HUB_DISABLE_TELEMETRY": "1"})
                .add_local_dir(files, "/opt/convert", ignore=["**/__pycache__/**"])
            )
        for n in names:
            img = img.add_local_file(root / n, f"/root/owc_trainer/{n}")
        return img

    # ------------------------------------------------------------ 지켜보기와 끄기

    def poll(self, call_id: str) -> Poll:
        import modal

        ex = modal.exception
        try:
            return Poll("done", json.loads(modal.FunctionCall.from_id(call_id).get(timeout=0)))
        except (ex.OutputExpiredError, ex.FunctionTimeoutError, ex.FunctionCallError, ex.RemoteError, ex.NotFoundError) as e:
            return Poll("lost", error=_text(e))
        except (ex.ConnectionError, ex.ServiceError, ex.InternalError, ex.AuthError, ex.ResourceExhaustedError, OSError) as e:
            if isinstance(e, TimeoutError) and not isinstance(e, ex.Error):
                return Poll("running")
            raise CloudError(_text(e)) from e
        except ex.Error as e:
            raise CloudError(_text(e)) from e
        except Exception as e:  # noqa: BLE001 - 컨테이너 안에서 난 오류가 그대로 올라온다
            return Poll("lost", error=_text(e))

    def apps(self) -> list[dict]:
        """우리가 켠 앱 중 아직 멈추지 않은 것."""
        rows = [r for r in self._list("app") if str(r.get("description", "")).startswith(f"{APP}-")]
        return [r for r in rows if not str(r.get("state", "")).lower().startswith("stopped") or int(r.get("tasks") or 0)]

    def containers(self) -> list[dict]:
        """우리가 켠 앱의 켜져 있는 컨테이너."""
        return [r for r in self._list("container") if str(r.get("app_name", "")).startswith(f"{APP}-")]

    def stop(self, id: str, x: Launch) -> None:
        """앱을 멈추고 컨테이너가 남지 않았는지 확인한다. 확인하지 못하면 CloudError."""
        import modal

        name = app_name(id, x.key)
        ids = {x.app_id} if x.app_id else set()
        ids |= {r["app_id"] for r in self.apps() if r["description"] == name}
        for a in ids:
            try:
                modal.App.lookup(a).stop()
            except modal.exception.NotFoundError:
                continue
            except Exception as e:  # noqa: BLE001 - 이미 멈춘 앱이면 아래 확인에서 넘어간다
                if any(r["app_id"] == a for r in self.apps()):
                    raise CloudError(f"Modal 작업을 멈추지 못했습니다. {_text(e)}") from e
        if any(r["app_name"] == name for r in self.containers()):
            raise CloudError("컨테이너가 아직 꺼지지 않았습니다.")

    def _list(self, what: str) -> list[dict]:
        try:
            r = subprocess.run(
                [sys.executable, "-m", "modal", what, "list", "--json"], capture_output=True, text=True, encoding="utf-8", timeout=60,
                stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUTF8": "1"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode:
                raise CloudError(f"Modal 상태를 읽지 못했습니다. {(r.stderr or r.stdout).strip()[-200:]}")
            rows = json.loads(r.stdout or "[]")
        except (subprocess.TimeoutExpired, ValueError) as e:
            raise CloudError("Modal 상태를 읽지 못했습니다.") from e
        return [{k.lower().replace(" ", "_"): v for k, v in row.items()} for row in rows]

    # ------------------------------------------------------------ 파일

    def upload(self, gate: Gate, id: str, volume: str, folder: Path) -> None:
        """학습 자료를 올린다. 허락받은 작업의 자료만 올릴 수 있다. 비교용 상황 파일은 올리지 않는다."""
        import modal

        s = gate.entry(id)
        if s.state != "open" or s.plan.dataset != Path(folder).name:
            raise CostError("허락받지 않은 자료는 올릴 수 없습니다.")
        try:
            vol = modal.Volume.from_name(volume, create_if_missing=True, version=2)
            with vol.batch_upload(force=True) as b:
                for name in ("train.jsonl", "val.jsonl"):
                    b.put_file(Path(folder) / name, f"/data/{name}")
                if any((Path(folder) / "images").iterdir()):
                    b.put_directory(Path(folder) / "images", "/data/images")
        except Exception as e:  # noqa: BLE001
            raise CloudError(f"학습 자료를 올리지 못했습니다. {_text(e)}") from e

    def read(self, volume: str, path: str) -> Iterator[bytes]:
        import modal

        try:
            yield from modal.Volume.from_name(volume).read_file(path)
        except Exception as e:  # noqa: BLE001
            raise CloudError(f"Modal에서 파일을 받지 못했습니다. {_text(e)}") from e

    def delete_volume(self, volume: str) -> None:
        import modal

        try:
            modal.Volume.objects.delete(volume, allow_missing=True)
        except Exception as e:  # noqa: BLE001
            raise CloudError(f"올린 자료를 지우지 못했습니다. {_text(e)}") from e


def _installed(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def _text(e: BaseException) -> str:
    return (str(e) or type(e).__name__).strip()[:400]

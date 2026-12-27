import json

import pytest

from owc_core.commentary.prompt import PROMPT_VERSION
from owc_core.fixtures.demo import demo_package
from owc_core.package import (
    MANIFEST, LlmInfo, Package, PackageError, PackageFile, import_package, list_packages, next_version, publish,
)


@pytest.fixture()
def pkg(tmp_path):
    return demo_package(tmp_path / "reg")


def test_publish_and_open(pkg, tmp_path):
    again = Package.open(pkg.folder)
    again.verify()
    r = again.readers()
    assert r.version == "demo-1" and r.ult is None and "ana" in r.heroes.keys
    assert again.table().name("ana") == "아나"
    good, bad = list_packages(tmp_path / "reg")
    assert [p.version for p in good] == ["demo-1"] and not bad


def test_changed_file_is_refused(pkg):
    p = pkg.path("hero_table")
    raw = p.read_bytes()
    p.write_bytes(raw.replace("아나".encode(), "안나".encode(), 1))
    with pytest.raises(PackageError, match="발행할 때와 다릅니다"):
        Package.open(pkg.folder).verify()
    p.write_bytes(raw + b" ")
    with pytest.raises(PackageError, match="크기"):
        Package.open(pkg.folder)


def test_missing_file_and_broken_manifest_are_listed_with_a_reason(pkg, tmp_path):
    pkg.path("hero_refs").unlink()
    good, bad = list_packages(tmp_path / "reg")
    assert not good and "영웅 기준 이미지" in bad["demo-1"]
    (pkg.folder / MANIFEST).write_text("{", encoding="utf-8")
    assert "깨져" in list_packages(tmp_path / "reg")[1]["demo-1"]


def test_same_version_is_not_overwritten(pkg, tmp_path):
    with pytest.raises(PackageError, match="이미 있는 버전"):
        demo_package(tmp_path / "reg")


def test_import_checks_before_copying(pkg, tmp_path):
    other = tmp_path / "other"
    got = import_package(pkg.folder, registry=other)
    assert got.folder.parent == other
    got.verify()
    p = pkg.path("hero_table")
    p.write_bytes(p.read_bytes().replace(b"a", b"b", 1))
    with pytest.raises(PackageError):
        import_package(pkg.folder, registry=tmp_path / "third")
    assert not (tmp_path / "third").exists() or not list((tmp_path / "third").iterdir())


def test_names_cannot_leave_the_folder(pkg):
    for bad in ("../x.onnx", "a/b", "C:\\x", "", ".hidden"):
        with pytest.raises(ValueError):
            PackageFile(name=bad, size=1, sha256="0" * 64)
    m = json.loads((pkg.folder / MANIFEST).read_text(encoding="utf-8"))
    m["files"]["hero_table"]["name"] = "../../secret.json"
    (pkg.folder / MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageError):
        Package.open(pkg.folder)
    with pytest.raises(PackageError):
        publish({"hero_table": pkg.path("hero_refs")}, version="../up", registry=pkg.folder.parent)


def test_failed_publish_leaves_nothing_behind(tmp_path):
    junk = tmp_path / "x.onnx"
    junk.write_bytes(b"not a model")
    with pytest.raises(Exception):
        publish({"ult_reader": junk}, version="v1", registry=tmp_path / "reg")
    assert not list((tmp_path / "reg").iterdir())


def test_llm_needs_its_information(tmp_path):
    g = tmp_path / "m.gguf"
    g.write_bytes(b"GGUF" + b"\0" * 100)
    reg = tmp_path / "reg"
    with pytest.raises(PackageError, match="해설 모델 정보"):
        publish({"llm": g}, version="v1", registry=reg)
    with pytest.raises(PackageError, match="해설 모델이 없습니다"):
        publish({"mmproj": g}, version="v1", registry=reg)
    p = publish({"llm": g}, version="v1", registry=reg, llm=LlmInfo(base="B", quant="Q4", prompt_version=PROMPT_VERSION))
    assert p.path("llm").samefile(g)  # 큰 파일은 복사하지 않고 연결한다


def test_next_version_counts_up(tmp_path):
    a = next_version(tmp_path)
    (tmp_path / a).mkdir()
    b = next_version(tmp_path)
    assert a.endswith("-1") and b.endswith("-2")


def test_unreadable_manifest_is_listed_as_bad(pkg, tmp_path):
    odd = tmp_path / "reg" / "odd"
    (odd / MANIFEST).mkdir(parents=True)
    good, bad = list_packages(tmp_path / "reg")
    assert [p.version for p in good] == ["demo-1"] and "odd" in bad


def test_first_person_guesses_travel_with_the_package(tmp_path):
    from owc_core.skillguess import SkillHabit, SkillModel

    SkillModel({"ana__1": SkillHabit("수면총", 14.0, 0.1, 0.05, 0.6, (1.0, 0.0, 3.0))}).save(tmp_path / "s.json")
    p = publish({"skill_guess": tmp_path / "s.json"}, version="a", registry=tmp_path / "r")
    assert p.skill_guess().kit("ana") == ["ana__1"] and p.ult_guess() is None and p.readers().ear is None

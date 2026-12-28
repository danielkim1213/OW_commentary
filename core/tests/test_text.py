import pytest

from owc_core.heroes import default_table
from owc_core.hud.text import clean_name, parse_clock, parse_health, parse_meters, parse_objective, parse_progress, similarity, vote_name


@pytest.mark.parametrize("raw,want", [("3:47", 227), ("347", 227), ("3•47", 227), ("3 : 42", 222), ("10:15", 615), ("00羽0", None), ("3:75", None), ("0|47", 47), ("1!23", 83), ("10|15", 615), ("", None), ("abc", None), ("| 402", 242), ("! 1:28", 88), ("1 145", 105), ("00:00 1", 0), ("11:45", 705), ("1 336", 216), ("1 3:36", 216), ("0600", 0), ("0612", None), ("0:47", 47)])
def test_clock(raw, want):
    assert parse_clock(raw) == want


@pytest.mark.parametrize("raw,want", [("11.72미터", "11.72미터"), ("1172미터", "11.72미터"), ("10 90미터", "10.90미터"), ("47%", "47%"), ("47%|", "47%"), ("47 0/0", "47%"), ("100%", "100%"), ("1.47%", None), ("120%", None), ("미터", None)])
def test_progress(raw, want):
    assert parse_progress(raw) == want


def test_distance_keeps_both_ways_to_read_a_border():
    assert parse_meters("79.81m") == [(79.81, 0.0)] and parse_meters("") == [] and parse_meters("47%") == []
    assert parse_meters("1 79.81m")[0][0] == 79.81 and {v for v, _ in parse_meters("1 79.81m")} == {79.81, 179.81}
    assert parse_meters("172.30m")[0][0] == 172.3 and {v for v, _ in parse_meters("172.30m")} == {72.3, 172.3}
    assert parse_meters("51 '20m")[0][0] == 51.2


@pytest.mark.parametrize("raw,want", [("455 525", (455, 525)), ("0/700", (0, 700)), ("| 7OO 700", (700, 700)), ("1 75 175", None), ("1 75", None), ("525", None)])
def test_health(raw, want):
    assert parse_health(raw) == want


def test_objective_drops_neighbouring_score():
    assert parse_objective("1 화물을 호위하십시오 |") == "화물을 호위하십시오"
    assert parse_objective("3 |") is None


def test_names_are_voted_per_letter():
    assert vote_name(["MAPIE", "mAPLE", "MAPLE", "MAPL"])[0] == "MAPLE"
    assert vote_name(["", "|"]) == (None, 0.0)
    # 받침은 빠뜨리기 쉬우므로 소수여도 받침 있는 쪽을 고른다
    assert vote_name(["혀무", "혀무", "현무", "혀무"])[0] == "현무"
    assert clean_name("sol!t") == "SOLIT"
    assert similarity("PEBBLE", "PEBBIE") > 0.8 > similarity("PEBBLE", "COPPER")


def test_hero_table():
    t = default_table()
    assert len(t.heroes) >= 55 and t.name("tracer") == "트레이서"
    assert t.name("brand-new") == "brand-new" and t.name(None) is None
    assert t.mentioned("솔저: 76과 디바, 다시 솔저") == ["soldier-76", "dva"]
    assert t.ults_mentioned("펄스 폭탄이 들어갑니다") == ["tracer"]


def test_clipped_objective_is_completed():
    assert parse_objective("IPOINT UNLOCKS IN") == parse_objective("CONTROL POINT UNLOCKS IN") == "CONTROL POINT UNLOCKS IN"
    assert parse_objective("ESCORT THE PAYLOAD") == "ESCORT THE PAYLOAD"

import random
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from apply_sathi.scheduler import (
    digest_due,
    due_search_slots,
    next_gap,
    slot_name,
    start_of_day,
    within_active_hours,
)

IST = ZoneInfo("Asia/Kolkata")
TIMES = [time(10, 0), time(16, 0)]


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 8, hour, minute, tzinfo=IST)


def test_slot_name() -> None:
    assert slot_name(time(9, 5)) == "09:05"


def test_no_slot_before_first_time() -> None:
    assert due_search_slots(at(9, 59), TIMES, lambda slot: False) == []


def test_slot_due_once_reached() -> None:
    assert due_search_slots(at(10, 0), TIMES, lambda slot: False) == ["10:00"]


def test_already_ran_slots_are_skipped() -> None:
    assert due_search_slots(at(17), TIMES, lambda slot: slot == "10:00") == ["16:00"]


def test_missed_slots_are_all_reported() -> None:
    assert due_search_slots(at(18), TIMES, lambda slot: False) == ["10:00", "16:00"]


def test_active_hours_window() -> None:
    hours = (time(9, 30), time(19, 0))
    assert not within_active_hours(at(9, 29), hours)
    assert within_active_hours(at(9, 30), hours)
    assert not within_active_hours(at(19, 0), hours)


def test_digest_due_once_per_day() -> None:
    assert not digest_due(at(18, 59), time(19, 0), None)
    assert digest_due(at(19, 0), time(19, 0), None)
    assert digest_due(at(19, 0), time(19, 0), "2026-12-07")
    assert not digest_due(at(20, 0), time(19, 0), "2026-12-08")


def test_start_of_day() -> None:
    assert start_of_day(at(15, 30)) == datetime(2026, 12, 8, tzinfo=IST)


def test_next_gap_within_bounds() -> None:
    rng = random.Random(7)
    for _ in range(50):
        gap = next_gap(rng, (60, 120))
        assert timedelta(seconds=60) <= gap <= timedelta(seconds=120)

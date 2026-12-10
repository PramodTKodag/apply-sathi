"""Pure time rules: when to search, when applying is allowed, when the digest goes out."""

import random
from collections.abc import Callable
from datetime import datetime, time, timedelta


def slot_name(moment: time) -> str:
    return moment.strftime("%H:%M")


def due_search_slots(
    now_local: datetime, search_times: list[time], already_ran: Callable[[str], bool]
) -> list[str]:
    current = now_local.time()
    return [
        slot_name(moment)
        for moment in sorted(search_times)
        if moment <= current and not already_ran(slot_name(moment))
    ]


def within_active_hours(now_local: datetime, active_hours: tuple[time, time]) -> bool:
    start, end = active_hours
    return start <= now_local.time() < end


def digest_due(now_local: datetime, digest_time: time, last_digest_day: str | None) -> bool:
    return now_local.time() >= digest_time and last_digest_day != now_local.date().isoformat()


def start_of_day(now_local: datetime) -> datetime:
    return now_local.replace(hour=0, minute=0, second=0, microsecond=0)


def next_gap(rng: random.Random, gap_seconds: tuple[int, int]) -> timedelta:
    return timedelta(seconds=rng.uniform(*gap_seconds))

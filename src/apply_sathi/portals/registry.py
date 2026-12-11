"""Portal name → adapter. Add a portal here only together with its adapter module."""

from collections.abc import Callable

from apply_sathi.portals.base import JobPortal
from apply_sathi.portals.internshala import InternshalaPortal
from apply_sathi.portals.naukri import NaukriPortal

_PORTALS: dict[str, Callable[[], JobPortal]] = {
    "naukri": NaukriPortal,
    "internshala": InternshalaPortal,
}


def build_portal(name: str) -> JobPortal:
    return _PORTALS[name]()

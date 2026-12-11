import pytest

from apply_sathi.portals.base import is_https_url_on

HOSTS = frozenset({"example.org", "www.example.org"})


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/jobs",
        "https://www.example.org/jobs",
        "HTTPS://WWW.EXAMPLE.ORG/jobs",
        "https://example.org:443/jobs",
    ],
)
def test_an_https_url_on_a_listed_host_is_allowed(url: str) -> None:
    assert is_https_url_on(url, HOSTS)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/jobs",
        "javascript:alert(1)",
        "https://example.org.example.com/jobs",
        "https://example.org./jobs",
        "https://jobs.example.org/jobs",
        "https://user@example.org/jobs",
        "https://user:secret@example.org/jobs",
        "https://example.org:8443/jobs",
        "https://example.org:bad/jobs",
        "https://[::1/jobs",
        "https://example.com\\@example.org/jobs",
        "https://example.org/a b",
        "https://example.org/\t",
        "https://example.org/\x00",
        "https://example.org/\x7f",
    ],
)
def test_lookalike_hosts_and_parser_tricks_are_refused(url: str) -> None:
    assert not is_https_url_on(url, HOSTS)


def test_only_the_given_hosts_are_allowed() -> None:
    assert not is_https_url_on("https://example.org/jobs", frozenset({"www.example.org"}))
    assert not is_https_url_on("https://example.org/jobs", frozenset())

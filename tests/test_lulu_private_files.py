"""Private print files are swapped for signed links. The network and gh login are faked."""

from __future__ import annotations

import io
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip("yaml")

LULU = Path(__file__).resolve().parents[1] / "scripts" / "lulu"
sys.path.insert(0, str(LULU))

import orders
import private_files
from orders import OrderError
from private_files import PrivateFiles

from tests.lulu_fakes import FakeOpener

NAME = "github-release://me/books/Print files/a.pdf"
RELEASES = [{"id": 5, "name": "Print files"}, {"id": 6, "name": "Other"}]
ASSETS = [{"id": 9, "name": "a.pdf"}]


def answer(code, **headers):
    return urllib.error.HTTPError("u", code, "x", headers, io.BytesIO())


@pytest.fixture
def connect(monkeypatch):
    def _connect(*responses):
        opener = FakeOpener(*responses)
        monkeypatch.setattr(private_files.urllib.request, "build_opener", lambda *_: opener)
        login = subprocess.CompletedProcess([], 0, stdout="secret\n")
        monkeypatch.setattr(private_files.subprocess, "run", lambda *_, **__: login)
        return PrivateFiles(), opener

    return _connect


def test_public_links_are_left_alone(connect):
    files, opener = connect()
    assert files.link("https://x.test/a.pdf") == "https://x.test/a.pdf"
    assert opener.requests == []


def test_every_use_gets_a_fresh_link(connect):
    files, opener = connect(
        RELEASES, ASSETS, answer(302, Location="https://s/1"), answer(302, Location="https://s/2")
    )
    assert [files.link(NAME), files.link(NAME)] == ["https://s/1", "https://s/2"]
    assert opener.requests[-1].full_url.endswith("/repos/me/books/releases/assets/9")
    assert opener.requests[-1].get_header("Authorization") == "Bearer secret"


def test_files_past_the_first_page_are_found(connect):
    full = [{"id": n, "name": f"{n}.pdf"} for n in range(private_files.PAGE_SIZE)]
    files, _ = connect(RELEASES, full, ASSETS, answer(302, Location="https://s/1"))
    assert files.link(NAME) == "https://s/1"


@pytest.mark.parametrize(
    ("responses", "message"),
    [
        ([[]], "Expected one release"),
        ([[RELEASES[0], RELEASES[0]]], "Expected one release"),
        ([RELEASES, []], "no file a.pdf"),
        ([answer(404)], "GitHub refused"),
        ([RELEASES, ASSETS, answer(404)], "no download link"),
        ([RELEASES, ASSETS, {}], "no download link"),
        ([TimeoutError("slow")], "Could not reach GitHub"),
    ],
)
def test_problems_are_explained_without_the_login(connect, responses, message):
    files, _ = connect(*responses)
    with pytest.raises(OrderError, match=message) as caught:
        files.link(NAME)
    assert "secret" not in str(caught.value)


def test_a_missing_github_login_is_explained(connect, monkeypatch):
    files, _ = connect()

    def fail(*_, **__):
        raise FileNotFoundError("gh")

    monkeypatch.setattr(private_files.subprocess, "run", fail)
    with pytest.raises(OrderError, match="gh auth login"):
        files.link(NAME)


def test_an_order_gets_links_for_both_files(connect):
    files, _ = connect(
        RELEASES, ASSETS, answer(302, Location="https://s/1"), answer(302, Location="https://s/2")
    )
    book = orders.Book("T", "P", 32, 1, NAME, NAME)
    order = orders.Order("n", "e", "MAIL", {}, (book,))
    ready = files.order(order).books[0]
    assert (ready.interior_url, ready.cover_url) == ("https://s/1", "https://s/2")

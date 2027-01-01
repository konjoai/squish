"""Tests for the Lulu ordering tool. HTTP is always mocked; nothing is ever ordered."""

from __future__ import annotations

import http.client
import io
import json
import sys
import urllib.error
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

LULU = Path(__file__).resolve().parents[1] / "scripts" / "lulu"
sys.path.insert(0, str(LULU))

import lulu_client
import order_books
import order_client
import orders
from lulu_client import Credentials, LuluError
from orders import OrderError

from tests.lulu_fakes import FakeOpener, cost_response

SAMPLE = LULU / "samples" / "sample_order.yaml"
LOGIN = {"access_token": "tok", "expires_in": 3600}
NO_JOBS = {"results": []}
SIZE = {"width": "17.382", "height": "8.750"}
INTERIOR_OK = {"status": "NORMALIZED", "page_count": 32}
COVER_OK = {"status": "NORMALIZED"}
FILES_OK = [SIZE, {"id": 1}, INTERIOR_OK, {"id": 2}, COVER_OK]
JOB = {
    "id": 7,
    "external_id": "sandbox-sample-001",
    "status": {"name": "CREATED", "message": "Waiting"},
    "line_items": [{"title": "Sandbox Sample Book", "status": {"name": "CREATED"}}],
}


def http_error(code):
    return urllib.error.HTTPError("u", code, "no", {}, io.BytesIO(b"bad address"))


@pytest.fixture
def order():
    return orders.load_order(SAMPLE)


@pytest.fixture
def network(monkeypatch):
    def _network(*responses):
        opener = FakeOpener(*responses)
        monkeypatch.setattr(lulu_client.urllib.request, "build_opener", lambda *_: opener)
        return opener

    return _network


@pytest.fixture
def connect(network):
    def _connect(*responses):
        opener = network(LOGIN, *responses)
        credentials = Credentials("key", "secret")
        return order_client.OrderClient(credentials, order_client.SANDBOX_URL), opener

    return _connect


@pytest.fixture
def run(network, monkeypatch, tmp_path):
    """Run the command line with sandbox keys only."""
    monkeypatch.setattr(order_books, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(order_books.time, "sleep", lambda _: None)
    for name in lulu_client.PRODUCTION_KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name in order_client.SANDBOX_KEY_NAMES:
        monkeypatch.setenv(name, "sandbox-value")

    def _run(argv, *responses):
        opener = network(LOGIN, *responses)
        return order_books.main([str(arg) for arg in argv]), opener

    return _run


def calls(opener):
    """Return every request after the login."""
    return [(request.get_method(), request.full_url) for request in opener.requests[1:]]


def created(opener):
    return ("POST", f"{order_client.SANDBOX_URL}/print-jobs/") in calls(opener)


# Order files


def write_order(tmp_path, change):
    data = yaml.safe_load(SAMPLE.read_text())
    change(data)
    path = tmp_path / "order.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("external_id"), "missing external_id"),
        (lambda d: d.update(external_id=5), "external_id must be text"),
        (lambda d: d.update(gift=True), "unknown gift"),
        (lambda d: d.update(shipping_level="PIGEON"), "shipping_level must be"),
        (lambda d: d.update(books=[]), "at least one book"),
        (lambda d: d.update(ship_to="home"), "expected a set of named fields"),
        (lambda d: d["ship_to"].update(postcode=22310), "postcode must be text"),
        (lambda d: d.update(shipping_level=["MAIL"]), "shipping_level must be text"),
        (lambda d: d["ship_to"].update(street2=5), "street2 must be text"),
        (lambda d: d["ship_to"].update(is_business="no"), "is_business must be"),
        (lambda d: d["ship_to"].update(phone_number="call me"), "phone_number"),
        (lambda d: d["books"][0].update(quantity=0), "quantity must be a whole number"),
        (lambda d: d["books"][0].update(quantity=True), "quantity must be a whole number"),
        (lambda d: d["books"][0].update(page_count="32"), "page_count must be a whole number"),
        (lambda d: d["books"][0].update(cover_url="http://x.test/c.pdf"), "https://"),
        (lambda d: d["books"][0].update(cover_url="github-release://me/c.pdf"), "RELEASE/FILE"),
    ],
)
def test_bad_order_files_are_refused(tmp_path, change, message):
    with pytest.raises(OrderError, match=message):
        orders.load_order(write_order(tmp_path, change))


@pytest.mark.parametrize("text", [None, "{", "", "- a"])
def test_unreadable_order_files_are_refused(tmp_path, text):
    path = tmp_path / "order.yaml"
    if text is not None:
        path.write_text(text)
    with pytest.raises(OrderError):
        orders.load_order(path)


# Client


@pytest.mark.parametrize(
    ("method", "path"),
    [("DELETE", "/print-jobs/7/"), ("POST", "/webhooks/"), ("PUT", "/print-jobs/7/"), ("GET", "/")],
)
def test_order_client_refuses_calls_it_does_not_need(connect, method, path):
    client, opener = connect()
    with pytest.raises(LuluError, match="Refusing"):
        client._send(method, path, None, {})
    assert opener.requests == []


def test_an_old_login_is_renewed(connect):
    client, opener = connect(JOB, LOGIN, JOB)
    client.get_job(7)
    client._token_expires = 0.0
    client.get_job(7)
    assert sum("openid-connect" in request.full_url for request in opener.requests) == 2


def test_file_check_waits_for_lulu_to_finish(connect, order):
    waiting, done = {"status": "VALIDATING"}, {"status": "NORMALIZED", "page_count": "32"}
    client, opener = connect({"id": 3}, {"status": None}, waiting, done)
    naps = []
    assert client.check_interior(order.books[0], naps.append) == []
    assert len(naps) == 2
    assert opener.requests[-1].full_url.endswith("/validate-interior/3/")


def test_file_check_waits_past_validated_for_a_later_error(connect, order):
    validated = {"status": "VALIDATED", "page_count": 32}
    failed = {"status": "ERROR", "errors": ["bad image"]}
    client, _ = connect({"id": 3}, validated, failed)
    assert client.check_interior(order.books[0], lambda _: None) == ["bad image"]


def test_file_check_accepts_validated_if_nothing_follows(connect, order):
    validated = {"status": "VALIDATED", "page_count": 32}
    client, _ = connect({"id": 3}, *[validated] * order_client.VALIDATED_LOOKS)
    assert client.check_interior(order.books[0], lambda _: None) == []


def test_unusable_cover_size_is_an_error(connect, order):
    client, _ = connect({"width": None, "height": "8.75"})
    with pytest.raises(LuluError, match="unusable cover size"):
        client.cover_size(order.books[0])


def test_file_check_gives_up_eventually(connect, order, monkeypatch):
    monkeypatch.setattr(order_client, "POLL_LIMIT_SECONDS", 2 * order_client.POLL_SECONDS)
    client, _ = connect({"id": 3}, {"status": None}, {"status": None})
    with pytest.raises(LuluError, match="did not finish"):
        client.check_cover(order.books[0], lambda _: None)


@pytest.mark.parametrize(
    ("result", "problem"),
    [
        ({"status": "ERROR", "errors": ["fonts not embedded"]}, "fonts not embedded"),
        ({"status": "ERROR", "errors": "one message"}, "one message"),
        ({"status": "ERROR", "errors": None}, "without a reason"),
        ({"status": "NORMALIZED", "page_count": "31"}, "31 pages but the order says 32"),
        ({"status": "NORMALIZED"}, "unknown number of pages"),
        ({"status": "NORMALIZED", "page_count": 32, "errors": ["odd"]}, "odd"),
    ],
)
def test_file_problems_are_reported(connect, order, result, problem):
    client, _ = connect({"id": 3}, result)
    (found,) = client.check_interior(order.books[0])
    assert problem in found


@pytest.mark.parametrize(
    ("job", "found"),
    [
        (JOB, True),
        ({**JOB, "status": {"name": "CANCELED"}}, False),
        ({**JOB, "external_id": "sandbox-sample-0011"}, False),
    ],
)
def test_find_job_wants_a_live_job_with_the_exact_order_number(connect, job, found):
    client, _ = connect({"results": [job]})
    assert (client.find_job("sandbox-sample-001") is not None) is found


def test_find_job_refuses_to_guess_when_there_are_more_pages(connect):
    client, _ = connect({"results": [], "next": "page 2"})
    with pytest.raises(LuluError, match="Too many jobs"):
        client.find_job("1")


# Commands


def test_place_creates_the_order_in_the_sandbox(run, capsys):
    code, opener = run(
        ["place", SAMPLE, "--max-total", "73.04"], NO_JOBS, *FILES_OK, cost_response(), JOB
    )
    assert code == 0
    assert created(opener)
    assert all(r.full_url.startswith(order_client.SANDBOX_URL) for r in opener.requests)
    body = json.loads(opener.requests[-1].data)
    assert body["external_id"] == "sandbox-sample-001"
    assert body["shipping_address"]["postcode"] == "22310"
    files = body["line_items"][0]["printable_normalization"]
    assert files["interior"]["source_url"].endswith("sample_interior.pdf")
    assert files["cover"]["source_url"].endswith("sample_cover.pdf")
    assert "Lulu job 7" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("limit", "responses", "message"),
    [
        ("73.03", [NO_JOBS, *FILES_OK, cost_response()], "over your limit"),
        ("99", [{"results": [JOB]}], "already exists as Lulu job 7"),
        ("99", [NO_JOBS, *FILES_OK, cost_response(currency="EUR")], "Expected a USD price"),
        ("99", [NO_JOBS, *FILES_OK, cost_response(total_cost_incl_tax="NaN")], "total of NaN"),
        (
            "99",
            [NO_JOBS, SIZE, {"id": 1}, {**INTERIOR_OK, "page_count": 200}, {"id": 2}, COVER_OK],
            "Some files have problems",
        ),
    ],
)
def test_place_orders_nothing_when_something_is_wrong(run, caplog, limit, responses, message):
    code, opener = run(["place", SAMPLE, "--max-total", limit], *responses)
    assert code == 1
    assert not created(opener)
    assert message in caplog.text


@pytest.mark.parametrize(
    ("failure", "unsure"),
    [
        (http_error(400), False),
        (http_error(408), True),
        (http_error(502), True),
        (urllib.error.URLError("lost"), True),
        (http.client.RemoteDisconnected("closed"), True),
        (http.client.IncompleteRead(b"{"), True),
        (b"\xff", True),
    ],
)
def test_place_never_retries_and_says_when_the_order_may_exist(run, caplog, failure, unsure):
    code, opener = run(
        ["place", SAMPLE, "--max-total", "99"], NO_JOBS, *FILES_OK, cost_response(), failure
    )
    assert code == 1
    assert (
        sum(call[0] == "POST" and call[1].endswith("/print-jobs/") for call in calls(opener)) == 1
    )
    assert ("may or may not exist" in caplog.text) is unsure


@pytest.mark.parametrize(
    ("job", "message"),
    [
        ({"id": 7}, "The order exists"),
        ([], "The order exists"),
        ({**JOB, "costs": {"total_cost_incl_tax": "99.01"}}, "Cancel it now with: cancel 7"),
    ],
)
def test_place_always_says_when_an_order_was_created(run, capsys, caplog, job, message):
    argv = ["place", SAMPLE, "--max-total", "99"]
    code, _ = run(argv, NO_JOBS, *FILES_OK, cost_response(), job)
    assert code == 1
    assert "Order created: Lulu job" in capsys.readouterr().out
    assert message in caplog.text


@pytest.mark.parametrize(
    "warning", [{"message": "street1 changed"}, [{"message": "street1 changed"}]]
)
def test_address_warnings_are_shown(run, capsys, warning):
    run(["status", "7"], {**JOB, "shipping_address": {"warnings": warning}})
    assert "Check the address: street1 changed" in capsys.readouterr().out


def test_the_sample_order_cannot_go_live(run, caplog):
    code, opener = run(["--live", "place", SAMPLE, "--max-total", "25"])
    assert code == 1
    assert opener.requests == []
    assert "made-up sample" in caplog.text


@pytest.mark.parametrize(
    "limit", [[], ["--max-total", "0"], ["--max-total", "NaN"], ["--max-total", "x"]]
)
def test_place_needs_a_real_spending_limit(limit):
    with pytest.raises(SystemExit):
        order_books.parse_args(["place", "order.yaml", *limit])


def test_live_needs_the_production_keys(run, caplog):
    code, opener = run(["--live", "status", "7"])
    assert code == 1
    assert opener.requests == []
    assert "LULU_CLIENT_KEY" in caplog.text


def test_live_uses_production(run, monkeypatch, capsys):
    for name in lulu_client.PRODUCTION_KEY_NAMES:
        monkeypatch.setenv(name, "live-value")
    code, opener = run(["--live", "status", "7"], JOB)
    assert code == 0
    assert all(r.full_url.startswith("https://api.lulu.com/") for r in opener.requests)
    assert "real money" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("cover", "code", "text"),
    [
        (COVER_OK, 0, "cover: OK"),
        ({"status": "ERROR", "errors": ["wrong size"]}, 1, "cover: wrong size"),
    ],
)
def test_check_reports_files_and_price_without_ordering(run, capsys, cover, code, text):
    actual, opener = run(["check", SAMPLE], *FILES_OK[:-1], cover, cost_response())
    out = capsys.readouterr().out
    assert actual == code
    assert not created(opener)
    assert "17.382 x 8.750 in" in out
    assert text in out
    assert "Total $73.04" in out


def test_status_shows_tracking(run, capsys):
    item = {"title": "Book", "status": {"name": "SHIPPED"}, "tracking_urls": ["https://t.test/1"]}
    run(["status", "7"], {**JOB, "status": {"name": "SHIPPED"}, "line_items": [item]})
    assert "https://t.test/1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "messages, shown",
    [
        (
            {"printable_normalization": {"interior": ["Too few pages"]}},
            "    interior: Too few pages\n",
        ),
        ({"info": "Being validated"}, "    info: Being validated\n"),
        ("Plain text", "    Plain text\n"),
        ({}, "Book: REJECTED\n"),
        (None, "Book: REJECTED\n"),
    ],
)
def test_status_shows_item_messages_in_plain_words(run, capsys, messages, shown):
    item = {"title": "Book", "status": {"name": "REJECTED", "messages": messages}}
    code, _ = run(["status", "7"], {**JOB, "line_items": [item]})
    out = capsys.readouterr().out
    assert code == 0
    assert shown in out
    assert "{" not in out


def test_cancel_cancels_then_shows_the_job(run, capsys):
    canceled = {**JOB, "status": {"name": "CANCELED"}}
    code, opener = run(["cancel", "7"], {"name": "CANCELED"}, canceled)
    assert code == 0
    assert calls(opener)[0] == ("PUT", f"{order_client.SANDBOX_URL}/print-jobs/7/status/")
    assert "CANCELED" in capsys.readouterr().out


def test_money_keeps_cents_exact():
    args = order_books.parse_args(["place", "o.yaml", "--max-total", "10.10"])
    assert args.max_total == Decimal("10.10")


def test_place_sends_lulu_fresh_links_for_private_files(run, tmp_path, monkeypatch):
    private = "github-release://me/books/Print files/a.pdf"
    made = []

    def link(_self, url):
        made.append(url)
        return f"https://signed.test/{len(made)}"

    monkeypatch.setattr(order_books.PrivateFiles, "link", link)
    path = write_order(
        tmp_path, lambda d: d["books"][0].update(interior_url=private, cover_url=private)
    )
    code, opener = run(
        ["place", path, "--max-total", "80"], NO_JOBS, *FILES_OK, cost_response(), JOB
    )
    sent = json.loads(opener.requests[-1].data)["line_items"][0]["printable_normalization"]
    assert code == 0
    assert set(made) == {private}
    assert sent["interior"]["source_url"] == f"https://signed.test/{len(made) - 1}"

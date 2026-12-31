"""Tests for the read-only Lulu pricing tool. HTTP is always mocked."""

from __future__ import annotations

import base64
import csv
import dataclasses
import io
import json
import logging
import sys
import urllib.error
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lulu"))

import catalog
import lulu_client
import price_bundles
import report
from lulu_client import Credentials, LineItem, LuluClient, LuluError

ITEM = LineItem("0850X0850.FC.STD.PB.060UW444.GXX", 41, 12)
ADDRESS = price_bundles.DESTINATIONS[0][2]
FEE = {"fee_type": "FULFILLMENT_FEE", "total_cost_excl_tax": "0.75"}


def cost_response(**changes):
    data = {
        "currency": "USD",
        "line_item_costs": [{"total_cost_excl_tax": "53.52"}],
        "shipping_cost": {"total_cost_excl_tax": "14.64"},
        "fulfillment_cost": {"total_cost_excl_tax": "0.75"},
        "fees": [FEE],
        "total_tax": "4.13",
        "total_cost_incl_tax": "73.04",
    }
    return {**data, **changes}


class FakeOpener:
    """Stands in for the network: records requests and replays responses."""

    def __init__(self, *responses):
        self.requests = []
        self._responses = list(responses)

    def open(self, request, timeout):
        self.requests.append(request)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(
            response if isinstance(response, bytes) else json.dumps(response).encode()
        )


@pytest.fixture
def connect(monkeypatch):
    def _connect(*responses):
        opener = FakeOpener(*responses)
        monkeypatch.setattr(lulu_client.urllib.request, "build_opener", lambda *_: opener)
        return LuluClient(Credentials("my-key", "my-secret")), opener

    return _connect


def test_calculate_cost_authenticates_once_and_sends_the_order(connect):
    client, opener = connect({"access_token": "tok"}, cost_response(), cost_response())
    quote = client.calculate_cost([ITEM], ADDRESS, "MAIL")
    client.calculate_cost([ITEM], ADDRESS, "GROUND_HD")

    auth, first, second = opener.requests
    expected = base64.b64encode(b"my-key:my-secret").decode()
    assert auth.get_header("Authorization") == f"Basic {expected}"
    assert first.full_url == "https://api.lulu.com/print-job-cost-calculations/"
    assert first.get_header("Authorization") == "Bearer tok"
    body = json.loads(first.data)
    assert body["line_items"] == [
        {"pod_package_id": ITEM.pod_package_id, "page_count": 41, "quantity": 12}
    ]
    assert body["shipping_address"]["postcode"] == "22310"
    assert body["shipping_option"] == "MAIL"
    assert json.loads(second.data)["shipping_option"] == "GROUND_HD"
    assert quote.print_cost == Decimal("53.52")


@pytest.mark.parametrize("path", ["/print-jobs/", "/print-jobs/1/status/", "/webhooks/", ""])
def test_client_refuses_any_other_path_without_calling_out(connect, path):
    client, opener = connect()
    with pytest.raises(LuluError, match="read-only"):
        client._post(path, b"{}", {})
    assert opener.requests == []


def test_redirects_are_not_followed():
    request = lulu_client.urllib.request.Request("https://api.lulu.com/")
    handler = lulu_client._NoRedirect()
    assert handler.redirect_request(request, None, 302, "", {}, "https://elsewhere.test/") is None


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"denied")), "HTTP 401.*denied"),
        (urllib.error.URLError("offline"), "offline"),
        (b"<html>", "Could not read"),
        ({}, "no access_token"),
    ],
)
def test_failures_raise_without_leaking_credentials(connect, response, message):
    client, _ = connect(response)
    with pytest.raises(LuluError, match=message) as caught:
        client.calculate_cost([ITEM], ADDRESS, "MAIL")
    assert "my-key" not in str(caught.value)
    assert "my-secret" not in str(caught.value)


def test_quote_counts_the_fulfillment_fee_once_and_keeps_other_fees():
    handling = {"fee_type": "HANDLING_FEE", "total_cost_excl_tax": "14.00"}
    quote = lulu_client.parse_quote(cost_response(fees=[FEE, handling]))
    assert quote.fulfillment == Decimal("0.75")
    assert quote.other_fees == Decimal("14.00")


def test_quote_reads_the_fulfillment_fee_from_fees_when_that_is_the_only_place():
    quote = lulu_client.parse_quote(cost_response(fulfillment_cost=None))
    assert quote.fulfillment == Decimal("0.75")


def test_quote_warns_when_parts_do_not_add_up(caplog):
    with caplog.at_level(logging.WARNING):
        lulu_client.parse_quote(cost_response())
        assert caplog.records == []
        lulu_client.parse_quote(cost_response(total_cost_incl_tax="99.00"))
    assert "99.00" in caplog.text


@pytest.mark.parametrize("change", [{"shipping_cost": None}, {"total_tax": "abc"}])
def test_unusable_cost_response_raises(change):
    with pytest.raises(LuluError, match="Unexpected cost response"):
        lulu_client.parse_quote(cost_response(**change))


def test_credentials_come_from_file_and_environment_wins(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# note=1\nexport LULU_CLIENT_KEY='file-key'\nLULU_CLIENT_SECRET=a=b\n")
    from_file = lulu_client.load_credentials(env, {})
    assert (from_file.key, from_file.secret) == ("file-key", "a=b")
    assert lulu_client.load_credentials(env, {"LULU_CLIENT_KEY": "env-key"}).key == "env-key"
    assert "file-key" not in repr(from_file)


def test_missing_credentials_name_the_variable(tmp_path):
    with pytest.raises(LuluError, match="LULU_CLIENT_SECRET"):
        lulu_client.load_credentials(tmp_path / ".env", {"LULU_CLIENT_KEY": "k"})


@pytest.mark.parametrize(
    ("print_cost", "shipping", "currency", "error"),
    [
        ("53.52", "14.89", "USD", None),
        ("53.52", "14.90", "USD", "shipping at 14.90"),
        ("53.26", "14.64", "USD", "print at 53.26"),
        ("53.52", "14.64", "GBP", "returned GBP"),
    ],
)
def test_cart_check_stops_on_a_price_or_currency_mismatch(
    connect, print_cost, shipping, currency, error
):
    response = cost_response(
        currency=currency,
        line_item_costs=[{"total_cost_excl_tax": print_cost}],
        shipping_cost={"total_cost_excl_tax": shipping},
    )
    client, _ = connect({"access_token": "t"}, response)
    if error is None:
        price_bundles.check_cart(client)
    else:
        with pytest.raises(LuluError, match=error):
            price_bundles.check_cart(client)


CATALOG = """
packages: {color: PKG}
titles:
  a: {name: A, package: color, pages: 40}
  b: {name: B, package: color, pages: null, estimated_pages: 34}
  all:
    name: All
    package: color
    estimate: {from: [a, b], repeated_pages_per_book: 4}
bundles:
  - {name: Solid, price: "20.00", titles: [a]}
  - {name: Pair, price: "50.00", titles: [a, b]}
  - {name: Combined, price: "30.00", titles: [all]}
"""


@pytest.fixture
def bundles_file(tmp_path):
    path = tmp_path / "bundles.yaml"
    path.write_text(CATALOG)
    return path


def test_catalog_marks_estimates_and_subtracts_repeated_pages(bundles_file):
    solid, pair, combined = catalog.load_bundles(bundles_file)
    assert (solid.pages, solid.estimated) == (40, False)
    assert (pair.pages, pair.estimated) == (74, True)
    assert (combined.pages, combined.estimated) == (40 + 34 - 4, True)
    assert pair.line_items() == [LineItem("PKG", 40), LineItem("PKG", 34)]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (", estimated_pages: 34", "", "b has no page count"),
        ("titles: [a]", "titles: [zzz]", "zzz"),
    ],
)
def test_catalog_rejects_missing_pages_and_unknown_titles(bundles_file, old, new, message):
    bundles_file.write_text(CATALOG.replace(old, new))
    with pytest.raises(catalog.CatalogError, match=message):
        catalog.load_bundles(bundles_file)


def test_shipped_catalog_loads_with_printable_page_counts():
    bundles = catalog.load_bundles(price_bundles.BUNDLES_FILE)
    assert len(bundles) == 8
    titles = {title for bundle in bundles for title in bundle.titles}
    assert all(32 <= title.pages <= 800 for title in titles)


def make_row(bundle, total="10.00", region="US", destination=report.HOME, level="MAIL"):
    quote = lulu_client.parse_quote(cost_response())
    quote = dataclasses.replace(quote, total=Decimal(total))
    return report.Row(bundle, region, destination, level, quote)


def test_kept_subtracts_lulu_total_and_card_fee(bundles_file):
    pair = catalog.load_bundles(bundles_file)[1]
    row = make_row(pair, total="20.00")
    assert row.card_fee == Decimal("1.75")
    assert row.kept == Decimal("28.25")
    assert row.kept_percent == Decimal("56.5")


def test_reports_show_ranges_low_margins_estimates_and_failures(bundles_file, tmp_path):
    solid, pair, _ = catalog.load_bundles(bundles_file)
    rows = [
        make_row(solid, "10.00"),
        make_row(pair, "10.00"),
        make_row(pair, "20.00", destination="Austin TX"),
        make_row(pair, "49.00", region="international", destination="London UK"),
    ]
    text = report.render_markdown(rows, ["Pair, GROUND, Austin TX: HTTP 400"])
    assert "| Pair \\* | $28.25 to $38.25 | not returned | -$0.75 to -$0.75 |" in text
    assert "US Mail order:** Solid\n" in text
    assert "B: 34 pages" in text
    assert "- Pair, GROUND, Austin TX: HTTP 400" in text

    path = tmp_path / "out.csv"
    report.write_csv(rows, path)
    lines = list(csv.DictReader(path.open()))
    assert len(lines) == 4
    assert lines[1]["kept"] == "38.25"
    assert lines[1]["pages_estimated"] == "True"


@pytest.fixture
def run_main(connect, monkeypatch, tmp_path, bundles_file):
    monkeypatch.setenv("LULU_CLIENT_KEY", "k")
    monkeypatch.setenv("LULU_CLIENT_SECRET", "s")
    monkeypatch.setattr(price_bundles, "BUNDLES_FILE", bundles_file)
    monkeypatch.setattr(price_bundles, "OUT_DIR", tmp_path / "out")

    def _run(*responses):
        connect({"access_token": "t"}, *responses)
        return price_bundles.main(), tmp_path / "out"

    return _run


COMBINATIONS = 3 * sum(len(price_bundles.LEVELS[d[0]]) for d in price_bundles.DESTINATIONS)


def test_main_writes_both_reports(run_main, capsys):
    code, out = run_main(*[cost_response()] * (1 + COMBINATIONS))
    assert code == 0
    assert len(list(csv.DictReader((out / "bundle_costs.csv").open()))) == COMBINATIONS
    assert (out / "bundle_costs.md").read_text() == capsys.readouterr().out


def test_main_keeps_going_and_reports_a_failed_combination(run_main):
    failure = urllib.error.HTTPError("u", 400, "no", {}, io.BytesIO(b"no such level"))
    code, out = run_main(cost_response(), failure, *[cost_response()] * (COMBINATIONS - 1))
    assert code == 1
    assert len(list(csv.DictReader((out / "bundle_costs.csv").open()))) == COMBINATIONS - 1
    assert "no such level" in (out / "bundle_costs.md").read_text()


def test_main_prices_nothing_when_the_cart_does_not_match(run_main):
    code, out = run_main(cost_response(shipping_cost={"total_cost_excl_tax": "20.00"}))
    assert code == 1
    assert not out.exists()

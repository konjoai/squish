"""Price every bundle with Lulu's live API. Read-only: never places an order.

Lulu's prices are first checked against a real cart. Nothing else runs if they differ.
"""

from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

from catalog import Bundle, CatalogError, load_bundles
from lulu_client import CostQuote, LineItem, LuluClient, LuluError, load_credentials
from report import HOME, Row, render_markdown, write_csv

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE.parents[1] / ".env"
BUNDLES_FILE = HERE / "bundles.yaml"
OUT_DIR = HERE / "out"
TOLERANCE = Decimal("0.25")
# Lulu has no plain GROUND service to US addresses; GROUND_HD is ground to a home.
LEVELS = {"US": ("MAIL", "GROUND_HD"), "international": ("MAIL",)}
WORKERS = 4


def _address(city: str, state: str, postcode: str, country: str = "US") -> dict[str, str]:
    return {
        "name": "Price Check",
        "street1": "1 Main Street",
        "city": city,
        "state_code": state,
        "postcode": postcode,
        "country_code": country,
        "phone_number": "5555555555",
    }


# (region, label, address)
DESTINATIONS = (
    ("US", HOME, _address("Alexandria", "VA", "22310")),
    ("US", "Los Angeles CA", _address("Los Angeles", "CA", "90012")),
    ("US", "Austin TX", _address("Austin", "TX", "78701")),
    ("US", "New York NY", _address("New York", "NY", "10001")),
    ("US", "Chicago IL", _address("Chicago", "IL", "60601")),
    ("international", "London UK", _address("London", "", "SW1A 1AA", "GB")),
    ("international", "Toronto Canada", _address("Toronto", "ON", "M5H 2N2", "CA")),
    ("international", "Sydney Australia", _address("Sydney", "NSW", "2000", "AU")),
)

# Lulu cart of 2026-12-31: 12 copies of Learning ABCs with Squish, shipped by Mail.
CART_ITEM = LineItem("0850X0850.FC.STD.PB.060UW444.GXX", page_count=41, quantity=12)
CART_PRINT = Decimal("53.52")
CART_SHIPPING = Decimal("14.64")


def check_cart(client: LuluClient) -> None:
    """Raise ``LuluError`` unless Lulu still quotes the real cart's print and shipping."""
    quote = _usd_quote(client, [CART_ITEM], DESTINATIONS[0][2], "MAIL")
    for name, actual, expected in (
        ("print", quote.print_cost, CART_PRINT),
        ("shipping", quote.shipping, CART_SHIPPING),
    ):
        if abs(actual - expected) > TOLERANCE:
            raise LuluError(
                f"Lulu quotes {name} at {actual}, but the real cart was {expected} "
                f"({CART_ITEM.pod_package_id}). Nothing was priced."
            )


def price_all(client: LuluClient, bundles: list[Bundle]) -> tuple[list[Row], list[str]]:
    """Price every combination. Return the rows and a description of each failure."""

    def price(job: tuple[Bundle, str, str, str, dict[str, str]]) -> Row | str:
        bundle, level, region, label, address = job
        try:
            quote = _usd_quote(client, bundle.line_items(), address, level)
        except LuluError as exc:
            log.warning("No price for %s, %s, %s: %s", bundle.name, level, label, exc)
            return f"{bundle.name}, {level}, {label}: {exc}"
        return Row(bundle, region, label, level, quote)

    jobs = [
        (bundle, level, region, label, address)
        for bundle in bundles
        for region, label, address in DESTINATIONS
        for level in LEVELS[region]
    ]
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(price, jobs))
    rows = [result for result in results if isinstance(result, Row)]
    return rows, [result for result in results if isinstance(result, str)]


def _usd_quote(
    client: LuluClient, items: list[LineItem], address: dict[str, str], level: str
) -> CostQuote:
    quote = client.calculate_cost(items, address, level)
    if quote.currency != "USD":
        raise LuluError(f"Expected a USD price but Lulu returned {quote.currency}")
    return quote


def main() -> int:
    """Check the cart, price every bundle and write the reports. Return an exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        bundles = load_bundles(BUNDLES_FILE)
        client = LuluClient(load_credentials(ENV_FILE))
        check_cart(client)
    except (LuluError, CatalogError) as exc:
        log.error("%s", exc)
        return 1
    rows, failures = price_all(client, bundles)
    OUT_DIR.mkdir(exist_ok=True)
    write_csv(rows, OUT_DIR / "bundle_costs.csv")
    summary = render_markdown(rows, failures)
    (OUT_DIR / "bundle_costs.md").write_text(summary, encoding="utf-8")
    sys.stdout.write(summary)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

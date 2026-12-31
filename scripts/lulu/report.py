"""Margin math and the CSV and Markdown reports."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from catalog import Bundle
from lulu_client import CostQuote

CENT = Decimal("0.01")
CARD_RATE = Decimal("0.029")
CARD_FIXED = Decimal("0.30")
LOW_MARGIN = Decimal("15")
HOME = "Alexandria VA"
TAX_NOTE = (
    "Lulu charges tax on your own cost. A resale certificate can be added to a Lulu account, "
    "but Lulu's help pages say it must come from the ship-to state and never mention Virginia, "
    "so whether a Virginia certificate removes this tax is **unverified**."
)


@dataclass(frozen=True)
class Row:
    """One priced bundle, shipping level and destination."""

    bundle: Bundle
    region: str
    destination: str
    level: str
    quote: CostQuote

    @property
    def card_fee(self) -> Decimal:
        """Card processing fee: 2.9% of the sale price plus $0.30."""
        return (self.bundle.price * CARD_RATE + CARD_FIXED).quantize(CENT, ROUND_HALF_UP)

    @property
    def kept(self) -> Decimal:
        """Sale price minus Lulu's total (tax included) minus the card fee."""
        return self.bundle.price - self.quote.total - self.card_fee

    @property
    def kept_percent(self) -> Decimal:
        """``kept`` as a percentage of the sale price."""
        return (self.kept / self.bundle.price * 100).quantize(Decimal("0.1"), ROUND_HALF_UP)


def write_csv(rows: Iterable[Row], path: Path) -> None:
    """Write one line per priced combination."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            "bundle,books,pages_total,pages_estimated,region,destination,level,print_cost,shipping,"
            "fulfillment_fee,other_fees,tax,lulu_total,sale_price,card_fee,kept,kept_percent".split(
                ","
            )
        )
        for row in rows:
            bundle, quote = row.bundle, row.quote
            writer.writerow(
                [bundle.name, len(bundle.titles), bundle.pages, bundle.estimated]
                + [row.region, row.destination, row.level, quote.print_cost, quote.shipping]
                + [quote.fulfillment, quote.other_fees, quote.tax, quote.total]
                + [bundle.price, row.card_fee, row.kept, row.kept_percent]
            )


def render_markdown(rows: list[Row], failures: list[str]) -> str:
    """Return the summary report."""
    bundles = list(dict.fromkeys(row.bundle for row in rows))
    low = [bundle.name for bundle in bundles if _is_low(rows, bundle)]
    sections = [
        "# Lulu bundle costs",
        f"## One bundle to {HOME} by Mail",
        _home_table(rows, bundles),
        "## Kept, lowest to highest across destinations",
        _range_table(rows, bundles),
        f"**Under ${LOW_MARGIN} kept on at least one US Mail order:** {', '.join(low) or 'none'}",
        "## Notes",
        "\n".join(f"- {note}" for note in _notes(bundles)),
        "## Not returned by the API",
        "\n".join(f"- {failure}" for failure in failures) or "Nothing missing.",
    ]
    return "\n\n".join(sections) + "\n"


def _home_table(rows: list[Row], bundles: list[Bundle]) -> str:
    lines = [
        "| Bundle | Books | Pages | Price | Print | Ship | Fee | Tax | Lulu total | Card | Kept | % |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for bundle in bundles:
        for row in _select(rows, bundle, "US", "MAIL"):
            if row.destination != HOME:
                continue
            quote = row.quote
            fees = quote.fulfillment + quote.other_fees
            money = [bundle.price, quote.print_cost, quote.shipping, fees, quote.tax, quote.total]
            cells = [_label(bundle), len(bundle.titles), bundle.pages]
            cells += [_usd(value) for value in (*money, row.card_fee)]
            cells += [f"**{_usd(row.kept)}**", f"{row.kept_percent}%"]
            lines.append(f"| {' | '.join(map(str, cells))} |")
    return "\n".join(lines)


def _range_table(rows: list[Row], bundles: list[Bundle]) -> str:
    lines = [
        "| Bundle | US Mail | US Ground (home) | International Mail |",
        "|---|--:|--:|--:|",
    ]
    for bundle in bundles:
        ranges = [
            _range(_select(rows, bundle, region, level))
            for region, level in (("US", "MAIL"), ("US", "GROUND_HD"), ("international", "MAIL"))
        ]
        lines.append(f"| {_label(bundle)} | {' | '.join(ranges)} |")
    return "\n".join(lines)


def _notes(bundles: list[Bundle]) -> list[str]:
    notes = [
        "Kept = sale price - Lulu total (tax included) - card fee (2.9% + $0.30). "
        "Shipping is assumed free to the customer.",
        TAX_NOTE,
    ]
    guesses = {title.name: title.pages for b in bundles for title in b.titles if title.estimated}
    if guesses:
        listed = ", ".join(f"{name}: {pages} pages" for name, pages in guesses.items())
        notes.append(f"\\* Includes an estimated page count ({listed}).")
    return notes


def _select(rows: list[Row], bundle: Bundle, region: str, level: str) -> list[Row]:
    return [r for r in rows if (r.bundle, r.region, r.level) == (bundle, region, level)]


def _is_low(rows: list[Row], bundle: Bundle) -> bool:
    return any(row.kept < LOW_MARGIN for row in _select(rows, bundle, "US", "MAIL"))


def _range(rows: list[Row]) -> str:
    kept = [row.kept for row in rows]
    return f"{_usd(min(kept))} to {_usd(max(kept))}" if kept else "not returned"


def _label(bundle: Bundle) -> str:
    return bundle.name + (" \\*" if bundle.estimated else "")


def _usd(value: Decimal) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):.2f}"

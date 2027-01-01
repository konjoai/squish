"""Check, place, track and cancel Lulu orders. Uses the free sandbox unless told --live."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from lulu_client import (
    BASE_URL,
    PRODUCTION_KEY_NAMES,
    CostQuote,
    LuluError,
    LuluRefused,
    load_credentials,
)
from order_client import SANDBOX_KEY_NAMES, SANDBOX_URL, OrderClient, job_status
from orders import Order, OrderError, load_order

log = logging.getLogger(__name__)

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
# Lulu accepts 3 interior checks a minute.
INTERIOR_CHECK_GAP_SECONDS = 21


def connect(live: bool) -> OrderClient:
    """Return a client for production if ``live``, otherwise for the sandbox."""
    names, url = (PRODUCTION_KEY_NAMES, BASE_URL) if live else (SANDBOX_KEY_NAMES, SANDBOX_URL)
    return OrderClient(load_credentials(ENV_FILE, names=names), url)


def check(client: OrderClient, order: Order) -> int:
    """Have Lulu check every file in the order and price it. Orders nothing."""
    failed = False
    for number, book in enumerate(order.books):
        if number:
            time.sleep(INTERIOR_CHECK_GAP_SECONDS)
        width, height = client.cover_size(book)
        _say(f"{book.title}: cover wrap must be {width:.3f} x {height:.3f} in")
        for name, problems in (
            ("interior", client.check_interior(book)),
            ("cover", client.check_cover(book)),
        ):
            failed = failed or bool(problems)
            _say(f"  {name}: {'; '.join(problems) or 'OK'}")
    _say_quote(_quote(client, order))
    return 1 if failed else 0


def place(client: OrderClient, order: Order, max_total: Decimal) -> int:
    """Create the order, unless it already exists or costs more than ``max_total``."""
    existing = client.find_job(order.external_id)
    if existing:
        raise LuluError(f"Order {order.external_id} already exists as Lulu job {existing['id']}")
    quote = _quote(client, order)
    _say_quote(quote)
    if quote.total > max_total:
        raise LuluError(f"The total is over your limit of ${max_total}. Nothing was ordered.")
    try:
        job = client.create_job(order)
    except LuluRefused:
        raise
    except LuluError as exc:
        raise LuluError(
            f"{exc}\nThe order may or may not exist. Look in your Lulu account before trying again."
        ) from exc
    _say_job(job)
    return 0


def _quote(client: OrderClient, order: Order) -> CostQuote:
    items = [book.line_item() for book in order.books]
    quote = client.calculate_cost(items, order.ship_to, order.shipping_level)
    if quote.currency != "USD":
        raise LuluError(f"Expected a USD price but Lulu returned {quote.currency}")
    return quote


def _say(text: str) -> None:
    sys.stdout.write(f"{text}\n")


def _say_quote(quote: CostQuote) -> None:
    fees = quote.fulfillment + quote.other_fees
    _say(
        f"Total ${quote.total}: print ${quote.print_cost}, shipping ${quote.shipping}, "
        f"fees ${fees}, tax ${quote.tax}"
    )


def _say_job(job: dict[str, Any]) -> None:
    _say(f"Lulu job {job['id']} ({job.get('external_id')}): {job_status(job)}")
    if message := job["status"].get("message"):
        _say(f"  {message}")
    for item in job.get("line_items") or []:
        status = item.get("status") or {}
        _say(f"  {item.get('title')}: {status.get('name')} {status.get('messages') or ''}".rstrip())
        for url in item.get("tracking_urls") or []:
            _say(f"    {url}")


def _money(text: str) -> Decimal:
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"{text} is not an amount") from exc
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("the limit must be more than 0")
    return amount


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use the real account: costs money")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check the files and price").add_argument("file", type=Path)
    placing = commands.add_parser("place", help="create the order")
    placing.add_argument("file", type=Path)
    placing.add_argument("--max-total", type=_money, required=True, help="most you will pay, USD")
    for name, text in (("status", "show an order"), ("cancel", "cancel an unpaid order")):
        commands.add_parser(name, help=text).add_argument("job_id", type=int)
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> int:
    order = load_order(args.file) if args.command in ("check", "place") else None
    client = connect(args.live)
    _say("LIVE: real orders, real money" if args.live else "Sandbox: nothing is printed or charged")
    if order and args.command == "check":
        return check(client, order)
    if order:
        return place(client, order, args.max_total)
    if args.command == "cancel":
        client.cancel_job(args.job_id)
    _say_job(client.get_job(args.job_id))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command. Return an exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        return _run(parse_args(argv))
    except (LuluError, OrderError) as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Read-only client for the Lulu Print API.

Only authentication and cost-calculation calls are possible:
``LuluClient`` refuses every other path, so it cannot create or pay for an order.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

BASE_URL = "https://api.lulu.com"
TOKEN_PATH = "/auth/realms/glasstree/protocol/openid-connect/token"
COST_PATH = "/print-job-cost-calculations/"
READ_ONLY_PATHS = frozenset({TOKEN_PATH, COST_PATH})
TIMEOUT_SECONDS = 30
FULFILLMENT_FEE = "FULFILLMENT_FEE"


class LuluError(RuntimeError):
    """A Lulu call failed, was refused, or returned something unusable."""


@dataclass(frozen=True)
class Credentials:
    """Lulu API key pair. Both values are hidden from ``repr``."""

    key: str = field(repr=False)
    secret: str = field(repr=False)


@dataclass(frozen=True)
class LineItem:
    """One title in an order."""

    pod_package_id: str
    page_count: int
    quantity: int = 1

    def payload(self) -> dict[str, Any]:
        """Return the JSON object Lulu expects for this line."""
        return {
            "pod_package_id": self.pod_package_id,
            "page_count": self.page_count,
            "quantity": self.quantity,
        }


@dataclass(frozen=True)
class CostQuote:
    """Cost of an order. Every part excludes tax except ``tax`` and ``total``."""

    currency: str
    print_cost: Decimal
    shipping: Decimal
    fulfillment: Decimal
    other_fees: Decimal
    tax: Decimal
    total: Decimal


def load_credentials(env_file: Path, environ: Mapping[str, str] = os.environ) -> Credentials:
    """Read the key pair from the environment, falling back to ``env_file``."""
    values = _read_env_file(env_file)
    names = ("LULU_CLIENT_KEY", "LULU_CLIENT_SECRET")
    found = {name: environ.get(name) or values.get(name, "") for name in names}
    missing = [name for name in names if not found[name]]
    if missing:
        raise LuluError(f"Missing {', '.join(missing)}: set them in {env_file}")
    return Credentials(key=found[names[0]], secret=found[names[1]])


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("\"'")
    return values


def parse_quote(data: Mapping[str, Any]) -> CostQuote:
    """Convert a cost-calculation response into a ``CostQuote``.

    Lulu reports the fulfillment fee both in ``fulfillment_cost`` and in ``fees``;
    it is counted once here.
    """
    try:
        fees = data.get("fees") or []
        listed = [f for f in fees if f["fee_type"] == FULFILLMENT_FEE]
        fulfillment = [data["fulfillment_cost"]] if data.get("fulfillment_cost") else listed
        quote = CostQuote(
            currency=data["currency"],
            print_cost=_sum_excl_tax(data["line_item_costs"]),
            shipping=_sum_excl_tax([data["shipping_cost"]]),
            fulfillment=_sum_excl_tax(fulfillment),
            other_fees=_sum_excl_tax([f for f in fees if f["fee_type"] != FULFILLMENT_FEE]),
            tax=Decimal(data["total_tax"]),
            total=Decimal(data["total_cost_incl_tax"]),
        )
    except (KeyError, TypeError, InvalidOperation) as exc:
        raise LuluError(f"Unexpected cost response from Lulu: {exc!r}") from exc
    _warn_if_unbalanced(quote)
    return quote


def _sum_excl_tax(costs: list[Mapping[str, Any]]) -> Decimal:
    return sum((Decimal(cost["total_cost_excl_tax"]) for cost in costs), Decimal("0"))


def _warn_if_unbalanced(quote: CostQuote) -> None:
    parts = quote.print_cost + quote.shipping + quote.fulfillment + quote.other_fees + quote.tax
    if abs(parts - quote.total) > Decimal("0.02"):
        log.warning("Lulu cost parts add up to %s but the total is %s", parts, quote.total)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so credentials never reach another address."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        """Return no follow-up request, which surfaces the redirect as an error."""
        return None


class LuluClient:
    """Minimal client limited to ``READ_ONLY_PATHS``."""

    def __init__(self, credentials: Credentials) -> None:
        self._credentials = credentials
        self._token: str | None = None
        self._opener = urllib.request.build_opener(_NoRedirect)

    def calculate_cost(
        self, items: list[LineItem], address: Mapping[str, str], shipping_option: str
    ) -> CostQuote:
        """Price an order without creating it."""
        payload = {
            "line_items": [item.payload() for item in items],
            "shipping_address": dict(address),
            "shipping_option": shipping_option,
        }
        if self._token is None:
            self._token = self._fetch_token()
        return parse_quote(self._post_json(COST_PATH, payload, self._token))

    def _fetch_token(self) -> str:
        pair = f"{self._credentials.key}:{self._credentials.secret}".encode()
        headers = {
            "Authorization": f"Basic {base64.b64encode(pair).decode()}",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        data = self._post(TOKEN_PATH, b"grant_type=client_credentials", headers)
        token = data.get("access_token") if isinstance(data, dict) else None
        if not token:
            raise LuluError("Lulu's token response had no access_token")
        return token

    def _post_json(self, path: str, payload: Mapping[str, Any], token: str) -> Any:
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        return self._post(path, json.dumps(payload).encode(), headers)

    def _post(self, path: str, body: bytes, headers: Mapping[str, str]) -> Any:
        if path not in READ_ONLY_PATHS:
            raise LuluError(f"Refusing to call {path}: this client is read-only")
        request = urllib.request.Request(
            BASE_URL + path,
            data=body,
            headers={**headers, "Accept": "application/json", "User-Agent": "bundle-pricing/1.0"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise LuluError(f"Lulu returned HTTP {exc.code} for {path}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LuluError(f"Could not read a Lulu response for {path}: {exc}") from exc

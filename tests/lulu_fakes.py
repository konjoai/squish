"""Shared stand-ins for the Lulu API."""

from __future__ import annotations

import io
import json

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

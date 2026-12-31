# Lulu bundle pricing

Asks the Lulu Print API what each Learning with Squish bundle costs to print and ship, then
works out what is kept per sale. It is read-only: the client can only log in and request cost
calculations, so it cannot create, pay for or cancel an order.

## Run it

1. Put your **production** keys from <https://developers.lulu.com/user-profile/api-keys> in a
   `.env` file at the repo root. Git ignores this file; never commit or share it.

   ```
   LULU_CLIENT_KEY=...
   LULU_CLIENT_SECRET=...
   ```

2. Install the one dependency and run:

   ```bash
   python -m pip install pyyaml
   python scripts/lulu/price_bundles.py
   ```

Before pricing anything, the script re-prices a real cart from Dec 31, 2026. If print or shipping
is off by more than $0.25 it stops.

If you see `CERTIFICATE_VERIFY_FAILED` on a Mac, that Python has no root certificates. Run it as
`SSL_CERT_FILE=/etc/ssl/cert.pem python scripts/lulu/price_bundles.py`.

## Output

Written to `scripts/lulu/out/`, which git ignores because it shows costs and margins:

- `bundle_costs.csv`: every bundle, shipping level and destination
- `bundle_costs.md`: the summary

The exit code is 1 if the cart check fails or any price is missing.

## Change prices, contents or page counts

Edit `bundles.yaml`. Titles with `estimated_pages` are not confirmed; set `pages` to the real
interior page count and remove the estimate.

US orders are priced at `MAIL` and `GROUND_HD` (ground to a home), because Lulu offers no plain
`GROUND` service to US addresses. International orders are priced at `MAIL` only.

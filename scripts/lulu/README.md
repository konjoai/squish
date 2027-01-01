# Lulu pricing and ordering

- [Bundle pricing](#bundle-pricing): `price_bundles.py`, read-only
- [Ordering books](#ordering-books): `order_books.py`, sandbox by default

## Bundle pricing

Asks the Lulu Print API what each Learning with Squish bundle costs to print and ship, then
works out what is kept per sale. It is read-only: the client can only log in and request cost
calculations, so it cannot create, pay for or cancel an order.

### Run it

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

### Output

Written to `scripts/lulu/out/`, which git ignores because it shows costs and margins:

- `bundle_costs.csv`: every bundle, shipping level and destination
- `bundle_costs.md`: the summary

The exit code is 1 if the cart check fails or any price is missing.

### Change prices, contents or page counts

Edit `bundles.yaml`. Titles with `estimated_pages` are not confirmed; set `pages` to the real
interior page count and remove the estimate.

US orders are priced at `MAIL` and `GROUND_HD` (ground to a home), because Lulu offers no plain
`GROUND` service to US addresses. International orders are priced at `MAIL` only.

## Ordering books

Lulu's sandbox is a practice copy of its service: orders there are never printed, and are paid
for with test cards. `order_books.py` uses the sandbox unless you add `--live`.

### Set up the sandbox

1. Create a separate account at <https://developers.sandbox.lulu.com/>.
2. Copy its keys from <https://developers.sandbox.lulu.com/user-profile/api-keys> into `.env`:

   ```
   LULU_SANDBOX_CLIENT_KEY=...
   LULU_SANDBOX_CLIENT_SECRET=...
   ```

### Commands

```bash
python scripts/lulu/order_books.py check scripts/lulu/samples/sample_order.yaml
python scripts/lulu/order_books.py place scripts/lulu/samples/sample_order.yaml --max-total 25
python scripts/lulu/order_books.py status JOB_ID
python scripts/lulu/order_books.py cancel JOB_ID
```

- `check` has Lulu inspect every file and price the order. It orders nothing.
- `place` runs the same checks, then creates the order. It stops if a file has a problem, if the
  total, with shipping and tax, is over `--max-total`, or if that `external_id` was already ordered.
- `cancel` works until production starts. That can be an hour after payment, so cancel at once.

An order starts as `CREATED` while Lulu inspects it, so run `status` a few minutes later. It then
becomes `UNPAID`, or `REJECTED` with a reason. Pay for it on the Lulu developer site, which takes
test cards in the sandbox.

### Real orders

Put the order file in `scripts/lulu/orders/`, which git ignores because it holds addresses.

**`--live` uses the real account.** If a card is saved there, Lulu may charge it without asking
again.

Lulu downloads the print files without logging in. Each `interior_url` and `cover_url` can be:

- an `https` link that anyone can open, or
- a file in a private GitHub release: `github-release://OWNER/REPO/RELEASE NAME/FILE.pdf`. This
  needs the `gh` command, logged in. The tool gives Lulu a signed link that works for about five
  minutes, and makes a new one each time Lulu needs the file.

Covers need Lulu's own size: its spine is wider than KDP's, and
`check` prints the size it wants.

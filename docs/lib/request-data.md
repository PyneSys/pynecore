<!--
---
weight: 507
title: "request.currency_rate() & Corporate Events"
description: "Use request.currency_rate() for timestamp-based currency conversion in PyneCore. Download and read the dividends, splits and earnings of stocks."
icon: "currency_exchange"
date: "2026-03-28"
lastmod: "2027-01-01"
draft: false
toc: true
categories: ["Reference"]
tags: ["request", "currency", "dividends", "splits", "earnings", "corporate-events"]
---
-->

# request.currency_rate() & Corporate Events

PyneCore supports `request.currency_rate()` for currency conversion, and provides graceful
fallback behavior for `request.dividends()`, `request.splits()`, and `request.earnings()`.

## request.currency_rate()

Returns the exchange rate between two currencies at the current bar's timestamp.

### Function Signature

```python
request.currency_rate(from_currency: str, to_currency: str) -> float
```

| Parameter       | Type   | Description                                        |
|-----------------|--------|----------------------------------------------------|
| `from_currency` | string | Source currency code (`"EUR"`, `currency.EUR`, etc) |
| `to_currency`   | string | Target currency code (`"USD"`, `currency.USD`, etc) |

**Returns:** Exchange rate as `float`, or `na` if no data is available.

### How It Works

`request.currency_rate()` resolves exchange rates from OHLCV data files by reading their TOML
metadata. Every OHLCV file has an accompanying `.toml` with `currency` and `basecurrency` fields:

```toml
# capitalcom_EURUSD_1D.toml
[symbol]
currency = "USD"
basecurrency = "EUR"
```

When you call `request.currency_rate("EUR", "USD")`, PyneCore:

1. Looks for a source whose metadata has `basecurrency = "EUR"` and `currency = "USD"`, in this
   order of priority:
   1. a rate-source feed that a data provider plugin supplies for this run (it runs as a hidden
      security context) — the latest close it has published is used; ordinary
      `request.security()` calls of the script are never read as rates;
   2. an OHLCV file from `security_data` whose `.toml` matches (if several match, the one with
      more bars wins);
   3. the same lookups for the inverse pair (`USD`→`EUR`), returning `1.0 / rate`;
   4. the chart itself, if it is the pair (or its inverse) — PyneCore reads `lib.close` directly.
2. For a file source, lazy-loads the OHLCV file on first access
3. For a file source, takes the close of the last rate bar that has **already closed** at the
   current chart bar's open time. A rate bar opening at `t` closes at `t + period`, so on a chart
   bar opening at `c` only rate bars with `t + period <= c` count. With an hourly rate file, the
   bar that opened at 10:00 is first usable on a chart bar opening at 11:00; a chart bar opening at
   10:30 gets the 09:00 bar's close. Reading the still-open bar would be lookahead.
4. Returns that close as the exchange rate

### Special Cases

| Condition                    | Result             |
|------------------------------|--------------------|
| `from == to`                 | `1.0`              |
| `from` or `to` is empty `""` | `1.0`              |
| `from` or `to` is `NONE`     | `na`               |
| No matching data             | `na`               |
| Inverse pair available       | `1.0 / close`      |
| Chart is the currency pair   | `lib.close` direct |

### Data Preparation

Provide FX or crypto OHLCV data via the `security_data` parameter. The key names don't matter —
currency pairs are detected from TOML metadata:

```python
from pathlib import Path
from pynecore.core.script_runner import ScriptRunner
from pynecore.core.ohlcv import OHLCVReader
from pynecore.core.syminfo import SymInfo

syminfo = SymInfo.load_toml("workdir/data/BTCUSDT_4h.toml")
reader = OHLCVReader("workdir/data/BTCUSDT_4h.ohlcv")
reader.open()

runner = ScriptRunner(
    script_path=Path("workdir/scripts/portfolio.py"),
    ohlcv_iter=reader,
    syminfo=syminfo,
    security_data={
        # Key names are arbitrary — currency pairs are detected from TOML
        "eurusd": "workdir/data/capitalcom_EURUSD_1D",
        "btcusd": "workdir/data/ccxt_BINANCE_BTC_USDT_1D",
    },
)
```

CLI:

```bash
pyne run portfolio.py BTCUSDT_4h \
  --security "eurusd=capitalcom_EURUSD_1D" \
  --security "btcusd=ccxt_BINANCE_BTC_USDT_1D"
```

### Example: Multi-Currency Comparison

```python
"""@pyne"""

from pynecore.lib import *
from pynecore.types import *


@script.indicator("BTC in Multiple Currencies")
def main():
    btc_usd: Series[float] = close  # Chart is BTC/USD

    # Convert BTC price to EUR and GBP
    eur_rate: float = request.currency_rate("USD", "EUR")
    gbp_rate: float = request.currency_rate("USD", "GBP")

    btc_eur: Series[float] = btc_usd * eur_rate
    btc_gbp: Series[float] = btc_usd * gbp_rate

    plot.plot(btc_usd, "BTC/USD", color=color.blue)
    plot.plot(btc_eur, "BTC/EUR", color=color.green)
    plot.plot(btc_gbp, "BTC/GBP", color=color.red)
```

### Pair Resolution

When multiple OHLCV files match the same currency pair (e.g., two EUR/USD sources at different
timeframes), the file with the most bars is selected. This ensures the best timestamp coverage.

Inverse lookups are automatic: if you only have EUR/USD data but request
`currency_rate("USD", "EUR")`, PyneCore returns `1.0 / close`.

### Relationship to request.security() currency Parameter

The `currency` parameter in `request.security()` auto-converts results to a target currency using
the same `CurrencyRateProvider`. When a `currency` argument is provided, the security runtime
reads the source currency from the security context's TOML metadata, fetches the exchange rate
via `request.currency_rate()`, and multiplies the result automatically.

### File Reference

| File                  | Purpose                                           |
|-----------------------|---------------------------------------------------|
| `core/currency.py`   | CurrencyRateProvider: TOML scan, OHLCV cache      |
| `lib/request.py`     | `currency_rate()` function stub + provider bridge  |
| `core/script_runner.py` | Provider creation, injection, and cleanup       |

## Corporate Event Functions

### request.dividends(), request.splits(), request.earnings()

These functions answer with the dividends, stock splits and earnings reports of a stock. With
`barmerge.gaps_on` they return a value on the bar an event shows on and `na` on the others, with
`barmerge.gaps_off` the last value stays.

```python
new_dividend = request.dividends(syminfo.tickerid, dividends.gross, barmerge.gaps_on)
eps = request.earnings("NASDAQ:AAPL", earnings.actual)
```

### Downloading the events

The events come from a plugin that knows them, and are stored before the run:

```bash
pyne data events PROVIDER:SYMBOL
```

The command writes `workdir/data/events/NASDAQ_AAPL.toml`, one file per stock, named after the symbol the
script asks for. Run it again to refresh the file. When the script uses another symbol for the
stock than the plugin does, name it with `--ticker BATS:AAPL`, or map it in
`config/symbol_map.toml`. `PYNE_EVENTS_DIR` names another directory for a run started from
Python.

The file is plain TOML and can be written by hand as well:

```toml
version = 1
ticker = "NASDAQ:AAPL"
timezone = "America/New_York"
currency = "USD"
open = 09:30:00

[events]
dividends = [
    { date = 2026-05-11, gross = 0.27 },
    { date = 2026-08-10, gross = 0.27 },
]
splits = []
earnings = [
    { date = 2026-07-30, time = 16:30:00, actual = 1.57, estimate = 1.43 },
    { date = 2026-10-29, when = "after_close", actual = 1.85 },
]
```

- `splits = []` says that the company had no split, so the answer is `na`. A missing list says that
  nobody has downloaded them, which is an error.
- A dividend is the amount that was paid at the time, not adjusted for later splits.
- An earnings report has the `time` it came out, or `when` with `before_open`, `after_close` or
  `unknown`. `before_open` and `unknown` need the `open` of the regular session.
- Two plugins can fill one file: a download replaces only the kinds of event it brings.

### Keeping the events fresh in live mode

A live run does not download events itself, it reads the file again when it has changed. Schedule
the same command outside of the run, for example with cron, and a running bot sees the new events
from its next bar on, without a restart:

```bash
# Every hour on weekdays
5 * * * 1-5  cd /path/to/project && venv/bin/pyne data events PROVIDER:SYMBOL
```

- Nothing changes inside a bar: every update of a forming bar sees the same events.
- An event that arrives after its own bar has passed shows on the first bar after the download, also
  with `gaps_on`. After a restart it is on its own bar, as in a backtest.
- Some sources list a dividend only once its ex-date has begun, so let the schedule run during the
  trading day too.
- When the download fails, or the file is deleted or spoiled, the run goes on with the events it has.

### When an event shows

An event shows on the first bar that **closes after** it was published: a dividend and a split at
midnight of their date in the exchange's timezone, an earnings report at its own time. A report of
16:30 is on the 16:00 bar of a 60-minute extended-hours chart, and on the next day's 09:30 bar of a
regular-hours one.

On daily and longer charts `barmerge.lookahead_off` shows it one bar later. Intraday charts behave the same
with both modes. The first bar of the chart shows the last event before it, also with `gaps_on`.

**Difference from TradingView:** with `barmerge.lookahead_on` TradingView shows a report published
after the close already on that day's daily bar, before it was known. PyneCore does not
reproduce lookahead, the report shows on the next bar.

With `currency` the value is converted at the exchange rate of the event's day (see
[currency rates](#requestcurrency_rate)).

### Without stored events

| Call                                                                                         | Result |
|----------------------------------------------------------------------------------------------|--------|
| the chart's own ticker on a crypto, forex, index, futures, CFD, bond or economic chart       | `na`   |
| `ignore_invalid_symbol=True`                                                                 | `na`   |
| anything else, also a field the source does not know (`dividends.net` is often missing)      | error  |

### request.footprint()

`request.footprint()` returns TradingView's per-bar volume footprint (buy/sell aggressor
split, delta, and the POC / VAH / VAL price rows). TradingView derives it from tick-level
bid/ask order-flow data; PyneCore only has OHLCV bars, so that data source is unavailable.

**Current status:** `request.footprint()` returns `na` rather than raising. Well-written
footprint scripts already guard every read with `na()` (TradingView itself returns `na`
when footprint data is unavailable), so they keep running and fall back to their
price-action paths instead of aborting the whole script.

```python
# The required Pine pattern — guard the footprint, degrade gracefully:
fp = request.footprint(50, 70)
buy = footprint.buy_volume(fp) if not na(fp) else 0.0  # na fp -> price-action fallback
```

## Other request.* Functions

The following functions are not implemented and are intended as plugin extension points:

| Function              | Data Source           | Status              |
|-----------------------|-----------------------|---------------------|
| `request.financial()` | FactSet (proprietary) | Plugin extension    |
| `request.economic()`  | Macro data            | Plugin extension    |
| `request.quandl()`    | Nasdaq Data Link      | Plugin extension    |
| `request.seed()`      | GitHub repositories   | Plugin extension    |

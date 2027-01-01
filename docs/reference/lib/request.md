<!--
---
weight: 428
title: "request"
description: "Request other symbols, timeframes and currency rates in PyneCore. Look up request functions and check the fallback behavior of unsupported corporate event data."
icon: "cloud_download"
date: "2026-03-28"
lastmod: "2027-01-01"
draft: false
toc: true
categories: ["Reference"]
tags: ["request", "request-security"]
---
-->

# request

Request data from other symbols, timeframes, and economic sources. The most commonly used function is `request.security()`, which allows you to evaluate expressions from different symbols and timeframes. PyneCore also provides currency conversion rates and the dividends, splits and earnings of stocks.

## Quick Example

```python
from pynecore.lib import (
    close, high, low, open, bar_index, ta, script, request, label
)

@script.indicator(title="Multi-Symbol SMA", overlay=True)
def main():
    # Get 20-bar SMA from a different symbol at 1-hour timeframe
    btc_sma: float = request.security("BTCUSD", "60", ta.sma(close, 20))
    
    # Convert a value from EUR to USD
    rate: float = request.currency_rate("EUR", "USD")
    converted: float = close * rate
    
    # Compare current symbol's close with Bitcoin
    if close > btc_sma:
        label.new(bar_index, high, "Price above BTC SMA")
```

## Functions

### security()

Evaluates an expression from a specified symbol and timeframe.

| Parameter | Type | Description |
|-----------|------|-------------|
| symbol | str | Symbol to request (e.g., "BTCUSD", "SPY") |
| timeframe | str | Timeframe as string (e.g., "60", "D", "W") |
| expression | any | Expression to evaluate in the target context |
| gaps | barmerge | Gap handling mode (`barmerge.gaps_off` or `barmerge.gaps_on`) |
| lookahead | barmerge | Alignment mode: `barmerge.lookahead_off`, `barmerge.lookahead_on`, or `barmerge.lookahead_last_closed` |
| ignore_invalid_symbol | bool | Return `na` for invalid symbols instead of raising an error |
| currency | str | Target currency — auto-converts result using `CurrencyRateProvider` |
| calc_bars_count | int | Number of bars to calculate. A static call, one the script reaches unguarded or behind at least one series condition (a condition on prices, `bar_index` or `barstate`, or a loop), registers its request before the first bar, even when it never runs; a call reached only behind input or other simple conditions (`if showHtf`, `if timeframe.isintraday`) is dynamic and registers nothing. A static call on the chart's own symbol and timeframe limits the whole script to the last N chart bars (the largest such count wins, the declaration's included); a dynamic one limits nothing. The calls on one feed (symbol, chart type, timeframe) read one window: the widest static request on it (the largest count, or the whole script window when one of them has no count) or, when no static call reads the feed, the request of the first dynamic call that runs; never fewer bars than the script calculates. A call in a function, a method or an imported library function counts by the path that reaches it; a call in a function nothing calls does not count, nor does one in a method overload no call selects or in a script method named like a builtin array, matrix, map or drawing method when only such an object reaches it. A static call's request is known before the first bar when it is computed from inputs, constants and simple built-in values, including names bound and rebound in a straight line inside its own branch ahead of the call; a request reading a value rebound under a nested condition or in a loop inside that branch, or after the call, counts only once the call runs. A `var` or `varip` bound once to an input is a simple condition; one reassigned anywhere is series. The feed windows are cut only when the chart's length is known before the run: not in a live or broker run, and not with a script timeframe |

**Returns:** The result of the expression evaluated in the target context. Type matches the expression type.

**Example:**
```python
sma_value: float = request.security("EURUSD", "D", ta.sma(close, 50))  # Daily 50-bar SMA
upper_band: float = request.security("SPY", "240", ta.highest(high, 14))  # Highest of last 14 bars
```

**Lookahead behavior:** `barmerge.lookahead_off` (the default) and the PyneSys-native
`barmerge.lookahead_last_closed` return closed security bars and are repaint-free.

With `barmerge.lookahead_on`, a same-symbol higher-timeframe request steps into the
higher-timeframe bar that contains the chart bar. That bar is built from the chart data up to the
current chart bar and is unconfirmed, in historical and live mode alike. A bare `close` therefore
reads the period **as built so far**, never the period's final value. This is a deliberate
divergence from TradingView, which hands the final value of the containing period to every chart
bar of it on historical data, i.e. future data on all but the period's last bar (see
[No lookahead, ever](../../overview/compatibility.md#no-lookahead-ever)). The `close[1]` idiom,
`request.security(sym, "D", close[1], lookahead=barmerge.lookahead_on)`, reads the just-closed
prior period and matches TradingView exactly.

A cross-symbol higher-timeframe request cannot build the developing bar from the chart data (it is
the wrong instrument), so with `lookahead_on` it yields `na` while the period is open and the
period's close once it has closed, in historical and live mode alike.

**Implementation:** `SecurityTransformer` rewrites calls into the security execution protocol at
compile time; the Python stub itself is not called by a transformed script. Conditional calls and
nested security requests are supported.

Drawing constructors and copies (`label.new`, `line.new`, `box.new`, `table.new`,
`polyline.new`, `linefill.new`, and the corresponding `copy` functions) are not
allowed in request expressions. AST validation follows local helpers and variable
dependencies, and applies to handwritten Pyne as well as compiled Pine. This also
applies to `security_lower_tf()`.

A returned UDT may contain drawing fields initialized to `na`. Create its drawings
in the chart context after the request returns; declaring an empty drawing field
does not create a drawing in the requested context.

### security_lower_tf()

Requests intrabar values from a lower timeframe, returning an array of values per chart bar.

| Parameter | Type | Description |
|-----------|------|-------------|
| symbol | str | Symbol to request |
| timeframe | str | Lower timeframe (must be ≤ chart timeframe) |
| expression | any | Expression to evaluate per intrabar |
| ignore_invalid_symbol | bool | Return empty array for invalid symbols |
| currency | str | Target currency — auto-converts result using `CurrencyRateProvider` |
| ignore_invalid_timeframe | bool | Return `na` instead of stopping the script when the timeframe is higher than the chart's |
| calc_bars_count | int | Number of bars to calculate (not yet used) |

**Returns:** Array of values, one per intrabar within each chart bar. Empty array if no data.
`na` when the timeframe is higher than the chart's and `ignore_invalid_timeframe` is true.

**Example:**
```python
ltf_closes: list[float] = request.security_lower_tf("EURUSD", "5", close)  # All 5-min closes per chart bar
ltf_volumes: list[float] = request.security_lower_tf("SPY", "15", volume)  # All 15-min volumes
```

**Note:** Fully implemented with multiprocessing support. Returns an array of intrabar values per chart bar. At the chart's own timeframe the array has one element, the chart bar itself. A timeframe higher than the chart's stops the script before its first bar with an error; with `ignore_invalid_timeframe=True` every read is `na` instead, each element of a tuple expression included, and no data feed is needed for it.

### currency_rate()

Gets the exchange rate between two currencies at the current bar's timestamp.

| Parameter | Type | Description |
|-----------|------|-------------|
| from_currency | str | Source currency code (e.g., "EUR", "GBP") |
| to_currency | str | Target currency code (e.g., "USD") |
| ignore_invalid_currency | bool | Return `na` instead of failing when no rate can be calculated (default `False`) |

**Returns:** Exchange rate as float, or `na` if no data is available. The rate is `1.0` when the
two codes are equal or either is an empty string ("no conversion").

PyneCore cannot tell an invalid pair from one whose rate data was not provided, so a pair without
rate data returns `na` whatever `ignore_invalid_currency` says.

**Example:**
```python
eur_to_usd: float = request.currency_rate("EUR", "USD")  # 1.095
gbp_to_eur: float = request.currency_rate("GBP", "EUR")  # 1.168
```

**Note:** Looks up rates from OHLCV data whose metadata matches the requested currency pair, using
only rate bars that have already closed. Automatically uses inverse pairs (1.0 / rate) if only the
reverse pair is available. See [Currency rates](../../lib/request-data.md) for source priority and
timing.

### dividends()

Requests dividend data for a symbol.

| Parameter | Type | Description |
|-----------|------|-------------|
| ticker | str | Symbol ticker |
| field | str | Dividend field (gross, net) |
| gaps | barmerge | Gap handling mode |
| lookahead | barmerge | Lookahead mode |
| ignore_invalid_symbol | bool | Return `na` instead of raising error |
| currency | str | Currency the returned values are converted to |

**Returns:** Dividend value or `na`.

**Note:** The answer comes from the stored events of the stock, which `pyne data events` downloads; see [Corporate events](../../lib/request-data.md#corporate-event-functions). Returns `na` when `ticker` is the chart's own ticker on a crypto, forex, index, futures, CFD, bond or economic chart (no corporate events on TradingView either). Without stored events it returns `na` with `ignore_invalid_symbol=True` and raises `NotAvailableError` otherwise.

### splits()

Requests stock split data for a symbol.

| Parameter | Type | Description |
|-----------|------|-------------|
| ticker | str | Symbol ticker |
| field | str | Split field (numerator, denominator) |
| gaps | barmerge | Gap handling mode |
| lookahead | barmerge | Lookahead mode |
| ignore_invalid_symbol | bool | Return `na` instead of raising error |

**Returns:** Split value or `na`.

**Note:** The answer comes from the stored events of the stock, which `pyne data events` downloads; see [Corporate events](../../lib/request-data.md#corporate-event-functions). Returns `na` when `ticker` is the chart's own ticker on a crypto, forex, index, futures, CFD, bond or economic chart (no corporate events on TradingView either). Without stored events it returns `na` with `ignore_invalid_symbol=True` and raises `NotAvailableError` otherwise.

### earnings()

Requests earnings data for a symbol.

| Parameter | Type | Description |
|-----------|------|-------------|
| ticker | str | Symbol ticker |
| field | str | Earnings field (actual, estimate, standardized) |
| gaps | barmerge | Gap handling mode |
| lookahead | barmerge | Lookahead mode |
| ignore_invalid_symbol | bool | Return `na` instead of raising error |
| currency | str | Currency the returned values are converted to |

**Returns:** Earnings value or `na`.

**Note:** The answer comes from the stored events of the stock, which `pyne data events` downloads; see [Corporate events](../../lib/request-data.md#corporate-event-functions). Returns `na` when `ticker` is the chart's own ticker on a crypto, forex, index, futures, CFD, bond or economic chart (no corporate events on TradingView either). Without stored events it returns `na` with `ignore_invalid_symbol=True` and raises `NotAvailableError` otherwise.

### financial()

Requests a company's financial data (revenue, earnings per share, debt ratios, ...) from FactSet.

| Parameter | Type | Description |
|-----------|------|-------------|
| symbol | str | Symbol to request (e.g. `"NASDAQ:AAPL"`) |
| financial_id | str | Id of the financial metric (e.g. `"TOTAL_REVENUE"`) |
| period | str | Reporting period: `"FQ"` (quarter), `"FH"` (half-year), `"FY"` (year), `"TTM"` (trailing twelve months) or `"D"` (daily) |
| gaps | barmerge | Gap handling mode (`barmerge.gaps_off` or `barmerge.gaps_on`) |
| ignore_invalid_symbol | bool | Return `na` instead of raising an error (default `False`) |
| currency | str | Currency the returned values are converted to |

**Returns:** `na` with `ignore_invalid_symbol=True`; otherwise the call raises
`NotImplementedError`.

**Example:**
```python
# na in PyneCore, so the script can take its fallback path
revenue: float = request.financial("NASDAQ:AAPL", "TOTAL_REVENUE", "FQ", ignore_invalid_symbol=True)
```

**Note:** PyneCore has no FactSet data feed, so the function never returns real data. Only
`ignore_invalid_symbol` changes the result, the other parameters are not used.

### economic()

Requests economic data such as GDP, inflation rate, or employment statistics.

| Parameter | Type | Description |
|-----------|------|-------------|
| country_code | str | Code of the country or region (e.g. `"US"`) |
| field | str | Code of the economic metric (e.g. `"GDP"`) |
| gaps | barmerge | Gap handling mode (`barmerge.gaps_off` or `barmerge.gaps_on`) |
| ignore_invalid_symbol | bool | Return `na` instead of raising an error (default `False`) |

**Returns:** `na` with `ignore_invalid_symbol=True`; otherwise the call raises
`NotImplementedError`.

**Example:**
```python
# na in PyneCore, so the script can take its fallback path
gdp: float = request.economic("US", "GDP", ignore_invalid_symbol=True)
```

**Note:** PyneCore has no economic data feed, so the function never returns real data. Only
`ignore_invalid_symbol` changes the result, the other parameters are not used. If you have the
series as an OHLCV file, read it with `request.security()` instead.

### quandl()

Requests data from Nasdaq Data Link (formerly Quandl).

**Note:** Not implemented. The function raises `NotImplementedError`.

### seed()

Requests data from user-maintained GitHub repositories (Pine Seeds).

| Parameter | Type | Description |
|-----------|------|-------------|
| source | str | Seed repository name (e.g. `"seed_crypto_santiment"`) |
| symbol | str | Data series name within the repository |
| expression | series or tuple | Expression evaluated in the seed context |
| ignore_invalid_symbol | bool | Return `na` for invalid symbols |
| calc_bars_count | int | Number of bars to calculate (unused) |

**Returns:** `na`, or a tuple of `na` when `expression` is a tuple.

**Note:** Seed repositories are unavailable to PyneCore. The function returns `na`, allowing scripts
that guard the result with `na()` to take their fallback path. A tuple expression keeps its arity, so
`devAct, devActSMA = request.seed(src, sym, (close, ta.sma(close, 10)))` unpacks into two `na` values
instead of failing. An array expression yields a single `na`, matching TradingView, where calling an
array function on the result halts the script.

### footprint()

Requests volume footprint data for the current bar.

| Parameter | Type | Description |
|-----------|------|-------------|
| ticks_per_row | int | Number of ticks per footprint row |
| va_percent | float | Value Area percentage (default `70`) |
| imbalance_percent | float | Buy/sell imbalance threshold percentage (default `300`) |

**Returns:** `Footprint | na`.

**Note:** Footprint data requires Level 2 / tick-by-tick market data, which standard OHLCV files do
not contain. PyneCore returns `na` so scripts can use their normal unavailable-data fallback. See
[footprint](footprint.md) for the `footprint` and `volume_row` API.

## Compatibility Notes

- **Implemented**: `request.security()`, `request.security_lower_tf()`, `request.currency_rate()`
- **Implemented, with downloaded data**: `request.dividends()`, `request.splits()`, `request.earnings()` read the events `pyne data events` stored
- **Unavailable data fallbacks**: `request.seed()` and `request.footprint()` return `na`.
  `request.financial()` and `request.economic()` return `na` when `ignore_invalid_symbol=True` and
  raise `NotImplementedError` otherwise. `request.quandl()` always raises `NotImplementedError`.
- **Gap handling**: Both `barmerge.gaps_off` (forward-fill, default) and `barmerge.gaps_on` (return `na` between periods) are supported
- **Currency conversion**: The `currency` parameter auto-converts results using `CurrencyRateProvider` when OHLCV metadata for the currency pair is available
- **Lookahead modes**: `barmerge.lookahead_off`, `barmerge.lookahead_on`, and
  `barmerge.lookahead_last_closed` are supported; their differing historical, live, and
  cross-symbol behavior is described above.
- **Data sources**: `request.security()` and `request.security_lower_tf()` require separate OHLCV data files per symbol/timeframe. `request.currency_rate()` uses OHLCV metadata to auto-detect currency pairs.

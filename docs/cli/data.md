<!--
---
weight: 303
title: "Data Management"
description: "Download historical OHLCV data with the PyneCore CLI, convert local files between supported formats and aggregate bars into the timeframes your scripts need."
icon: "database"
date: "2025-04-03"
lastmod: "2027-01-01"
draft: false
toc: true
categories: ["CLI"]
tags: ["data", "ohlcv", "download", "conversion", "aggregation", "ccxt", "csv", "json", "cli"]
---
-->

# Data Management

The PyneCore CLI provides a set of commands for managing OHLCV (Open, High, Low, Close, Volume) data. These commands allow you to download historical data from various providers, convert between formats, and manage your local data files.

## Data Commands Overview

The data commands are organized under the `data` subcommand:

```bash
pyne data [COMMAND] [OPTIONS] [ARGUMENTS]
```

Available data commands:
- `download`: Download historical OHLCV data from a provider
- `convert-to`: Convert PyneCore format to other formats (CSV, JSON)
- `convert-from`: Convert other formats to PyneCore format
- `aggregate`: Aggregate data from a lower to a higher timeframe

## Downloading Data

The `download` command allows you to fetch historical OHLCV data from various providers.

### Basic Usage

```bash
pyne data download PROVIDER_STRING
```

A **provider string** packs the provider, the broker/exchange, the symbol and the
timeframe into a single argument — the same syntax [`pyne run`](./run.md) uses:

```
provider[:broker]:symbol[@timeframe]
```

```bash
# CCXT, Bybit perpetual futures, daily candles
pyne data download ccxt:BYBIT:BTC/USDT:USDT@1D

# CCXT, Binance spot, 4-hour candles
pyne data download ccxt:BINANCE:ETH/USDT@240

# Capital.com (single-broker provider), EUR/USD, 1-hour candles
pyne data download capitalcom:EURUSD@60
```

| Part        | Example         | Description                                                                          |
|-------------|-----------------|--------------------------------------------------------------------------------------|
| `provider`  | `ccxt`          | Plugin name (entry point); case-insensitive                                          |
| `broker`    | `BYBIT`         | Broker/exchange selector — multi-broker providers only (see note)                    |
| `symbol`    | `BTC/USDT:USDT` | Instrument in the broker's native format                                             |
| `timeframe` | `1D`            | TradingView timeframe (`1`, `5`, `60`, `1D`, `1W`, `1M`); optional, defaults to `1D` |

> **Multi-broker providers.** Some providers reach many brokers/exchanges through a
> single plugin — CCXT alone covers 100+ crypto exchanges. For these the segment
> right after the provider name selects the broker (`ccxt:BYBIT:…`). Single-broker
> providers such as Capital.com have no broker segment (`capitalcom:EURUSD@…`).

To see which providers are installed, run `pyne plugin list` (provider plugins are tagged `[provider]`).

### Download Options

- `--from`, `-f`: Start date or days back from now, or 'continue' to resume last download
- `--to`, `-t`: End date or days from start date
- `--list-brokers`, `-lb`: List the available brokers/exchanges of a multi-broker provider
- `--list-symbols`, `-ls`: List the available symbols of the provider (or selected broker)
- `--symbol-info`, `-si`: Show symbol information
- `--force-save-info`, `-fi`: Force save symbol information
- `--truncate`, `-tr`: Truncate file before downloading (all data will be lost)
- `--chunk-size`, `-cs`: Bars per API request (overrides the provider's automatic limit)
- `--extra-data`, `-ed`: Also download per-bar data that costs the provider extra requests, such as the ask side cTrader rebuilds from tick history; off by default, and ignored by providers with nothing extra to fetch. Providers that receive the ask side with the bars (Capital.com) always store it (see [Ask Side](../advanced/ohlcv-reader-writer.md#ask-side))
- `--symbol`, `-s` / `--timeframe`, `-tf`: Supply the symbol/timeframe separately instead of writing them into the provider string (see [Alternative form](#alternative-separate-provider-symbol-and-timeframe))

### Interactive Symbol Browser

If you run a provider without a symbol on an interactive terminal — either a bare provider name or a broker-only provider string — an interactive TUI opens for picking the symbol, timeframe and date range:

```bash
pyne data download ccxt:BYBIT     # browse a specific broker
pyne data download capitalcom     # browse a single-broker provider
```

See [Symbol Browser TUI](./symbol-browser.md) for the full key map, wizard behaviour and progress-strip details.

### Alternative: separate provider, symbol and timeframe

The symbol and timeframe can also be passed as separate options instead of being written into the provider string — the provider name as the argument, the symbol via `--symbol`/`-s` and the timeframe via `--timeframe`/`-tf`. This is equivalent to a provider string; for a multi-broker provider the broker is written in front of the symbol:

```bash
# Equivalent to ccxt:BYBIT:BTC/USDT:USDT@1D
pyne data download ccxt -s BYBIT:BTC/USDT:USDT -tf 1D
```

### Download Examples

```bash
# Download Bitcoin daily data from CCXT/Bybit, continuing from the last download
pyne data download ccxt:BYBIT:BTC/USDT:USDT@1D

# Download Binance spot ETH/USDT, last 90 days
pyne data download ccxt:BINANCE:ETH/USDT@1D --from "90"

# Download Capital.com EUR/USD 1-hour data for a specific range
pyne data download capitalcom:EURUSD@60 --from "2023-01-01" --to "2023-12-31"

# Truncate existing data and download everything again
pyne data download ccxt:BINANCE:BTC/USDT@1D --truncate
```

### Understanding Date Formats

The `--from` and `--to` options accept several formats:

1. **ISO date format**: `YYYY-MM-DD` or `YYYY-MM-DD HH:MM:SS`
   ```bash
   --from "2023-01-01" --to "2023-12-31 23:59:59"
   ```

2. **Number of days** (for `--from` only): Number of days back from now
   ```bash
   --from "90"  # Last 90 days
   ```

3. **"continue"** (for `--from` only): Continue from the last downloaded point
   ```bash
   --from "continue"
   ```

If `--from` is not specified, it defaults to "continue" (or one year if no data exists).
If `--to` is not specified, it defaults to the current date and time.

### Symbol Information

When downloading data, PyneCore also fetches and stores symbol information in a TOML file. This includes:
- Full symbol name and description
- Exchange details
- Trading hours
- Tick size and value
- Contract specifications (for futures)

You can view this information with the `--symbol-info` flag:
```bash
pyne data download ccxt:BINANCE:BTC/USDT@1D --symbol-info
```

### Listing Brokers and Symbols

A multi-broker provider can list its brokers/exchanges:

```bash
pyne data download ccxt --list-brokers
```

To list the tradable symbols, give a broker-only provider string (multi-broker) or just the provider name (single-broker):

```bash
pyne data download ccxt:BYBIT --list-symbols    # symbols on Bybit
pyne data download capitalcom --list-symbols     # Capital.com symbols
```


## Downloading Corporate Events

`pyne data events` downloads the dividends, splits and earnings of a stock, which
`request.dividends()`, `request.splits()` and `request.earnings()` answer with:

```bash
pyne data events PROVIDER:SYMBOL

# The script asks for the stock by another symbol than the plugin does
pyne data events PROVIDER:SYMBOL --ticker BATS:AAPL
```

Without a symbol (`pyne data events`, or `pyne data events PROVIDER`) a list of the provider's stocks opens
in a terminal. The stocks whose events or bars you have already downloaded are at the top, so refreshing them
is one Enter away. Type to search by symbol or by company name; if the plugin has its own search, its matches
are added a moment later. The last row is the text as you typed it, for a symbol that is in neither.

It needs a plugin that knows corporate events; the command lists the installed ones when the given
one does not. The events go to `workdir/data/events`, one file per stock, and running the command
again refreshes them. A live run picks up the change, so the command can be
[scheduled](../lib/request-data.md#keeping-the-events-fresh-in-live-mode) beside it. See
[Corporate events](../lib/request-data.md#corporate-event-functions) for the file and for the bar
an event shows on.

## Converting Data Formats

PyneCore uses a binary format (`.ohlcv`) for storing OHLCV data efficiently. However, you can convert this data to and from other formats for interoperability.

### Converting to Other Formats

The `convert-to` command converts PyneCore OHLCV format to CSV or JSON:

```bash
pyne data convert-to OHLCV_FILE [OPTIONS]
```

Where `OHLCV_FILE` is the path to the OHLCV file to convert.

Options:
- `--format`, `-f`: Output format (csv or json, default: csv)
- `--as-datetime`, `-dt`: Save timestamp as datetime instead of UNIX timestamp

The command automatically:
- Adds `.ohlcv` extension if not specified
- Creates output file with the same name but different extension
- Looks in `workdir/data/` if only filename is provided

Example:
```bash
# Convert OHLCV file to CSV
pyne data convert-to BTCUSDT_1D.ohlcv

# Convert to JSON with human-readable dates
pyne data convert-to BTCUSDT_1D.ohlcv --format json --as-datetime

# Short form (extension optional)
pyne data convert-to BTCUSDT_1D -f csv -dt
```

### Converting from Other Formats

The `convert-from` command converts CSV or JSON format to PyneCore format:

```bash
pyne data convert-from FILE_PATH [OPTIONS]
```

Where `FILE_PATH` is the path to the CSV or JSON file to convert.

Options:
- `--provider`, `-p`: Data provider name (defaults to auto-detected from filename)
- `--symbol`, `-s`: Symbol name (defaults to auto-detected from the filename, then from the `symbol` or `ticker` column of a CSV)
- `--timezone`, `-tz`: Timezone of the timestamps (defaults to UTC)

**Automatic Detection Features:**
- **Symbol Detection**: The command automatically detects symbols from common filename patterns
- **Provider Detection**: Recognizes provider names in filenames (BINANCE, BYBIT, CAPITALCOM, etc.)
- **Format Support**: Supports CSV and JSON files, auto-detected from file extension

**Filename Pattern Examples:**
- `BTCUSDT.csv` → Symbol: BTC/USDT
- `EUR_USD.csv` → Symbol: EUR/USD  
- `ccxt_BYBIT_BTC_USDT.csv` → Symbol: BTC/USDT, Provider: bybit
- `BINANCE_ETHUSDT_1h.csv` → Symbol: ETH/USDT, Provider: binance
- `capitalcom_EURUSD.csv` → Symbol: EUR/USD, Provider: capitalcom

If no symbol is found, as with `my_data.csv`, the command stops with an error and converts nothing. Give the symbol with `--symbol` then.

Example:
```bash
# Convert CSV with automatic detection
pyne data convert-from ./data/BTCUSDT.csv  # Auto-detects BTC/USDT

# Override auto-detected values if needed
pyne data convert-from ./data/btcusd.csv --symbol "BTC/USD" --provider "kraken"

# Give the symbol if the filename does not contain it
pyne data convert-from ./data/my_data.csv --symbol "EURUSD"

# Convert with timezone specification
pyne data convert-from ./data/eurusd.csv --timezone "Europe/London"
```

#### Supported Source Files

The first row must hold the column names. The import finds its way in the files of most exchanges, brokers and data vendors without any setting:

- **Columns**: a time column and `open`, `high`, `low`, `close`, in any order and case. Common other names work too, such as `Last`, `Price` or `Close/Last` for the close, `Vol.` or `<TICKVOL>` for the volume, and separate date and time columns.
- **Volume** is optional. Without it, every bar gets a volume of 0.
- **One value per row**: a file with a date and a single value column, such as an index or an economic figure, gives that value as open, high, low and close.
- **Separators**: comma, semicolon, tab or `|`.
- **Dates**: Unix timestamps (seconds to nanoseconds), `2026-12-24`, `20261224`, `12/24/2026`, `24.12.2026`, `Dec 24, 2026` and similar, with or without a time, AM/PM and UTC offset.
- **Numbers**: `7434.47`, `7,434.47`, `$394.40` and `1.2M`; in a file not separated by commas also `7 434,47`.
- **Row order**: oldest or newest first.
- Rows without any price, such as holidays or a note at the end, are skipped.

Whether the month or the day comes first in a date like `03/04/2026` is decided from all rows together: the right order gives every row a valid date and keeps the rows closest to each other. If both orders fit equally, the month is taken first. In a date written with dots (`03.04.2026`) the day comes first. A short file can be ambiguous, so check the detected timeframe in the generated TOML file.

Bars whose high or low is not the extreme of their prices, a common typing error in old data, are imported as they are. A warning tells how many there are and names the first row.

**Generated TOML Configuration:**

If there is no TOML configuration file next to the data file yet, the conversion generates one with:
- **Smart Symbol Type Detection**: Automatically identifies forex, crypto, or other asset types
- **Tick Size Analysis**: Analyzes price data to determine the minimum price increment
- **Opening Hours Detection**: Detects trading hours from actual trading activity
- **Interval Detection**: Automatically determines the timeframe from timestamp intervals

The generated TOML file includes all detected information and can be manually adjusted if needed. An existing TOML file is kept, so your changes survive a new conversion, but `--symbol`, `--provider` and `--timezone` have no effect then. Delete the file to have it generated again.

## Aggregating Timeframes

The `aggregate` command combines lower timeframe candles into higher timeframe candles. For example, you can create weekly candles from daily data, or 1-hour candles from 5-minute data — without downloading the data again.

### Basic Usage

```bash
pyne data aggregate SOURCE --timeframe TARGET_TF
```

Where `SOURCE` is the path to the source `.ohlcv` file and `TARGET_TF` is the desired output timeframe.

### Options

| Option               | Short | Description                                          |
|----------------------|-------|------------------------------------------------------|
| `--timeframe`        | `-tf` | Target timeframe in TradingView format (**required**) |
| `--output`           | `-o`  | Custom output path (auto-generated if not specified) |

### How It Works

Aggregation follows standard OHLCV rules:

| Field    | Rule                                   |
|----------|----------------------------------------|
| Open     | First candle's open price              |
| High     | Maximum high across all source candles |
| Low      | Minimum low across all source candles  |
| Close    | Last candle's close price              |
| Volume   | Sum of all volumes                     |

The command reads the source timeframe and timezone from the `.toml` metadata file. Timezone is important for daily, weekly, and monthly aggregation — it determines where calendar day boundaries fall.

### Aggregation Examples

```bash
# Daily to weekly
pyne data aggregate capitalcom_EURUSD_1D -tf 1W

# 5-minute to 1-hour
pyne data aggregate ccxt_BINANCE_BTC_USDT_5 -tf 60

# 15-minute to 4-hour with custom output path
pyne data aggregate my_data_15 -tf 240 -o my_data_4h.ohlcv

# Full path also works
pyne data aggregate /path/to/data_1D.ohlcv -tf 1M
```

### Output

- **OHLCV file**: Auto-generated by replacing the timeframe in the source filename (e.g., `symbol_1D.ohlcv` → `symbol_1W.ohlcv`)
- **TOML file**: Copied from source with the `period` field updated to the target timeframe
- If the output file already exists, the command asks for confirmation before overwriting

### Supported Timeframe Combinations

Only **upscaling** is supported — you can only aggregate from smaller to larger timeframes, and
every source bar has to fit inside a single target bar:

- **Intraday and daily targets** (`60`, `240`, `1D`, `3D`, …): the target's length must be an exact
  multiple of the source's.
- **Weekly and monthly targets** (`1W`, `2W`, `1M`, `3M`, …) are calendar periods without a fixed
  length. The source must be an intraday timeframe that divides the day evenly, `1D`, or the same
  calendar unit with a multiplier that divides the target's (`1M` → `3M`). Weekly bars cannot form
  monthly ones, because a week can straddle two months.

| Source        | Valid Targets                    |
|---------------|----------------------------------|
| 1 (1 min)     | 5, 15, 30, 60, 240, 1D, 1W, 1M   |
| 5 (5 min)     | 15, 30, 60, 240, 1D, 1W, 1M      |
| 15 (15 min)   | 30, 60, 240, 1D, 1W, 1M          |
| 60 (1 hour)   | 240, 1D, 1W, 1M                  |
| 240 (4 hour)  | 1D, 1W, 1M                       |
| 1D (daily)    | 1W, 1M, 3M, 12M                  |
| 1W (weekly)   | 2W, 4W                           |
| 1M (monthly)  | 3M, 6M, 12M                      |

Daily, weekly and monthly bars follow the trading day: on a market whose session opens the
evening before (FX, futures), a daily bar belongs to the month of its trading day, and each monthly
bar is stamped with the session open of its first trading day. An intraday source bar belongs to
the trading day it ends in, so a bar that contains the session open already starts the new day; a
session end inside the bar is where it ends.

> **Note:** Downscaling (e.g., 1-hour to 5-minute) is not possible — it would require fabricating data that doesn't exist.

## Data File Structure

PyneCore uses a structured approach to store OHLCV data:

### File Locations

Data files are stored in the `workdir/data/` directory with standardized naming:
```
<provider>_<symbol>_<timeframe>.ohlcv       # OHLCV data file
<provider>_<symbol>_<timeframe>.toml        # Symbol information file
<provider>_<symbol>_<timeframe>.extra.csv   # Extra per-bar fields (only if there are any)
```

For example:
```
ccxt_BINANCE_BTC_USDT_1D.ohlcv
ccxt_BINANCE_BTC_USDT_1D.toml
```

### OHLCV File Format

The `.ohlcv` format is a self-describing binary format optimized for:
- Fast reading and writing
- Compact storage
- Efficient bar-by-bar access
- Support for time range queries

Its header declares the timeframe, the column layout, the record count and the first and last timestamp, so those questions are answered without scanning the data. Only real bars are stored — a missing interval produces no record — and every timestamp is Unix milliseconds. Details are in [OHLCV Reader/Writer](../advanced/ohlcv-reader-writer.md).

When converted to CSV, the format has the following columns:
```
timestamp,open,high,low,close,volume
```

## Advanced Usage

### Working with Large Datasets

When working with large datasets, consider:

1. **Incremental downloads**: Use the `--from "continue"` option to download only new data
2. **Date range restriction**: Use `--from` and `--to` to download specific periods
3. **Date filters in scripts**: Apply time filters in your scripts to process only relevant data


## Provider-Specific Information

### CCXT Provider

The CCXT provider uses the [CCXT library](https://github.com/ccxt/ccxt) to connect to various cryptocurrency exchanges.

CCXT is a **multi-broker** provider: the broker segment of the provider string selects the exchange, e.g. `ccxt:BINANCE:BTC/USDT` or `ccxt:BYBIT:BTC/USDT:USDT` (the optional `:SETTLE` suffix marks a settled perpetual/future). List the exchanges with `pyne data download ccxt --list-brokers`.

Available exchanges depend on the CCXT library, which supports 100+ cryptocurrency exchanges.

### Capital.com Provider

The Capital.com provider connects to the Capital.com API for forex, stocks, indices, and more.

Capital.com is a single-broker provider, so there is no broker segment: `capitalcom:EURUSD@60` (or `capitalcom -s EURUSD -tf 60`).

## Troubleshooting

### Download Issues

If you encounter issues when downloading data:

1. **Connection errors**: Check your internet connection and try again
2. **Provider issues**: The provider might be temporarily unavailable, try later
3. **Rate limiting**: You might be hitting rate limits, slow down your requests
4. **Authentication**: Some providers require authentication - check the configuration in `workdir/config/`

### Format Conversion Issues

When converting formats:

1. **CSV format issues**: Ensure the first row names the columns and that there is a time column and open, high, low, close (see [Supported Source Files](#supported-source-files))
2. **Timestamp format**: The error names the row and the timestamp that could not be read; all dates of a file must be written in the same order
3. **Timezone issues**: Specify the correct timezone with `--timezone` when converting from external sources

### Missing Symbol Information

If symbol information is missing:

1. **Force update**: Use `--force-save-info` to fetch new symbol information
2. **Manual creation**: Create a TOML file manually following the expected format
3. **Provider support**: Some providers might not support all symbols or have limited information

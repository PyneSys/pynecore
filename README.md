<div align="center">

<img src="https://raw.githubusercontent.com/PyneSys/pynecore/refs/heads/main/docs/logo.svg" alt="PyneCore Logo">
<h1>PyneCore™</h1>
<strong>Build Pine Script®-style indicators and strategies in Python.<br>
Measured bit-for-bit against TradingView.</strong><br><br>

<a href="https://pypi.org/project/pynesys-pynecore/"><img src="https://img.shields.io/pypi/v/pynesys-pynecore" alt="PyPI version"></a>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-blue" alt="Python"></a>
<a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a><br>
<a href="https://wild.pynesys.io/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fwild.pynesys.io%2Fassets%2Fheadline.json&amp;query=%24.tv_fidelity_pct&amp;label=Matching%20outputs&amp;color=blue&amp;suffix=%25" alt="Matching outputs"></a>
<a href="https://wild.pynesys.io/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fwild.pynesys.io%2Fassets%2Fheadline.json&amp;query=%24.scripts_total&amp;label=Scripts%20tested&amp;color=blue" alt="Scripts tested"></a>
<a href="https://wild.pynesys.io/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fwild.pynesys.io%2Fassets%2Fheadline.json&amp;query=%24.bars_compared_millions&amp;label=Values%20compared&amp;color=blue&amp;suffix=M" alt="Values compared"></a>

**Have Pine Script code? [Convert it to Python](https://pynesys.io/)**

</div>

## What is PyneCore?

PyneCore is a free, open-source Python framework for writing indicators and backtesting strategies on your own data.
Your code runs one bar at a time, just as it does in Pine Script. You can use `close[1]` for the previous close,
keep state between bars and call Python libraries such as NumPy and pandas in the same script.

## Tested against TradingView

[Pyne in the Wild](https://wild.pynesys.io/) converts published Pine Script v1–v6 scripts to Python with
[PyneComp](https://pynesys.io/) and runs them with PyneCore. Where TradingView results are available,
the report compares plotted values bar by bar and checks the timing of strategy trades.

| Metric                   | Snapshot <!--wild:generated_at-->2027-01-01<!--/wild-->                                |
|--------------------------|---------------------------------------------------------------------------------------:|
| Published scripts tested | <!--wild:scripts_total-->1,512<!--/wild-->                                             |
| Matching outputs         | <!--wild:tv_verified-->3,692<!--/wild--> of <!--wild:tv_comparable-->3,692<!--/wild--> |
| Plotted values compared  | <!--wild:bars_compared-->402,226,735<!--/wild-->                                       |
| Bit-identical values     | <!--wild:bars_exact_pct-->100.000<!--/wild-->%                                         |
| Strategy trades compared | <!--wild:strategy_trades-->1,014,662<!--/wild-->                                         |

[Explore the latest results by script](https://wild.pynesys.io/) · [Check feature compatibility](https://pynecore.org/docs/overview/compatibility/)

## Quick start

Install PyneCore with the command-line tools and the CCXT data provider.
You can run Python scripts locally without a PyneSys account or API key.

```bash
python -m pip install "pynesys-pynecore[all]"
```

Run the bundled example on local data. When prompted, enter `y` to create the `workdir` directory.

```bash
pyne run demo.py demo.ohlcv
```

Open `workdir/output/demo.csv` to see the plotted values.

### If you can read Pine Script, you can read Pyne.

Save the Python example below as `workdir/scripts/bands.py`.
It enters a long position when the close crosses back above
the lower Bollinger Band and exits when the close crosses above the moving average.

<table width="100%">
<tr><th width="1000">Pine Script® v6</th><th width="1000">Pyne (Python)</th></tr>
<tr>
<td valign="top">

```js
//@version=6





strategy(
    "Bands", overlay=true
)

mid = ta.sma(close, 20)
dev = 2 * ta.stdev(close, 20)
lower = mid - dev

if ta.crossover(close, lower)
    strategy.entry(
        "L", strategy.long
    )
if ta.crossover(close, mid)
    strategy.close("L")

plot(mid, "Basis")
plot(lower, "Lower")
```

</td>
<td valign="top">

```python
"""@pyne"""
from pynecore.lib import (
    script, strategy,
    ta, close, plot
)

@script.strategy(
    "Bands", overlay=True
)
def main():
    mid = ta.sma(close, 20)
    dev = 2 * ta.stdev(close, 20)
    lower = mid - dev

    if ta.crossover(close, lower):
        strategy.entry(
            "L", strategy.long
        )
    if ta.crossover(close, mid):
        strategy.close("L")

    plot(mid, "Basis")
    plot(lower, "Lower")
```

</td>
</tr>
</table>

From the directory containing `workdir`, run the backtest on the last 500 daily bars of BTC/USDT from Bybit via CCXT.

```bash
pyne run bands.py ccxt:BYBIT:BTC/USDT:USDT@1D -f -500 --trade trades.csv
```

Open `trades.csv` to inspect the entries and exits.
For a version with configurable inputs and both long and short orders,
[see the full side-by-side comparison](https://pynecore.org/#pineCompare).

## Key features

- Access historical values with `Series` and keep state across bars with `Persistent`.
- Each written call to a function keeps its own state.
- Use Pine Script v6's `ta.*` functions and familiar `na` handling.
- Backtest strategies and export plots, trades and performance statistics to CSV.
- Run the core library with just the Python standard library.

## Converting Pine Script

If you have Pine Script code you want to run in Python, PyneComp converts it to Pyne code. You can use it on the [web](https://pynesys.io), from the `pyne` CLI with an API key, or through the [PyneSys Discord bot](https://discord.pynesys.io): `/pyne-help` shows how the bot works, `/pyne-convert` converts a script, and every Discord user gets 3 free conversions.

The subscription plans on [pynesys.io](https://pynesys.io) raise the daily conversion limit and the maximum script size. They also fund the development of PyneCore, which stays free and open source.

### Running Pine Script files

The CLI sends `.pine` files to PyneComp for conversion.
Save the Pine example as `workdir/scripts/original.pine`.
Both commands below require a [PyneSys API key](https://pynesys.io/).

```bash
# Convert and run in one step
pyne run original.pine ccxt:BYBIT:BTC/USDT:USDT@1D -f -500 --api-key YOUR_API_KEY

# Or save the Python code for local use
pyne compile original.pine --api-key YOUR_API_KEY
```

## Installation options

```bash
# Basic installation
python -m pip install pynesys-pynecore

# With CLI tools for local files
python -m pip install "pynesys-pynecore[cli]"

# With CLI tools and CCXT for the quick start
python -m pip install "pynesys-pynecore[all]"
```

> **Windows:** PyneCore needs timezone data that Windows does not ship. The `[cli]` and `[all]` extras install the `tzdata` package. With the basic installation, run `pip install tzdata` if you get timezone errors.

## Core concepts

### The `@pyne` magic comment

A script is marked with a magic comment in its docstring:

```python
"""
@pyne
"""
```

PyneCore's import hook recognizes the marker and applies its AST transformations to the module when it is imported.

### Series variables

A series variable keeps its history across bars, as in Pine Script:

```python
from pynecore import Series

price: Series[float] = close
previous_price = price[1]  # Access previous bar's price
```

### Persistent variables

A `Persistent` annotation keeps a variable's value from one bar to the next:

```python
from pynecore import Persistent

counter: Persistent[int] = 0
counter += 1  # Increments with each bar
```

### Function isolation

Each call site has its own persistent state. Here the two calls track separate running totals:

```python
def running_total(value):
    total: Persistent[float] = 0.0
    total += value
    return total

sum_high = running_total(high)
sum_low = running_total(low)
```

## Documentation and support

- Documentation: [pynecore.org](https://pynecore.org/docs)
- Validation report: [Pyne in the Wild](https://wild.pynesys.io/), where you can inspect individual comparisons with TradingView

### Community

- Discussions: [GitHub Discussions](https://github.com/pynesys/pynecore/discussions)
- Discord: [discord.pynesys.io](https://discord.pynesys.io)
- X: [x.com/pynesys](https://x.com/pynesys)
- Website: [pynecore.org](https://pynecore.org)

## Commercial support

PyneCore is part of the PyneSys ecosystem. For commercial support, custom development or enterprise solutions, contact us at [pynesys.com/contact](https://pynesys.com/contact).

## License

PyneCore is licensed under the [Apache License 2.0](LICENSE).

## Disclaimer

Pine Script™ is a trademark of TradingView, Inc. PyneCore is not affiliated with, endorsed by, or sponsored by TradingView. This project is an independent implementation of the Pine Script language concept in Python; its results are measured against TradingView on [Pyne in the Wild](https://wild.pynesys.io/).

### Risk warning

Trading involves significant risk of loss and is not suitable for all investors. The use of PyneCore does not guarantee any specific results. Past performance is not indicative of future results.

- PyneCore is provided "as is" without any warranty of any kind
- PyneCore is not a trading advisor and does not provide trading advice
- Scripts created with PyneCore should be thoroughly tested before using with real funds
- Users are responsible for their own trading decisions
- You should consult with a licensed financial advisor before making any financial decisions

By using PyneCore, you acknowledge that you are using the software at your own risk. The creators and contributors of PyneCore shall not be held liable for any financial loss or damage resulting from the use of this software.

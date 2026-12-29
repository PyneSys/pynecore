"""
Default sizing divides a budget by a unit cost on TradingView's 10-digit grid

TradingView rounds the money budget, and the unit cost that carries a percent commission,
half up to 10 significant decimal digits, then divides and floors to the lot. A unit cost
without a percent commission is not rounded. There is no account size at which another rule
starts.

MEASURED on TradingView with entries whose budget lay within about one unit of a lot boundary
(CAPITALCOM:EURUSD and BINANCE:BTCUSDT 30m, 2026-12-29, 39997 of 39997 entries), and earlier on
the wild corpus scripts `Fractal Breakout Strategy [KL]` and `Hybrid: RSI + Breakout +
Dashboard`. Every budget, price and lot count below is TradingView's.

At 100% percent_of_equity a budget that rounds up buys a position the account cannot margin,
and the creation-time margin gate, which reads the raw equity, refuses to open it.
"""
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.lib import strategy
from pynecore.lib.strategy import commission

EURUSD = (0.00001, 10.0)
BTCUSDT = (0.01, 100000.0)


def _lots(monkeypatch, market, equity, price, qty_type=strategy.percent_of_equity, qty_value=100.0,
          fee_type=commission.percent, fee=0.0, rate=1.0) -> int:
    """Lots a default-sized entry buys at ``price``, a ``rate`` being the account point value."""
    mintick, rfactor = market
    monkeypatch.setattr(lib, '_script', SimpleNamespace(
        default_qty_type=qty_type, default_qty_value=qty_value, commission_type=fee_type,
        commission_value=fee, position=SimpleNamespace(equity=equity)))
    monkeypatch.setattr(strategy.syminfo, 'mintick', mintick)
    monkeypatch.setattr(strategy.syminfo, '_size_round_factor', rfactor, raising=False)
    money, unit_cost = strategy._default_entry_budget(price, rate)  # noqa
    return round(strategy._size_floor(money / unit_cost) * rfactor)  # noqa


@pytest.mark.parametrize("market, equity, price, fee, lots", [
    pytest.param(EURUSD, 9998256.039037, 1.03153, 0.015, 96911931, id='eurusd_1e7'),
    pytest.param(EURUSD, 999361.1369678003, 1.03235, 0.015, 9678996, id='eurusd_1e6'),
    pytest.param(EURUSD, 9985980.578622, 1.03625, 0.037, 96330876, id='eurusd_tie_in_the_cost'),
    pytest.param(BTCUSDT, 97445222.78771222, 94206.95, 0.015, 103421890, id='btcusdt_1e8'),
    pytest.param(BTCUSDT, 9695081.1082631, 102334.4, 0.015, 9472500, id='btcusdt_1e7'),
])
def __test_percent_commission_cost_is_rounded__(monkeypatch, market, equity, price, fee, lots):
    """The unit cost with a percent commission is rounded to 10 digits before the division.

    With the cost left unrounded every case comes out one lot off. 1.03625 * 1.00037 =
    1.0366334125 sits on half a digit, which goes up.
    """
    assert _lots(monkeypatch, market, equity, price, fee=fee) == lots


@pytest.mark.parametrize("market, equity, price, percent, lots", [
    pytest.param(EURUSD, 10000116.007724, 1.03153, 100.0, 96944500, id='eurusd_up'),
    pytest.param(BTCUSDT, 100143983.8189016, 93786.03, 100.0, 106779211, id='btcusdt_down'),
    pytest.param(BTCUSDT, 50339185.945264585, 80261.78, 100.0, 62718751, id='fractal_2025_03_11'),
    pytest.param(BTCUSDT, 49966033.61529095, 83097.99, 100.0, 60129052, id='fractal_2026_01_31'),
    pytest.param(BTCUSDT, 49869517.34895752, 66468.21, 100.0, 75027622, id='fractal_2026_03_29'),
    pytest.param(BTCUSDT, 50082766.739484586, 79128.0, 100.0, 63293356, id='fractal_2026_08_25'),
    pytest.param(BTCUSDT, 102996363.0495567, 84934.02, 100.0, 121266322, id='hybrid_2026_01_29'),
])
def __test_budget_is_rounded__(monkeypatch, market, equity, price, percent, lots):
    """The money budget is rounded to 10 digits at every account size, up or down."""
    assert _lots(monkeypatch, market, equity, price, qty_value=percent) == lots


def __test_percentage_is_taken_before_the_rounding__(monkeypatch):
    """The budget is rounded after the equity share is taken, not before."""
    assert _lots(monkeypatch, EURUSD, 29957750.653490994, 1.02749, qty_value=33.3,
                 fee=0.015) == 97075735


def __test_price_is_its_tick_product__(monkeypatch):
    """A budget of exactly 85162084 lots at 1.17 buys one less, as 117000 ticks * 1e-5 > 1.17."""
    assert _lots(monkeypatch, EURUSD, 9963963.827648027, 1.17) == 85162083


def __test_account_rate_is_part_of_the_rounded_cost__(monkeypatch):
    """An account rate is rounded with the commission, and stays unrounded without one."""
    assert _lots(monkeypatch, BTCUSDT, 100866706.80176634, 94637.69, fee=0.015,
                 rate=0.9636) == 110591507
    assert _lots(monkeypatch, BTCUSDT, 100718100.72182891, 97737.48, rate=0.9703) == 106203873


def __test_cash_fees_are_not_rounded__(monkeypatch):
    """A fee per contract joins the raw cost, a fee per order comes off the rounded budget."""
    assert _lots(monkeypatch, EURUSD, 9999631.023115, 1.02625,
                 fee_type=commission.cash_per_contract, fee=0.0001234567) == 97426828
    assert _lots(monkeypatch, EURUSD, 10009971.898445394, 1.03486,
                 fee_type=commission.cash_per_order, fee=12.3456789) == 96727669


def __test_cash_sizing_leaves_the_commission_out__(monkeypatch):
    """``strategy.cash`` divides its value by the price alone."""
    assert _lots(monkeypatch, EURUSD, 1e7, 1.03545, qty_type=strategy.cash,
                 qty_value=9876543.217, fee=0.015) == 95384066


def __test_creation_time_gate_rejects_a_rounded_up_size__(monkeypatch):
    """Hybrid 2026-05-14 14:30: the rounded-up budget buys more than the raw equity margins.

    TradingView closes the reversed short at the next open and leaves the long unopened.
    """
    equity, close = 468246869.3555109, 80964.85
    lots = _lots(monkeypatch, BTCUSDT, equity, close)
    assert lots == 578333523
    assert not strategy._tick_gate_admits(equity, lots, 100000.0, 1.0, 1.0, 0.01, close, close)  # noqa
    assert strategy._tick_gate_admits(equity, lots - 1, 100000.0, 1.0, 1.0, 0.01, close, close)  # noqa

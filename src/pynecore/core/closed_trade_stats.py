"""Cumulative statistics for finalized closed trades."""

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from ..lib.strategy import Trade

# The closed trades a strategy lists at most, newest first: TradingView's limit,
# the size of the in-memory history of a backtest
# (:attr:`~pynecore.lib.strategy.SimPosition.closed_trades`) and of a live run
# (:attr:`~pynecore.core.broker.position.BrokerPosition.closed_trades`). Both
# read it from this module when they use it, so a test can patch it here.
STRATEGY_CLOSED_TRADES_LIMIT: Final[int] = 9000

_UNIX_EPOCH = datetime(1970, 1, 1)


def utc_month_index(time_ms: int) -> int:
    """
    Number the UTC calendar month a UNIX time falls in.

    :param time_ms: UNIX time in milliseconds
    :return: ``year * 12 + month - 1``, so consecutive months differ by one
    """
    moment = _UNIX_EPOCH + timedelta(milliseconds=time_ms)
    return moment.year * 12 + moment.month - 1


class _SideClosedTradeStats:
    """Cumulative closed-trade statistics for one position direction."""

    __slots__ = (
        "count",
        "winning_count",
        "net_profit",
        "gross_profit",
        "gross_loss",
        "largest_winning_trade",
        "largest_winning_trade_percent",
        "largest_losing_trade",
        "largest_losing_trade_percent",
        "bar_length_sum",
        "bar_length_count",
        "margin_calls",
    )

    def __init__(self) -> None:
        self.count: int = 0
        self.winning_count: int = 0
        self.net_profit: float = 0.0
        self.gross_profit: float = 0.0
        self.gross_loss: float = 0.0
        self.largest_winning_trade: float = 0.0
        self.largest_winning_trade_percent: float = 0.0
        self.largest_losing_trade: float = 0.0
        self.largest_losing_trade_percent: float = 0.0
        self.bar_length_sum: int = 0
        self.bar_length_count: int = 0
        # The trades of this side a margin call closed, wholly or in part. The
        # liquidation counts them itself, ``add`` cannot tell them apart.
        self.margin_calls: int = 0

    def add(self, profit: float, profit_percent: float, bar_length: int | None) -> None:
        """Add one finalized trade from this direction."""
        self.count += 1
        self.net_profit += profit

        if profit > 0.0:
            self.winning_count += 1
            self.gross_profit += profit
            if profit > self.largest_winning_trade:
                self.largest_winning_trade = profit
                self.largest_winning_trade_percent = profit_percent
        elif profit < 0.0:
            self.gross_loss += profit
            if profit < self.largest_losing_trade:
                self.largest_losing_trade = profit
                self.largest_losing_trade_percent = profit_percent

        if bar_length is not None:
            self.bar_length_sum += bar_length
            self.bar_length_count += 1


class ClosedTradeStats:
    """Cumulative statistics for finalized closed trades, kept beyond the trade history."""

    __slots__ = (
        "month_profit",
        "first_entry_time",
        "commission",
        "winning_count",
        "losing_count",
        "winning_profit_sum",
        "losing_profit_sum",
        "largest_winning_trade",
        "largest_winning_trade_percent",
        "largest_losing_trade",
        "largest_losing_trade_percent",
        "bar_length_sum",
        "bar_length_count",
        "winning_bar_length_sum",
        "winning_bar_length_count",
        "losing_bar_length_sum",
        "losing_bar_length_count",
        "current_winning_streak",
        "current_losing_streak",
        "max_winning_streak",
        "max_losing_streak",
        "long",
        "short",
    )

    def __init__(self) -> None:
        # The report's Sharpe and Sortino ratios work on monthly returns: the realized
        # profit of each UTC calendar month, keyed by ``utc_month_index`` of the exit
        # and summed in closing order, and the earliest entry the month range starts at.
        self.month_profit: dict[int, float] = {}
        self.first_entry_time: int | None = None
        self.commission: float = 0.0
        self.winning_count: int = 0
        self.losing_count: int = 0
        self.winning_profit_sum: float = 0.0
        self.losing_profit_sum: float = 0.0
        self.largest_winning_trade: float = 0.0
        self.largest_winning_trade_percent: float = 0.0
        self.largest_losing_trade: float = 0.0
        self.largest_losing_trade_percent: float = 0.0
        self.bar_length_sum: int = 0
        self.bar_length_count: int = 0
        self.winning_bar_length_sum: int = 0
        self.winning_bar_length_count: int = 0
        self.losing_bar_length_sum: int = 0
        self.losing_bar_length_count: int = 0
        self.current_winning_streak: int = 0
        self.current_losing_streak: int = 0
        self.max_winning_streak: int = 0
        self.max_losing_streak: int = 0
        self.long = _SideClosedTradeStats()
        self.short = _SideClosedTradeStats()

    def add(self, trade: 'Trade') -> None:
        """Add a finalized closed trade to the cumulative statistics."""
        profit = float(trade.profit)
        profit_percent = float(trade.profit_percent)
        self.commission += float(trade.commission)

        month = utc_month_index(trade.exit_time)
        self.month_profit[month] = self.month_profit.get(month, 0.0) + profit
        if self.first_entry_time is None or trade.entry_time < self.first_entry_time:
            self.first_entry_time = trade.entry_time

        if profit > 0.0:
            self.winning_count += 1
            self.winning_profit_sum += profit
            self.current_winning_streak += 1
            self.current_losing_streak = 0
            if self.current_winning_streak > self.max_winning_streak:
                self.max_winning_streak = self.current_winning_streak
            if profit > self.largest_winning_trade:
                self.largest_winning_trade = profit
                self.largest_winning_trade_percent = profit_percent
        elif profit < 0.0:
            self.losing_count += 1
            self.losing_profit_sum += profit
            self.current_losing_streak += 1
            self.current_winning_streak = 0
            if self.current_losing_streak > self.max_losing_streak:
                self.max_losing_streak = self.current_losing_streak
            if profit < self.largest_losing_trade:
                self.largest_losing_trade = profit
                self.largest_losing_trade_percent = profit_percent
        else:
            self.current_winning_streak = 0
            self.current_losing_streak = 0

        if trade.sign > 0.0:
            self.long.add(profit, profit_percent, None)
        elif trade.sign < 0.0:
            self.short.add(profit, profit_percent, None)

        if trade.exit_bar_index >= 0:
            self.add_bar_length(trade)

    def add_bar_length(self, trade: 'Trade') -> None:
        """Add the bar length of a closed trade already added without one.

        :meth:`add` counts a trade's bar length only when its exit bar index is
        known (``exit_bar_index >= 0``). A live run that restarted learns the
        exit bar of a trade closed before its first bar later (see
        :class:`~pynecore.core.broker.strategy_state.BarIndexRemap`), and adds
        the length then.

        :param trade: A closed trade :meth:`add` took, its ``exit_bar_index``
            now known.
        """
        bar_length = trade.exit_bar_index - trade.entry_bar_index
        profit = float(trade.profit)
        self.bar_length_sum += bar_length
        self.bar_length_count += 1
        if profit > 0.0:
            self.winning_bar_length_sum += bar_length
            self.winning_bar_length_count += 1
        elif profit < 0.0:
            self.losing_bar_length_sum += bar_length
            self.losing_bar_length_count += 1
        side = self.long if trade.sign > 0.0 else self.short if trade.sign < 0.0 else None
        if side is not None:
            side.bar_length_sum += bar_length
            side.bar_length_count += 1

    def amend(self, trade: 'Trade', profit_delta: float, commission_delta: float) -> None:
        """Move a trade these statistics already hold by a change of its profit.

        For statistics that no longer have the trade list to rebuild from (the
        trades folded into a live run's base, see
        :attr:`~BrokerPosition._stats_base`). The
        sums, the counts, the bar lengths and the monthly returns move exactly,
        a trade that changes between winning, losing and even included; a
        largest trade
        moves when the new profit beats it, and the streaks stay as they are.

        :param trade: The trade, its ``profit`` already the new one.
        :param profit_delta: The new profit less the old one.
        :param commission_delta: The commission added to the trade.
        """
        new = float(trade.profit)
        old = new - profit_delta
        self.commission += commission_delta
        month = utc_month_index(trade.exit_time)
        self.month_profit[month] = self.month_profit.get(month, 0.0) + profit_delta
        if old > 0.0:
            self.winning_count -= 1
            self.winning_profit_sum -= old
        elif old < 0.0:
            self.losing_count -= 1
            self.losing_profit_sum -= old
        if new > 0.0:
            self.winning_count += 1
            self.winning_profit_sum += new
            if new > self.largest_winning_trade:
                self.largest_winning_trade = new
                self.largest_winning_trade_percent = float(trade.profit_percent)
        elif new < 0.0:
            self.losing_count += 1
            self.losing_profit_sum += new
            if new < self.largest_losing_trade:
                self.largest_losing_trade = new
                self.largest_losing_trade_percent = float(trade.profit_percent)
        if trade.exit_bar_index >= 0:
            bar_length = trade.exit_bar_index - trade.entry_bar_index
            if old > 0.0:
                self.winning_bar_length_sum -= bar_length
                self.winning_bar_length_count -= 1
            elif old < 0.0:
                self.losing_bar_length_sum -= bar_length
                self.losing_bar_length_count -= 1
            if new > 0.0:
                self.winning_bar_length_sum += bar_length
                self.winning_bar_length_count += 1
            elif new < 0.0:
                self.losing_bar_length_sum += bar_length
                self.losing_bar_length_count += 1
        side = self.long if trade.sign > 0.0 else self.short if trade.sign < 0.0 else None
        if side is None:
            return
        side.net_profit += profit_delta
        if old > 0.0:
            side.winning_count -= 1
            side.gross_profit -= old
        elif old < 0.0:
            side.gross_loss -= old
        if new > 0.0:
            side.winning_count += 1
            side.gross_profit += new
            if new > side.largest_winning_trade:
                side.largest_winning_trade = new
                side.largest_winning_trade_percent = float(trade.profit_percent)
        elif new < 0.0:
            side.gross_loss += new
            if new < side.largest_losing_trade:
                side.largest_losing_trade = new
                side.largest_losing_trade_percent = float(trade.profit_percent)

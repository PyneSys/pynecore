"""
Fake position port, journal and envelope builders of the one-way emulator tests
"""
import asyncio
from dataclasses import replace
from collections.abc import Iterable

from pynecore.core.broker.exceptions import (
    ExchangeOrderRejectedError,
    OrderDispositionUnknownError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.idempotency import KIND_ENTRY
from pynecore.core.broker.models import (
    CancelIntent,
    CloseIntent,
    DispatchEnvelope,
    EntryIntent,
    ExitIntent,
    OrderType,
    PositionLeg,
)
from pynecore.core.broker.one_way_emulator import OneWayEmulator, close_leg_row_client_order_id
from pynecore.core.broker.storage import BrokerStore, OrderRow, RunContext, RunIdentity
from pynecore.core.broker.store_helpers import (
    CLOSE_LEG_STATE_DISPATCHED,
    ENTRY_KIND_POSITION,
    EXTRAS_KEY_BRACKET_OWN_STATE,
    EXTRAS_KEY_CLOSE_LEG_STATE,
    create_close_leg_row,
    create_entry_order_row,
    iter_active_bracket_ownerships,
    iter_active_close_legs,
    iter_active_residual_opens,
)


class _FakePort:
    """Minimal :class:`PositionPort`: canned legs, ``int`` quantizer, records
    every ``close_leg`` call as ``(symbol, leg_id, volume, coid)``."""

    def __init__(
            self, legs: list[PositionLeg], *,
            min_qty: float = 0.0, max_qty: float | None = None,
            fail_amend_leg: str | None = None,
            fail_amend_unknown_leg: str | None = None,
            fail_place_leg: Exception | None = None,
            fail_close_leg: Exception | None = None,
            fail_close_leg_id: str | None = None,
    ) -> None:
        self._legs = list(legs)
        self._min_qty = min_qty
        self._max_qty = max_qty
        self._fail_amend_leg = fail_amend_leg
        # When set, place_leg raises this exception instead of recording the
        # placement — models a residual entry the exchange rejects (definitive)
        # or whose disposition is ambiguous.
        self._fail_place_leg = fail_place_leg
        # When set, close_leg raises this exception instead of recording the
        # close — models a reversal's FIFO close leg the exchange rejects
        # (definitive) or whose disposition is ambiguous.
        self._fail_close_leg = fail_close_leg
        # When set, only THIS leg's close_leg raises ``fail_close_leg``; the
        # other legs dispatch normally — models a fan the venue cuts short.
        self._fail_close_leg_id = fail_close_leg_id
        # Per-leg ambiguous-timeout: amend_bracket for THIS leg raises
        # OrderDispositionUnknownError, modelling an independent broker round-trip
        # that times out while the other legs amend cleanly.
        self.fail_amend_unknown_leg = fail_amend_unknown_leg
        # Toggle: when True, every amend_bracket raises the ambiguous-timeout
        # error, modelling a clear whose disposition the broker never confirmed.
        self.fail_amend_unknown = False
        # Broker volume grid: 1 keeps the identity quantizer most tests
        # rely on, 100 models a centi-unit venue (cTrader-like).
        self.volume_scale = 1
        self.closed: list[tuple[str, str, int, str]] = []
        self.placed: list[tuple[str, float]] = []
        self.amended: list[tuple[str, str, float | None, float | None, float | None, str]] = []
        # The protected quantity of every confirmed amend, in call order.
        self.amended_qty: list[tuple[str, float]] = []
        # What each leg holds at the venue: (tp, sl, trail, qty) of the last
        # write that took effect. An amend of unknown outcome takes effect
        # only when ``unknown_amends_land`` is set.
        self.venue: dict[str, tuple[float | None, float | None, float | None, float]] = {}
        self.unknown_amends_land = False
        # When True, bracket_matches answers "cannot tell" (None), modelling a
        # venue that does not report what tells the write from the leg's
        # earlier protection (a trailing distance it does not return).
        self.cannot_tell = False
        self.match_calls = 0
        self.fetch_calls = 0
        # What the venue records each close coid executed (broker grid), and
        # whether it can answer at all: ``None`` models records that cannot
        # settle a close yet (still working, or a read that came back short).
        self.executed_by_coid: dict[str, int] = {}
        self.executed_unknown = False
        self.executed_queries: list[tuple[str, tuple[str, ...]]] = []
        # When True, a close executes in full at once: the next read no longer
        # lists the closed volume (a venue whose position view is current as
        # soon as the close call returns). Off by default, so the legs stay
        # listed exactly as a test set them.
        self.closes_execute = False

    def set_legs(self, legs: list[PositionLeg]) -> None:
        self._legs = list(legs)

    async def fetch_raw_positions(self, symbol: str) -> list[PositionLeg]:
        self.fetch_calls += 1
        return [leg for leg in self._legs if leg.symbol == symbol]

    async def get_volume_quantizer(self, symbol: str):
        scale = self.volume_scale
        return lambda u: int(u * scale)

    async def close_leg(self, symbol: str, leg_id: str, volume: int, coid: str) -> None:
        if self._fail_close_leg is not None and (
                self._fail_close_leg_id is None or leg_id == self._fail_close_leg_id):
            raise self._fail_close_leg
        self.closed.append((symbol, leg_id, volume, coid))
        if self.closes_execute:
            left = []
            for leg in self._legs:
                if leg.leg_id == leg_id:
                    remaining = leg.qty - volume / self.volume_scale
                    if remaining <= 1e-12:
                        continue
                    leg = replace(leg, qty=remaining)
                left.append(leg)
            self._legs = left

    async def close_leg_executed(
            self, symbol: str, leg_id: str, coids, since_ms: int,
    ) -> int | None:
        self.executed_queries.append((leg_id, tuple(coids)))
        if self.executed_unknown:
            return None
        return sum(self.executed_by_coid.get(coid, 0) for coid in coids)

    async def reject_out_of_range(self, envelope: DispatchEnvelope, qty: float) -> None:
        if qty < self._min_qty or (self._max_qty is not None and qty > self._max_qty):
            raise OrderSkippedByPlugin(
                f"size {qty} out of range",
                intent_key=envelope.intent.intent_key,
                reason="out_of_range",
            )

    async def place_leg(self, envelope: DispatchEnvelope, qty: float):
        if self._fail_place_leg is not None:
            raise self._fail_place_leg
        self.placed.append((envelope.intent.symbol, qty))
        return ["order"]

    async def amend_bracket(
            self, symbol: str, leg_id: str, *,
            side: str, tp_price: float | None, sl_price: float | None,
            trail_offset: float | None, qty: float, coid: str,
    ) -> None:
        if leg_id == self._fail_amend_leg:
            raise ExchangeOrderRejectedError(f"amend rejected for leg {leg_id}")
        if self.fail_amend_unknown or leg_id == self.fail_amend_unknown_leg:
            if self.unknown_amends_land:
                self.venue[leg_id] = (tp_price, sl_price, trail_offset, qty)
            raise OrderDispositionUnknownError(
                f"amend disposition unknown for leg {leg_id}", client_order_id=coid,
            )
        self.amended.append((leg_id, side, tp_price, sl_price, trail_offset, coid))
        self.amended_qty.append((leg_id, qty))
        self.venue[leg_id] = (tp_price, sl_price, trail_offset, qty)

    async def bracket_matches(
            self, symbol: str, leg_id: str, *,
            side: str, tp_price: float | None, sl_price: float | None,
            trail_offset: float | None, qty: float,
    ) -> bool | None:
        self.match_calls += 1
        if self.cannot_tell:
            return None
        return self.venue.get(leg_id, (None, None, None, qty)) == (
            tp_price, sl_price, trail_offset, qty)


def _leg(leg_id, side, qty, *, symbol="EURUSD", open_time=0.0, price=1.10,
         entry_id=None, venue_qty=None) -> PositionLeg:
    return PositionLeg(
        leg_id=leg_id, symbol=symbol, side=side, qty=qty,
        entry_price=price, open_time=open_time, unrealized_pnl=0.0,
        entry_id=entry_id, venue_qty=venue_qty,
    )


def _close_env(side, qty, *, symbol="EURUSD", pine_id="Long") -> DispatchEnvelope:
    intent = CloseIntent(pine_id=pine_id, symbol=symbol, side=side, qty=qty)
    return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)


def _dispatched(port: _FakePort) -> list[tuple[str, int]]:
    return [(leg_id, volume) for _sym, leg_id, volume, _coid in port.closed]


def _assert_close_leg_rows_finalised(ctx, port: _FakePort) -> None:
    """Every leg close the port received has a persisted row, finalised as dispatched.

    An empty :func:`~pynecore.core.broker.store_helpers.iter_active_close_legs` alone
    would also hold if nothing had been persisted at all; the row lookup proves the
    persist-first write happened.
    """
    assert port.closed, "no leg close was dispatched"
    for _sym, leg_id, _volume, coid in port.closed:
        row = ctx.get_order(close_leg_row_client_order_id(coid))
        assert row is not None, f"leg {leg_id}: no close-leg row was persisted"
        leg_state = (row.extras or {}).get(EXTRAS_KEY_CLOSE_LEG_STATE)
        assert leg_state == CLOSE_LEG_STATE_DISPATCHED, f"leg {leg_id}: close-leg state {leg_state!r}"


def _rows_live_at_send(ctx, port: _FakePort, *coids: str) -> list[tuple[str, bool, bool]]:
    """Record, at each ``close_leg`` call, whether the rows that must precede it are on disk.

    Each entry is ``(leg_id, close_row_live, other_rows_live)``: the leg's own
    close-leg row and every row in ``coids`` must be live (persisted, not yet
    finalised) when the close leaves the client. The end state alone would also
    hold for a row written after the send.
    """
    seen: list[tuple[str, bool, bool]] = []
    real = port.close_leg

    async def close_leg(symbol: str, leg_id: str, volume: int, coid: str) -> None:
        live = {row.client_order_id for row in iter_active_close_legs(ctx)}
        live |= {row.client_order_id for row in iter_active_residual_opens(ctx)}
        seen.append((leg_id, close_leg_row_client_order_id(coid) in live,
                     all(c in live for c in coids)))
        await real(symbol, leg_id, volume, coid)

    port.close_leg = close_leg  # type: ignore[method-assign]
    return seen


def _run(coro):
    return asyncio.run(coro)


def _identity() -> RunIdentity:
    return RunIdentity(
        strategy_id="oneway-test",
        symbol="EURUSD",
        timeframe="60",
        account_id="acc-1",
    )


def _make_store(tmp_path) -> tuple[BrokerStore, RunContext]:
    store = BrokerStore(tmp_path / "broker.db", plugin_name="ctrader")
    ctx = store.open_run(_identity(), script_source="// test")
    return store, ctx


class _Journal:
    """Where an emulator keeps its bracket ownership: an on-disk store, or no store.

    Without a store the emulator keeps the ownership rows in memory; the
    in-session scenarios run in both modes and must behave the same.
    """

    def __init__(self, mode: str, tmp_path) -> None:
        self.mode = mode
        self._store: BrokerStore | None = None
        self._ctx: RunContext | None = None
        if mode == "store":
            self._store, self._ctx = _make_store(tmp_path)
        self._emulator: OneWayEmulator | None = None

    def emulator(self, **kwargs) -> OneWayEmulator:
        self._emulator = OneWayEmulator(store_ctx=self._ctx, **kwargs)
        return self._emulator

    def rows(self) -> list[OrderRow]:
        """The live ownership rows: read from the store itself, or from the emulator."""
        if self._ctx is not None:
            return list(iter_active_bracket_ownerships(self._ctx))
        assert self._emulator is not None
        return list(self._emulator.iter_bracket_ownerships())

    def close(self) -> None:
        if self._store is not None:
            self._store.close()


def _pending_leg_row(ctx, *, leg_id, volume, qty, pre_volume=None):
    create_close_leg_row(
        ctx,
        coid=f"t000-x-y-c:{leg_id}",
        symbol="EURUSD",
        side="sell",
        qty=qty,
        intent_key="Long",
        pine_entry_id="Long",
        parent_close_coid="t000-x-y-c",
        leg_id=leg_id,
        leg_volume=volume,
        leg_pre_volume=volume if pre_volume is None else pre_volume,
    )


def _entry_env(side, qty, *, symbol="EURUSD", pine_id="Long",
               order_type=OrderType.MARKET, limit=None, stop=None,
               stop_fired=False) -> DispatchEnvelope:
    intent = EntryIntent(
        pine_id=pine_id, symbol=symbol, side=side, qty=qty,
        order_type=order_type, limit=limit, stop=stop,
        triggered_entry=stop_fired,
    )
    return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)


def _exit_env(pine_id, from_entry, *, side="sell", qty=3.0, symbol="EURUSD",
              tp=None, sl=None, trail=None, trail_price=None) -> DispatchEnvelope:
    intent = ExitIntent(
        pine_id=pine_id, from_entry=from_entry, symbol=symbol, side=side, qty=qty,
        tp_price=tp, sl_price=sl, trail_offset=trail, trail_price=trail_price,
    )
    return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)


def _cancel_env(pine_id, *, from_entry=None, symbol="EURUSD") -> DispatchEnvelope:
    intent = CancelIntent(pine_id=pine_id, symbol=symbol, from_entry=from_entry)
    return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)


def _amended_levels(port: _FakePort) -> list[tuple[str, float | None, float | None]]:
    return [(leg_id, tp, sl) for leg_id, _side, tp, sl, _trail, _coid in port.amended]


def _capture_warnings(monkeypatch) -> list[str]:
    warnings: list[str] = []
    monkeypatch.setattr(
        "pynecore.core.broker.one_way_emulator._blog_warning",
        lambda msg, *args, **_kw: warnings.append(msg % args),
    )
    return warnings


def _own_states(rows: Iterable[OrderRow]) -> dict[str, str]:
    return {row.intent_key: row.extras[EXTRAS_KEY_BRACKET_OWN_STATE] for row in rows}


def _live_residuals(eng: OneWayEmulator) -> list[OrderRow]:
    """The live residual-open breadcrumbs, from the store or the in-memory journal."""
    return list(iter_active_residual_opens(eng._close_journal))  # type: ignore[attr-defined]


class _RowLeavingPort(_FakePort):
    """A port whose ``place_leg`` persists its entry row before it fails pre-send.

    Models a plugin's persist-first ``submitted`` row left behind by an
    :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError` (the request
    never left the client).
    """

    def __init__(self, legs, ctx: RunContext | None) -> None:
        super().__init__(legs)
        self._ctx = ctx

    async def place_leg(self, envelope, qty):
        if self._fail_place_leg is not None and self._ctx is not None:
            intent = envelope.intent
            create_entry_order_row(
                self._ctx, coid=envelope.client_order_id(KIND_ENTRY), symbol=intent.symbol,
                side=intent.side, qty=qty, intent_key=intent.intent_key,
                pine_entry_id=intent.pine_id, kind=ENTRY_KIND_POSITION, order_type="market",
            )
        return await super().place_leg(envelope, qty)


def _leg_skip() -> OrderSkippedByPlugin:
    return OrderSkippedByPlugin(
        "leg busy", intent_key="Long", reason="position_locked",
    )


def _fail_storage_once(journal, method: str, when=lambda *args, **fields: True, *,
                       times: int = 1) -> None:
    """Make the next ``times`` matching ``method`` calls of ``journal`` raise a storage error."""
    import sqlite3
    real = getattr(journal, method)
    state = {'left': times}

    def wrapper(*args, **fields):
        if state['left'] and when(*args, **fields):
            state['left'] -= 1
            raise sqlite3.OperationalError("disk I/O error")
        return real(*args, **fields)

    setattr(journal, method, wrapper)

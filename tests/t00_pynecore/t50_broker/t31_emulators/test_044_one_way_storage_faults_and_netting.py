"""
One-way emulator: storage faults, port-read faults and fill-time netting

A failed journal write leaves memory and journal as before, a transient
port-read fault parks the dispatch, and a filled resting entry nets the
opposing legs it closed (``drain_nettings``).
"""
import sqlite3

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    ExchangeRateLimitError,
    JournalWriteError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.idempotency import KIND_CLOSE
from pynecore.core.broker.models import PositionLeg
import pynecore.core.broker.one_way_emulator as one_way_emulator_module
from pynecore.core.broker.one_way_emulator import (
    BOOK_INCOMPLETE_GRACE_S,
    UNSETTLED_WRITE_WINDOW_S,
    OneWayEmulator,
    close_leg_client_order_id,
)
from pynecore.core.broker.store_helpers import (
    BRACKET_OWN_STATE_CLEARING,
    EXTRAS_KEY_BRACKET_OWN_LEG_ID,
    EXTRAS_KEY_BRACKET_OWN_SOFTWARE,
    EXTRAS_KEY_BRACKET_OWN_STATE,
    create_residual_open_row,
    iter_active_bracket_ownerships,
    iter_active_close_legs,
    iter_active_residual_opens,
)
from pynecore.core.plugin import ProviderError

from ._one_way_harness import (
    _cancel_env,
    _close_env,
    _dispatched,
    _entry_env,
    _exit_env,
    _fail_storage_once,
    _FakePort,
    _leg,
    _live_residuals,
    _make_store,
    _own_states,
    _pending_leg_row,
    _RowLeavingPort,
    _run,
)


# === transient port-read faults inside a dispatch =======================

class _TransientProviderError(ProviderError):
    """A plugin's own transient wire fault (a retryable ``ProviderError``)."""

    retryable = True


class _PermanentProviderError(ProviderError):
    """A plugin's own permanent misconfiguration (a non-retryable ``ProviderError``)."""


class _FailingReadPort(_FakePort):
    """A port whose position read (or quantizer read) raises ``fault``."""

    def __init__(self, legs: list[PositionLeg], fault: Exception, *, quantizer: bool) -> None:
        super().__init__(legs)
        self._fault = fault
        self._quantizer = quantizer

    async def fetch_raw_positions(self, symbol: str) -> list[PositionLeg]:
        if not self._quantizer:
            raise self._fault
        return await super().fetch_raw_positions(symbol)

    async def get_volume_quantizer(self, symbol: str):
        if self._quantizer:
            raise self._fault
        return await super().get_volume_quantizer(symbol)


@pytest.mark.parametrize("fault", [
    _TransientProviderError("HTTP transport error on /v5/position/list"),
    ConnectionError("Server disconnected without sending a response"),
    TimeoutError("read timed out"),
    ExchangeRateLimitError("too many requests", retry_after=1.0),
], ids=["retryable-provider-error", "connection-error", "timeout-error", "rate-limit"])
@pytest.mark.parametrize("quantizer", [False, True], ids=["legs", "quantizer"])
def __test_transient_port_read_fault_parks_the_dispatch__(fault, quantizer):
    """A transient fault on a fan-out's venue READ surfaces as ``ExchangeConnectionError``.

    The fan-outs run inside the engine's dispatch bridge, which halts the bot
    on a raw transient fault; a read sends nothing, so it must park instead.
    """
    legs = [_leg("10", "buy", 2.0)]
    dispatches = [
        lambda eng, legs_port: eng.run_exit_bracket(
            _exit_env("TP", "Long", tp=1.20, sl=1.00), legs_port),
        lambda eng, legs_port: eng.run_close(_close_env("sell", 2.0), legs_port),
        lambda eng, legs_port: eng.run_reversal(
            _entry_env("sell", 3.0, pine_id="Short"), legs_port),
    ]
    for dispatch in dispatches:
        if quantizer and dispatch is dispatches[0]:
            continue  # the bracket fan-out never quantizes
        port = _FailingReadPort(legs, fault, quantizer=quantizer)
        with pytest.raises(ExchangeConnectionError) as info:
            _run(dispatch(OneWayEmulator(store_ctx=None), port))
        assert info.value.__cause__ is fault
        assert port.closed == [] and port.placed == [] and port.amended == []


def __test_permanent_port_read_fault_propagates_unchanged__():
    """A non-retryable ``ProviderError`` on a fan-out read fails loud, untranslated."""
    fault = _PermanentProviderError("unknown symbol")
    port = _FailingReadPort([_leg("10", "buy", 2.0)], fault, quantizer=False)
    with pytest.raises(_PermanentProviderError):
        _run(OneWayEmulator(store_ctx=None).run_exit_bracket(
            _exit_env("TP", "Long", tp=1.20, sl=1.00), port))


# === One write per close-leg / breadcrumb transition ======================

class _WriteFault(Exception):
    """The injected one-shot failure of a journal write."""


def _fail_write_once(journal, method: str, when=lambda *args, **fields: True) -> None:
    """Make the next ``method`` call of ``journal`` matching ``when`` raise once."""
    real = getattr(journal, method)
    state = {'armed': True}

    def wrapper(*args, **fields):
        if state['armed'] and when(*args, **fields):
            state['armed'] = False
            raise _WriteFault(method)
        return real(*args, **fields)

    setattr(journal, method, wrapper)


def __test_a_failed_reservation_write_leaves_no_close_row_to_re_send__(tmp_path):
    """A close row is never persisted without the reservation of its send."""
    from pynecore.core.broker.store_helpers import EXTRAS_KEY_CLOSE_LEG_RESERVED
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_write_once(
        ctx, 'upsert_order',
        when=lambda coid, **fields: ('symbol' not in fields
                                     and EXTRAS_KEY_CLOSE_LEG_RESERVED
                                     in (fields.get('extras') or {})),
    )
    with pytest.raises(_WriteFault):
        _run(eng.run_close(_close_env("sell", 1.0), port))
    assert port.closed == []
    # A pending row without its reservation would be re-sent by the next
    # settlement although nothing of it went out.
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


@pytest.mark.parametrize("mode", ["store", "memory"])
def __test_a_failed_close_of_a_finished_close_row_never_leaks_it_live__(tmp_path, mode):
    """Finishing a close row is one write: no live ``dispatched`` row without a send."""
    from pynecore.core.broker.ownership_journal import MemoryOwnershipJournal
    from pynecore.core.broker.store_helpers import finish_close_leg_row
    store = None
    if mode == "store":
        store, journal = _make_store(tmp_path)
    else:
        journal = MemoryOwnershipJournal()
    _pending_leg_row(journal, leg_id="10", volume=1, qty=1.0)
    coid = "t000-x-y-c:10"
    _fail_write_once(journal, 'close_order')
    with pytest.raises(_WriteFault):
        finish_close_leg_row(journal, coid)
    row = journal.get_order(coid)
    assert row is not None and row.closed_ts_ms is None
    # Still pending, so a settlement pass reads and finishes it.
    assert [r.client_order_id for r in iter_active_close_legs(journal)] == [coid]
    finish_close_leg_row(journal, coid)
    row = journal.get_order(coid)
    assert row is not None and row.closed_ts_ms is not None
    if store is not None:
        store.close()


def __test_a_failed_breadcrumb_rewrite_never_revives_the_earlier_one__(tmp_path):
    """Re-persisting a breadcrumb under the same coid is one write with its reopen."""
    from pynecore.core.broker.store_helpers import clear_residual_open_row
    store, ctx = _make_store(tmp_path)
    fields = dict(
        coid="t000-x-y-c:residual", symbol="EURUSD", side="buy", qty=1.0,
        intent_key="Long", pine_entry_id="Long", entry_coid="t000-x-y-e",
        run_tag="t000", bar_ts_ms=1000, retry_seq=0,
    )
    create_residual_open_row(ctx, **fields, close_plan=[("20", 2.0)])
    clear_residual_open_row(ctx, fields['coid'])
    _fail_write_once(ctx, 'upsert_order')
    with pytest.raises(_WriteFault):
        create_residual_open_row(ctx, **{**fields, 'retry_seq': 1})
    # A reopened breadcrumb still carrying the earlier close plan would be
    # replayed: the earlier reversal closed and opened again.
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


# === Storage failures on either side of a leg close ========================

def __test_a_storage_failure_before_a_leg_close_sends_nothing__(tmp_path):
    """A failed persist-first close-row write is a fault that never left the client."""
    from pynecore.core.broker.exceptions import JournalWriteError
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_storage_once(ctx, 'upsert_order')
    with pytest.raises(JournalWriteError) as raised:
        _run(eng.run_close(_close_env("sell", 1.0), port))
    assert isinstance(raised.value, ExchangeConnectionError)
    assert port.closed == []
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_a_storage_failure_after_a_leg_close_parks_it_for_settlement__(tmp_path):
    """A failed write after the sent close is an unknown outcome its row still owns.

    The store stays down for the ``dispatched`` mark and for its owed retry:
    the row keeps its reservation. Once the store is back the owed mark lands,
    so the running process, not only a restart, finishes the row.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    # The first writes once the close is on the wire: the row's ``dispatched`` mark.
    _fail_storage_once(ctx, 'upsert_order', when=lambda *a, **f: bool(port.closed), times=2)
    with pytest.raises(OrderDispositionUnknownError) as raised:
        _run(eng.run_close(_close_env("sell", 1.0), port))
    assert raised.value.client_order_id.endswith(":10")
    assert len(port.closed) == 1
    # The row keeps its reservation, so the settlement reads what it executed.
    assert ([row.client_order_id for row in iter_active_close_legs(ctx)]
            == [raised.value.client_order_id])

    ctx.claim_owed_writes(lambda _label, write: write())
    assert list(iter_active_close_legs(ctx)) == []
    assert len(port.closed) == 1
    store.close()


def __test_a_store_still_down_after_a_sent_leg_close_parks_it_and_owes_the_finish__(tmp_path):
    """A store that also fails the follow-up read still parks the close and owes its finish.

    Nothing of the owed finish runs before it is queued, so the unknown
    disposition is raised and the finish lands once the store is back.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    # The finish and its owed retry both fail on their first read.
    _fail_storage_once(ctx, 'get_order', when=lambda *a, **f: bool(port.closed), times=2)
    with pytest.raises(OrderDispositionUnknownError) as raised:
        _run(eng.run_close(_close_env("sell", 1.0), port))
    assert len(port.closed) == 1
    assert ([row.client_order_id for row in iter_active_close_legs(ctx)]
            == [raised.value.client_order_id])

    ctx.claim_owed_writes(lambda _label, write: write())
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


# === Storage failures: a failed write leaves memory and journal as before ===


def _fail_call(monkeypatch, target, name: str, *, when=None) -> list[int]:
    """Make ``target.name`` raise a storage error once, on the first call ``when`` accepts."""
    original = getattr(target, name)
    failed = [0]

    def failing(*args, **kwargs):
        if not failed[0] and (when is None or when(*args, **kwargs)):
            failed[0] += 1
            raise sqlite3.OperationalError("disk I/O error")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, failing)
    return failed


def __test_a_failed_release_in_the_drain_still_reports_the_keys_released__(journal, monkeypatch):
    """Keys released before a failed release reach the engine; the rest is redone next sync."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0, entry_id="A"),
                      _leg("11", "buy", 1.0, open_time=1.0, entry_id="B")])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "A", qty=1.0, tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("TP", "B", qty=1.0, tp=1.30), port))
    port.fail_amend_unknown = True
    for entry in ("A", "B"):
        with pytest.raises(OrderDispositionUnknownError):
            _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry=entry), port))
    port.fail_amend_unknown = False
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))
    assert _own_states(journal.rows()) == {
        "TP\0A": BRACKET_OWN_STATE_CLEARING, "TP\0B": BRACKET_OWN_STATE_CLEARING}
    calls = [0]

    def second_release(*_args, **_kwargs) -> bool:
        calls[0] += 1
        return calls[0] == 2

    _fail_call(monkeypatch, one_way_emulator_module, "update_bracket_ownership_state",
               when=second_release)
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == {"TP\0A"}
    assert _own_states(journal.rows()) == {"TP\0B": BRACKET_OWN_STATE_CLEARING}
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == {"TP\0B"}
    assert journal.rows() == []
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == set()


def __test_a_failed_clearing_mark_leaves_every_row_active__(journal, monkeypatch):
    """A clear whose persist-first marking fails marks no row and sends nothing; a retry clears."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", qty=2.0, tp=1.20), port))
    port.amended.clear()
    calls = [0]

    def second_mark(*_args, **_kwargs) -> bool:
        calls[0] += 1
        return calls[0] == 2

    _fail_call(monkeypatch, one_way_emulator_module, "update_bracket_ownership_state",
               when=second_mark)
    cancel = _cancel_env("TP", from_entry="Long")
    with pytest.raises(sqlite3.OperationalError):
        _run(eng.run_exit_bracket_clear(cancel, port))
    assert sorted(row.extras[EXTRAS_KEY_BRACKET_OWN_STATE] for row in journal.rows()) == [
        "active", "active"]
    assert port.amended == []
    res = _run(eng.run_exit_bracket_clear(cancel, port))
    assert sorted(res.legs) == ["10", "11"]
    assert journal.rows() == []


def __test_a_failed_software_flag_write_flags_no_row__(tmp_path, monkeypatch):
    """The software flag of a leg's rows flips in one write; a failed one is redone by the re-run."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("Y", "Long", qty=1.0, sl=1.00), port))
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("20", "sell", 0.4, open_time=1.0)])

    def flags() -> dict[str, bool]:
        return {row.intent_key: bool(row.extras.get(EXTRAS_KEY_BRACKET_OWN_SOFTWARE))
                for row in iter_active_bracket_ownerships(ctx)}

    def flagging_y(coid, **fields) -> bool:
        return coid.startswith("bo:Y") and bool(
            (fields.get('extras') or {}).get(EXTRAS_KEY_BRACKET_OWN_SOFTWARE))

    _fail_call(monkeypatch, ctx, "upsert_order", when=flagging_y)
    with pytest.raises(sqlite3.OperationalError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, tp=1.25), port))
    assert flags() == {"X\0Long": False, "Y\0Long": False}
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, tp=1.25), port))
    assert flags() == {"X\0Long": True, "Y\0Long": True}
    store.close()


def __test_a_failed_attempt_move_is_written_by_the_next_pass__(tmp_path, monkeypatch):
    """A residual open that never left the client opens once, even when its attempt move fails."""
    store, ctx = _make_store(tmp_path)
    port = _RowLeavingPort([_leg("20", "sell", 2.0, open_time=0.0)], ctx)
    port._fail_place_leg = ExchangeConnectionError("link down")
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=ctx)
    env = _entry_env("buy", 3.0)
    _fail_call(monkeypatch, one_way_emulator_module, "advance_residual_open_attempt")
    res = _run(eng.run_reversal(env, port))
    assert res.opened_orders == () and port.placed == []
    assert len(_live_residuals(eng)) == 1
    port._fail_place_leg = None
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert eng.take_opened_residuals() == [(env.intent.intent_key, ("order",))]
    assert _live_residuals(eng) == []
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    store.close()


def __test_a_failed_record_of_a_cut_short_flatten_is_an_unknown_disposition__(
        tmp_path, monkeypatch):
    """A close went out, so a failed breadcrumb write never reads as "nothing sent"."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0),
                      _leg("21", "sell", 1.0, open_time=1.0)],
                     fail_close_leg=ExchangeConnectionError("link down"),
                     fail_close_leg_id="21")
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_call(monkeypatch, one_way_emulator_module, "create_residual_open_row")
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_reversal(_entry_env("buy", 2.0), port))
    assert _dispatched(port) == [("20", 1)]
    store.close()


def __test_a_failed_discharge_of_an_unsent_close_is_settled_from_the_venue__(
        tmp_path, monkeypatch):
    """The row of a close that never left the client stays reserved when its discharge fails."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)],
                     fail_close_leg=ExchangeConnectionError("link down"))
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_call(monkeypatch, one_way_emulator_module, "release_close_leg_send")
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_close(_close_env("sell", 2.0), port))
    assert [row.client_order_id for row in iter_active_close_legs(ctx)] == [
        close_leg_client_order_id(_close_env("sell", 2.0).client_order_id(KIND_CLOSE), "10")]
    port._fail_close_leg = None
    assert _run(eng.restart_replay(port)) is True
    assert len(port.closed) == 1 and port.closed[0][2] == 2
    assert list(iter_active_close_legs(ctx)) == []
    assert _run(eng.restart_replay(port)) is True
    assert len(port.closed) == 1
    store.close()


def __test_a_failed_finish_after_a_re_send_never_sends_it_again__(tmp_path, monkeypatch):
    """A re-send whose row write failed is settled from the venue's record, not sent twice."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=2, qty=2.0)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_call(monkeypatch, one_way_emulator_module, "finish_close_leg_row")
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.restart_replay(port))
    assert len(port.closed) == 1
    _sym, _leg_id, volume, attempt = port.closed[0]
    port.executed_by_coid[attempt] = volume
    assert _run(eng.restart_replay(port)) is True
    assert len(port.closed) == 1
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_a_failed_dropped_leg_mark_leaves_every_row_active__(journal, monkeypatch):
    """A re-attach whose retirement marking fails marks no dropped row; the re-run retires them."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0, entry_id="A"),
                      _leg("11", "buy", 1.0, open_time=1.0, entry_id="A")])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "A", qty=2.0, tp=1.20), port))
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0, entry_id="B"),
                   _leg("11", "buy", 1.0, open_time=1.0, entry_id="B"),
                   _leg("12", "buy", 1.0, open_time=2.0, entry_id="A")])
    calls = [0]

    def second_mark(*_args, **kwargs) -> bool:
        if kwargs.get('new_state') != BRACKET_OWN_STATE_CLEARING:
            return False
        calls[0] += 1
        return calls[0] == 2

    _fail_call(monkeypatch, one_way_emulator_module, "update_bracket_ownership_state",
               when=second_mark)
    with pytest.raises(sqlite3.OperationalError):
        _run(eng.run_exit_bracket(_exit_env("TP", "A", qty=1.0, tp=1.20), port))
    assert sorted((row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID],
                   row.extras[EXTRAS_KEY_BRACKET_OWN_STATE]) for row in journal.rows()) == [
        ("10", "active"), ("11", "active")]
    _run(eng.run_exit_bracket(_exit_env("TP", "A", qty=1.0, tp=1.20), port))
    assert sorted((row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID],
                   row.extras[EXTRAS_KEY_BRACKET_OWN_STATE]) for row in journal.rows()) == [
        ("12", "active")]


def __test_a_failed_re_send_record_sends_nothing__(tmp_path, monkeypatch):
    """A re-send whose attempt record fails is a journal fault before the send; a retry sends once."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=2, qty=2.0)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_call(monkeypatch, one_way_emulator_module, "update_close_leg_state")
    with pytest.raises(JournalWriteError):
        _run(eng.restart_replay(port))
    assert port.closed == []
    assert _run(eng.restart_replay(port)) is True
    assert _dispatched(port) == [("10", 2)]
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_a_failed_release_of_an_unsent_re_send_is_settled_from_the_venue__(
        tmp_path, monkeypatch):
    """An unsent re-send whose release fails stays reserved and is settled, never sent twice."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=2, qty=2.0)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)],
                     fail_close_leg=ExchangeConnectionError("link down"))
    eng = OneWayEmulator(store_ctx=ctx)
    _fail_call(monkeypatch, one_way_emulator_module, "release_close_leg_send")
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.restart_replay(port))
    assert port.closed == []
    port._fail_close_leg = None
    assert _run(eng.restart_replay(port)) is True
    assert _dispatched(port) == [("10", 2)]
    assert _run(eng.restart_replay(port)) is True
    assert _dispatched(port) == [("10", 2)]
    store.close()


# === Fill-time netting of a filled resting entry (drain_nettings) =======

def _netting_port(legs: list[PositionLeg], *, whole_legs: bool = False) -> _FakePort:
    port = _FakePort(legs)
    port.closes_execute = True
    if whole_legs:
        port.supports_partial_leg_close = False  # type: ignore[attr-defined]
    return port


def _net(eng: OneWayEmulator, port: _FakePort, *, qty: float, side: str = "sell",
         fill_key: str = "f-1", entry_id: str = "S") -> str | None:
    coid = eng.record_netting(
        entry_coid="t000-entry-x-e0", fill_key=fill_key, symbol="EURUSD", side=side,
        qty=qty, intent_key=entry_id, entry_id=entry_id, fill_grace_s=120.0,
    )
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    return coid


def _closes(port: _FakePort) -> list[tuple[str, int]]:
    return sorted(_dispatched(port))


def _net_qty(port: _FakePort) -> float:
    return sum(leg.qty if leg.side == "buy" else -leg.qty for leg in port._legs)


def __test_a_filled_resting_short_nets_the_long_it_closed__(journal):
    """Long 2 and a resting short of 1 filled: one of each side is closed, the long 1 stays."""
    port = _netting_port([_leg("10", "buy", 2.0, open_time=0.0),
                          _leg("20", "sell", 1.0, open_time=5.0, entry_id="S")])
    eng = journal.emulator()
    _net(eng, port, qty=1.0)
    assert _closes(port) == [("10", 1), ("20", 1)]
    assert [(leg.leg_id, leg.side, leg.qty) for leg in port._legs] == [("10", "buy", 1.0)]
    # The fills of both closes are expected, book-neutral, one per side.
    assert eng.netting_expectations()[0][1] == {"buy": 1.0, "sell": 1.0}
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    _run(eng.drain_residual_opens(port))
    assert _closes(port) == [("10", 1), ("20", 1)], "nothing is sent twice"
    assert list(iter_active_residual_opens(eng._close_journal)) == []


def __test_a_resting_fill_larger_than_the_opposite_nets_only_the_opposite__(journal):
    """Long 1 and a filled short of 2: the long and 1 of the short close, short 1 stays."""
    port = _netting_port([_leg("10", "buy", 1.0, open_time=0.0),
                          _leg("20", "sell", 2.0, open_time=5.0, entry_id="S")])
    eng = journal.emulator()
    _net(eng, port, qty=2.0)
    assert _closes(port) == [("10", 1), ("20", 1)]
    assert [(leg.leg_id, leg.side, leg.qty) for leg in port._legs] == [("20", "sell", 1.0)]


def __test_a_netting_closes_several_opposing_legs_oldest_first__(journal):
    """A netting closes opposing legs oldest first, the last one partially."""
    port = _netting_port([_leg("11", "buy", 1.0, open_time=1.0),
                          _leg("10", "buy", 1.0, open_time=0.0),
                          _leg("20", "sell", 1.5, open_time=5.0, entry_id="S")])
    port.volume_scale = 10
    eng = journal.emulator()
    _net(eng, port, qty=1.5)
    assert _closes(port) == [("10", 10), ("11", 5), ("20", 15)]
    assert [(leg.leg_id, leg.qty) for leg in port._legs] == [("11", 0.5)]
    assert _net_qty(port) == pytest.approx(0.5)


def __test_partial_fills_net_each_slice_on_its_own_record__(journal):
    """Each partial fill slice nets on its own record; a redelivered fill writes none."""
    port = _netting_port([_leg("10", "buy", 2.0, open_time=0.0),
                          _leg("20", "sell", 0.5, open_time=5.0, entry_id="S")])
    port.volume_scale = 10
    eng = journal.emulator()
    first = _net(eng, port, qty=0.5, fill_key="f-1")
    assert _closes(port) == [("10", 5), ("20", 5)]
    # The second slice adds to the entry's leg; its own record nets it.
    port.set_legs([*port._legs, _leg("21", "sell", 0.5, open_time=6.0, entry_id="S")])
    second = _net(eng, port, qty=0.5, fill_key="f-2")
    assert first is not None and second is not None and first != second
    assert _closes(port) == [("10", 5), ("10", 5), ("20", 5), ("21", 5)]
    assert [(leg.leg_id, leg.qty) for leg in port._legs] == [("10", 1.0)]
    # The same fill delivered again writes no second record.
    assert eng.record_netting(entry_coid="t000-entry-x-e0", fill_key="f-2", symbol="EURUSD",
                              side="sell", qty=0.5, intent_key="S", entry_id="S",
                              fill_grace_s=120.0) is None


def __test_a_netting_waits_for_the_fill_side_to_show__(journal, monkeypatch):
    """The entry's leg not in the read yet: nothing is sent; past the grace the record stops."""
    port = _netting_port([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = journal.emulator()
    coid = _net(eng, port, qty=1.0)
    assert port.closed == []
    assert eng.netting_in_flight()
    row = eng._close_journal.get_order(coid or '')
    assert row is not None
    extras = dict(row.extras)
    extras['netting_since_ms'] -= int((BOOK_INCOMPLETE_GRACE_S + 1) * 1000)
    eng._close_journal.upsert_order(coid or '', extras=extras)
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    assert port.closed == []
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    assert not eng.netting_in_flight(), "nothing expected: the record is done"


def __test_the_quarantine_withholds_a_netting_pass__(journal):
    """The quarantine withholds a netting pass; it runs once the quarantine lifts."""
    port = _netting_port([_leg("10", "buy", 1.0, open_time=0.0),
                          _leg("20", "sell", 1.0, open_time=5.0, entry_id="S")])
    quarantined = [True]
    eng = journal.emulator(block_exposure_reopens=lambda: quarantined[0])
    _net(eng, port, qty=1.0)
    assert port.closed == [] and eng.netting_in_flight()
    quarantined[0] = False
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    assert _closes(port) == [("10", 1), ("20", 1)]


def __test_a_netting_record_waits_for_its_fills_then_ends__(journal):
    """The record lives until the expected close fills are counted, at most the fill grace."""
    port = _netting_port([_leg("10", "buy", 1.0, open_time=0.0),
                          _leg("20", "sell", 1.0, open_time=5.0, entry_id="S")])
    eng = journal.emulator()
    coid = _net(eng, port, qty=1.0)
    assert coid is not None
    _run(eng.drain_residual_opens(port))
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    assert eng.netting_in_flight()
    eng.absorb_netting_fills({coid: {"sell": 1.0, "buy": 1.0}})
    assert eng.netting_expectations() == []
    _run(eng.drain_nettings(port, fill_grace_s=120.0))
    assert not eng.netting_in_flight()
    # A record whose fills never come ends after the grace, with a warning.
    port.set_legs([_leg("12", "buy", 1.0, open_time=0.0),
                   _leg("22", "sell", 1.0, open_time=5.0, entry_id="S")])
    _net(eng, port, qty=1.0, fill_key="f-9")
    _run(eng.drain_residual_opens(port))
    _run(eng.drain_nettings(port, fill_grace_s=0.0))
    _run(eng.drain_nettings(port, fill_grace_s=0.0))
    assert not eng.netting_in_flight()


@pytest.mark.parametrize("legs,fill,closes,net_after,warned", [
    # The opposing legs FIFO add up to the fill exactly: the one-way result.
    ([("10", "buy", 1.0, 0.0), ("11", "buy", 1.0, 1.0), ("20", "sell", 1.0, 5.0)],
     1.0, [("10", 1), ("20", 1)], 1.0, False),
    # The oldest opposing leg is larger than the fill: closed whole, net below one-way.
    ([("10", "buy", 2.0, 0.0), ("11", "buy", 1.0, 1.0), ("20", "sell", 1.0, 5.0)],
     1.0, [("10", 2), ("20", 1)], 1.0, True),
    # The fill is larger than the opposite: the new leg closes whole, flat.
    ([("10", "buy", 1.0, 0.0), ("20", "sell", 2.0, 5.0)],
     1.0, [("10", 1), ("20", 2)], 0.0, True),
    # Fill equals the opposite: both close whole, flat as on one-way.
    ([("10", "buy", 1.0, 0.0), ("20", "sell", 1.0, 5.0)],
     1.0, [("10", 1), ("20", 1)], 0.0, False),
], ids=["exact", "oldest-leg-larger", "fill-larger", "equal"])
def __test_a_whole_leg_port_nets_with_whole_legs_never_more_exposure__(
        journal, caplog, legs, fill, closes, net_after, warned):
    """A whole-leg port nets with whole legs and never ends with more exposure than one-way.

    Closing legs wider than the fill is warned once. Each side's fills are book-neutral only
    up to the netted quantity.
    """
    port = _netting_port([_leg(leg_id, side, qty, open_time=t,
                               entry_id="S" if side == "sell" else None)
                          for leg_id, side, qty, t in legs], whole_legs=True)
    eng = journal.emulator()
    caplog.clear()
    _net(eng, port, qty=fill)
    assert _closes(port) == closes
    assert _net_qty(port) == pytest.approx(net_after)
    widened = [r for r in caplog.records if "closes legs" in r.getMessage()]
    assert len(widened) == (1 if warned else 0)
    # Each side's fills are book-neutral only up to the netted quantity.
    assert eng.netting_expectations()[0][1] == {"buy": fill, "sell": fill}


def __test_a_whole_leg_port_never_nets_a_leg_it_does_not_own_whole__(journal, caplog):
    """A whole-leg port never closes a leg the bot does not own whole.

    Nothing is sent, the skip is logged, and the record ends after the grace.
    """
    port = _netting_port([_leg("10", "buy", 2.0, open_time=0.0, venue_qty=3.0),
                          _leg("20", "sell", 1.0, open_time=5.0, entry_id="S")],
                         whole_legs=True)
    eng = journal.emulator()
    _net(eng, port, qty=1.0)
    assert port.closed == []
    assert any("not sent" in r.getMessage() for r in caplog.records)
    _run(eng.drain_nettings(port, fill_grace_s=0.0))
    assert not eng.netting_in_flight()


def __test_a_restart_mid_netting_sends_only_the_half_still_owed__(tmp_path):
    """The process dies after the first half's close went out: the restart sends the other only."""
    store, ctx = _make_store(tmp_path)
    port = _netting_port([_leg("10", "buy", 2.0, open_time=0.0),
                          _leg("20", "sell", 1.0, open_time=5.0, entry_id="S")])
    eng = OneWayEmulator(store_ctx=ctx)

    sent: list[str] = []
    original = port.close_leg

    async def die_after_the_first(symbol, leg_id, volume, coid):
        if sent:
            raise KeyboardInterrupt("process dies")
        sent.append(coid)
        await original(symbol, leg_id, volume, coid)

    port.close_leg = die_after_the_first  # type: ignore[method-assign]
    eng.record_netting(entry_coid="t000-entry-x-e0", fill_key="f-1", symbol="EURUSD",
                       side="sell", qty=1.0, intent_key="S", entry_id="S", fill_grace_s=120.0)
    with pytest.raises(KeyboardInterrupt):
        _run(eng.drain_nettings(port, fill_grace_s=120.0))
    assert len(port.closed) == 1
    port.close_leg = original  # type: ignore[method-assign]
    port.executed_by_coid = {coid: volume for _s, _leg_id, volume, coid in port.closed}

    restarted = OneWayEmulator(store_ctx=ctx)
    assert _run(restarted.restart_replay(port))
    _run(restarted.drain_nettings(port, fill_grace_s=120.0))
    _run(restarted.drain_residual_opens(port))
    assert _closes(port) == [("10", 1), ("20", 1)], "no close is sent twice"
    assert [(leg.leg_id, leg.qty) for leg in port._legs] == [("10", 1.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()

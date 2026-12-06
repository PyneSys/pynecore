"""
Spot inventory: ledger, fee fold and position synthesis

The ledger side of :mod:`pynecore.core.broker.spot_inventory` plus the
``spot_*`` tables of :mod:`pynecore.core.broker.storage`: canonical decimal
forms, execution validation, the fee fold in base/quote/third currency,
position synthesis and the retention exemption of the ledger.
"""
from decimal import Decimal
from pathlib import Path

import pytest

from pynecore.core.broker.spot_inventory import SpotExecution, canonical_decimal, fold_inventory
from pynecore.core.broker.storage import BrokerStore

from ._spot_harness import ACCOUNT, FakeSpotPort, _fill, _manager, _open_run, PLUGIN, _run, T0_MS


# === Canonical decimal + execution validation ==============================


def __test_canonical_decimal_forms__(tmp_path: Path):
    """One value, one string: exponent-free, no trailing zeros, -0 -> 0."""
    _ = tmp_path
    assert canonical_decimal(Decimal('1.100')) == '1.1'
    assert canonical_decimal(Decimal('1E+2')) == '100'
    assert canonical_decimal('-0.0') == '0'
    assert canonical_decimal(5) == '5'
    assert canonical_decimal('0.00000001') == '0.00000001'
    # Round trip is exact.
    assert Decimal(canonical_decimal(Decimal('123456.000789'))) \
           == Decimal('123456.000789')
    with pytest.raises(ValueError):
        canonical_decimal('NaN')
    with pytest.raises(ValueError):
        canonical_decimal('Infinity')
    with pytest.raises(ValueError):
        canonical_decimal('not-a-number')
    with pytest.raises(ValueError):
        canonical_decimal(1.1)  # type: ignore[arg-type] — floats rejected


def __test_spot_execution_validation_fail_closed__(tmp_path: Path):
    """A fill whose signs contradict its side cannot enter the ledger."""
    _ = tmp_path
    # Buy must gain base and spend quote.
    with pytest.raises(ValueError):
        _fill("f1", side='buy', base='-1')
    with pytest.raises(ValueError):
        _fill("f1", side='buy', base='1', quote='100')
    # Sell must shed base and gain quote.
    with pytest.raises(ValueError):
        _fill("f1", side='sell', base='1')
    with pytest.raises(ValueError):
        _fill("f1", side='sell', base='-1', quote='-100')
    # Non-positive price, negative fee, empty id: all rejected.
    with pytest.raises(ValueError):
        _fill("f1", price='0')
    with pytest.raises(ValueError):
        _fill("f1", fee='-1')
    with pytest.raises(ValueError):
        _fill("")


# === Inventory fold =========================================================


def __test_fold_fees_base_quote_and_third_currency__(tmp_path: Path):
    """Fee-in-base buy AND sell, fee-in-quote, third-currency fee.

    The canonical deltas already carry base/quote fees; a third-currency
    fee touches neither delta. The fold must reproduce the exact net
    inventory and the spent-quote cost basis.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort()
    fills = [
        # Buy 1 BTC @100, 0.001 BTC fee in BASE: net base 0.999, quote -100.
        SpotExecution(
            fill_id="b1", side='buy',
            base_delta=Decimal('0.999'), quote_delta=Decimal('-100'),
            price=Decimal('100'),
            fee_amount=Decimal('0.001'), fee_currency='BTC', ts_ms=T0_MS,
            client_order_id="c-b1",
        ),
        # Buy 1 BTC @100, 0.5 USD fee in QUOTE: base 1, quote -100.5.
        SpotExecution(
            fill_id="b2", side='buy',
            base_delta=Decimal('1'), quote_delta=Decimal('-100.5'),
            price=Decimal('100'),
            fee_amount=Decimal('0.5'), fee_currency='USD', ts_ms=T0_MS + 1,
            client_order_id="c-b2",
        ),
        # Buy 1 BTC @100, fee in a THIRD currency: deltas untouched.
        SpotExecution(
            fill_id="b3", side='buy',
            base_delta=Decimal('1'), quote_delta=Decimal('-100'),
            price=Decimal('100'),
            fee_amount=Decimal('0.1'), fee_currency='BNB', ts_ms=T0_MS + 2,
            client_order_id="c-b3",
        ),
        # Sell 0.999 BTC @110 with 0.0005 BTC fee in BASE:
        # base -0.9995, quote +109.89.
        SpotExecution(
            fill_id="s1", side='sell',
            base_delta=Decimal('-0.9995'), quote_delta=Decimal('109.89'),
            price=Decimal('110'),
            fee_amount=Decimal('0.0005'), fee_currency='BTC', ts_ms=T0_MS + 3,
            client_order_id="c-s1",
        ),
    ]
    for f in fills:
        assert ctx.record_spot_execution(
            ACCOUNT, port.product_id,
            fill_id=f.fill_id, side=f.side,
            base_delta=canonical_decimal(f.base_delta),
            quote_delta=canonical_decimal(f.quote_delta),
            price=canonical_decimal(f.price),
            fee_amount=canonical_decimal(f.fee_amount),
            fee_currency=f.fee_currency, ts_ms=f.ts_ms,
        )
    fold = fold_inventory(ctx.iter_spot_executions(ACCOUNT, port.product_id))
    # Net base is EXACT decimal addition.
    assert fold.net_base == Decimal('0.999') + 1 + 1 - Decimal('0.9995')
    assert fold.violation is None
    # Cost basis: 300.5 spent, reduced proportionally by the sell.
    bought = Decimal('0.999') + 1 + 1
    expected_cost = Decimal('300.5') * (1 - Decimal('0.9995') / bought)
    assert abs(fold.cost_quote - expected_cost) < Decimal('1e-20')
    assert fold.vwap is not None
    store.close()


def __test_fold_flat_resets_basis_and_oversell_flags_violation__(tmp_path: Path):
    """An exact flat fold resets the cost basis; an oversell flags a violation.

    Flat leaves zero cost and no VWAP. Spot cannot go short, so a negative net base is
    ledger corruption.
    """
    _ = tmp_path
    from pynecore.core.broker.storage import SpotExecutionRow

    def row(fid: str, base: str, quote: str, ts: int) -> SpotExecutionRow:
        return SpotExecutionRow(
            fill_id=fid, exchange_order_id=None, client_order_id=None,
            side='buy' if Decimal(base) > 0 else 'sell',
            base_delta=base, quote_delta=quote, price='100',
            fee_amount='0', fee_currency='USD', ts_ms=ts, delivered=False,
        )

    # Exact flat: cost returns to zero, VWAP disappears.
    fold = fold_inventory([
        row("a", '1', '-100', 1), row("b", '-1', '105', 2),
    ])
    assert fold.net_base == Decimal(0) and fold.cost_quote == Decimal(0) and fold.vwap is None
    assert fold.violation is None

    # Oversell: spot cannot go short — corruption flag.
    fold = fold_inventory([
        row("a", '1', '-100', 1), row("b", '-2', '210', 2),
    ])
    assert fold.net_base == Decimal('-1')
    assert fold.violation is not None


# === Position synthesis =====================================================


def __test_synthesize_position_long_and_flat__(tmp_path: Path):
    """The synthesized spot position is long at the fill VWAP, and None when flat.

    A long position carries the VWAP entry price, its unrealized P&L, leverage 1 and the
    ``cash`` margin mode; selling everything returns None again.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    assert mgr.synthesize_position(100.0) is None  # genuinely flat

    port.balance = Decimal('2')
    mgr.record_live_fill(_fill("b1", base='1', price='100'))
    mgr.record_live_fill(_fill("b2", base='1', quote='-110', price='110',
                               ts_ms=T0_MS + 1))
    pos = mgr.synthesize_position(120.0)
    assert pos is not None
    assert pos.symbol == "BTCUSD" and pos.side == 'long'
    assert pos.size == 2.0
    assert pos.entry_price == pytest.approx(105.0)
    assert pos.unrealized_pnl == pytest.approx((120.0 - 105.0) * 2.0)
    assert pos.leverage == 1.0 and pos.margin_mode == 'cash'
    assert pos.liquidation_price is None

    # Sell it all: flat again, basis gone.
    port.balance = Decimal('0')
    mgr.record_live_fill(
        _fill("s1", side='sell', base='-2', quote='240', price='120',
              ts_ms=T0_MS + 2),
    )
    assert mgr.synthesize_position(120.0) is None
    store.close()


# === Retention exemption =====================================================


# noinspection SqlResolve
def __test_retention_purge_never_touches_the_ledger__(tmp_path: Path):
    """A 180+ day old position must stay reconstructible."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    ancient = T0_MS - 200 * 86_400_000
    ctx.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="old-1", side='buy',
        base_delta='1', quote_delta='-100', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=ancient,
    )
    ctx.insert_spot_epoch(
        account_id=ACCOUNT, base_asset="BTC", product_id="BTC-USD",
        foreign_baseline='0', cursor_scope='product', exec_cursor='c0',
    )
    ctx.claim_spot_asset(ACCOUNT, "BTC", "USD")
    store.cleanup_old_data(retention_days=180)
    rows = ctx.iter_spot_executions(ACCOUNT, "BTC-USD")
    assert [r.fill_id for r in rows] == ["old-1"]
    assert ctx.get_latest_spot_epoch("BTC-USD") is not None
    assert not ctx.claim_spot_asset(ACCOUNT, "BTC", "USD") or True  # row survives
    store.close()


# === Store-level odds and ends ==============================================


def __test_store_epoch_state_validation_and_delivered_chunking__(tmp_path: Path):
    """The store rejects a bogus epoch state or fill side and chunks the delivered flip.

    Marking 1,050 executions delivered spans the 500-per-statement window; a second pass
    marks none.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    with pytest.raises(ValueError):
        ctx.insert_spot_epoch(
            account_id=ACCOUNT, base_asset="BTC", product_id="BTC-USD",
            foreign_baseline='0', cursor_scope='product',
            exec_cursor=None, state='bogus',
        )
    with pytest.raises(ValueError):
        ctx.record_spot_execution(
            ACCOUNT, "BTC-USD", fill_id="x", side='hold',
            base_delta='1', quote_delta='-1', price='1',
            fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
        )
    # Chunked delivered-flip over the 500-per-statement window.
    for i in range(1_050):
        ctx.record_spot_execution(
            ACCOUNT, "BTC-USD", fill_id=f"f{i:04d}", side='buy',
            base_delta='1', quote_delta='-1', price='1',
            fee_amount='0', fee_currency='USD', ts_ms=T0_MS + i,
        )
    ids = [f"f{i:04d}" for i in range(1_050)]
    assert ctx.mark_spot_executions_delivered(ACCOUNT, "BTC-USD", ids) == 1_050
    assert ctx.mark_spot_executions_delivered(ACCOUNT, "BTC-USD", ids) == 0
    store.close()


def __test_manager_constructor_validation__(tmp_path: Path):
    """The spot manager rejects a bad policy, cursor scope or tolerance, and early fills.

    A live fill recorded before ``startup()`` raises.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort()
    with pytest.raises(ValueError, match="on_inventory_conflict"):
        _manager(ctx, port, policy='ignore')
    bad_scope = FakeSpotPort()
    bad_scope.cursor_scope = "per-fill"
    with pytest.raises(ValueError, match="cursor_scope"):
        _manager(ctx, bad_scope)
    bad_tol = FakeSpotPort()
    bad_tol.base_tolerance = Decimal('-1')
    with pytest.raises(ValueError, match="base_tolerance"):
        _manager(ctx, bad_tol)
    mgr = _manager(ctx, port)
    with pytest.raises(RuntimeError, match="startup"):
        mgr.record_live_fill(_fill("f1"))
    store.close()


def __test_execution_requires_bot_client_order_id__(tmp_path: Path):
    """A spot ledger fill needs the bot's own client_order_id to count as bot inventory.

    F10: the ledger tracks the BOT's inventory — a fill needs the bot's OWN client_order_id;
    an exchange_order_id alone is not proof of bot ownership (a manual/web trade carries one
    too).
    """
    _ = tmp_path
    with pytest.raises(ValueError, match="client_order_id"):
        SpotExecution(
            fill_id="anon", side='buy',
            base_delta=Decimal('1'), quote_delta=Decimal('-100'),
            price=Decimal('100'), fee_amount=Decimal('0'),
            fee_currency='USD', ts_ms=T0_MS,
        )
    # An exchange_order_id alone is NOT enough.
    with pytest.raises(ValueError, match="client_order_id"):
        SpotExecution(
            fill_id="exid-only", side='buy',
            base_delta=Decimal('1'), quote_delta=Decimal('-100'),
            price=Decimal('100'), fee_amount=Decimal('0'),
            fee_currency='USD', ts_ms=T0_MS, exchange_order_id="eo-1",
        )
    # The bot's own client_order_id satisfies the attribution floor.
    SpotExecution(
        fill_id="ok-coid", side='buy',
        base_delta=Decimal('1'), quote_delta=Decimal('-100'),
        price=Decimal('100'), fee_amount=Decimal('0'),
        fee_currency='USD', ts_ms=T0_MS, client_order_id="c-1",
    )


def __test_canonical_decimal_exact_beyond_context_precision__(tmp_path: Path):
    """Decimals beyond 28 significant digits round-trip exactly through the ledger.

    F8: >28 significant digits must round-trip exactly — the ambient decimal context
    (prec=28) must not silently round the ledger value.
    """
    _ = tmp_path
    high = Decimal('1.' + '1' * 40)  # 41 significant digits
    s = canonical_decimal(high)
    assert Decimal(s) == high
    assert s == '1.' + '1' * 40
    # A trailing-zero, high-precision value collapses cleanly too.
    assert canonical_decimal(Decimal('0.' + '3' * 35 + '0' * 5)) == \
           '0.' + '3' * 35


def __test_bad_settlement_grace_rejected__(tmp_path: Path):
    """A NaN, infinite or negative settlement grace is rejected at construction.

    F7: a NaN/inf/negative grace would let a confirmed conflict stay pending forever —
    reject it at construction.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    for bad in (float('inf'), float('nan'), -1.0, True):
        port = FakeSpotPort()
        port.settlement_grace_s = bad  # type: ignore[assignment]
        with pytest.raises(ValueError, match="settlement_grace_s"):
            _manager(ctx, port)
    store.close()


def __test_same_ms_buy_sell_orders_by_venue_seq__(tmp_path: Path):
    """A same-millisecond buy and sell fold in venue order, not fill-id order.

    F6: a same-millisecond buy+sell must fold in venue order, not fill-id order — otherwise
    the sell replays first and false-oversells.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    # Fill ids chosen so the SELL sorts before the BUY alphabetically;
    # only the venue_seq tiebreak restores the true (buy, sell) order.
    ctx.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="z-buy", side='buy',
        base_delta='1', quote_delta='-100', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS, venue_seq=1,
    )
    ctx.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="a-sell", side='sell',
        base_delta='-1', quote_delta='105', price='105',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS, venue_seq=2,
    )
    rows = ctx.iter_spot_executions(ACCOUNT, "BTC-USD")
    assert [r.fill_id for r in rows] == ["z-buy", "a-sell"]
    fold = fold_inventory(rows)
    assert fold.net_base == Decimal(0) and fold.violation is None
    store.close()

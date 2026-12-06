"""
Tests for the WS3 broker-exception taxonomy additions.

Covers:
- ``AuthenticationError`` construction and reason echo.
- ``InsufficientMarginError`` as a typed ``ExchangeOrderRejectedError``.
- ``AuthenticationFailedEvent`` dataclass.
"""
from __future__ import annotations

from pynecore.core.broker.exceptions import (
    AuthenticationError,
    BracketAttachAfterFillRejectedError,
    BrokerError,
    ExchangeOrderRejectedError,
    InsufficientMarginError,
)
from pynecore.core.broker.models import (
    AuthenticationFailedEvent,
    BrokerEvent,
    ExchangeOrder,
    OrderStatus,
    OrderType,
)


# === AuthenticationError ===

def __test_authentication_error_is_broker_error__():
    """``AuthenticationError`` is a subclass of ``BrokerError``."""
    exc = AuthenticationError("Invalid API key")
    assert isinstance(exc, BrokerError)


def __test_authentication_error_reason_defaults_to_message__():
    """``AuthenticationError.reason`` defaults to the message when none is given."""
    exc = AuthenticationError("API key revoked")
    assert exc.reason == "API key revoked"


def __test_authentication_error_reason_can_be_distinct__():
    """An explicit ``reason`` differs from the message yet appears in ``str(exc)``."""
    exc = AuthenticationError(
        "Broker authentication failed at startup — cannot begin trading: bad key",
        reason="bad key",
    )
    assert exc.reason == "bad key"
    assert "bad key" in str(exc)


# === InsufficientMarginError ===

def __test_insufficient_margin_is_rejected_error__():
    """``InsufficientMarginError`` is a rejected-order error carrying its ``order``."""
    order = ExchangeOrder(
        id="1", symbol="BTCUSDT", side="buy", order_type=OrderType.MARKET,
        qty=10.0, filled_qty=0.0, remaining_qty=10.0,
        price=None, stop_price=None, average_fill_price=None,
        status=OrderStatus.REJECTED, timestamp=0.0, fee=0.0, fee_currency="",
    )
    exc = InsufficientMarginError("Not enough margin", order=order)
    assert isinstance(exc, ExchangeOrderRejectedError)
    assert isinstance(exc, BrokerError)
    assert exc.order is order


# === BracketAttachAfterFillRejectedError ===


def __test_bracket_attach_after_fill_rejected_carries_position_context__():
    """A typed rejected-order error whose position-context fields survive construction.

    It subclasses ``ExchangeOrderRejectedError``, and the sync engine reads
    these fields to build the defensive CloseIntent — they must survive
    construction unchanged."""
    exc = BracketAttachAfterFillRejectedError(
        "rejected",
        position_deal_id='deal-99', position_coid='coid-99',
        symbol='BTCUSDT', position_side='sell', qty=2.5,
        from_entry='Short',
    )
    assert isinstance(exc, ExchangeOrderRejectedError)
    assert isinstance(exc, BrokerError)
    assert exc.position_deal_id == 'deal-99'
    assert exc.position_coid == 'coid-99'
    assert exc.symbol == 'BTCUSDT'
    assert exc.position_side == 'sell'
    assert exc.qty == 2.5
    assert exc.from_entry == 'Short'


def __test_bracket_attach_after_fill_rejected_optional_diagnostic_fields__():
    """Optional fields carry through when set, else default to None.

    Plugins may surface filled qty + error code/message + exit id for
    operator diagnostics. ``from_entry`` is informational — recovery
    dispatches do not require it (CloseIntent has no from_entry field). The
    cross-broker recovery key is ``position_coid``; ``position_deal_id`` is
    plugin-specific (Capital.com deal id, IB permId, Bybit orderId) and may
    not exist for every plugin. All optional, default to None."""
    exc = BracketAttachAfterFillRejectedError(
        "rejected",
        position_coid='coid-1', symbol='EURUSD',
        position_side='buy', qty=2.0,
        exit_id='TP', filled_qty=1.5,
        error_code='E_LIMIT', error_message='price too far',
    )
    assert exc.exit_id == 'TP'
    assert exc.filled_qty == 1.5
    assert exc.error_code == 'E_LIMIT'
    assert exc.error_message == 'price too far'

    bare = BracketAttachAfterFillRejectedError(
        "rejected",
        position_coid='coid-1', symbol='EURUSD',
        position_side='buy', qty=1.0,
    )
    assert bare.exit_id is None
    assert bare.filled_qty is None
    assert bare.error_code is None
    assert bare.error_message is None
    assert bare.from_entry is None
    assert bare.position_deal_id is None


# === BracketAttachRejectContext ===

def __test_bracket_attach_reject_context_from_exit_intent__():
    """For an ExitIntent the entry id falls back to ``intent.from_entry``.

    The fallback applies when the exception omits the entry id.
    """
    from pynecore.core.broker.models import BracketAttachRejectContext, ExitIntent
    err = BracketAttachAfterFillRejectedError(
        "rejected",
        position_coid='coid-99', symbol='BTCUSDT',
        position_side='sell', qty=2.5,
    )
    intent = ExitIntent(
        pine_id='TP', from_entry='Short',
        symbol='BTCUSDT', side='buy', qty=2.5, tp_price=99.0,
    )
    ctx = BracketAttachRejectContext.from_exception(err, intent)
    assert ctx.intent_key == intent.intent_key
    assert ctx.from_entry == 'Short'
    assert ctx.position_coid == 'coid-99'
    assert ctx.position_deal_id is None
    assert ctx.exit_id is None


def __test_bracket_attach_reject_context_from_entry_intent__():
    """For an EntryIntent the entry id falls back to ``intent.pine_id``.

    The fallback applies when the exception omits the entry id.
    """
    from pynecore.core.broker.models import (
        BracketAttachRejectContext, EntryIntent, OrderType,
    )
    err = BracketAttachAfterFillRejectedError(
        "rejected",
        position_coid='coid-1', symbol='EURUSD',
        position_side='buy', qty=1.0,
    )
    intent = EntryIntent(
        pine_id='Long', symbol='EURUSD', side='buy', qty=1.0,
        order_type=OrderType.MARKET,
    )
    ctx = BracketAttachRejectContext.from_exception(err, intent)
    assert ctx.from_entry == 'Long'


def __test_bracket_attach_reject_context_exception_from_entry_wins__():
    """Exception-supplied ``from_entry`` overrides the intent fallback.

    When the exception supplies ``from_entry`` it overrides the
    intent fallback (plugin knows best, e.g. partial-fill remainder)."""
    from pynecore.core.broker.models import BracketAttachRejectContext, ExitIntent
    err = BracketAttachAfterFillRejectedError(
        "rejected",
        position_coid='coid-1', symbol='EURUSD',
        position_side='buy', qty=1.0,
        from_entry='ExplicitParent',
    )
    intent = ExitIntent(
        pine_id='TP', from_entry='IntentFallback',
        symbol='EURUSD', side='sell', qty=1.0, tp_price=1.1,
    )
    ctx = BracketAttachRejectContext.from_exception(err, intent)
    assert ctx.from_entry == 'ExplicitParent'


def __test_bracket_attach_reject_context_carries_optional_diagnostics__():
    """Optional diagnostic fields set on the exception show up on the context.

    Optional fields pass through ``getattr(..., None)`` — when set on
    the exception they show up on the context."""
    from pynecore.core.broker.models import BracketAttachRejectContext, ExitIntent
    err = BracketAttachAfterFillRejectedError(
        "rejected",
        position_coid='coid-1', symbol='EURUSD',
        position_side='buy', qty=2.0,
        exit_id='TP', filled_qty=1.5,
        error_code='E_LIMIT', error_message='price too far',
    )
    intent = ExitIntent(
        pine_id='TP', from_entry='Long',
        symbol='EURUSD', side='sell', qty=2.0, tp_price=1.1,
    )
    ctx = BracketAttachRejectContext.from_exception(err, intent)
    assert ctx.exit_id == 'TP'
    assert ctx.filled_qty == 1.5
    assert ctx.error_code == 'E_LIMIT'
    assert ctx.error_message == 'price too far'


# === BracketAttachRejectContext (de)serialize ===

def __test_bracket_attach_reject_context_roundtrip__():
    """Full field set round-trips losslessly through to_dict/from_dict.

    Full field set round-trips losslessly through to_dict/from_dict —
    the path used by BrokerStore extras serialization."""
    from pynecore.core.broker.models import BracketAttachRejectContext
    import json
    ctx = BracketAttachRejectContext(
        intent_key='TP\x00Long',
        position_coid='coid-1',
        position_side='buy',
        qty=1.0,
        symbol='EURUSD',
        position_deal_id='deal-1',
        from_entry='Long',
        exit_id='TP',
        filled_qty=0.5,
        error_code='E1',
        error_message='msg',
    )
    payload = ctx.to_dict()
    # Must be JSON-serializable.
    rehydrated = BracketAttachRejectContext.from_dict(json.loads(json.dumps(payload)))
    assert rehydrated == ctx


def __test_bracket_attach_reject_context_from_dict_rejects_missing_required__():
    """from_dict raises ValueError when a required field is missing.

    Required-field absence raises ValueError so the engine can
    log+skip instead of crashing."""
    from pynecore.core.broker.models import BracketAttachRejectContext
    import pytest as _pytest
    with _pytest.raises(ValueError):
        BracketAttachRejectContext.from_dict({
            'intent_key': 'x', 'position_coid': 'y',
            # missing position_side, qty, symbol
        })


def __test_bracket_attach_reject_context_from_dict_rejects_wrong_type__():
    """Type mismatch on a required field raises ValueError."""
    from pynecore.core.broker.models import BracketAttachRejectContext
    import pytest as _pytest
    with _pytest.raises(ValueError):
        BracketAttachRejectContext.from_dict({
            'intent_key': 'x', 'position_coid': 'y',
            'position_side': 123,  # wrong type
            'qty': 1.0, 'symbol': 'EURUSD',
        })


def __test_bracket_attach_reject_context_from_dict_rejects_non_dict__():
    """``from_dict`` raises ValueError when given a non-dict payload."""
    from pynecore.core.broker.models import BracketAttachRejectContext
    import pytest as _pytest
    with _pytest.raises(ValueError):
        BracketAttachRejectContext.from_dict('not a dict')  # type: ignore[arg-type]


# === PendingDefensiveClose ===

def __test_pending_defensive_close_roundtrip__():
    """Full marker round-trips through to_extras_dict / from_extras_dict.

    Full marker round-trips through to_extras_dict / from_extras_dict
    including the nested context."""
    from pynecore.core.broker.models import (
        BracketAttachRejectContext, PendingDefensiveClose,
    )
    import json
    marker = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref='broker-ref-42',
        pending_since=1700000000.123,
        reject_context=BracketAttachRejectContext(
            intent_key='TP\x00Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol='EURUSD',
        ),
    )
    payload = marker.to_extras_dict()
    rehydrated = PendingDefensiveClose.from_extras_dict(
        json.loads(json.dumps(payload))
    )
    assert rehydrated == marker


def __test_pending_defensive_close_close_order_ref_may_be_none__():
    """close_order_ref is allowed to be None and survives the round-trip.

    close_order_ref is allowed to be None (position-attached close
    plugins never surface a ref)."""
    from pynecore.core.broker.models import (
        BracketAttachRejectContext, PendingDefensiveClose,
    )
    marker = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='ck',
        close_order_ref=None,
        pending_since=1.0,
        reject_context=BracketAttachRejectContext(
            intent_key='k', position_coid='c',
            position_side='buy', qty=1.0, symbol='S',
        ),
    )
    rehydrated = PendingDefensiveClose.from_extras_dict(marker.to_extras_dict())
    assert rehydrated.close_order_ref is None


def __test_pending_defensive_close_from_extras_dict_rejects_malformed__():
    """from_extras_dict raises ValueError on malformed input.

    Missing/incorrect fields raise ValueError so the engine's startup
    replay can log+skip instead of crashing."""
    from pynecore.core.broker.models import PendingDefensiveClose
    import pytest as _pytest
    with _pytest.raises(ValueError):
        PendingDefensiveClose.from_extras_dict('not a dict')  # type: ignore[arg-type]
    with _pytest.raises(ValueError):
        PendingDefensiveClose.from_extras_dict({
            # missing entry_id
            'close_intent_key': 'k',
            'pending_since': 1.0,
            'reject_context': {},
        })
    with _pytest.raises(ValueError):
        PendingDefensiveClose.from_extras_dict({
            'entry_id': 'e', 'close_intent_key': 'k',
            'pending_since': 'not-numeric',
            'reject_context': {
                'intent_key': 'i', 'position_coid': 'c',
                'position_side': 'buy', 'qty': 1.0, 'symbol': 'S',
            },
        })


# === AuthenticationFailedEvent ===

def __test_authentication_failed_event_is_broker_event__():
    """``AuthenticationFailedEvent`` is a ``BrokerEvent`` exposing its ``reason``."""
    evt = AuthenticationFailedEvent(reason="Invalid API key")
    assert isinstance(evt, BrokerEvent)
    assert evt.reason == "Invalid API key"

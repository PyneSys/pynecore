"""
Unit tests for the broker plugin data models.

Focus on the stable diff keys (:attr:`intent_key`) used by the Order Sync
Engine and the tick-unresolved flag on :class:`ExitIntent`.
"""
import pytest

from pynecore.core.broker.models import (
    OrderType,
    EntryIntent,
    ExitIntent,
    CloseIntent,
    CancelIntent,
    format_intent_key,
)


def __test_entry_intent_key_is_pine_id__():
    """``EntryIntent.intent_key`` is just the ``pine_id``."""
    intent = EntryIntent(
        pine_id="Long",
        symbol="BTCUSDT",
        side="buy",
        qty=1.0,
        order_type=OrderType.MARKET,
    )
    assert intent.intent_key == "Long"


def __test_exit_intent_key_combines_pine_id_and_from_entry__():
    """
    ExitIntent.intent_key combines pine_id and from_entry so different entries don't collide.

    Two strategy.exit(id="TP") calls with different from_entry values must
    produce different intent_keys — otherwise the sync engine would treat
    them as the same intent and lose one.
    """
    a = ExitIntent(pine_id="TP", from_entry="Long", symbol="BTCUSDT",
                   side="sell", qty=1.0)
    b = ExitIntent(pine_id="TP", from_entry="Short", symbol="BTCUSDT",
                   side="buy", qty=1.0)
    assert a.intent_key != b.intent_key
    assert a.intent_key == "TP\0Long"
    assert b.intent_key == "TP\0Short"


def __test_exit_intent_has_unresolved_ticks__():
    """
    has_unresolved_ticks is True for a tick-based exit, False for an absolute-price exit.

    Tick-based exit against an unfilled entry cannot compute absolute
    prices yet; the sync engine must defer until the entry fills.
    """
    resolved = ExitIntent(pine_id="TP", from_entry="L", symbol="S",
                          side="sell", qty=1.0, tp_price=50000.0)
    unresolved = ExitIntent(pine_id="TP", from_entry="L", symbol="S",
                            side="sell", qty=1.0, profit_ticks=100.0)
    assert resolved.has_unresolved_ticks is False
    assert unresolved.has_unresolved_ticks is True


def __test_close_intent_synthetic_provenance_validates__():
    """A synthetic CloseIntent needs a kind and the target that kind requires."""
    close = CloseIntent(
        pine_id='synthetic', symbol='BTCUSDT', side='sell', qty=1.0,
        synthetic_kind='marketable_exit', target_entry_id='L',
    )
    assert close.synthetic_kind == 'marketable_exit'
    assert close.target_entry_id == 'L'
    assert close.target_position_coid is None

    with pytest.raises(ValueError, match='requires target_entry_id'):
        CloseIntent(
            pine_id='synthetic', symbol='BTCUSDT', side='sell', qty=1.0,
            synthetic_kind='marketable_exit',
        )
    with pytest.raises(ValueError, match='require synthetic_kind'):
        CloseIntent(
            pine_id='script', symbol='BTCUSDT', side='sell', qty=1.0,
            target_position_coid='coid',
        )
    defensive = CloseIntent(
        pine_id='defensive', symbol='BTCUSDT', side='sell', qty=1.0,
        synthetic_kind='defensive_close', target_position_coid='coid',
    )
    assert defensive.target_exchange_id is None


def __test_close_intent_key_is_pine_id__():
    """``CloseIntent.intent_key`` is just the ``pine_id``."""
    intent = CloseIntent(pine_id="Long", symbol="BTCUSDT",
                         side="sell", qty=1.0)
    assert intent.intent_key == "Long"


def __test_cancel_intent_key_with_and_without_from_entry__():
    """``CancelIntent.intent_key`` is ``pine_id``, or ``pine_id\\0from_entry`` if scoped."""
    bare = CancelIntent(pine_id="TP", symbol="BTCUSDT")
    scoped = CancelIntent(pine_id="TP", symbol="BTCUSDT", from_entry="Long")
    assert bare.intent_key == "TP"
    assert scoped.intent_key == "TP\0Long"


def __test_format_intent_key_makes_separator_readable__():
    """``format_intent_key`` swaps the NUL separator for a readable glyph in logs.

    A compound exit/cancel key renders the NUL as ``\\x00`` in operator logs;
    the formatter replaces it. Keys without the separator (entry/close intents,
    plain ids) pass through unchanged, so it is safe to apply to any logged key.
    """
    assert format_intent_key("TP\0Long") == "TP|Long"  # compound exit key
    assert "\0" not in format_intent_key("TP\0Long")
    assert format_intent_key("Long") == "Long"  # plain pine id — unchanged
    assert format_intent_key("") == ""  # degenerate input — no crash
    assert format_intent_key(None) is None  # optional error/context key — no crash


def __test_exit_intent_rejects_reduce_only_false__():
    """Constructing an ``ExitIntent`` with ``reduce_only=False`` raises ``ValueError``."""
    with pytest.raises(ValueError, match="reduce_only must be True"):
        ExitIntent(
            pine_id="TP", from_entry="L", symbol="BTCUSDT",
            side="sell", qty=1.0, reduce_only=False,
        )


def __test_close_intent_rejects_reduce_only_false__():
    """Constructing a ``CloseIntent`` with ``reduce_only=False`` raises ``ValueError``."""
    with pytest.raises(ValueError, match="reduce_only must be True"):
        CloseIntent(
            pine_id="L", symbol="BTCUSDT", side="sell", qty=1.0,
            reduce_only=False,
        )

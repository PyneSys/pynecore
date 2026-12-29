"""The stop loss an entry order carries itself.

A script that gives a stop together with its entry gets it from two venue
writes: the entry, and the exit once the entry filled. Between the two the
position stands without a stop, for as long as the bot is cut off from the
venue. A plugin that declares
:attr:`~ExchangeCapabilities.market_entry_stop` closes that gap: the core puts
the script's stop on the entry order (:func:`choose_attached_stop`), so the
venue protects the position from its fill on.

The attached stop is a stand-in, never the exit itself. It ends in one of three
ways: the script's exit reached the venue and took its place, the script
withdrew the exit and the stop was removed, or it fired. What was sent, and how
far it got, is kept in the journal row of the entry (:class:`AttachedStopRecord`),
written before the order leaves: a restart, a lost answer and the plugin's
protection guard all read from there that the stop is the bot's own.
"""
import dataclasses
import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from pynecore.core.broker.models import AttachedStop, EntryIntent, ExitIntent

if TYPE_CHECKING:
    from pynecore.core.broker.storage import OrderRow, RunContext

__all__ = [
    'ATTACHED_STOP_CLEARED',
    'ATTACHED_STOP_FIRED',
    'ATTACHED_STOP_REPLACED',
    'ATTACHED_STOP_SEEN',
    'ATTACHED_STOP_SENT',
    'AttachedStopRecord',
    'EXTRAS_KEY_ATTACHED_STOP',
    'attached_stop_extras',
    'attached_stop_of',
    'choose_attached_stop',
    'mark_attached_stop',
]

#: The key of :class:`AttachedStopRecord` in the ``extras`` of an entry row.
EXTRAS_KEY_ATTACHED_STOP = 'attached_stop'

#: The entry went out with the stop; the venue was not seen holding it yet. It
#: may never do so: cTrader fills the entry and drops a stop inside the spread
#: without a word.
ATTACHED_STOP_SENT = 'sent'
#: The venue was seen holding the stop on the position.
ATTACHED_STOP_SEEN = 'seen'
#: The script's own exit stands on the venue in its place.
ATTACHED_STOP_REPLACED = 'replaced'
#: The script withdrew the exit, and the stop was removed.
ATTACHED_STOP_CLEARED = 'cleared'
#: The stop closed the position.
ATTACHED_STOP_FIRED = 'fired'

#: Relative slack when the exits' quantity is compared with the position's.
_QTY_SLACK = 1e-9


@dataclasses.dataclass(frozen=True)
class AttachedStopRecord:
    """An attached stop as the journal row of its entry holds it.

    :ivar stop: The stop as it was sent.
    :ivar state: One of the ``ATTACHED_STOP_*`` states.
    """

    stop: AttachedStop
    state: str = ATTACHED_STOP_SENT

    @property
    def standing(self) -> bool:
        """Whether the stop can still be what protects the position."""
        return self.state in (ATTACHED_STOP_SENT, ATTACHED_STOP_SEEN)


def choose_attached_stop(
        entry: EntryIntent, exits: Iterable[ExitIntent], *,
        reference: float | None, mintick: float, held_qty: float = 0.0,
) -> AttachedStop | None:
    """The stop to send with a market entry, or ``None`` when it goes out bare.

    The stops of the entry's exits must together cover everything the entry id
    holds once it filled: a stop on the venue closes the whole position, so it
    would also close a part the script asked no stop for. A trailing stop is no
    stop before it activates and does not count. Of several stops the farthest
    is sent, like the native fail-safe of partial brackets does: none of them
    may be hit earlier than the script said.

    :param entry: The entry about to be sent.
    :param exits: The script's exits, tick distances kept
        (``ExitIntent.loss_ticks`` wins over ``sl_price``).
    :param reference: The price the entry is expected to fill at.
    :param mintick: The price of one tick.
    :param held_qty: What the entry id already holds.
    """
    if reference is None or not math.isfinite(reference) or reference <= 0.0:
        return None
    sign = 1.0 if entry.side == 'buy' else -1.0
    covered = 0.0
    farthest: AttachedStop | None = None
    for each in exits:
        if each.from_entry != entry.pine_id or each.side == entry.side:
            continue
        distance: float | None = None
        if each.loss_ticks is not None:
            distance = each.loss_ticks * mintick
            level = reference - sign * distance
        elif each.sl_price is not None:
            level = each.sl_price
        else:
            continue
        if not math.isfinite(level) or level <= 0.0 or (reference - level) * sign <= 0.0:
            return None
        covered += each.qty
        if farthest is None or (farthest.level - level) * sign > 0.0:
            farthest = AttachedStop(
                exit_id=each.pine_id, level=level, reference=reference, distance=distance)
    needed = held_qty + entry.qty - entry.flip_qty
    if farthest is None or covered < needed * (1.0 - _QTY_SLACK):
        return None
    return farthest


def attached_stop_extras(stop: AttachedStop | None) -> dict[str, Any]:
    """The ``extras`` an entry row carries for ``stop``; empty without one."""
    if stop is None:
        return {}
    return {EXTRAS_KEY_ATTACHED_STOP: {**dataclasses.asdict(stop), 'state': ATTACHED_STOP_SENT}}


def attached_stop_of(row: 'OrderRow') -> AttachedStopRecord | None:
    """The attached stop of an entry row, ``None`` when the entry carried none."""
    extras: Mapping[str, Any] = row.extras or {}
    stored = extras.get(EXTRAS_KEY_ATTACHED_STOP)
    if stored is None:
        return None
    fields = dict(stored)
    state = fields.pop('state')
    return AttachedStopRecord(stop=AttachedStop(**fields), state=state)


def mark_attached_stop(store: 'RunContext', row: 'OrderRow', state: str) -> None:
    """Move the attached stop of an entry row to ``state``.

    The row is read again first, so a field written since ``row`` was read stays.
    An entry without an attached stop, or one already there, is left alone.
    """
    fresh = store.get_order(row.client_order_id)
    record = None if fresh is None else attached_stop_of(fresh)
    if fresh is None or record is None or record.state == state:
        return
    extras = dict(fresh.extras or {})
    extras[EXTRAS_KEY_ATTACHED_STOP] = {**extras[EXTRAS_KEY_ATTACHED_STOP], 'state': state}
    store.upsert_order(row.client_order_id, extras=extras)

from typing import (Iterable, Iterator, Generator, Callable, Sequence, TYPE_CHECKING, Any, TypeVar,
                    cast)
from collections.abc import Coroutine
from types import ModuleType
import asyncio
import concurrent.futures
import hashlib
import importlib.util
import itertools
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass, field as dataclasses_field
from functools import partial
from pathlib import Path
from datetime import datetime, UTC

from pynecore.core import import_hook
from pynecore import lib
from pynecore.core import script as script_mod
from pynecore.lib import timeframe as timeframe_lib
from pynecore.lib.log import (broker_debug, broker_error, broker_info, broker_warning, ohlcv_info,
                              sim_info,
                              logger)
from pynecore.core.broker.clock_guard import (CLOCK_CHECK_INTERVAL_S, CLOCK_SAMPLE_TIMEOUT_S,
                                              CLOCK_STARTUP_REMEASURES, CLOCK_STARTUP_SAMPLES,
                                              ClockMeasurement, ClockVerdict, VenueClockGuard,
                                              VenueTimeUnreadableError, describe_offset)
from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.interrupt_guard import critical_section
from pynecore.types.ohlcv import OHLCV
from pynecore.types.na import na_float, set_bool_na
from pynecore.core.syminfo import SymInfo, mintick_decimals
from pynecore.types.session import Session
from pynecore.core.csv_file import CSVWriter
from pynecore.core.data_path import with_data_extension
from pynecore.core.drawing_snapshot import DrawingSnapshot
from pynecore.errorcodes import (InvalidDataError, InvalidOptionError, InvalidTimeframeError,
                            MissingFileError, NotAvailableError, ProviderUnavailableError,
                            LiveSecuritySymbolError, ResourceLimitError,
                            ScriptNotRunnableError, SecurityDataMissingError,
                            SecurityTimeframeHigherError, VenueClockOffsetError)
from pynecore.core.error_location import located
from pynecore.core.errors import MAIN_MODULE, MODULE_ID, PyneError
from pynecore.core.live_timing import is_catch_up, is_stale_update
from pynecore.core.lookahead import ALLOW_LOOKAHEAD
from pynecore.core.bar_magnifier import BarMagnifier
from pynecore.core.ohlcv import ChartBarWindow, OHLCVReader, copy_ohlcv_tail
from pynecore.core.script_timeframe import ScriptTimeframe
from pynecore.core.series import close_collection_bar
from pynecore.core.strategy_stats import calculate_strategy_statistics, write_strategy_statistics_csv
from pynecore.core import viz
from pynecore.core.viz import VizWriter

from pynecore.types import script_type
from pynecore.core.plugin.live_provider import PluginSymbol

if TYPE_CHECKING:
    # noinspection PyProtectedMember
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess
    from zoneinfo import ZoneInfo
    from pynecore.core.script import script
    from pynecore.lib.strategy import Trade, SimPosition
    from pynecore.core.broker.position import BrokerPosition
    from pynecore.core.plugin.broker import BrokerPlugin
    from pynecore.core.plugin.live_provider import LiveProviderPlugin
    from pynecore.core.broker.sync_engine import OrderSyncEngine
    from pynecore.core.broker.storage import RunContext
    from pynecore.core.security import DevBatchSpec
    from pynecore.core.profiler import RunProfiler
    from pynecore.core.symbol_map import MappedSymbol

__all__ = [
    'script_module_name',
    'import_script',
    'ScriptRunner',
    'LIVE_TRANSITION',
    'SecurityRequirement',
    'DataRequirements',
    'profile_option_error',
    'history_trades_option_error',
]

LIVE_TRANSITION = OHLCV(timestamp=-1, open=-1, high=-1, low=-1, close=-1, volume=-1)
"""Sentinel inserted between historical and live OHLCV data in the iterator."""

_LAST_PATH_NODE = 2
"""Last node of the assumed intrabar path a COOF re-execution can stand on.

The emulator walks open (0) -> the extreme nearest it (1) -> the other extreme
(2) -> close (3), and a fill-driven re-execution stands on one of those nodes.
Node 3 is the definitive execution's own place, so a pass would have nothing left
of the bar to see there — reaching it ends the loop. That is also where the "at
most FOUR body runs per bar" observation comes from: the ordinary run plus nodes
0, 1 and 2. Measured with a ``varip`` execution counter plotted as
``execs - execs[1]``: a body that closes and re-enters on every pass — which
would otherwise fill forever — flatlines at 4, and caps at four entries per bar
in its TradingView trade list; while a body entering on a stop and closing at
once reports 2 when both fills land on node 2 and 3 when they land on node 1
(1100 entry bars on BINANCE:BTCUSDT 30m, no exception).

MAX_COOF_RE_EXECUTIONS below is the magnified path's fallback: there real
sub-bars replace the assumed one, so there are no nodes to run out of.
"""

_T = TypeVar('_T')

STARTUP_RECONCILE_RETRY_BASE_S = 2.0
"""First wait before the startup reconcile retries a transient venue read fault."""

STARTUP_RECONCILE_RETRY_MAX_S = 60.0
"""Cap of the startup reconcile's doubling retry wait."""

RESTART_SETTLE_RETRIES = 3
"""Retries of a failed restart settle before the first fresh bar's script runs.

They wait like the startup reconcile (:data:`STARTUP_RECONCILE_RETRY_BASE_S`,
doubling). A settle still failing after them leaves the restart unsettled, which
every later sync retries; nothing derived from the unrebuilt book is sent.
"""

STARTUP_RECONCILE_QUIET_S = 60.0
"""Outage length the startup reconcile rides out at INFO before it warns.

A venue that answers a moment later (an execution index catching up with a fill
that landed during the restart, a dropped keep-alive) is a routine startup step;
only an outage that outlasts this keeps the bot away from trading long enough to
deserve a warning.
"""

MAX_COOF_RE_EXECUTIONS = 3
"""Fill-driven re-executions allowed on one MAGNIFIED bar per sub-bar.

TradingView runs the body at most four times per tick source: the ordinary
execution plus three. The emulator's four ticks are the chart bar's own OHLC only
while the assumed intrabar path is in use — that case is bounded by
``_LAST_PATH_NODE`` instead.
With the bar magnifier the ticks come from the lower-timeframe bars instead, and a
script "can execute more than four times per chart bar" there — see
:func:`_max_coof_re_executions`.
"""


def _max_coof_re_executions(sub_bar_count: int) -> int:
    """Re-execution bound for a magnified chart bar.

    Each lower-timeframe bar contributes its own four ticks, so the body may run
    four times per sub-bar rather than four times per chart bar. The bound is
    therefore scaled by the sub-bar count; it only has to keep a body that fills
    on every pass from never leaving the bar.

    :param sub_bar_count: Number of lower-timeframe bars inside this chart bar.
    :return: Maximum number of fill-driven re-executions for the chart bar.
    """
    return (MAX_COOF_RE_EXECUTIONS + 1) * max(1, sub_bar_count) - 1


def _close_price_or_none() -> float | None:
    """Best-effort current bar close, ``None`` before any bar is ingested.

    The runner rebinds ``lib.close`` to a float on every bar; at startup
    (and during a pre-bar refresh window) it still holds the
    :class:`~pynecore.types.source.Source` sentinel placeholder. Returning
    ``None`` in that case lets the broker engine's partial-bracket WATCH
    phase short-circuit cleanly until a real price lands.
    """
    val = getattr(lib, 'close', None)
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _wall_clock_ms() -> float:
    """The system clock as UNIX milliseconds, the live runner's default clock."""
    return time.time() * 1000.0


def script_module_name(script_path: Path) -> str:
    """The name :func:`import_script` registers a script's module under.

    Derived from the file's canonical path, so two scripts that share a file name
    never share a module, and every process that imports the same file -- a
    security child included -- names it the same.

    :param script_path: Path of the script file
    :return: The module name, the file stem followed by a digest of the path
    """
    digest = hashlib.sha1(str(script_path.resolve()).encode()).hexdigest()[:16]
    return f"{script_path.stem.replace('.', '_')}__{digest}"


# noinspection PyProtectedMember
def import_script(script_path: Path, *, inputs: dict[str, Any] | None = None,
                  settings: dict[str, Any] | None = None,
                  save_overrides: bool = False,
                  resolved_configs: dict[str, script_mod.ScriptConfig] | None = None) -> ModuleType:
    """
    Import the script: execute exactly this file as a fresh module.

    The module is registered in ``sys.modules`` under :func:`script_module_name`,
    replacing what an earlier import of the same file left there, so every call
    starts the script from its first statement.

    The script's ``@script.indicator``/``@script.strategy`` decorator applies the
    overrides over its sibling ``.toml``, in the order declaration < ``.toml`` <
    ``settings``/``inputs``. Overrides the import does not consume (a library script)
    are dropped, so they never reach the next import.

    The decorator also (re)writes that ``.toml`` unless ``PYNE_SAVE_SCRIPT_TOML=0``.
    By default the overrides only configure this import and the file keeps what it
    held; ``save_overrides`` records them in it.

    :param script_path: Path of the script file
    :param inputs: Input values keyed by the ``main()`` parameter name
    :param settings: Script settings keyed by decorator argument name (``initial_capital``,
                     ``commission_value``, ...); see :meth:`Script.settable_fields`
    :param save_overrides: Write ``inputs`` and ``settings`` into the script's ``.toml``
    :param resolved_configs: Per-module chart configuration for a security replica;
                            matching modules do not read or write their TOML
    :return: The executed module
    :raises MissingFileError: If the file does not exist
    :raises ScriptNotRunnableError: If the file cannot be read, is not Pyne code or has no
                         ``main`` function
    :raises InvalidOptionError: If an ``inputs`` key is not an input of the script, or a
                       ``settings`` key is not a settable script field
    """
    # Check for @pyne magic doc comment before importing (prevents import errors)
    # Without this user may get strange errors which are very hard to debug.
    # The import hook's head detector is the single source of truth here: it
    # matches a docstring that BEGINS with ``@pyne`` without needing the
    # closing quotes in the window, so a module docstring longer than the
    # read-ahead cannot fail the check (a 1KB closed-docstring regex once
    # rejected valid scripts whose docstring closed past the window).
    try:
        with open(script_path, 'rb') as f:
            head = f.read(4096)
    except FileNotFoundError:
        raise MissingFileError(path=str(script_path)) from None
    except OSError as e:
        raise ScriptNotRunnableError(path=str(script_path),
                                     why=f"it cannot be read ({e.strerror})") from None
    if not import_hook.source_starts_with_pyne(head):
        raise ScriptNotRunnableError(path=str(script_path),
                                     why="its docstring does not start with `@pyne`")

    # The file itself, never what its stem resolves to: a cached module of another
    # script with the same file name, or any other module of that name
    name = script_module_name(script_path)
    spec = importlib.util.spec_from_file_location(
        name, script_path, loader=import_hook.PyneLoader(name, str(script_path)))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The script's module is ``main`` where an error names it, whatever it is
    # registered under (see core/error_location.py)
    setattr(module, MODULE_ID, MAIN_MODULE)
    # Registered before it runs, as an import would: the script's own types are
    # looked up through ``sys.modules`` by their ``__module__``
    sys.modules[name] = module
    # The script's directory is on the path while it runs, for the libraries it imports
    sys.path.insert(0, str(script_path.parent))
    script_mod.inputs.clear()
    previous_configs = script_mod._resolved_configs
    script_mod._resolved_configs = resolved_configs
    if inputs:
        script_mod._programmatic_inputs.update(inputs)
    if settings:
        script_mod._programmatic_settings.update(settings)
    script_mod._save_programmatic_overrides = save_overrides
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.path.pop(0)
        script_mod._programmatic_inputs.clear()
        script_mod._programmatic_settings.clear()
        script_mod._save_programmatic_overrides = False
        # The decorator clears its input values when it completes; a failed import must not
        # hand them to the next one either
        script_mod._old_input_values.clear()
        script_mod.inputs.clear()
        script_mod._resolved_configs = previous_configs

    if not hasattr(module, 'main'):
        raise ScriptNotRunnableError(path=str(script_path), why="it has no `main` function")

    return module


# noinspection PyShadowingNames
def _set_path_bar(lib: ModuleType, node: int, bar: tuple[float, float, float, float, float],
                  near_is_high: bool) -> None:
    """
    Show the bar as it had built at one node of the emulator's assumed path.

    A body that runs mid-bar — a ``calc_on_order_fills`` re-execution, or a
    ``calc_on_every_history_tick`` pass — must not see the bar's final extremes.
    TradingView hands those out anyway; PyneCore does not reproduce lookahead,
    so ``high``/``low`` here carry the running max/min over the nodes walked SO
    FAR, ``close`` is this node's price, and ``volume`` is the quarter-by-quarter
    share TradingView's 4-ticks-per-bar model implies (measured: cumulative
    ``(node + 1) / 4`` of the bar's volume, exact on every probed bar).

    ``open`` never moves — it is the one price the bar starts with.

    That TradingView leaks the whole bar here is measured, not assumed: a
    ``varip`` probe recording ``open``/``high``/``low``/``close`` on a bar's FIRST
    body run and plotting them against the definitive run's reports a zero
    difference on all 296 fill bars of BINANCE:BTCUSDT 30m. Under
    ``PYNE_ALLOW_LOOKAHEAD`` the bar is therefore handed out whole, which is what
    makes a strategy's dependence on that leak measurable as a difference between
    the two runs.

    :param lib: The ``pynecore.lib`` module whose price globals are rewritten
    :param node: Path node, 0..3 (open, nearer extreme, farther extreme, close);
                 ``>= 3`` restores the whole bar
    :param bar: The bar's own ``(open, high, low, close, volume)``
    :param near_is_high: Whether the emulator walks the high first. Decided by
                         :meth:`SimPosition._path_price` on the TICK GRID, and
                         passed in rather than recomputed, so what the script
                         sees cannot disagree with where orders fill.
    """
    o, h, lo, c, v = bar
    if node < 3 and not ALLOW_LOOKAHEAD:
        walk = (o, h, lo) if near_is_high else (o, lo, h)
        seen = walk[:node + 1]
        h, lo, c = max(seen), min(seen), walk[node]
        v *= (node + 1) / 4.0
    _set_partial_bar(lib, o, h, lo, c, v)


# noinspection PyShadowingNames
def _set_partial_bar(lib: ModuleType, o: float, h: float, lo: float, c: float,
                     v: float) -> None:
    """
    Rewrite the price globals to a bar built only up to some point inside it.

    ``open`` is passed in unchanged — the bar starts with it — and the derived
    sources are recomputed from the truncated OHLC so a mid-bar body cannot read
    ``hlc3`` and get the completed bar back.

    :param lib: The ``pynecore.lib`` module whose price globals are rewritten
    :param o: Bar open
    :param h: High so far
    :param lo: Low so far
    :param c: Price at this point of the bar
    :param v: Volume accumulated so far
    """
    props = vars(lib)
    props['open'], props['high'], props['low'] = o, h, lo
    props['close'], props['volume'] = c, v
    props['hl2'] = (h + lo) / 2.0
    props['hlc3'] = (h + lo + c) / 3.0
    props['ohlc4'] = (o + h + lo + c) / 4.0
    props['hlcc4'] = (h + lo + 2 * c) / 4.0


# noinspection PyProtectedMember
def _set_lib_properties(ohlcv: OHLCV, bar_index: int, tz: 'ZoneInfo',
                        last_bar_index: int | None = None,
                        last_bar_time: int | None = None):
    """
    Set lib properties from OHLCV

    The bar is published as it arrives. A bar read from a file is already clean
    (:class:`~pynecore.core.ohlcv.OHLCVReader` removes the float32 storage
    artifacts), and a provider's bar never went through storage.
    """
    # The 18 properties below are written straight into the module namespace:
    # a module attribute store costs twice a dict store (measured 20.4 vs
    # 10.4 ns), and this whole block runs once per bar. The reads stay on the
    # attribute form — those are already a specialized single opcode, and they
    # keep the type checker's view of the module, which a dict store loses.
    # Safe to lose here because every name written this way is either one of
    # Pine's own built-ins (frozen by the language) or a ``_dg_*`` internal the
    # attribute reads below still cover.
    props = vars(lib)

    # Roll ``lib._last_close`` before the new bar overwrites ``close`` — see the
    # declaration in ``lib`` for why a ta.* machine cannot keep this itself. Only on a
    # real bar change: the live path re-enters here on every tick of the SAME bar, and
    # rolling then would hand out this bar's own close as the previous one.
    last_close_bar = props['_last_close_bar']
    if last_close_bar != bar_index:
        # None on the run's first bar, where ``close`` is still the Source placeholder
        props['_last_close'] = na_float if last_close_bar is None else props['close']
        props['_last_close_bar'] = bar_index
        # The previous bar is over: its arrays, matrices and maps go into history
        # as they are now
        close_collection_bar()

    # A Pine int is a double at runtime: the published bar index is a float
    props['bar_index'] = float(bar_index)
    props['last_bar_index'] = float(bar_index if last_bar_index is None else last_bar_index)

    o, h, lo, c = ohlcv.open, ohlcv.high, ohlcv.low, ohlcv.close
    props['open'] = o
    props['high'] = h
    props['low'] = lo
    props['close'] = c
    props['volume'] = ohlcv.volume
    props['extra_fields'] = ohlcv.extra_fields if ohlcv.extra_fields else {}

    # TradingView fills ``bid``/``ask`` only on the ``"1T"`` (tick) feed and reports ``na``
    # on every bar timeframe. A feed that stores the ask side gives both real values on
    # every quoted bar instead -- the bid side is the main OHLC there. Both stay ``na``
    # together wherever the ask is missing, so data without it keeps the TV behaviour.
    ask = ohlcv.ask
    if ask is None or ask.close != ask.close:
        props['bid'] = props['ask'] = na_float
        props['_ask_bar'] = None
    else:
        props['bid'] = c
        props['ask'] = ask.close
        props['_ask_bar'] = ask

    props['hl2'] = (h + lo) / 2.0
    props['hlc3'] = (h + lo + c) / 3.0
    props['ohlc4'] = (o + h + lo + c) / 4.0
    props['hlcc4'] = (h + lo + 2 * c) / 4.0

    # ``fromtimestamp(ts, tz)`` converts straight to the exchange timezone (same
    # instant as a UTC roundtrip), and the epoch milliseconds are the raw
    # timestamp itself — no astimezone/timestamp C calls per bar.
    props['_time'] = t = ohlcv.timestamp  # PineScript representation of time
    bar_opens = props['_bar_opens']
    bar_opens[bar_index % len(bar_opens)] = t
    props['_datetime'] = datetime.fromtimestamp(t / 1000, tz)
    # Historical runs anchor ``last_bar_time`` to the chart's final bar (Pine
    # semantics — the whole history is known up front); live updates pass
    # ``None`` so it tracks the current (realtime) bar, which IS the last bar.
    props['last_bar_time'] = float(t if last_bar_time is None else last_bar_time)

    # Multi-period scheduled-grid tracker (lib._dg_*): one compare per bar,
    # the roll path runs at most once per trading day. It works in epoch seconds.
    ts_sec = t // 1000
    if ts_sec >= lib._dg_next_roll:
        lib._dg_on_roll(ts_sec)
    # Remember this bar so the next roll can measure the day it closes (the
    # holiday half-day fold needs the previous day's last bar end).
    props['_dg_last_ts'] = ts_sec


# The ``lib.syminfo`` cells behind its module properties, by SymInfo slot: the
# property name itself must keep its function.
_SYMINFO_PROPERTY_CELLS = {'prefix': '_prefix', 'ticker': '_ticker'}
# Optional provider details, set on ``lib.syminfo`` only when the provider supplies them
_SYMINFO_OPTIONAL = frozenset(('avg_spread', 'taker_fee', 'maker_fee'))


def _set_lib_syminfo_properties(syminfo: SymInfo):
    """
    Set syminfo library properties from this object
    """
    for slot_name in syminfo.__slots__:  # type: ignore
        value = getattr(syminfo, slot_name)
        if value is not None:
            # A Pine int is a double at runtime (pricescale, minmove, ...)
            if type(value) is int:
                value = float(value)
            try:
                setattr(lib.syminfo, _SYMINFO_PROPERTY_CELLS.get(slot_name, slot_name), value)
            except AttributeError:
                pass
        elif slot_name in _SYMINFO_OPTIONAL and hasattr(lib.syminfo, slot_name):
            # Not supplied for this symbol: drop the value an earlier run left behind
            delattr(lib.syminfo, slot_name)

    lib.syminfo.root = syminfo.ticker
    lib.syminfo.tickerid = syminfo.prefix + ':' + syminfo.ticker
    lib.syminfo.main_tickerid = lib.syminfo.tickerid

    lib.syminfo._opening_hours = syminfo.opening_hours
    lib.syminfo._session_starts = syminfo.session_starts
    lib.syminfo._session_ends = syminfo.session_ends
    lib.syminfo._extended_hours = syminfo.extended_hours
    lib.syminfo.session = Session(syminfo.session)
    if syminfo.regular_hours is None:
        lib.syminfo._regular_hours = syminfo.opening_hours
        lib.syminfo._regular_corrections = syminfo.session_corrections or None
    else:
        lib.syminfo._regular_hours = syminfo.regular_hours
        lib.syminfo._regular_corrections = syminfo.regular_session_corrections or None

    # Order sizes are truncated to the symbol's quantity grid, exactly like TV
    # floors sizes to syminfo.mincontract. SymInfo guarantees a positive value
    # (exchange value, volume-data analysis or heuristic fallback).
    factor = round(1.0 / syminfo.mincontract) if syminfo.mincontract > 0 else 1
    lib.syminfo._size_round_factor = max(1, factor)


# noinspection PyProtectedMember
def _reset_lib_vars():
    """
    Reset lib variables to be able to run other scripts
    """
    from ..types.source import Source

    lib.open = Source("open")
    lib.high = Source("high")
    lib.low = Source("low")
    lib.close = Source("close")
    lib.volume = Source("volume")
    lib.bid = Source("bid")
    lib.ask = Source("ask")
    lib.hl2 = Source("hl2")
    lib.hlc3 = Source("hlc3")
    lib.ohlc4 = Source("ohlc4")
    lib.hlcc4 = Source("hlcc4")

    lib._last_close = na_float
    lib._last_close_bar = None
    close_collection_bar()
    lib._ask_bar = None

    lib._time = 0
    lib._next_time = 0
    lib._datetime = datetime.fromtimestamp(0, UTC)

    lib.extra_fields = {}
    lib._lib_semaphore = False
    lib._in_lib_main = False
    lib._is_live = False
    lib._strategy_suppressed = False
    lib._dg_reset()

    lib.barstate.isfirst = True
    lib.barstate.islast = False
    lib.barstate.isconfirmed = True
    lib.barstate.ishistory = True
    lib.barstate.isrealtime = False
    lib.barstate.isnew = False
    lib.barstate.islastconfirmedhistory = False

    from ..lib import request
    request._reset_request_state()

    # Indicator-only processes never import the strategy package; don't pull in its
    # 4.8k lines just to reset a memo that cannot exist yet.
    strategy_mod = sys.modules.get('pynecore.lib.strategy')
    if strategy_mod is not None:
        strategy_mod._reset_currency_state()


def _same_timeframe(one: str, other: str) -> bool:
    """
    Whether two timeframe strings name the same bar grid.

    Compared canonically, so ``'W'`` and ``'1W'`` are the same context while
    ``'1D'`` and ``'1440'`` — equal in seconds, different grids — are not.

    :param one: First timeframe string.
    :param other: Second timeframe string.
    :return: Whether both name the same grid.
    """
    if one == other:
        return True
    one_sec = _try_in_seconds(one)
    other_sec = _try_in_seconds(other)
    if one_sec is None or other_sec is None or one_sec != other_sec:
        return False
    # noinspection PyProtectedMember
    return timeframe_lib._process_tf(one)[0] == timeframe_lib._process_tf(other)[0]


def _iter_chart_bar_times(path: Path, first_time_ms: int,
                          last_time_ms: int) -> Iterator[int]:
    """
    Yield the bar open times of an OHLCV file inside an inclusive window.

    :param path: The chart data file.
    :param first_time_ms: Inclusive lower bound in milliseconds.
    :param last_time_ms: Inclusive upper bound in milliseconds.
    :return: Iterator of bar open times.
    """
    with OHLCVReader(path) as reader:
        yield from reader.iter_timestamps(first_time_ms, last_time_ms)


# noinspection PyProtectedMember
def _try_in_seconds(period: str | None) -> int | None:
    """Convert a TradingView period to seconds, or ``None`` when unparseable.

    :param period: Period in TradingView notation, or ``None``.
    :return: The period in seconds, or ``None``.
    """
    if not period:
        return None
    try:
        return timeframe_lib._in_seconds(period)
    except (ValueError, AssertionError):
        return None


def _ltf_timeframe_too_high(timeframe: str, script_tf: str) -> bool:
    """Whether a ``request.security_lower_tf()`` timeframe is above the script's.

    Such a request has no intrabars to collect at all. TradingView answers ``na``
    when the call passes ``ignore_invalid_timeframe=true``, and stops the script
    at its start otherwise; the same timeframe is valid (one intrabar, the bar
    itself).

    :param timeframe: The requested timeframe.
    :param script_tf: The timeframe the script body runs on.
    :return: Whether both parse and the requested one is the longer.
    """
    req_sec = _try_in_seconds(timeframe)
    script_sec = _try_in_seconds(script_tf)
    return req_sec is not None and script_sec is not None and req_sec > script_sec


def profile_option_error() -> InvalidOptionError:
    """The error of profiling asked for outside a backtest."""
    return InvalidOptionError(option='--profile',
                              why="it is available for backtests only, not with --live or "
                                  "--broker")


def history_trades_option_error() -> InvalidOptionError:
    """The error of trading on the warmup bars asked for outside live paper trading."""
    return InvalidOptionError(option='--history-trades',
                              why="it is available with --live paper trading only, not with "
                                  "--broker or in a backtest")


def _ltf_timeframe_error(timeframe: str, script_tf: str) -> SecurityTimeframeHigherError:
    """The error of a ``request.security_lower_tf()`` above the script's timeframe.

    :param timeframe: The requested timeframe.
    :param script_tf: The timeframe the script body runs on.
    :return: The error to raise.
    """
    return SecurityTimeframeHigherError(timeframe=timeframe, chart=script_tf)


def _measure_feed_period_sec(path: Path, declared: str | None = None,
                             from_bars: bool = True) -> int | None:
    """Read an OHLCV feed's period in seconds from the file itself.

    The file header owns the period: the same timestamps cannot mean a different
    resolution just because a sidecar says so. When the sidecar declares one too,
    a disagreement means the sidecar is stale and is reported rather than silently
    winning. A legacy file carries no header period, so there the sidecar answers,
    and failing that the first two bar timestamps do.

    :param path: Path to the ``.ohlcv`` feed.
    :param declared: ``period`` from the sibling ``.toml``, when it has one.
    :param from_bars: Fall back to the first two bar timestamps. Their distance
        overstates the period when a session gap separates them.
    :return: The feed's period in seconds, or ``None`` when it cannot be told.
    :raises InvalidDataError: If ``declared`` disagrees with the file header.
    """
    from .ohlcv import OHLCVReader

    declared_sec = _try_in_seconds(declared)
    with OHLCVReader(path) as reader:
        header_sec = _try_in_seconds(reader.period)
        if header_sec is not None:
            if declared_sec is not None and declared_sec != header_sec:
                raise InvalidDataError(
                    where=str(path), why=f"its symbol description declares the period "
                                         f"{declared}, the file holds {reader.period} bars")
            return header_sec
        if declared_sec is not None:
            return declared_sec
        if not from_bars or reader.size < 2:
            return None
        return (reader.read(1).timestamp - reader.read(0).timestamp) // 1000


# noinspection PyProtectedMember
def _refuse_coarser_own_symbol_feed(data_path: str, timeframe: str) -> None:
    """Refuse a feed coarser than an intraday context of the chart's own symbol.

    The chart's own instrument has bars at the chart's resolution, so a feed
    coarser than the context's periods can only be a wrong mapping: every period
    would read a bar of another length. Another symbol may have no finer data at
    all, and TradingView serves the resolution it has (the daily-only
    ``USI:ADVN.NY`` on a 5-minute chart), so this applies to the chart's own
    symbol only. D/W/M contexts follow the calendar and sessions, not a fixed
    length, and are left alone.

    :param data_path: The mapped ``.ohlcv`` feed.
    :param timeframe: The context's timeframe.
    :raises InvalidDataError: If the feed's declared period is coarser than
        ``timeframe``.
    """
    try:
        if timeframe_lib._process_tf(timeframe)[0] not in ('S', ''):
            return
    except (ValueError, AssertionError):
        return
    target_sec = _try_in_seconds(timeframe)
    src = Path(data_path)
    if target_sec is None or not src.exists():
        return
    toml_path = src.with_suffix('.toml')
    declared = SymInfo.load_toml(toml_path).period if toml_path.exists() else None
    source_sec = _measure_feed_period_sec(src, declared, from_bars=False)
    if source_sec is not None and source_sec > target_sec:
        raise InvalidDataError(
            where=str(src), why=f"its {timeframe_lib.from_seconds(source_sec)} bars are coarser than the {timeframe} "
                                f"periods of the chart symbol's security context it is "
                                f"given for; give it at {timeframe} or at a finer "
                                f"timeframe that divides it")


# noinspection PyProtectedMember
def _resample_finer_security_feed(data_path: str, target_tf: str,
                                  tmp_dir_holder: 'list[str]') -> str:
    """Pre-resample a finer ``--security`` base feed to the security timeframe.

    The native ``request.security()`` child exposes the feed bar at the confirmed
    period boundary — correct only when the feed is already at the security
    resolution (one bar per period). When a FINER base feed is mapped to an HTF
    context (the documented "resampled from the chart base data" usage), the child
    would otherwise expose a single raw sub-bar of the period instead of the
    period aggregate, so ``request.security(.., open/high/low/close)`` diverges
    from TradingView. This resamples the base feed to ``target_tf`` (via
    :func:`~pynecore.core.aggregator.aggregate_ohlcv`) so the child reads ONE aggregated bar
    per period and every field matches TradingView.

    :return: Path to a temporary resampled ``.ohlcv`` (with a cloned ``.toml``
        sidecar) when the feed is finer than ``target_tf``; otherwise ``data_path``
        unchanged (feed already at/above the security resolution, or no syminfo
        metadata to drive the grid). Temp files live in a per-run directory whose
        path is stored in ``tmp_dir_holder`` and removed at run teardown.
    """
    from .aggregator import VOLUME_ERROR_SECURITY, aggregate_ohlcv
    from .datetime import parse_timezone

    src = Path(data_path)
    toml_path = src.with_suffix('.toml')
    if not toml_path.exists():
        # No syminfo metadata to drive the resample grid — keep the existing feed.
        return data_path
    try:
        target_sec = timeframe_lib._in_seconds(target_tf)
    except (ValueError, AssertionError):
        return data_path
    si = SymInfo.load_toml(toml_path)
    # Decide the source resolution from the DECLARED period, not the empirical
    # first-bar delta. An at-resolution feed whose first two bars are shorter than the
    # nominal period — a monthly feed's 28-day Feb->Mar gap, or a session-bounded
    # intraday feed — would otherwise look "finer" than ``target_tf`` and get needlessly
    # resampled, inserting aggregate bars that corrupt the security history.
    source_sec = _measure_feed_period_sec(src, si.period)
    if source_sec is None or source_sec >= target_sec:
        # Feed already at (or coarser than) the security resolution: the child
        # reads the period bar directly, no aggregation needed.
        return data_path
    if (timeframe_lib._process_tf(target_tf)[0] in ('S', '')
            and target_sec % source_sec != 0):
        # An intraday period that ends inside a source bar: the aggregation assigns
        # whole bars by their open, so that bar's prices would land in the wrong
        # period. D/W/M periods follow the calendar and sessions instead.
        raise InvalidDataError(
            where=str(src), why=f"its {si.period or f'{source_sec}S'} bars do not divide the "
                                f"{target_tf} periods of the security context it is given "
                                f"for; give it at {target_tf} or at a finer timeframe that "
                                f"divides it")

    # Same resolution as the runner's own ``syminfo.timezone`` (empty -> UTC), so the
    # resampled grid and the security child agree on the exchange day.
    tz = parse_timezone(si.timezone or 'UTC')

    if not tmp_dir_holder:
        tmp_dir_holder.append(tempfile.mkdtemp(prefix='pyne_sec_resample_'))
    # Hash the resolved source path into the name so two same-stem feeds from
    # different directories never collide on one temp file.
    src_key = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:12]
    out = Path(tmp_dir_holder[0]) / f"{src.stem}__{src_key}__{target_tf}.ohlcv"
    if out.exists():
        # Another context already resampled this exact (source, target) earlier
        # this run. Reuse it instead of re-running ``aggregate_ohlcv`` with
        # ``truncate=True``, which would zero/rewrite a file a sibling security
        # child has already mmap'ed (potential SIGBUS / wrong read). Spawning is
        # serial on the chart process, so the file is fully written by now.
        return str(out)

    _, target_count = aggregate_ohlcv(
        src, out, target_tf, tz=tz,
        session_starts=si.session_starts or None,
        opening_hours=si.opening_hours or None,
        sym_type=si.type, source_tf=si.period, prefix=si.prefix,
        volume_error=VOLUME_ERROR_SECURITY,
        session_anchors=si.regular_session_anchors,
        corrections=si.session_corrections or None,
    )
    if target_count == 0:
        # An empty source (no bars) resamples to an empty file; swapping the child
        # onto it would make ``request.security()`` read nothing and return ``na``.
        # Keep the original feed and drop the empty temp so the reuse guard above
        # never returns it later. (A single-record source does NOT reach here:
        # ``aggregate_ohlcv`` emits its lone bar floored onto the target grid, which
        # ``load_htf_bar_opens`` then confirms at the period boundary.)
        out.unlink(missing_ok=True)
        return data_path
    # The resampled feed IS the security timeframe; the cloned sidecar keeps every
    # other field (timezone, sessions, mintick, ...) so the child's syminfo and
    # grid args stay correct.
    si.period = target_tf
    si.save_toml(out.with_suffix('.toml'))
    return str(out)


def _calc_window_security_feed(data_path: str, ctx_tf: str, calc_tf: str,
                               calc_bars_count: int, chart_last_ms: int,
                               tmp_dir_holder: 'list[str]') -> str:
    """Cut a security context's feed to the bars a ``calc_bars_count`` script calculates.

    A script declared with ``calc_bars_count = N`` calculates each of its security
    contexts only on the last ``max(1, floor(N * calc_tf / ctx_tf))`` bars of the
    context's OWN feed, ending at the chart's last bar. Nothing before them is
    calculated, so the context starts cold on its first calculated bar exactly like
    the chart does. The count is in context bars, not a time span: a session-bound
    instrument's daily context keeps that many trading days whatever calendar time
    the chart's bars cover.

    :param data_path: The context's resolved ``.ohlcv`` feed, at its own timeframe.
    :param ctx_tf: The context's timeframe.
    :param calc_tf: The timeframe ``calc_bars_count`` counts bars of (the chart's).
    :param calc_bars_count: The script's ``calc_bars_count``.
    :param chart_last_ms: Open time (ms) of the chart's last bar; the context's last
        calculated bar is its last bar opening at or before it.
    :param tmp_dir_holder: Per-run temp directory holder, shared with
        :func:`_resample_finer_security_feed` and removed at run teardown.
    :return: Path to the cut feed (with a copied ``.toml`` sidecar), or ``data_path``
        when the feed holds no more bars than the context calculates.
    """
    # MEASURED (BINANCE:BTCUSDT@30 and NASDAQ:AAPL@30, calc_bars_count 500, each
    # context plotting its own bar_index and time): "15" holds 1000 bars (it opens
    # one bar BEFORE the chart's window), "60" 250, "240" 62 (= floor(62.5)), "D" 10,
    # "W" and "M" 1; another symbol's "30" 500, request.security_lower_tf alike. The
    # AAPL "D" context holds 10 days while the chart's 500 bars span eight weeks.
    ctx_sec = _try_in_seconds(ctx_tf)
    calc_sec = _try_in_seconds(calc_tf)
    if not ctx_sec or not calc_sec:
        return data_path
    keep = max(1, calc_bars_count * calc_sec // ctx_sec)

    src = Path(data_path)
    with OHLCVReader(src) as reader:
        # A legacy feed's ``volume == -1`` gap fills are not bars of the context
        is_legacy_feed = reader.period is None
        start = reader.size
        while start > 0 and reader.read(start - 1).timestamp > chart_last_ms:
            start -= 1
        counted = 0
        while start > 0 and counted < keep:
            start -= 1
            if not (is_legacy_feed and reader.read(start).volume < 0):
                counted += 1
    if start == 0:
        return data_path

    if not tmp_dir_holder:
        tmp_dir_holder.append(tempfile.mkdtemp(prefix='pyne_sec_resample_'))
    src_key = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:12]
    out = Path(tmp_dir_holder[0]) / f"{src.stem}__{src_key}__from{start}.ohlcv"
    if out.exists():
        # Same reuse rule as the resampled feeds: a sibling child may have mmap'ed it
        return str(out)
    copy_ohlcv_tail(src, out, start)
    toml_path = src.with_suffix('.toml')
    if toml_path.exists():
        shutil.copyfile(toml_path, out.with_suffix('.toml'))
    return str(out)


# noinspection PyProtectedMember
def _chart_bars_tile_period(timeframe: str, chart_tf: str) -> bool:
    """Whether whole chart bars make up every period of a same-symbol context.

    TradingView builds an intraday-notated context on the chart's own instrument
    from the chart's bars only while ``timeframe`` is a whole multiple of the
    chart's: every period boundary then falls on a chart bar boundary. A period of
    any other intraday timeframe ends inside a chart bar, and TradingView builds it
    from finer data instead. Measured on BINANCE:BTCUSDT@30 with ``"375"``
    (2026-12-05): the periods restart at every day's 00:00 (00:00, 06:15, 12:30,
    18:45, the last one 315 minutes), and the 00:00 period closes at the price of
    06:15, which no 30-minute bar closes at. No fold of chart bars can produce
    that, so such a context needs a feed of its own, just like another symbol;
    given TradingView's ``"375"`` series as its feed, PyneCore matched every field
    on all 33784 common bars.

    D/W/M and tick timeframes answer ``True``, leaving them to the notation rules
    of :func:`_derives_from_chart_feed`.

    :param timeframe: The context's timeframe.
    :param chart_tf: The chart's timeframe.
    :return: ``False`` only for an intraday timeframe that is not a whole
        multiple of ``chart_tf``.
    """
    try:
        if timeframe_lib._process_tf(timeframe)[0] not in ('S', ''):
            return True
        return timeframe_lib._in_seconds(timeframe) % timeframe_lib._in_seconds(chart_tf) == 0
    except (AssertionError, ValueError):
        return True


# noinspection PyProtectedMember
def _derives_from_chart_feed(symbol: str, timeframe: str, is_ltf: bool,
                             chart_symbol: str, chart_tf: str) -> bool:
    """Whether a security context is served by resampling the chart's own feed.

    TradingView builds an INTRADAY-notated context on the chart's instrument by
    aggregating the chart's own bars, as long as its timeframe is a whole multiple
    of the chart's (:func:`_chart_bars_tile_period`; a ``"375"`` period on a 30m
    chart ends inside a chart bar, so it needs a feed of its own): measured with
    ``bar_index`` and ``time`` read inside the context, such a context holds exactly
    ``ceil(chart_bars / (sec_tf / chart_tf))`` bars, starts at the chart's first
    bar and has neither pre-chart values nor pre-chart forward-fill. Its volume
    is the plain sum of the chart bars' volumes, which a separately downloaded
    feed at the context resolution does NOT reproduce (measured ~9e-7 relative
    on BTCUSDT@360). So the chart feed is not merely a convenient stand-in here,
    it is the more faithful source.

    A ``D``/``W``/``M``-notated context is a different feed with the
    instrument's full history and pre-chart forward-fill, so it is excluded —
    the split follows the NOTATION, which makes ``"1440"`` and ``"D"``
    behave differently despite the equal nominal resolution.

    :param symbol: The context's resolved symbol.
    :param timeframe: The context's resolved timeframe.
    :param is_ltf: ``True`` for ``request.security_lower_tf()``, which needs
        sub-bars the chart feed does not contain.
    :param chart_symbol: The chart's ``PREFIX:TICKER``.
    :param chart_tf: The chart's timeframe.
    :return: ``True`` when the chart feed is the correct source.
    """
    if is_ltf or symbol != chart_symbol or not timeframe:
        return False
    # A TradingView timeframe carries its modifier as the trailing letter, and is
    # all-digits for plain minutes. Only minutes and seconds aggregate from time
    # bars: D/W/M read another feed and ticks have no duration to compare.
    if timeframe[-1] in 'DWMT':
        return False
    try:
        if timeframe_lib._in_seconds(timeframe) < timeframe_lib._in_seconds(chart_tf):
            return False
    except (AssertionError, ValueError):
        return False
    return _chart_bars_tile_period(timeframe, chart_tf)


@dataclass(frozen=True)
class SecurityRequirement:
    """A single ``request.security()`` / ``request.security_lower_tf()`` data
    dependency extracted statically from a script's ``__security_contexts__``.

    :ivar sec_id: The transformer-assigned security context id.
    :ivar symbol: Resolved symbol string, or ``None`` when it is only known at
        runtime (computed from a variable/series/function parameter).
    :ivar timeframe: Resolved timeframe string (``''`` already normalized to the
        chart timeframe), or ``None`` when only known at runtime.
    :ivar is_ltf: ``True`` for ``request.security_lower_tf()`` (lower timeframe).
    :ivar ignore_invalid_symbol: ``True`` when the call passes
        ``ignore_invalid_symbol=true`` (missing data is tolerated, not an error).
    :ivar from_library: ``True`` when the context comes from an imported library
        module rather than the main script.
    :ivar has_security_mapping: ``True`` when a matching ``--security`` key was
        provided for this symbol/timeframe.
    :ivar derived_from_chart: ``True`` when the context is served by resampling
        the chart's own feed (:func:`_derives_from_chart_feed`) and therefore
        needs no data of its own.
    :ivar has_global_map: ``True`` when the global ``config/symbol_map.toml``
        maps this symbol (optionally per-timeframe).
    :ivar mapped_provider: Provider name of the global-map hit, or ``None``.
    :ivar mapped_native_symbol: Provider-native symbol of the global-map hit,
        or ``None``.
    :ivar mapped_file: The ``.ohlcv`` path derived from the global-map hit via
        ``ProviderPlugin.get_ohlcv_path`` (backtest), or ``None``.
    :ivar mapped_file_exists: ``True`` when :attr:`mapped_file` exists on disk.
    :ivar download_suggestion: A ready-to-run ``pyne data download`` command for
        the mapped-but-missing file, or ``None``.
    :ivar file_suggestions: Existing ``.ohlcv`` file stems in the data dir whose
        ticker matches this symbol (ignoring the exchange prefix) — candidate
        sources when there is no global-map hit.
    """
    sec_id: str
    symbol: str | None
    timeframe: str | None
    is_ltf: bool
    ignore_invalid_symbol: bool
    from_library: bool
    has_security_mapping: bool
    derived_from_chart: bool = False
    has_global_map: bool = False
    mapped_provider: str | None = None
    mapped_native_symbol: str | None = None
    mapped_file: str | None = None
    mapped_file_exists: bool = False
    download_suggestion: str | None = None
    file_suggestions: list[str] = dataclasses_field(default_factory=list)


@dataclass(frozen=True)
class DataRequirements:
    """Classified data dependencies of a script, relative to a chart symbol/TF.

    Each bucket holds the :class:`SecurityRequirement` entries that fall into it.
    See :meth:`ScriptRunner.list_data_requirements` for the classification rules.
    """
    chart_symbol: str
    chart_tf: str
    chart_main: list[SecurityRequirement]
    same_symbol_other_tf: list[SecurityRequirement]
    cross_symbol: list[SecurityRequirement]
    dynamic: list[SecurityRequirement]


# noinspection PyProtectedMember
def _tick_result(candle: OHLCV, body_ran: bool, is_strat: bool, position) -> tuple:
    """
    The item ``run_iter(yield_ticks=True)`` yields for an intra-bar live update.

    Every update is yielded, so the forming candle can be drawn on each one. When
    the body did not run on it (a strategy without ``calc_on_every_tick``), the
    plot data is empty and a strategy's trade list too: nothing was calculated on
    the update, and the runner's own containers still hold an earlier bar's values.

    :param candle: The live update.
    :param body_ran: Whether the body executed on this update.
    :param is_strat: Whether the script is a strategy.
    :param position: The strategy's position, ``None`` for other scripts.
    :return: ``(candle, plot_data)``, or ``(candle, plot_data, trades)`` for a strategy.
    """
    if not is_strat:
        return candle, (lib._plot_data if body_ran else {})
    if body_ran and position is not None:
        return candle, lib._plot_data, position.new_closed_trades
    return candle, {}, []


# noinspection PyProtectedMember
def _drop_discarded_run(drawing_snapshot: DrawingSnapshot) -> None:
    """
    Undo what a discarded body execution left behind.

    A bar's body runs again after every calc_on_order_fills fill and on every
    live intra-bar tick, and only the last run counts.

    :param drawing_snapshot: Snapshot taken before the bar's first execution
    """
    drawing_snapshot.restore()
    # A repeated title is numbered against the bar's own plot data, so without
    # this a re-executed bar exported the FIRST run's value under the real title
    # and the later runs as ``<title> 0``, ``<title> 1`` columns of their own.
    lib._plot_data.clear()
    lib._viz_dyn.clear()
    lib._viz_seq.clear()
    lib._plot_ids.clear()


def _security_group(sid: str, contexts: dict) -> tuple[str, int] | None:
    """The merge group of a context, qualified by the module that declared it.

    The transformer numbers ``group`` ordinals per module, while the runner
    merges the contexts of the script and of every library it imports into one
    map — two modules' group 0 are unrelated feeds. The sid's module part
    (``sec·<module hash>``) keeps them apart.

    :param sid: The context's id.
    :param contexts: ``__security_contexts__``.
    :return: ``(module part of the sid, ordinal)``, or None for an ungrouped context.
    """
    group = contexts.get(sid, {}).get('group')
    if group is None:
        return None
    return sid.rpartition('\xb7')[0], group


def _security_cyclic_groups(contexts: dict, states: dict) -> set[tuple[str, int]]:
    """Context groups that must NOT be merged, because merging would deadlock.

    A child publishes its own values and waits on its peers' rings, and what
    keeps that free of deadlock is that a consumer only waits for producers
    whose write site precedes its own read. Merging POOLS the dependencies of a
    group: a context with no producer of its own inherits its group-mates'.
    When two groups then depend on each other, each child has to wait for a
    value the other will only publish after the wait it is itself parked in.

    MEASURED shape (``test_032_dependent_cross_context``): a daily and a weekly
    context each read the other's group, so the daily child stops on its first
    bar waiting for the weekly one, which is waiting for the daily bars of that
    whole week.

    So the groups are laid over the dependency graph as units — every group as
    one node, every other context as its own — and each group sitting on a cycle
    is rejected. Rejecting all of them rather than just enough to break the cycle
    keeps the answer independent of the order the contexts start in.

    :param contexts: ``__security_contexts__``.
    :param states: The per-context runtime states (for the resolved ``depends``).
    :return: The groups (see :func:`_security_group`) that may not be merged.
    """
    unit_of: dict[str, tuple] = {}
    for sid in states:
        group = _security_group(sid, contexts)
        unit_of[sid] = ('g', group) if group is not None else ('s', sid)
    edges: dict[tuple, set[tuple]] = {}
    for sid, state in states.items():
        unit = unit_of[sid]
        for dep in state.depends:
            target = unit_of.get(dep)
            if target is None or target == unit:
                continue
            edges.setdefault(unit, set()).add(target)

    def _returns_to(start: tuple) -> bool:
        """Whether following the edges out of ``start`` leads back to it."""
        seen: set[tuple] = set()
        stack = list(edges.get(start, ()))
        while stack:
            node = stack.pop()
            if node == start:
                return True
            if node in seen:
                continue
            seen.add(node)
            stack.extend(edges.get(node, ()))
        return False

    return {unit[1] for unit in edges if unit[0] == 'g' and _returns_to(unit)}


def _security_merge_key(sid: str, contexts: dict, states: dict,
                        prepared: 'dict[str, tuple]'):
    """What a context must agree on to share a child process, or None.

    Two halves, because they answer to different things:

    * the FEED half — the resolved data source and the timeframe/lookahead shape
      the round protocol follows. It follows from the signal arguments, so a
      compile-time key that proves two contexts name the same feed proves this
      half; a difference here means that proof was wrong.
    * the BATCH half — whether the context's history runs as one batch round,
      and with which plan, whether it skips a period's developing re-ticks, plus
      the ``main()`` clone it runs. This does NOT follow from the feed:
      ``batch_eligible`` and ``dev_skip_active`` also ask whether the context has
      dependencies or consumers, so two contexts on one and the same feed can
      land in different round classes. A batched and a per-bar context cannot
      share one bar loop, and neither can two contexts whose developing rounds
      differ, so they simply do not group.

    Comparing the PREPARED result rather than the declaration is what makes this
    a runtime check: two contexts whose signal arguments are syntactically
    identical but which nevertheless resolved differently get different keys and
    stay apart.

    :param sid: The context's id.
    :param contexts: ``__security_contexts__``.
    :param states: The per-context runtime states.
    :param prepared: The per-sid ``_prepare_security_context`` results.
    :return: ``(feed key, batch key)``, or None when the context is not prepared
        and so cannot be compared at all.
    """
    entry = prepared.get(sid)
    if entry is None:
        return None
    source, capacity, arena, spec = entry
    state = states[sid]
    # Every element compares with ``==`` and never raises: the data source is
    # normalised to its ``repr``, the rest are strings, an enum, bools and ints,
    # and ``DevBatchSpec`` is a frozen dataclass whose own fields compare the
    # same way (its chart window is ONE object shared by every context of a run,
    # so identity is the right answer for it).
    feed = (
        repr(source), str(state.timeframe), state.lookahead,
        state.chart_type, state.chart_type_warmup,
        state.is_ltf, state.plain_ltf, state.same_timeframe,
        state.na_on_developing, state.ltf_live_stream,
    )
    batch = (state.batch_target, capacity, arena, spec, state.dev_skip,
             contexts[sid].get('slice_main'))
    return feed, batch


def _security_merge_group(sid: str, all_sec_ids: list[str], contexts: dict,
                          states: dict, prepared: 'dict[str, tuple]', processes: dict,
                          no_process_ids: set, unresolved_ids: set,
                          ohlcv_paths: dict, missing_data: dict,
                          disabled: bool, cyclic_groups: set) -> 'list[str] | None':
    """The contexts that may share ONE child process with ``sid``.

    The transformer's ``group`` is the compile-time half: those contexts' signal
    arguments are syntactically identical at the same program point, so they
    resolve to the same feed. This is the runtime half — a member joins only when
    it is not chart-served or feedless and has not started yet. What else it
    must satisfy depends on which rule the group formed under:

    * ``group_stable`` — the key is the signal arguments themselves, walked up
      to the script entry, and they cannot change during a bar. A member
      therefore reads the seed's feed whether or not it has signalled, so an
      unresolved member JOINS and the chart resolves it from the seed (see
      ``_start`` in :func:`~pynecore.core.security.create_chart_protocol`). Once resolved its
      FEED key must equal the seed's — that is exactly what the compile-time proof says —
      so a difference there is a bug in the key rule and is raised rather than
      filtered away. Its BATCH key may legitimately differ (batch eligibility
      also depends on the context's dependencies and consumers), and then it
      simply does not join.
    * otherwise the key is only meaningful at the program point the signal
      stands at, so a member joins only once it has actually signalled and
      resolved to the very same thing.

    A member read only behind a branch is NOT held back. Pine evaluates every
    ``request.security()`` call regardless of the conditional around it, so
    computing a member's expression in the shared child is Pine-consistent — and
    in the clone the write block keeps the enclosing conditionals it had in
    ``main()`` anyway. What the lazy start still guarantees is what it is for: a
    context nothing reads costs no child process of its own.

    :param sid: The context about to be started.
    :param all_sec_ids: Every context id, in declaration order.
    :param contexts: ``__security_contexts__``.
    :param states: The per-context runtime states.
    :param prepared: The per-sid ``_prepare_security_context`` results.
    :param processes: The live ``sec_id -> Process`` map.
    :param no_process_ids: Chart-served and ignored contexts.
    :param unresolved_ids: Contexts still waiting for their runtime symbol/TF.
    :param ohlcv_paths: Resolved data source per context.
    :param missing_data: Per-context ``(symbol, timeframe)`` of a missing feed, if any.
    :param disabled: ``PYNE_NO_SECURITY_MERGE`` — one child per context.
    :param cyclic_groups: Groups merging would deadlock (see
        :func:`_security_cyclic_groups`).
    :return: Every member including ``sid``, or None for no merge.
    """
    if disabled or sid in no_process_ids or sid in processes:
        return None
    group = _security_group(sid, contexts)
    if group is None or group in cyclic_groups:
        return None
    stable = bool(contexts[sid].get('group_stable'))
    group_sids = [other for other in all_sec_ids
                  if _security_group(other, contexts) == group]
    withheld_ids = unresolved_ids | {other for other, state in states.items()
                                     if state.gaps_pending}
    if any(states[other].depends & withheld_ids for other in group_sids):
        # A member depends on a context whose symbol, timeframe or gaps mode only
        # exists once its own signal runs, so it cannot be started with the group: the
        # child waits for that peer's registry record, which the chart sends at
        # a signal LATER in ``main()``. Merging pools that wait onto every
        # member, and the chart's read of the primary waits for all of them
        # (see ``_drive_pending``) — so the chart parks before it ever reaches
        # the signal the child is waiting for. Unmerged, only the member that
        # truly depends on the peer waits, and it is read after that signal.
        # The whole group is declined rather than just that member, so the
        # answer does not depend on the order the contexts start in.
        return None
    key = _security_merge_key(sid, contexts, states, prepared)
    if key is None:
        return None
    members = [sid]
    for other in all_sec_ids:
        if other == sid or _security_group(other, contexts) != group:
            continue
        if (other in no_process_ids or other in processes
                or states[other].started
                or missing_data.get(other) is not None):
            continue
        other_key = _security_merge_key(other, contexts, states, prepared)
        if stable:
            if other_key is None:
                # Not resolved yet. The chart adopts it from the seed and asks
                # again; only then is there a key to compare.
                members.append(other)
                continue
            if other_key[0] != key[0]:
                raise RuntimeError(
                    f"security contexts '{sid}' and '{other}' were proved to "
                    f"name the same feed at compile time but resolved "
                    f"differently ({key[0]!r} vs {other_key[0]!r})"
                )
            if other_key[1] != key[1]:
                continue
            members.append(other)
            continue
        if other in unresolved_ids or ohlcv_paths.get(other) is None:
            continue
        if other_key != key:
            continue
        members.append(other)
    return members if len(members) > 1 else None


def _security_spawn_maps(sid: str, members: 'list[str] | None', contexts: dict,
                         states: dict, prepared: 'dict[str, tuple]', consumers: dict,
                         capacity: int, arena: int) -> tuple:
    """Build the per-member spawn arguments of one security child process.

    One child serves either a single context or a whole group; everything the
    members do not share travels as a map keyed by sid, so each of them keeps its
    own result block, ring, events and plain-OHLCV fast path. ``sid`` is the
    primary and comes first: its slot is the only one the chart schedules.

    :param sid: The primary context's id.
    :param members: The group's members, or None for a lone context.
    :param contexts: ``__security_contexts__``.
    :param states: The per-context runtime states.
    :param prepared: The per-sid ``_prepare_security_context`` results.
    :param consumers: Sids consuming each context.
    :param capacity: The primary's chart-consumed ring capacity.
    :param arena: The primary's chart-consumed ring arena size.
    :return: ``(served, ohlcv_fields, ohlcv_tuple, slice_main, capacities,
        arenas, ready_events, done_events, member_consumers, watch_events)``.
    """
    served = [sid] + [m for m in (members or ()) if m != sid]
    # Plain-OHLCV fast path: a context whose expression is only raw price series
    # is served straight from each bar in the child, skipping the per-bar main()
    # re-run (SecurityTransformer records the field list per context).
    ohlcv_fields = {m: contexts[m].get('ohlcv_fields') for m in served}
    ohlcv_tuple = {m: bool(contexts[m].get('ohlcv_tuple')) for m in served}
    capacities = {sid: capacity}
    arenas = {sid: arena}
    for member in served[1:]:
        entry = prepared.get(member)
        capacities[member] = entry[1] if entry else 0
        arenas[member] = entry[2] if entry else 0
    ready_events = {m: states[m].data_ready for m in served}
    done_events = {m: states[m].done_event for m in served}
    watch_events: list = []
    for member in served:
        watch_events.append(states[member].data_ready)
        watch_events.append(states[member].done_event)
    return (served, ohlcv_fields, ohlcv_tuple,
            # One clone serves the whole group — it holds every member's write
            # block — so the primary's name is the group's.
            contexts[sid].get('slice_main'),
            capacities, arenas, ready_events, done_events,
            {m: consumers.get(m, []) for m in served}, tuple(watch_events))


def _join_security_processes(processes: dict) -> None:
    """Join every security child, terminating whatever outlives its grace period.

    One process can serve a whole context group, so the same object shows up
    under every member's sid — each is joined exactly once.

    :param processes: The live ``sec_id -> Process`` map.
    """
    joined: set[int] = set()
    for proc in processes.values():
        if id(proc) in joined:
            continue
        joined.add(id(proc))
        proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()


class ScriptRunner:
    """
    Script runner
    """

    __slots__ = ('script_module', 'script', 'ohlcv_iter', '_calc_bars_from_calls', '_probe_last_bar',
                 '_probe_feed_requests', '_probe_dynamic_first',
                 'syminfo', 'update_syminfo_every_run', 'bar_index', 'tz', 'plot_writer', 'strat_writer',
                 'trades_writer', 'last_bar_index', 'last_bar_time',
                 'viz_writer', 'viz_journal', '_viz_shadow', 'viz_events',
                 'first_price', 'last_price', '_trade_num',
                 '_script_path', '_security_data', '_magnifier_iter', '_magnifier_source_tf',
                 '_chart_provider_name', '_chart_provider_instance', '_chart_data_path',
                 '_time_from', '_sec_syminfos', '_chart_type_warmup', '_missing_sec_data',
                 '_signal_rate_sources_fn', '_sec_begin_bar_fn', '_sec_end_bar_fn',
                 '_broker_plugin', '_order_sync_engine', '_broker_event_loop',
                 '_engine_event_stream_future', '_quarantine_resume_watch_future',
                 '_clock_guard', '_clock_watch_future',
                 '_restart_settle_waited',
                 '_broker_stop_settle_s', 'broker_stop_settled', '_broker_stop_settle_ran',
                 '_broker_store_ctx', '_log_ohlcv', '_price_decimals',
                 '_config_dir', '_events_dir', '_symbol_map', '_script_timeframe',
                 '_chart_bar_window',
                 'broker_balance', '_sim_logged_open_ids', '_inputs', '_settings', '_live',
                 '_live_history_trades', '_history_as_of', '_live_clock', '_profiler')

    # noinspection PyProtectedMember
    def __init__(self, script_path: Path, ohlcv_iter: Iterable[OHLCV], syminfo: SymInfo, *,
                 plot_path: Path | None = None, strat_path: Path | None = None,
                 trade_path: Path | None = None,
                 viz_path: Path | None = None, viz_journal: bool = False,
                 update_syminfo_every_run: bool = False, last_bar_index: int | None = None,
                 last_bar_time: int | None = None,
                 live: bool = False,
                 live_history_trades: bool = False,
                 history_as_of: int | None = None,
                 live_clock: Callable[[], float] | None = None,
                 inputs: dict[str, Any] | None = None,
                 settings: dict[str, Any] | None = None,
                 security_data: 'dict[str, str | Path | PluginSymbol] | None' = None,
                 magnifier_iter: Iterable[OHLCV] | None = None,
                 magnifier_source_tf: str | None = None,
                 broker_plugin: 'BrokerPlugin | None' = None,
                 broker_event_loop: 'asyncio.AbstractEventLoop | None' = None,
                 broker_store_ctx: 'RunContext | None' = None,
                 broker_stop_settle_s: float = 0.0,
                 log_ohlcv: bool = False,
                 chart_provider_name: str | None = None,
                 chart_provider_instance: Any = None,
                 time_from: datetime | None = None,
                 chart_data_path: Path | None = None,
                 chart_bar_window: 'ChartBarWindow | None' = None,
                 config_dir: Path | None = None,
                 events_dir: Path | None = None,
                 profile_path: Path | None = None):
        """
        Initialize the script runner

        :param script_path: The path to the script to run
        :param ohlcv_iter: Iterator of OHLCV data
        :param chart_bar_window: The window ``ohlcv_iter`` was produced from
                                 (:class:`ChartBarWindow`), when it was — the
                                 caller's own window over its static feed. A
                                 ``lookahead_on`` higher-timeframe security
                                 context hands it to its child process, which
                                 reproduces the chart's bars from it to replay
                                 its whole historical round sequence while
                                 running ahead of the chart. ``None`` disables
                                 that.
        :param syminfo: Symbol information
        :param plot_path: Path to save the plot data
        :param strat_path: Path to save the strategy results
        :param trade_path: Path to save the trade data of the strategy
        :param viz_path: Path to write the plot/drawing visual data (NDJSON). ``None`` disables
                         file output; a ``viz_events`` callback still receives journal events
                         when ``viz_journal`` is set.
        :param viz_journal: If true, diff the live drawings every bar and emit
                            create/update/delete events (to the file and/or ``viz_events``)
        :param update_syminfo_every_run: If it is needed to update the syminfo lib in every run,
                                         needed for parallel script executions
        :param last_bar_index: Index of the last bar of the historical data, which Pine reports
                               as ``last_bar_index`` on every historical bar. ``None`` takes it
                               from a list or tuple ``ohlcv_iter``; for any other iterable it
                               tracks the current bar, as on a realtime bar. Ignored with a
                               ``magnifier_iter``: the chart is then the aggregated feed, and
                               its last bar is counted from ``chart_bar_window`` (see
                               :meth:`~ScriptRunner._magnified_chart_extent`)
        :param last_bar_time: UNIX time (ms) of the last bar of the historical data, reported as
                              ``last_bar_time`` on every historical bar. ``None`` takes it from a
                              list or tuple ``ohlcv_iter``; for any other iterable it tracks the
                              current bar, as on a realtime bar. Ignored with a
                              ``magnifier_iter``, like ``last_bar_index``
        :param live: Run in live mode. ``ohlcv_iter`` then yields the historical (warmup)
                     bars, then :data:`LIVE_TRANSITION`, then the live updates: ``OHLCV`` with
                     ``is_closed=False`` for each intra-bar tick and ``is_closed=True`` when the
                     bar closes. A closed live bar is executed and yielded as soon as it
                     arrives, while a historical bar is held until the next item shows
                     whether it was the last one. Strategy orders start at the transition:
                     the warmup bars only build the script's state, unless
                     ``live_history_trades`` is set. A closed live bar delivered too late
                     to be the live edge (:func:`~pynecore.core.live_timing.is_catch_up`,
                     judged by ``live_clock``) is a catch-up bar, replayed after an outage
                     or a slow reconnect: under the same condition it only builds state
                     too, and a broker run leaves the venue untouched on it. An intra-bar
                     update processed past its slot's close deadline
                     (:func:`~pynecore.core.live_timing.is_stale_update`) is held the
                     same way. The first fresh bar or update trades again.
        :param live_history_trades: Paper trading in live mode: let the strategy trade on the
                                    warmup bars too, as a backtest that the live phase then
                                    continues, position and all. Off by default, so a live run
                                    starts flat at the transition. Not available with
                                    ``broker_plugin``: a broker run trades for real, and only
                                    what it really trades may enter its record. The last warmup
                                    bar places no orders while its period has not ended yet:
                                    it is the bar the live feed goes on forming, and an order
                                    placed on its partial data could fill at a price from before
                                    it was placed.
        :param history_as_of: UNIX time (ms) no later than the moment the historical bars of a
                              live feed were downloaded. With ``live_history_trades`` the last
                              downloaded bar counts as partial when its period had not ended by
                              then, however late the warmup reaches it. ``None`` takes the time
                              the runner is created.
        :param live_clock: Returns the current UNIX time in milliseconds; a live run judges
                           by it whether a closed bar is a catch-up bar. ``None`` reads the
                           system clock. A feed replayed on a timeline of its own passes the
                           time that timeline is at.
        :param inputs: Optional dictionary of input values to pass to the script, keyed by
                       the ``main()`` parameter name; overrides values from .toml files
        :param settings: Optional dictionary of script settings (decorator arguments such as
                         ``initial_capital``); overrides values from .toml files
        :param security_data: Optional dict mapping ``"[SYMBOL:]TIMEFRAME"`` keys to
                              OHLCV file paths for request.security() contexts.
                              Examples: ``{"1D": "path/to/daily.ohlcv"}`` or
                              ``{"AAPL:1H": "path/to/aapl_1h.ohlcv"}``
        :param magnifier_iter: Optional sub-timeframe OHLCV iterator for bar magnifier mode.
                               When provided with use_bar_magnifier=true, order fills are checked
                               against each sub-bar for more accurate backtesting.
        :param magnifier_source_tf: Timeframe string of the ``magnifier_iter`` data —
                               multi-period (nD/nW/nM) chart timeframes resolve a sub-bar
                               by its last instant (see the ``resampler`` module docs).
        :param broker_plugin: If set, the runner operates in **broker (live trading) mode**:
                              ``script.position`` is replaced by a :class:`BrokerPosition`,
                              ``strategy.*`` orders are dispatched through an
                              :class:`OrderSyncEngine`, and the simulator's order processing
                              is bypassed. The plugin also drives the OHLCV stream
                              (a :class:`BrokerPlugin` extends :class:`LiveProviderPlugin`).
        :param broker_event_loop: The shared ``asyncio`` event loop on which the broker plugin
                                  runs. Passed to the :class:`OrderSyncEngine` so that
                                  broker coroutines can be awaited from the runner thread
                                  via ``run_coroutine_threadsafe``.
        :param broker_store_ctx: Optional :class:`RunContext` from the unified
                                 :class:`~pynecore.core.broker.storage.BrokerStore`. When
                                 provided the engine persists envelope identity and
                                 parked-verification entries through it, and the runner
                                 heartbeats this context on every sync so crash detection
                                 works. ``None`` means no persistence
                                 (tests, backtests) — the ``run_tag`` is then derived
                                 locally from the plugin's ``account_id``. Caller owns
                                 the lifecycle: ``close()`` on shutdown.
        :param broker_stop_settle_s: How long a broker run stopped by
                                     :class:`KeyboardInterrupt` waits for the fills of the
                                     market orders it already dispatched, before its
                                     teardown stops the broker event stream. ``0`` skips
                                     the wait. The outcome is
                                     :attr:`~ScriptRunner.broker_stop_settled`.
        :param events_dir: Directory of the corporate event files ``request.dividends()``,
                           ``request.splits()`` and ``request.earnings()`` read
                           (:mod:`~pynecore.core.corporate_events`). ``None`` takes it from
                           the ``PYNE_EVENTS_DIR`` environment variable
        :param profile_path: Profile the run and write the per-line profile here (see
                             :mod:`pynecore.core.profiler`). Backtests only.
        :raises MissingFileError: If the script file does not exist
        :raises ScriptNotRunnableError: If the script is not Pyne code, has no ``main``
            function, or its ``main`` is not decorated with
            ``@script.[indicator|strategy|library]``
        :raises OSError: If the plot file could not be opened
        :raises InvalidOptionError: If ``live_history_trades`` is set outside live paper trading,
            or ``profile_path`` outside a backtest
        :raises ProfilerUnavailable: If profiling is asked for but not possible here
        """
        if profile_path is not None and (live or broker_plugin is not None):
            raise profile_option_error()
        if live_history_trades and (not live or broker_plugin is not None):
            raise history_trades_option_error()
        self._script_path = script_path
        self._profiler: 'RunProfiler | None' = None
        self._security_data = security_data or {}
        self._magnifier_iter = magnifier_iter
        self._magnifier_source_tf = magnifier_source_tf
        self._chart_bar_window = chart_bar_window
        self._log_ohlcv = log_ohlcv
        # Chart provider hooks — used in live mode by ``_resolve_security_data``
        # to translate Pine-style cross-symbol security keys to plugin-native
        # symbols (via ``provider.resolve_symbol``) when the user did not
        # supply an explicit ``--security`` mapping.
        self._chart_provider_name: str | None = chart_provider_name
        self._chart_provider_instance: Any = chart_provider_instance
        # Chart's own ``.ohlcv`` path (backtest/file mode). Used as the source
        # feed for a ``ticker.heikinashi()`` request on the chart's own symbol
        # when no explicit ``--security`` mapping supplies one — the runner is
        # otherwise handed only an OHLCV iterator, not a file the security child
        # can open. ``None`` in live/provider streaming mode (no static file).
        self._chart_data_path: Path | None = chart_data_path
        # Global workdir symbol map (``config/symbol_map.toml``): translates
        # TradingView-style ``request.security()`` symbols to provider-native
        # ones for backtest file resolution and live ``PluginSymbol`` building.
        # A missing/malformed file yields an empty map (never crashes a run).
        from .symbol_map import SymbolMap
        self._config_dir: Path | None = config_dir
        self._events_dir: Path | None = events_dir
        self._symbol_map: SymbolMap = SymbolMap.load(config_dir)
        # Expose the global map + running provider name on the chart provider
        # so its ``resolve_symbol`` can fall back to the global map (gated on a
        # matching provider) after the plugin's own ``config.symbol_map``.
        if chart_provider_instance is not None:
            try:
                chart_provider_instance.global_symbol_map = self._symbol_map
                chart_provider_instance.provider_name = chart_provider_name
            except (AttributeError, TypeError):
                pass
        # Chart-side ``--from`` (already datetime). Forwarded into every
        # live-mode :class:`PluginSymbol` so each security context's warmup
        # window inherits the chart's look-back range instead of the
        # hard-coded subprocess default.
        self._time_from: datetime | None = time_from
        # Cache for pre-fetched ``SymInfo`` per live-mode security sec_id —
        # populated by ``_prefetch_sec_syminfos`` and consumed by the
        # currency-rate plumbing on the chart side. Empty in backtest mode.
        self._sec_syminfos: 'dict[str, SymInfo]' = {}
        # Chart-type (``ticker.heikinashi()``) warmup feeds per sec_id: a
        # ``--security`` file for a context the CHART feed serves, whose only
        # job is to seed the transform's recurrence from the bars preceding the
        # chart (see :meth:`_resolve_security_data`). Empty without such a
        # mapping.
        self._chart_type_warmup: 'dict[str, str]' = {}
        # Runtime-resolved security contexts whose feed turned out to be
        # missing, mapped to the error their first read raises. A context whose
        # symbol or timeframe is only known at runtime may sit in a branch the
        # run never takes, so its resolution tolerates a missing feed; the
        # demand is only real at a ``__sec_read__``, and that is where the error
        # belongs. Empty whenever every resolved context has data.
        self._missing_sec_data: 'dict[str, tuple[str, str]]' = {}
        # Optional per-bar driver for ``__auto_rate_*`` rate-source
        # subprocesses. Installed by ``create_chart_protocol`` when any
        # auto-rate sec_ids exist; left as ``None`` for backtests / runs
        # without ``currency=`` conversions, so the bar loop short-circuits.
        self._signal_rate_sources_fn: 'Callable[[], None] | None' = None
        # Chart bar-cycle hooks of the security protocol. ``begin`` fixes the
        # round's tick instant before any ``__sec_signal__`` of the bar runs;
        # ``end`` runs after ``main()`` returns — INCLUDING after an early
        # ``return`` that skipped every write block and ``__sec_wait__`` — so a
        # chart-context producer's frontier still rises and the bar's remaining
        # live steps are driven to the end.
        self._sec_begin_bar_fn: 'Callable[[int, int, bool], None] | None' = None
        self._sec_end_bar_fn: 'Callable[[], None] | None' = None

        # Import lib module to set syminfo properties before script import
        from .. import lib

        # Set syminfo properties BEFORE importing the script
        # This ensures that timestamp() calls in default parameters use the correct timezone
        _set_lib_syminfo_properties(syminfo)

        # Apply programmatic overrides to the initial import. Security replicas
        # receive the complete resolved configuration of the script and its libraries.
        self._inputs: dict[str, Any] = dict(inputs) if inputs else {}
        self._settings: dict[str, Any] = dict(settings) if settings else {}

        # Now import the script (default parameters will use correct timezone)
        self.script_module = import_script(script_path, inputs=self._inputs,
                                           settings=self._settings)

        if not hasattr(self.script_module.main, 'script'):
            raise ScriptNotRunnableError(
                path=str(script_path),
                why="its `main` is not decorated with `@script.indicator`, "
                    "`@script.strategy` or `@script.library`")

        self.script: script = self.script_module.main.script

        if profile_path is not None:
            # Imported on demand: the profiler names lib internals, and the lib may
            # only be imported once the import hook is in place
            from .profiler import RunProfiler
            self._profiler = RunProfiler(self, profile_path)

        # Broker (live trading) mode setup.
        # Done before ohlcv_iter is consumed so the engine is ready before run_iter.
        self._broker_plugin: 'BrokerPlugin | None' = broker_plugin
        self._broker_event_loop: 'asyncio.AbstractEventLoop | None' = broker_event_loop
        self._broker_store_ctx: 'RunContext | None' = broker_store_ctx
        self._order_sync_engine: 'OrderSyncEngine | None' = None
        # Whether the restart settle already rode out its pre-script retries
        # (:meth:`_settle_restart_before_script`).
        self._restart_settle_waited = False
        self._engine_event_stream_future: Any = None
        self._quarantine_resume_watch_future: Any = None
        # Venue clock guard of a broker run (None in every other run), and its
        # watcher on the broker loop
        self._clock_guard: VenueClockGuard | None = None
        self._clock_watch_future: Any = None
        self._broker_stop_settle_s = broker_stop_settle_s
        # Whether the stop wait saw every dispatched market order filled; None
        # when the run was not stopped (or has no broker, or no wait was asked)
        self.broker_stop_settled: bool | None = None
        self._broker_stop_settle_ran = False
        self.broker_balance: dict[str, float] | None = None
        # Identities of open SimPosition trades already announced via
        # ``[SIM]`` logging — so each fill is narrated once in paper mode.
        self._sim_logged_open_ids: set[int] = set()
        if broker_plugin is not None:
            from pynecore.core.broker.position import BrokerPosition
            from pynecore.core.broker.run_identity import RunIdentity
            from pynecore.core.broker.sync_engine import OrderSyncEngine
            # Swap the simulator position for a live tracker. The
            # @script.strategy(...) decorator already attached a SimPosition;
            # in live broker mode the exchange is authoritative, so the
            # simulator is dropped entirely.
            self.script.position = BrokerPosition()
            if broker_store_ctx is not None:
                # Persistence-backed run: the CLI already opened a RunContext
                # via BrokerStore.open_run(), which computed the canonical
                # run_tag from the full RunIdentity.
                run_tag = broker_store_ctx.run_tag
            else:
                # No-persistence fallback (tests, single-shot backtests):
                # derive the run_tag locally so every sub-path still has a
                # stable id. The fallback identity uses the plugin's
                # ``account_id`` (``"default"`` when the plugin has not been
                # authenticated), matching what the persistence path would
                # compute.
                identity = RunIdentity(
                    strategy_id=script_path.stem,
                    symbol=str(syminfo.ticker),
                    timeframe=str(syminfo.period or ""),
                    account_id=broker_plugin.account_id,
                    label=None,
                )
                run_tag = identity.make_run_tag(
                    script_path.read_text(encoding='utf-8'),
                )
            self._order_sync_engine = OrderSyncEngine(
                broker=broker_plugin,
                position=self.script.position,  # type: ignore[arg-type]
                symbol=str(syminfo.ticker),
                run_tag=run_tag,
                event_loop=broker_event_loop,
                mintick=float(syminfo.mintick) if syminfo.mintick else 0.01,
                # Tick-grid factors for the native fail-safe rounding
                # (mintick == minmove / pricescale). Only forwarded when the
                # symbol carries a real mintick; otherwise the ``0`` sentinel
                # keeps the manager from snapping levels to the synthetic
                # 0.01 fallback grid above.
                minmove=float(syminfo.minmove) if syminfo.mintick else 0.0,
                pricescale=int(syminfo.pricescale) if syminfo.mintick else 0,
                store_ctx=broker_store_ctx,
                # Mirror exchange position state every bar. The exchange is
                # the source of truth — without per-sync reconciliation, an
                # externally-closed position (manual web-UI close, broker
                # liquidation) would never propagate back to ``position.size``,
                # leaving Pine convinced the bot is still in a trade and
                # blocking all subsequent entries.
                reconcile_every_n_syncs=1,
            )
            # Plugin-side access to the storage run: the Capital.com plugin
            # uses this for ``find_by_ref`` lookups, order upserts and audit
            # event logging without having the context threaded through every
            # ``execute_*`` signature.
            broker_plugin.store_ctx = broker_store_ctx

            # §2.6.7 native fail-safe actuator. The engine's
            # ``drive_native_failsafe`` (run once per ``sync``) drains the
            # worst-SL state machine into this dispatcher; without it the
            # fail-safe is state-only and no protective stop is ever placed
            # at the broker — for single-row partial brackets too. The
            # dispatcher is a pure PUT-or-raise actuator: the engine records
            # a put-success on a normal return and a put-failure on any
            # exception (see ``OrderSyncEngine.set_native_bracket_dispatcher``),
            # so this closure must not touch the record_* hooks. The plugin
            # PUT is async and must run on the broker loop, so it is marshalled
            # through the engine's own ``_run_async`` (identical loop + timeout
            # to every other broker call). Only wired when the plugin actually
            # provides the actuator — other plugins simply stay state-only.
            _failsafe_attr = getattr(broker_plugin, 'publish_native_failsafe_sl', None)
            if _failsafe_attr is not None:
                _failsafe_publish = _failsafe_attr
                _engine = cast('OrderSyncEngine', self._order_sync_engine)

                # noinspection PyProtectedMember
                def _native_failsafe_dispatcher(snapshot):
                    _engine._run_async(_failsafe_publish(snapshot))

                _engine.set_native_bracket_dispatcher(
                    _native_failsafe_dispatcher,
                )

            # §2.6.7 native fail-safe recovery feed (the reverse channel of
            # the dispatcher above). The plugin's reconcile pass observes the
            # broker-side bracket levels per live position; this sink routes
            # them into the engine so a parent stuck in DEGRADING — a restart
            # replay, or a PUT retry whose success the broker could not confirm
            # directly — flips back to HEALTHY once the desired worst-SL is
            # observed in place. Without it the stale-window timer escalates
            # DEGRADING -> DEGRADED in seconds and blocks new entries / brackets
            # until a manual reset. The reconcile pass runs on the broker
            # event-loop thread, so the sink is the engine's thread-safe
            # ``enqueue_native_bracket_observed`` (it queues; the main thread
            # applies it in ``drive_native_failsafe``) — calling
            # ``record_native_bracket_observed`` directly here would race the
            # main-thread worst-SL machinery. Installed unconditionally: the
            # attribute defaults to ``None`` on the base, plugins opt in by
            # calling it, and the engine drops snapshots for refs it does not
            # track at drain time.
            broker_plugin.native_failsafe_observed_sink = (
                cast('OrderSyncEngine', self._order_sync_engine).enqueue_native_bracket_observed
            )
            # §2.6.7 withheld signal: the plugin's complete set of parents whose
            # stop it keeps off the venue on purpose. The engine keeps the latest
            # set and applies it before every new-entry admission, so new entries
            # stay blocked while the venue carries no stop for such a parent. The
            # setter is thread-safe (one reference assignment); installed
            # unconditionally like the feed above.
            broker_plugin.native_failsafe_withheld_sink = (
                cast('OrderSyncEngine', self._order_sync_engine).set_native_failsafe_withheld
            )

            # Quarantine latch for the disappearance tracking's ``stop``
            # policy: trading stops but the process (and the plugin's event
            # stream) stays alive. Wired unconditionally, like the observed
            # sink above — the engine latch is idempotent and thread-safe from
            # the broker event-loop thread; plugins without disappearance
            # tracking simply never call it. Without this wiring the tracker
            # falls back to raising the UnexpectedCancelError signal, which the
            # engine answers with the same quarantine.
            engine = cast('OrderSyncEngine', self._order_sync_engine)
            broker_plugin.quarantine_sink = engine.record_quarantine
            broker_plugin.quarantine_release_sink = engine.end_quarantine_cause
            # The read side of the same latch: every plugin checks it at its
            # transport chokepoint, so an external-intervention quarantine also
            # stops the plugin's own background writes.
            broker_plugin.venue_writes_blocked = lambda: engine.venue_writes_blocked
            # The operator-resume boundary for the plugin's own intervention
            # judges: the engine applied the resume at construction, before the
            # plugin connects.
            broker_plugin.operator_resume_ts_ms = engine.operator_resume_ts_ms

            # Native bulk-cancel expected-cancel arm. A plugin whose
            # ``execute_cancel_all`` calls a single native endpoint (e.g. Bybit
            # ``POST /v5/order/cancel-all``) bypasses the engine's per-order
            # ``_dispatch_cancel``; without this hook the venue's follow-up
            # ``CANCELLED`` pushes would be misread as external cancels and trip
            # the ``on_unexpected_cancel`` quarantine on the engine's OWN bulk
            # cancel. The plugin calls this before the venue round-trip; the
            # marker rides the thread-safe event queue and is applied on the main
            # thread ahead of those pushes. Installed unconditionally — plugins
            # without a native bulk cancel never call it.
            broker_plugin.native_cancel_all_expected_sink = (
                cast('OrderSyncEngine', self._order_sync_engine).enqueue_native_cancel_all_expected
            )

            # Venue clock guard: measures the local clock against the venue's
            # (start_broker decides on it) and tells the plugin where in local
            # time the offset is proven small. Wired unconditionally: a plugin
            # whose venue gives no time keeps the default ``fetch_venue_time``
            # and the hook then always answers ``None``. A duck-typed plugin
            # without the method reads no venue time either.
            clock_guard = VenueClockGuard(
                getattr(broker_plugin, 'fetch_venue_time', None),
                venue=self._broker_name(),
                quarantine_sink=engine.record_quarantine,
                release_sink=engine.end_quarantine_cause,
            )
            self._clock_guard = clock_guard
            broker_plugin.venue_clock_bound_ms = clock_guard.bound

        self.ohlcv_iter = ohlcv_iter
        # The largest ``calc_bars_count`` of the script's static chart-feed
        # ``request.security`` calls, found by the probe of :meth:`_probe_calc_bars`;
        # 0 until then, and when no call limits the script.
        self._calc_bars_from_calls = 0
        # Set while :meth:`_probe_calc_bars` probes the chart's last bar alone
        self._probe_last_bar = False
        # The ``calc_bars_count`` of every static security call the probe found, by
        # the feed it resolved to (see :meth:`_calc_window_keep`)
        self._probe_feed_requests: dict[tuple, list[int | None]] = {}
        # Per feed no static call names, the ``calc_bars_count`` of the dynamic call
        # that ran first on it in the probe (see :meth:`_calc_window_keep`)
        self._probe_dynamic_first: dict[tuple, int | None] = {}
        self.syminfo = syminfo
        self.update_syminfo_every_run = update_syminfo_every_run
        # A list or tuple of bars knows its own end; a stream does not, and its bars are left
        # tracking the current one. In live mode the sequence also holds the live updates.
        if isinstance(ohlcv_iter, Sequence) and ohlcv_iter and not live:
            if last_bar_index is None:
                last_bar_index = len(ohlcv_iter) - 1
            if last_bar_time is None:
                last_bar_time = ohlcv_iter[-1].timestamp
        self.last_bar_index = last_bar_index
        self.last_bar_time = last_bar_time
        self._live = live
        self._live_history_trades = live_history_trades
        self._history_as_of = (history_as_of if history_as_of is not None
                               else int(time.time() * 1000))
        self._live_clock = live_clock if live_clock is not None else _wall_clock_ms
        # Pre-increment scheme: bumped at the start of each bar's processing
        # (warmup, live, security loops). Starting at -1 keeps the first
        # processed bar at index 0 — matches Pine ``bar_index`` semantics.
        self.bar_index = -1

        # Precompute price decimals from ``syminfo.mintick`` so live OHLCV
        # log lines keep a constant column width (fix-width ``%.*f``). The
        # Pine ``format.mintick`` path in ``lib.string.tostring`` strips
        # trailing zeros and would jitter the width, which is why we don't
        # route through it here.
        #
        # The decimal count comes from ``str(mintick)`` (Python's shortest
        # round-trip repr), so ``0.05`` yields ``2`` without exposing float
        # dust. ``pricescale`` cannot be used: for fractional tick grids the
        # generated symbol info stores ``pricescale = round(1 / mintick)``
        # with ``minmove = 1`` (e.g. ``mintick=0.05`` -> ``pricescale=20``),
        # so ``len(str(pricescale)) - 1`` would under-count decimals. When
        # ``mintick`` is missing/zero we fall back to 2 decimals (the broker
        # path uses a synthetic ``0.01`` tick for the same case).
        _mintick = getattr(syminfo, 'mintick', 0.0) or 0.0
        self._price_decimals = mintick_decimals(_mintick) if _mintick > 0 else 2

        self.tz = lib._parse_timezone(syminfo.timezone)
        if magnifier_iter is not None and not live:
            self.last_bar_index, self.last_bar_time = self._magnified_chart_extent()

        # Script-level higher timeframe: ``indicator(..., timeframe='W')`` runs the
        # body once per completed weekly bar built from the chart feed, not once per
        # chart bar (see :mod:`pynecore.core.script_timeframe`). A script timeframe
        # equal to the chart's is a plain run; a lower one is rejected there.
        # Built before the output writers so a rejected timeframe leaves no open file.
        self._script_timeframe: 'ScriptTimeframe | None' = None
        script_tf = self.script.timeframe
        if script_tf:
            script_tf_sec = _try_in_seconds(script_tf)
            if script_tf_sec is None:
                raise InvalidTimeframeError(timeframe=script_tf)
            chart_tf = str(syminfo.period)
            # Modifier included: '1D' and '1440' are the same number of seconds
            # but not the same grid, so a daily script on a 1440-minute chart is
            # a higher-timeframe run, not a plain one.
            if ((script_tf_sec, timeframe_lib._process_tf(script_tf)[0])
                    != (_try_in_seconds(chart_tf), timeframe_lib._process_tf(chart_tf)[0])):
                self._script_timeframe = ScriptTimeframe(
                    script_tf, self.script.timeframe_gaps, chart_tf, syminfo, self.tz)

        # Initialize tracking variables for statistics
        self.first_price: float | None = None
        self.last_price: float | None = None
        self._trade_num = 0

        self.plot_writer = CSVWriter(plot_path) if plot_path else None
        # Visual data (plot styles + drawings) NDJSON writer. Journaling can also
        # run without a file: ``_viz_shadow`` drives the per-bar diff whose events
        # are handed to the ``viz_events`` callback (set by the caller).
        self.viz_writer = VizWriter(viz_path) if viz_path else None
        self.viz_journal = viz_journal
        self._viz_shadow: dict | None = {} if viz_journal else None
        self.viz_events: Callable[[list[dict]], None] | None = None
        # Money columns are reported in the account currency the strategy declared, prices
        # in the symbol's own — a price is a quote, not an amount, and does not convert.
        _account_currency = str(getattr(self.script, 'currency', 'NONE'))
        if _account_currency == 'NONE':
            _account_currency = syminfo.currency
        self.strat_writer = CSVWriter(strat_path, headers=(
            "Metric",
            f"All {_account_currency}", "All %",
            f"Long {_account_currency}", "Long %",
            f"Short {_account_currency}", "Short %",
        )) if strat_path else None
        self.trades_writer = CSVWriter(trade_path, headers=(
            "Trade #", "Bar Index", "Type", "Signal", "Date/Time", f"Price {syminfo.currency}",
            "Contracts", f"Profit {_account_currency}", "Profit %",
            f"Cumulative profit {_account_currency}", "Cumulative profit %",
            f"Run-up {_account_currency}", "Run-up %", f"Drawdown {_account_currency}",
            "Drawdown %",
        )) if trade_path else None


    def _chart_bar_times(self, first_time_ms: int,
                         last_time_ms: int | None) -> 'Iterator[int] | None':
        """
        Replay the chart bar open times of this run, when they are on disk.

        Lets :meth:`ScriptTimeframe.prepare` count the higher-timeframe bars the
        feed really contains instead of the scheduled ones (a market holiday or
        a data gap has no bar). ``None`` whenever the feed is not a file (live
        provider) or its end is unknown.

        :param first_time_ms: First chart bar's open time in milliseconds.
        :param last_time_ms: Last chart bar's open time in milliseconds.
        :return: Iterator of chart bar open times, or ``None``.
        """
        if self._chart_data_path is None or last_time_ms is None:
            return None
        return _iter_chart_bar_times(Path(self._chart_data_path),
                                     first_time_ms, last_time_ms)

    # === Broker startup ====================================================

    # noinspection PyProtectedMember
    def start_broker(self) -> None:
        """Start broker-side I/O after construction.

        Kept out of ``__init__`` so the caller can finish ``Loading PyneCore``
        (script import + runner setup) before any broker logs appear:

        1. Schedule :meth:`OrderSyncEngine.run_event_stream` on the broker
           event loop. Without this task, fill events never reach
           :meth:`BrokerPosition.record_fill` and ``position.size`` stays
           at 0 — the script then keeps re-entering on every flat-only
           branch tick because it never sees its own already-open position.
        2. Start measuring the local clock against the venue's on the broker
           loop (:meth:`_start_venue_clock_probe`). The measurement runs beside
           the replay and the reconcile, never ahead of them, and its result is
           logged as soon as it is taken, so it shows before the reconcile's
           own retries.
        3. Replay the pending defensive closes and run the startup reconcile.
           Adopts the exchange's authoritative
           state (``get_position`` → ``BrokerPosition.size``/``avg_price``,
           ``get_open_orders`` → ``_order_mapping``) before the first bar
           runs. Without this, a fresh process restart with an open
           exchange position would see ``position_size == 0`` in Pine and
           re-enter — opening a *second* position alongside the existing
           one.
        4. Decide on the clock (:meth:`_decide_venue_clock`), now that the
           run's venue state is known, and start the clock watcher. A run that
           holds something on the venue waits for the measurement at most
           :data:`CLOCK_SAMPLE_TIMEOUT_S` after it started, and without an
           answer starts with its new entries blocked, so its exits do not wait
           for the clock; a run that holds nothing waits until the venue
           answers (:meth:`_measure_venue_clock`). A local clock that stepped
           during or after the measurement is measured again first, at most
           :data:`CLOCK_STARTUP_REMEASURES` times: the decision rests on the
           clock the run starts with.

        No-op when not in broker mode.

        :raises VenueClockOffsetError: When the clock is proven off the venue's,
            or the venue time cannot be read, and the run holds nothing on the
            venue; the broker tasks this call started are stopped first.
        """
        if self._order_sync_engine is None:
            return
        engine = cast('OrderSyncEngine', self._order_sync_engine)
        # The startup reconcile books what the venue did while no process ran
        # (a close an earlier process journaled closes the restored trades it
        # holds), and that bookkeeping reads the script's capital through
        # ``strategy.equity``: the script is bound before the first bar binds it
        # again.
        lib._script = self.script
        # Plugin ``connect()`` (run during ``live_ohlcv_generator``) may have
        # mutated the ``envelopes`` / ``pending_verifications`` tables via
        # ``_retire_startup_orphans``. The engine cached both replays in its
        # ``__init__``, so refresh the in-memory anchors here BEFORE the
        # first dispatch to avoid popping a stale ``bar_ts_ms`` that resurrects
        # a just-retired ``client_order_id`` onto a row whose ``closed_ts_ms``
        # is still set.
        engine.refresh_anchors_from_store()
        loop = self._broker_event_loop
        if loop is not None:
            self._engine_event_stream_future = asyncio.run_coroutine_threadsafe(
                engine.run_event_stream(),
                loop,
            )
            # Picks up an operator ``pyne broker resume`` while the main thread
            # waits for market data (a closed market sends no updates).
            self._quarantine_resume_watch_future = asyncio.run_coroutine_threadsafe(
                engine.run_quarantine_resume_watch(),
                loop,
            )
        clock = cast(VenueClockGuard, self._clock_guard)
        # The clock is measured on the broker loop while the replay and the
        # reconcile run: its result is logged as soon as it is taken, ahead of
        # the reconcile's own retries, and a venue time that does not answer
        # holds up neither of them
        probe, probe_started_s = self._start_venue_clock_probe(clock)
        try:
            # Defensive-close pending markers from prior process instances
            # must be re-armed (or dropped, if the FILL already settled)
            # BEFORE the startup reconcile so the reconcile snapshot reflects
            # the in-flight-close set the engine should preserve through
            # ``_active_intents``. Without the replay a fresh process could
            # treat a flat exchange as an external flatten and re-enter on
            # the next bar against a position the previous instance was
            # already closing defensively.
            engine._replay_pending_defensive_closes()
            self._startup_reconcile(engine)
        except BaseException:
            probe.cancel()
            raise
        measurement, unreadable = self._settle_venue_clock(
            clock, probe, probe_started_s, engine.holds_venue_footprint())
        if not self._decide_venue_clock(clock, engine, measurement, unreadable):
            return
        if loop is not None:
            self._clock_watch_future = asyncio.run_coroutine_threadsafe(clock.run(), loop)

    def _start_venue_clock_probe(
            self, clock: VenueClockGuard,
    ) -> tuple['concurrent.futures.Future[ClockMeasurement | None]', float]:
        """Start the startup measurement of the venue clock on the broker loop.

        Without a broker loop (tests, single-shot runs) it is taken at once, on
        a loop of its own.

        :param clock: The run's venue clock guard.
        :return: The measurement's future, and the monotonic time it started.
        """
        started_s = time.monotonic()
        loop = self._broker_event_loop
        if loop is not None:
            return asyncio.run_coroutine_threadsafe(self._probe_venue_clock(clock), loop), started_s
        probe: concurrent.futures.Future[ClockMeasurement | None] = concurrent.futures.Future()
        try:
            probe.set_result(asyncio.run(self._probe_venue_clock(clock)))
        except (ExchangeConnectionError, VenueTimeUnreadableError) as exc:
            probe.set_exception(exc)
        return probe, started_s

    def _settle_venue_clock(
            self, clock: VenueClockGuard,
            probe: 'concurrent.futures.Future[ClockMeasurement | None]', started_s: float,
            holds: bool,
    ) -> tuple[ClockMeasurement | None, str | None]:
        """Settle the startup measurement the clock decision rests on.

        Takes the started measurement (:meth:`_venue_clock_probe_result`). One
        the venue time did not answer in time leaves a run that holds something
        unreadable, so its exits do not wait for the clock; a run that holds
        nothing rides the fault out (:meth:`_measure_venue_clock`). Whichever
        way a measurement was taken, one the local clock stepped during or after
        is taken again, at most :data:`CLOCK_STARTUP_REMEASURES` times, and the
        last one is voided (:meth:`~ClockMeasurement.voided`) when the clock is
        still stepping: it proves nothing about the clock the run starts with.
        The settled measurement is recorded (:meth:`VenueClockGuard.record`). A
        measurement still running when the wait ends otherwise (an operator
        interrupt) is cancelled.

        :param clock: The run's venue clock guard.
        :param probe: The started measurement (:meth:`_start_venue_clock_probe`).
        :param started_s: The monotonic time it started.
        :param holds: Whether the run holds anything on the venue.
        :return: The measurement (``None`` when there is none), and why the
            venue time cannot be read (``None`` when it could).
        """
        measurement: ClockMeasurement | None = None
        try:
            for remeasures_left in range(CLOCK_STARTUP_REMEASURES, -1, -1):
                measurement, unreadable, unanswered = self._venue_clock_probe_result(
                    probe, started_s, holds)
                if unreadable is not None:
                    return None, unreadable
                if unanswered is not None:
                    if holds:
                        # The exits of what the run holds must not wait for the
                        # venue's clock: the run starts with new entries blocked,
                        # and the watcher keeps reading the clock and ends the block
                        return None, unanswered
                    try:
                        measurement = self._measure_venue_clock(clock)
                    except VenueTimeUnreadableError as exc:
                        broker_error("venue clock: %s", exc)
                        return None, str(exc)
                if measurement is None or not clock.stepped_since(measurement):
                    break
                if not remeasures_left:
                    broker_warning("venue clock not verified: the local clock kept stepping during "
                                   "the startup measurements — entries go on; the %s clock is "
                                   "measured again in %.0fs", self._broker_name(),
                                   CLOCK_CHECK_INTERVAL_S)
                    measurement = measurement.voided()
                    break
                # The decision must rest on the clock the run starts with
                broker_warning("venue clock: the local clock stepped during or after the startup "
                               "measurement — measuring the %s clock again", self._broker_name())
                probe, started_s = self._start_venue_clock_probe(clock)
        except BaseException:
            probe.cancel()
            raise
        if measurement is not None:
            clock.record(measurement)
        return measurement, None

    async def _probe_venue_clock(self, clock: VenueClockGuard) -> ClockMeasurement | None:
        """Take one startup measurement and log it (:meth:`VenueClockGuard.report`).

        :param clock: The run's venue clock guard.
        :return: The measurement, or ``None`` when the plugin reads no venue time.
        :raises ExchangeConnectionError: When every counted read failed with a
            transient fault.
        :raises VenueTimeUnreadableError: When the venue time cannot be read for
            a reason other than a transient fault.
        """
        measurement = await clock.measure(CLOCK_STARTUP_SAMPLES)
        if measurement is None:
            broker_warning("venue clock not verified: the %s plugin reads no venue time — the "
                           "bot cannot check that the local clock agrees with the venue's; keep "
                           "it NTP-synchronised", self._broker_name())
        else:
            clock.report(measurement)
        return measurement

    def _venue_clock_probe_result(
            self, probe: 'concurrent.futures.Future[ClockMeasurement | None]', started_s: float,
            holds: bool,
    ) -> tuple[ClockMeasurement | None, str | None, str | None]:
        """Wait for a startup measurement, without riding out a transient fault.

        A run that holds something on the venue waits no longer than
        :data:`CLOCK_SAMPLE_TIMEOUT_S` after the measurement started: its exits
        must not wait for a venue time that does not answer. A run that holds
        nothing waits for the whole series. A measurement still running then is
        cancelled and counts as a transient fault.

        :param probe: The measurement's future (:meth:`_start_venue_clock_probe`).
        :param started_s: The monotonic time the measurement started.
        :param holds: Whether the run holds anything on the venue.
        :return: The measurement (``None`` when there is none), why the venue
            time cannot be read (``None`` when it could), and the transient
            fault that kept it from answering (``None`` when it answered).
        """
        budget_s = (CLOCK_SAMPLE_TIMEOUT_S if holds
                    else CLOCK_SAMPLE_TIMEOUT_S * (CLOCK_STARTUP_SAMPLES + 2))
        concurrent.futures.wait([probe], timeout=max(0.0, started_s + budget_s - time.monotonic()))
        if probe.cancel():
            unanswered = f"the {self._broker_name()} time did not answer within {budget_s:g}s"
            broker_info("venue clock could not be read yet (%s)", unanswered)
            return None, None, unanswered
        try:
            measurement = probe.result()
        except VenueTimeUnreadableError as exc:
            broker_error("venue clock: %s", exc)
            return None, str(exc), None
        except ExchangeConnectionError as exc:
            broker_info("venue clock could not be read yet (%s)", exc)
            return None, None, str(exc)
        return measurement, None, None

    def _venue_clock_fault(self, exc: BaseException) -> str:
        """Describe a transient fault of the startup measurement for the operator."""
        if isinstance(exc, TimeoutError):
            return (f"the {self._broker_name()} time did not answer within "
                    f"{CLOCK_SAMPLE_TIMEOUT_S * (CLOCK_STARTUP_SAMPLES + 2):g}s")
        return str(exc)

    def _measure_venue_clock(self, clock: VenueClockGuard) -> ClockMeasurement | None:
        """Take the startup measurement of the venue clock, riding out transient faults.

        A transient fault of every counted read is retried with the startup
        reconcile's doubling wait until the venue answers or the operator
        interrupts; :meth:`start_broker` waits so only for a run that holds
        nothing on the venue. The measurement is logged
        (:meth:`VenueClockGuard.report`).

        :param clock: The run's venue clock guard.
        :return: The measurement, or ``None`` when the plugin reads no venue time.
        :raises VenueTimeUnreadableError: When the venue time cannot be read for
            a reason other than a transient fault.
        """
        delay = STARTUP_RECONCILE_RETRY_BASE_S
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                measurement = self._on_broker_loop(
                    self._probe_venue_clock(clock),
                    CLOCK_SAMPLE_TIMEOUT_S * (CLOCK_STARTUP_SAMPLES + 2))
                break
            except (ExchangeConnectionError, TimeoutError) as e:
                attempt += 1
                log = (broker_warning
                       if time.monotonic() - started >= STARTUP_RECONCILE_QUIET_S
                       else broker_info)
                log("venue clock could not be read yet (%s) — retry #%d in %.0fs before the "
                    "first bar", self._venue_clock_fault(e), attempt, delay)
                delay = ScriptRunner._wait_before_retry(delay)
        return measurement

    def _decide_venue_clock(self, clock: VenueClockGuard, engine: 'OrderSyncEngine',
                            measurement: ClockMeasurement | None,
                            unreadable: str | None) -> bool:
        """Decide on the startup measurement once the run's venue state is known.

        A clock proven within the bound, or not proven either way, starts the
        run (:meth:`VenueClockGuard.report` already warned about the latter). A
        clock proven beyond it, and a venue time that cannot be read, refuse a
        run that holds nothing on the venue
        (:meth:`~OrderSyncEngine.holds_venue_footprint`): its broker tasks are
        stopped and :class:`VenueClockOffsetError` is raised. A run that holds
        something starts with its new entries blocked (:meth:`VenueClockGuard.latch`),
        so its exits keep running.

        :param clock: The run's venue clock guard.
        :param engine: The run's sync engine, after the startup reconcile.
        :param measurement: The startup measurement, ``None`` when there is
            none.
        :param unreadable: Why the venue time could not be read, ``None`` when
            it could (or the plugin reads none).
        :return: Whether the clock watcher has anything to watch (the plugin
            reads a venue time).
        :raises VenueClockOffsetError: When the run is refused.
        """
        if unreadable is not None:
            why = unreadable
            action = ("the bot cannot verify its clock without it: check the connection to "
                      "the venue and start the bot again.")
        elif measurement is None:
            return False
        elif measurement.verdict is ClockVerdict.VIOLATED:
            why = describe_offset(measurement, self._broker_name())
            action = ("a live bot needs an NTP-synchronised clock: enable NTP and start the "
                      "bot again.")
        else:
            return True
        if engine.holds_venue_footprint():
            clock.latch(why)
            return True
        self._stop_broker_tasks()
        raise VenueClockOffsetError(provider=self._broker_name(), why=why, action=action)

    def _on_broker_loop(self, coro: Coroutine[Any, Any, _T], timeout: float) -> _T:
        """Run a coroutine on the broker event loop and wait for its result.

        Without a broker loop (tests, single-shot runs) the coroutine runs on
        a loop of its own.

        :param coro: The coroutine to run.
        :param timeout: Seconds to wait for it on the broker loop.
        :raises TimeoutError: When it did not finish in time; it is cancelled,
            as it is when the wait ends otherwise (an operator interrupt).
        """
        loop = self._broker_event_loop
        if loop is None:
            return asyncio.run(coro)
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=timeout)
        except BaseException:
            future.cancel()
            raise

    def _stop_broker_tasks(self) -> None:
        """Cancel the broker loop tasks :meth:`start_broker` scheduled.

        The event stream is cancelled once, by the engine's
        :meth:`OrderSyncEngine.stop_event_stream`, which also awaits the task's
        actual unwinding — without that join the caller would close the broker
        store / HTTP client while a reconcile pass inside ``watch_orders`` is
        still mid-flight on the broker loop. A second cancellation (the
        concurrent future's ``cancel()`` before it) would land inside the
        stream's own cleanup and cut it short, so the future is cancelled only
        afterwards, which reaches only a task the join could not stop.
        """
        if self._clock_watch_future is not None:
            self._clock_watch_future.cancel()
            self._clock_watch_future = None
        if self._quarantine_resume_watch_future is not None:
            self._quarantine_resume_watch_future.cancel()
            self._quarantine_resume_watch_future = None
        if self._engine_event_stream_future is not None:
            stream_future = self._engine_event_stream_future
            self._engine_event_stream_future = None
            loop = self._broker_event_loop
            if (self._order_sync_engine is not None and loop is not None
                    and loop.is_running()):
                engine = cast('OrderSyncEngine', self._order_sync_engine)
                join = asyncio.run_coroutine_threadsafe(
                    engine.stop_event_stream(), loop)
                try:
                    join.result(timeout=10.0)
                except (concurrent.futures.TimeoutError,
                        concurrent.futures.CancelledError,
                        RuntimeError):
                    pass
            stream_future.cancel()

    @staticmethod
    def _startup_reconcile(engine: 'OrderSyncEngine') -> None:
        """Run the startup reconcile, riding out transient venue read faults.

        The startup reconcile is the adoption read: the first bar must not run
        before it succeeds, or a restart with an open venue position would
        re-enter beside it. A transient read fault
        (:class:`ExchangeConnectionError` — a dropped connection, a throttle, or
        a plugin read that cannot yet produce a consistent snapshot, such as an
        execution index still behind a fill that landed during the restart) is
        retried with a doubling wait capped at
        :data:`STARTUP_RECONCILE_RETRY_MAX_S` until the venue answers or the
        operator interrupts. The reconcile is re-entrant on that fault — the
        periodic reconcile already parks it and retries — and every plugin
        commits nothing from a failed adoption read. Anything else (a
        permanent misconfiguration) still propagates; a manual-intervention
        report of the plugin is answered by the engine with a quarantine.

        :param engine: The run's sync engine.
        """
        delay = STARTUP_RECONCILE_RETRY_BASE_S
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                engine.reconcile()
                return
            except ExchangeConnectionError as e:
                attempt += 1
                log = (broker_warning
                       if time.monotonic() - started >= STARTUP_RECONCILE_QUIET_S
                       else broker_info)
                log("startup reconcile could not read the venue yet (%s) — "
                    "retry #%d in %.0fs before the first bar", e, attempt, delay)
                delay = ScriptRunner._wait_before_retry(delay)

    @staticmethod
    def _wait_before_retry(delay: float) -> float:
        """Wait ``delay`` seconds before a venue retry of the startup path.

        The startup reconcile and the restart settle share this doubling wait.

        :param delay: The wait before this retry, in seconds.
        :return: The wait before the next retry, doubled and capped at
            :data:`STARTUP_RECONCILE_RETRY_MAX_S`.
        """
        threading.Event().wait(timeout=delay)
        return min(delay * 2.0, STARTUP_RECONCILE_RETRY_MAX_S)

    def _settle_restart_before_script(self, engine: 'OrderSyncEngine', bar_ts_ms: int) -> None:
        """Settle the restart before a fresh bar's script, riding out a short outage.

        The script must see the orders the previous process left in the book
        (:meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.settle_restart_state`).
        On the first fresh bar a failed settle is retried
        :data:`RESTART_SETTLE_RETRIES` times with the startup reconcile's
        doubling wait. A settle that still fails, or fails on a later bar, leaves
        the restart unsettled: the script runs, the sync sends nothing derived
        from the unrebuilt book and retries the settle, and a cancel the script
        issues meanwhile is applied once the book is rebuilt. Under a venue
        write quarantine the settle does not run, so there is nothing to wait for.

        :param engine: The run's sync engine.
        :param bar_ts_ms: The bar's timestamp, as the post-script sync receives it.
        """
        if engine.settle_restart_state(bar_ts_ms) or self._restart_settle_waited:
            return
        self._restart_settle_waited = True
        delay = STARTUP_RECONCILE_RETRY_BASE_S
        for attempt in range(1, RESTART_SETTLE_RETRIES + 1):
            if engine.venue_writes_blocked:
                return
            broker_info("restart settle could not complete yet — retry #%d in %.0fs "
                        "before the first bar's script", attempt, delay)
            delay = ScriptRunner._wait_before_retry(delay)
            if engine.settle_restart_state(bar_ts_ms):
                return
        broker_warning("restart settle still incomplete after %d retries — the script runs "
                       "without the previous process's orders; nothing derived from them is "
                       "sent, and every sync retries the settle", RESTART_SETTLE_RETRIES)

    # === Order-processing dispatch =========================================

    def _observe_history_bar(self, candle: OHLCV) -> None:
        """Show a live warmup bar to the order sync engine.

        A software stop-limit order armed before a restart is judged against
        the bars it did not see live by their range, so a stop crossed while
        the bot was away triggers as on TradingView
        (:meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.observe_history_bar`).
        """
        if self._order_sync_engine is not None:
            cast('OrderSyncEngine', self._order_sync_engine).observe_history_bar(
                candle.timestamp, candle.high, candle.low)

    def _broker_sync(self) -> None:
        """Run one engine sync, parking a recoverable broker connection loss.

        The broker plugin re-authorizes a mid-session account-auth / connection
        loss in-band; only a fully failed recovery surfaces
        :class:`ExchangeConnectionError` from dispatch. Park the cycle and retry
        on the next bar — the COID-idempotent diff re-dispatches safely — rather
        than crashing the live run. A manual-intervention report of the
        plugin never reaches this point: the engine latches its quarantine and
        the run goes on (:meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.sync`),
        and an order write that outran the dispatch bridge is parked by the
        engine as one of unknown outcome. A slow but recoverable re-auth
        surfaces as the ``ExchangeConnectionError`` above, bounded by
        ``_REAUTH_TIMEOUT``.
        """
        try:
            cast('OrderSyncEngine', self._order_sync_engine).sync(
                int(lib.last_bar_time),
                last_price=_close_price_or_none(),
            )
        except ExchangeConnectionError as e:
            broker_warning(
                "broker sync skipped after connection error: %s — "
                "retrying next bar", e,
            )
            return
        # Heartbeat the storage run on every sync — the RunContext rate-limits
        # internally to ``HEARTBEAT_INTERVAL_MS``, so the actual UPDATE fires at
        # most once per minute regardless of sync frequency. SIGKILL / OOM then
        # gets cleaned on the next open_run() via the stale-run threshold.
        if self._broker_store_ctx is not None:
            try:
                self._broker_store_ctx.heartbeat()
            except sqlite3.Error as e:
                # The engine bounds a failing store itself (it quarantines once
                # the failure persists); a missed heartbeat is caught up next sync.
                broker_warning("broker store heartbeat failed: %s — retried next sync", e)

    def _bar_open_at_download(self, candle: OHLCV) -> bool:
        """Whether the chart bar opened at ``candle`` was still forming when the history was
        downloaded.

        Measured against :attr:`~ScriptRunner._history_as_of`, not against the clock at
        execution: a bar whose period ended during the warmup still holds the partial data
        of the download. The bar ends at its scheduled close on the chart's calendar (a
        month at the month's end, a session-bound bar at the session's end), not after the
        timeframe's nominal length. An unparseable timeframe counts as still forming.

        :param candle: The bar to check.
        :return: ``True`` when the downloaded bar may hold partial data.
        """
        period = self.syminfo.period
        period_seconds = _try_in_seconds(period)
        if not period_seconds:
            return True
        # No scheduled close lies past twice the nominal length (a month is at most
        # 31 days of a nominal ~30.4), so only the last bars need the calendar
        if candle.timestamp + 2 * period_seconds * 1000 <= self._history_as_of:
            return False
        from .security import actual_bar_close, chart_bar_calendar
        scheduled_close = actual_bar_close(
            candle.timestamp, 0, chart_bar_calendar(self.syminfo, self.tz), period)
        return scheduled_close > self._history_as_of

    def _downloaded_partial(self, candle: OHLCV) -> bool:
        """Whether ``candle`` is a downloaded history bar that may hold partial data.

        A bar after the downloaded history came from the live stream, closed.

        :param candle: The bar to check.
        :return: ``True`` for a downloaded bar still forming at the download.
        """
        return ((self.last_bar_time is None or candle.timestamp <= self.last_bar_time)
                and self._bar_open_at_download(candle))

    def _process_orders(self, position) -> None:
        """Run one order-processing step.

        In backtest mode this invokes the :class:`SimPosition` simulator
        (OHLC fill detection, slippage, OCA, margin). In broker mode it
        hands the pending Pine order book to the :class:`OrderSyncEngine`,
        which dispatches real exchange calls and routes any fills that
        arrived asynchronously through :meth:`BrokerPosition.record_fill`.
        """
        if self._order_sync_engine is not None:
            self._broker_sync()
        else:
            position.process_orders()

    # noinspection PyProtectedMember
    def _write_viz_bar(self) -> None:
        """Emit the current bar's visual data (values + colors + journal events).

        Reads the just-populated ``lib._plot_data`` / ``lib._viz_dyn`` and the
        current-bar time (``lib._time``, already in milliseconds). Must be called
        after the script body ran and before the per-bar viz-state is cleared.
        """
        if self.viz_writer is None and self._viz_shadow is None:
            return
        if self.viz_writer is not None:
            self.viz_writer.write_bar(self.bar_index, lib._time, lib._plot_data, lib._viz_dyn)
        if self._viz_shadow is not None:
            events = viz.journal_diff(self._viz_shadow, self.bar_index)
            if self.viz_writer is not None:
                self.viz_writer.write_events(events)
            if self.viz_events is not None:
                self.viz_events(events)

    def _process_orders_magnified(self, position, sub_bars, candle) -> None:
        """Backtest sub-bar order processing; in broker mode, the exchange
        is the source of truth — magnification is irrelevant and the engine
        runs a plain sync."""
        if self._order_sync_engine is not None:
            self._broker_sync()
        else:
            position.process_orders_magnified(sub_bars, candle)

    def _log_sim_fills(self, position, closed_from: int = 0) -> None:
        """Narrate paper-trading fills in ``--live`` mode without a broker.

        The :class:`SimPosition` fills orders locally and silently. This is the
        simulator counterpart of the ``[BROKER]`` order narration: ``[SIM]``
        lines so the operator sees entries and exits as they happen. Exits come
        from ``new_closed_trades`` (refreshed by the simulator every bar);
        entries are announced once per open trade, tracked by object identity.

        :param position: The active :class:`SimPosition`.
        :param closed_from: Index of the first closed trade not narrated yet.
            Fills processed tick by tick keep the bar's earlier closes in
            ``new_closed_trades``, which were narrated on their own tick.
        """
        d = self._price_decimals
        for t in position.new_closed_trades[closed_from:]:
            side = "long" if t.size > 0 else "short"
            sim_info(
                "EXIT %s %s qty=%g entry=%.*f exit=%.*f pnl=%+.2f",
                side, t.exit_id or t.entry_id or "", abs(t.size),
                d, float(t.entry_price), d, float(t.exit_price), float(t.profit),
            )
        current_ids: set[int] = set()
        for t in position.open_trades:
            current_ids.add(id(t))
            if id(t) not in self._sim_logged_open_ids:
                side = "long" if t.size > 0 else "short"
                sim_info(
                    "ENTRY %s %s qty=%g @ %.*f",
                    side, t.entry_id or "", abs(t.size), d, float(t.entry_price),
                )
        self._sim_logged_open_ids = current_ids

    def _process_deferred_margin_call(self, position) -> None:
        """Simulator-only. The exchange handles margin in broker mode, so
        any deferred margin handling is a no-op there."""
        if self._order_sync_engine is None:
            position.process_deferred_margin_call()

    # noinspection PyProtectedMember
    @property
    def plot_meta(self) -> dict:
        """The registered plot-family metadata for the current/last run.

        Kept live after the run (drawing/meta state is reset only at run-start),
        so callers can introspect ``{id -> PlotMeta}`` programmatically.
        """
        return lib._plot_meta

    @staticmethod
    def drawings() -> dict:
        """Full snapshot of the live drawing objects (lines/labels/boxes/...)."""
        return viz.drawings_snapshot()

    def settle_broker_stop(self) -> None:
        """Ingest the fills of already-dispatched market orders at a stop.

        Runs while the run is unwinding from :class:`KeyboardInterrupt`, BEFORE
        the teardown stops the broker event stream: the fills arrive through
        that stream, and the position, the journal and the trade output must
        still be open to take them. A stop that lands inside the live stream
        unwinds through the stream's own teardown first, which disconnects the
        provider, so the stream calls this before it (see the ``on_interrupt``
        of :func:`~pynecore.core.live_runner.live_ohlcv_generator`); the run's
        own unwinding then finds the stop settled and does nothing.

        A repeated stop during the wait ends it early, and so does a lost broker
        connection; the teardown then proceeds and the next run reconciles the
        order from the venue.
        """
        if (self._order_sync_engine is None or self._broker_stop_settle_s <= 0.0
                or self._broker_stop_settle_ran):
            return
        self._broker_stop_settle_ran = True
        engine = cast('OrderSyncEngine', self._order_sync_engine)
        try:
            self.broker_stop_settled = engine.settle_in_flight_fills(self._broker_stop_settle_s)
        except KeyboardInterrupt:
            self.broker_stop_settled = False
        except ExchangeConnectionError as exc:
            broker_warning(
                "the stop could not settle the broker events (%s); the next run "
                "reconciles them from the venue", exc,
            )
            self.broker_stop_settled = not engine.awaiting_market_fills()

    @property
    def quarantine_resume_restart(self) -> bool:
        """Whether the run stopped because an operator resumed its quarantine.

        The caller then re-executes the process, so the bot re-syncs with the
        venue through the startup path.
        """
        engine = self._order_sync_engine
        return engine is not None and cast('OrderSyncEngine', engine).quarantine_resume_restart

    @property
    def broker_position_snapshot(self) -> 'Any | None':
        if self._order_sync_engine is None:
            return None
        return cast('OrderSyncEngine', self._order_sync_engine).exchange_position

    def _sec_grid_mode(self, sec_id: str) -> str | None:
        """The scheduled multi-period grid mode of a security context's symbol.

        The same :func:`~.resampler.grid_mode` its bar closes are computed on
        (``load_htf_bar_opens``), from the context's own syminfo or the chart's.
        An aggregator built without it infers the grid from its session anchor,
        which a 24/7 market does not need, and would count a ``3D`` or ``2M``
        period in weekdays.

        :param sec_id: The context's id.
        :return: ``'calendar'``, ``'weekday'`` or ``'observed'``; ``None`` without a syminfo.
        """
        from .resampler import grid_mode
        si = self._sec_syminfos.get(sec_id) or self.syminfo
        return grid_mode(si.type, si.opening_hours, si.prefix)

    def _dev_batch_spec(self, sec_state) -> 'DevBatchSpec':
        """What a context's child needs to reproduce its developing-batch rounds.

        The chart's half is its bar window, so the child walks exactly the bars
        the loop runs on: the same window object ``ohlcv_iter`` was produced from.
        The context's half is what the per-bar path derived each push from — the
        aggregator's own configuration and the chart's schedule.

        :param sec_state: The context's state, after ``load_htf_bar_opens``.
        :return: The spec to hand to the child.
        """
        from .security import DevBatchSpec
        assert self._chart_bar_window is not None
        return DevBatchSpec(
            window=self._chart_bar_window,
            timeframe=sec_state.timeframe,
            tz=sec_state.tz,
            session_starts=sec_state.session_starts,
            chart_span_ms=sec_state.chart_off + 1 if sec_state.chart_off else 0,
            chart_off=sec_state.chart_off,
            chart_timeframe=sec_state.chart_timeframe,
            chart_calendar=sec_state.chart_calendar,
            first_dev_only=sec_state.dev_skip,
            grid_mode=(sec_state.htf_aggregator.grid_mode
                       if sec_state.htf_aggregator is not None else None),
            corrections=sec_state.session_corrections,
        )

    def run_iter(self, on_progress: Callable[[datetime], None] | None = None,
                 on_tick: Callable[[OHLCV], None] | None = None, *, copy_results: bool = True,
                 yield_ticks: bool = False) \
            -> Iterator[tuple[OHLCV, dict[str, Any]] | tuple[OHLCV, dict[str, Any], list['Trade']]]:
        """
        Run the script on the data, yielding the results of every bar

        Indicators yield ``(candle, plot_data)``, strategies ``(candle, plot_data, new_trades)``
        where ``new_trades`` are the trades closed on that bar.

        :param on_progress: Callback to call on every iteration
        :param on_tick: Optional per-update live callback (see :meth:`run`).
        :param copy_results: Yield a fresh ``plot_data`` dict and ``new_trades`` list on every
                             bar. With ``False`` the runner yields its own containers, which it
                             refills for the next bar: faster, for a consumer that reads them
                             before asking for the next bar.
        :param yield_ticks: Live mode: also yield an item for every intra-bar update of the
                            forming bar. Its candle has ``is_closed=False``; it is provisional,
                            replaced by the next update of the same bar and by its close, which
                            is yielded as usual. When the body executed on the update (every
                            update for an indicator, with ``calc_on_every_tick`` for a
                            strategy) the item carries its results, and a strategy's
                            ``new_trades`` holds the trades closed so far on the bar. When it did
                            not, ``plot_data`` and ``new_trades`` are empty: only the candle is
                            new. The plot, trade and viz outputs are still written for closed
                            bars only.
        :return: Iterator over the per-bar results
        :raises AssertionError: If the 'main' function does not return a dictionary
        """
        results = self._results(on_progress, on_tick, yield_ticks)
        if not copy_results:
            return results
        return self._copy_results(results)

    def _results(self, on_progress: Callable[[datetime], None] | None,
                 on_tick: Callable[[OHLCV], None] | None,
                 yield_ticks: bool = False) -> Generator:
        """
        The generator of :meth:`_run_iter`, under the profiler when the run has one.

        :param on_progress: See :meth:`run_iter`
        :param on_tick: See :meth:`run_iter`
        :param yield_ticks: See :meth:`run_iter`
        :return: The per-bar results
        """
        results = self._run_iter(on_progress, on_tick, yield_ticks)
        if self._profiler is None:
            return results
        return cast('RunProfiler', self._profiler).profile(results)

    @staticmethod
    def _copy_results(results: Generator) -> Iterator:
        """
        Re-yield the per-bar results of :meth:`_run_iter` in containers of their own.

        :param results: The generator of :meth:`_run_iter`
        :return: Iterator over the copied results
        """
        try:
            for item in results:
                # A strategy's gap row of a script timeframe is a pair too
                if len(item) == 3:
                    yield item[0], dict(item[1]), list(item[2])
                else:
                    yield item[0], dict(item[1])
        except KeyboardInterrupt as stop:
            # A stop that lands here, between two bars, must still reach the
            # runner's own stop handling before its teardown
            results.throw(stop)
            raise
        finally:
            # Closing this iterator early (break, close()) must run the runner's cleanup now
            results.close()

    def _main_result_error(self) -> ScriptNotRunnableError:
        """The error of a ``main`` that returned something else than a dict."""
        return ScriptNotRunnableError(path=str(self._script_path),
                                      why="its `main` returns a value that is not a dict")

    def _broker_name(self) -> str:
        """The broker plugin's name as an error shows it."""
        plugin = self._broker_plugin
        return getattr(plugin, 'plugin_name', '') or type(plugin).__name__

    def _bar_magnifier(self, source: Iterable[OHLCV]) -> BarMagnifier:
        """The chart bars ``--timeframe`` aggregates from the sub-timeframe feed.

        :param source: The sub-timeframe bars.
        :return: The chart bar windows, each with its sub-bars.
        """
        return BarMagnifier(source, str(self.syminfo.period), tz=self.tz,
                            session_starts=self.syminfo.session_starts,
                            opening_hours=self.syminfo.opening_hours,
                            sym_type=self.syminfo.type,
                            source_tf=self._magnifier_source_tf,
                            prefix=self.syminfo.prefix,
                            session_anchors=self.syminfo.regular_session_anchors,
                            corrections=self.syminfo.session_corrections or None)

    def _magnified_chart_extent(self) -> tuple[int | None, int | None]:
        """The index and the open time of the last chart bar ``--timeframe`` aggregates.

        Under ``--timeframe`` the chart is the sub-timeframe feed aggregated, so the
        ``last_bar_index`` and ``last_bar_time`` Pine reports, and the last N bars a
        ``calc_bars_count`` calculates, are counted in aggregated bars. The run's chart
        bar window is walked through the aggregation once more to count them, since
        ``magnifier_iter`` itself can be read only once.

        :return: Both, or ``(None, None)`` without a chart bar window (a feed of
            unknown length) or without a bar in it.
        """
        if self._chart_bar_window is None:
            return None, None
        count = 0
        last_time: int | None = None
        for window in self._bar_magnifier(self._chart_bar_window.bars()):
            count += 1
            last_time = window.aggregated.timestamp
        return (count - 1, last_time) if count else (None, None)

    def _calc_window_known(self) -> bool:
        """Whether the run knows the chart bars a ``calc_bars_count`` counts back from.

        That is a historical run of known length on the chart's own bars: not live
        and not on a broker, whose chart goes on growing, nor under a script
        timeframe, whose bars are another timeframe's. Only such a run probes the
        calls' requests (:meth:`_probe_calc_bars`), so only such a run cuts a
        context's feed to a count (:meth:`_calc_window_keep`): elsewhere a context
        keeps its whole feed rather than a window fixed by whichever calls happened
        to run before it.
        """
        return (self.last_bar_index is not None and self.last_bar_time is not None
                and not self._live and self._broker_plugin is None
                and self._script_timeframe is None)

    def _calc_bars_count(self) -> int:
        """The number of last chart bars the script calculates, 0 for all of them.

        The larger of the declaration's ``calc_bars_count`` and the one its
        ``request.security`` calls impose (see :meth:`_probe_calc_bars`).
        MEASURED (BINANCE:BTCUSDT 30, 2026-12-08): a declaration of 100 with a
        call of 42 and a declaration of 42 with a call of 100 both calculate 100
        bars. The last-bar probe of :meth:`_probe_calc_bars` calculates that one bar.
        """
        if self._probe_last_bar:
            return 1
        return max(getattr(self.script, 'calc_bars_count', 0) or 0, self._calc_bars_from_calls)

    @staticmethod
    def _calc_bars_request(count: Any) -> int | None:
        """A call's ``calc_bars_count`` as its request on the feed it reads.

        :param count: The count the call passes.
        :return: The count, None for no count or an na one (it limits nothing).
        """
        if isinstance(count, int | float) and count == count and abs(count) != float('inf'):
            return int(count)
        return None

    @staticmethod
    def _calc_window_keep(requests: list[int | None], script_keep: int) -> int:
        """The number of its own last bars a security feed is calculated on, 0 for all.

        TradingView loads one series per feed (symbol, chart type and timeframe) and
        every ``request.security`` call that resolves to it reads that series, so the
        series covers what each request making it asks for: a call's
        ``calc_bars_count = N`` its last N bars, a call without one (or with an na
        count) the script's own window, which is all of history when nothing limits
        the script. The requests making it are the static calls' (see
        :meth:`_probe_calc_bars`), or, when no static call names the feed, the one
        of the dynamic call that runs first on it. MEASURED
        (CAPITALCOM:EURUSD 30, 2026-12-08, each context plotting its own
        ``bar_index``): with no script limit, a "240" call with
        ``calc_bars_count = 42`` and one without it both hold all 3011 bars; under a
        declared ``calc_bars_count = 50`` a "240" call alone holds 6 bars
        (``floor(50 * 30 / 240)``), with ``calc_bars_count = 500`` its last 500 bars
        (``ta.sma(close, 20)`` warm on the chart's first bar), and a call without a
        count beside it the same 500. A count under the script's window changes
        nothing (a "240" call with ``calc_bars_count = 3`` under a call-imposed
        limit of 42, BINANCE:BTCUSDT 30).

        :param requests: The ``calc_bars_count`` of every request making the feed,
            ``None`` for a call without one.
        :param script_keep: The feed's bars inside the script's window, 0 when
            nothing limits the script.
        :return: The bars to keep, 0 for the whole feed.
        """
        counts = [n for n in requests if n]
        if script_keep:
            return max([script_keep, *counts])
        if not counts or len(counts) < len(requests):
            return 0
        return max(counts)

    @staticmethod
    def _ltf_window_keep(requests: list[int | None], script_keep: int) -> tuple[int, bool]:
        """The number of its own last bars a lower-timeframe feed is calculated on.

        Every call reading the feed shares one window, ``request.security`` calls of
        the same symbol and timeframe too: when each of them passes a count, the
        last ``max(counts)`` intrabars, counted back from the last intrabar of the
        chart's last bar, even under a narrower script window; when any of them
        passes none, the script's own window. MEASURED on TradingView
        (CAPITALCOM:EURUSD 30, 2026-12-19, market closed, one probe script per
        case, a "1" context): ``calc_bars_count = 60`` served intrabars 21:00 ..
        21:59 of the last two chart bars, 99999 one intrabar less than none; 60
        and 5000 together both 5000; 60 beside a call without a count, or beside a
        ``request.security(syminfo.tickerid, "1", close)``, the whole feed; under a
        declared ``calc_bars_count = 500`` (15000 intrabars), 5000 gave 5000 and 50
        gave 50, while 50 beside a call without a count gave the 500 chart bars'
        14925. TradingView serves at most 100000 intrabars (BINANCE:BTCUSDT live: 60
        ended at the intrabar developing when the feed was served).

        :param requests: The ``calc_bars_count`` of every request making the feed,
            ``None`` for a call without one.
        :param script_keep: The feed's bars inside the script's window, 0 when
            nothing limits the script.
        :return: The bars to keep (0 for the whole feed), and whether the calls'
            counts set them.
        """
        counts = [n for n in requests if n]
        if counts and len(counts) == len(requests):
            return max(counts), True
        return script_keep, False

    def _security_modules(self, libraries: list) -> list:
        """The script module and every imported library module, which may all call
        ``request.security``.

        :param libraries: :func:`~pynecore.core.script.imported_libraries` of the script
        :return: The modules, the script's first
        """
        modules: list = [self.script_module]
        for _lib_title, lib_main in libraries:
            lib_mod = sys.modules.get(getattr(lib_main, '__module__', ''))
            if lib_mod is not None and lib_mod is not self.script_module:
                modules.append(lib_mod)
        return modules

    @staticmethod
    def _static_contexts(modules: list) -> set[str]:
        """The contexts TradingView registers before the first bar, across the
        script's libraries.

        A module's own entry reaches the contexts the security transformer marks
        ``static`` (see :mod:`~pynecore.transformers.security_reach`): the
        script's, and a library's from that library's own ``main``, which the
        runner runs every bar too. A library is transformed as a module of its
        own, so the transformer cannot see how the script calls its functions:
        it records the library functions each module's entry and each function of
        a library reach, with the path state of each call (``__security_reach__``,
        ``[binding, attribute path, state]`` triples), and the path states each
        function of a library reaches each of its contexts with (``roots``). This
        joins them, library to library too: a context is static when a path from
        the script's entry to it is unguarded or has a series guard. The states
        are those of :mod:`~pynecore.transformers.security_reach`: 0 for no
        guard, 1 for simple guards only, 2 for a series guard; a path going on
        under another guard takes the larger state. TradingView inlines a
        library, so a call in a library function counts as one of the script's
        on the path through that function: INFERRED from the behavior of the
        script's own functions, not measured (that needs a published library).

        :param modules: :meth:`_security_modules` of the script, the script first
        :return: The sids of the static contexts
        """
        static: set[str] = set()
        for module in modules:
            for sid, ctx in (getattr(module, '__security_contexts__', None) or {}).items():
                if ctx.get('static'):
                    static.add(sid)
        pending: list[tuple[Any, str, int]] = [(module, '', 0) for module in modules]
        seen: set[tuple[int, str, int]] = set()
        while pending:
            module, root, arrival = pending.pop()
            if (id(module), root, arrival) in seen:
                continue
            seen.add((id(module), root, arrival))
            if root:
                for sid, ctx in (getattr(module, '__security_contexts__', None) or {}).items():
                    states = (ctx.get('roots') or {}).get(root, ())
                    if any(max(arrival, state) != 1 for state in states):
                        static.add(sid)
            reach = getattr(module, '__security_reach__', None) or {}
            for binding, path, state in reach.get(root, ()):
                target = ScriptRunner._reach_target(module, binding, path, modules)
                if target is not None:
                    pending.append((*target, max(arrival, state)))
        return static

    def _probe_reads(self, read: Callable, static: set[str], states: dict, paths: dict,
                     no_process: set[str], same: set[str],
                     feed_key: Callable[[str, Any], tuple]) -> Callable:
        """Wrap the probe's chart-side read to note the dynamic call that runs
        first on each feed.

        A dynamic call registers nothing before the first bar (see
        :mod:`~pynecore.transformers.security_reach`): it reads its feed as the
        static requests made it, and when none names the feed, the first dynamic
        call that runs creates it with its own request, which every later one
        reads. MEASURED (CAPITALCOM:EURUSD 30, 2026-12-09, two "240" calls
        behind ``if on``): counts 42 then 500 give both the last 42 bars, 500
        then 42 the last 500, 42 then none all bars. Its guards are simple, so a
        dynamic call that runs at all runs on the first bar, in the order of the
        script. The real run then cuts every context of the feed to that
        request (:attr:`~ScriptRunner._probe_dynamic_first`).

        :param read: The chart-side ``__sec_read__``
        :param static: The static contexts (:meth:`_static_contexts`)
        :param states: The contexts' states, by sid
        :param paths: The data each context resolved to, by sid
        :param no_process: The contexts without a process of their own
        :param same: The contexts the chart serves itself
        :param feed_key: The feed a resolved context reads, from its sid and data
        :return: The wrapped read
        """
        dynamic_first = self._probe_dynamic_first
        noted: set[str] = set()

        def __sec_read__(sec_id: str, default=None, _scope_id=None):
            if sec_id not in noted:
                noted.add(sec_id)
                path = paths.get(sec_id)
                if (sec_id not in static
                        and path is not None and not isinstance(path, PluginSymbol)
                        and sec_id not in no_process and sec_id not in same):
                    dynamic_first.setdefault(feed_key(sec_id, path),
                                             states[sec_id].calc_bars_count)
            return read(sec_id, default, _scope_id)

        return __sec_read__

    @staticmethod
    def _reach_target(module: ModuleType, binding: str, path: str,
                      modules: list) -> tuple[ModuleType, str] | None:
        """The library function a ``__security_reach__`` pair names.

        :param module: The module the pair was recorded in
        :param binding: The name the module's import binds
        :param path: The attributes read off it, dotted, empty for a function
            imported by name
        :param modules: The script's library modules (:meth:`_security_modules`)
        :return: The library module and the function's name there, None for
            anything that is not a function of another one of them
        """
        parent: Any = None
        value: Any = vars(module).get(binding)
        name = binding
        for attr in path.split('.') if path else ():
            parent, value, name = value, getattr(value, attr, None), attr
        if isinstance(parent, ModuleType):
            return next(((lib_module, name) for lib_module in modules
                         if lib_module is parent), None)
        if value is None:
            return None
        for lib_module in modules:
            if lib_module is module:
                continue
            for key, item in vars(lib_module).items():
                if item is value:
                    return lib_module, key
        return None

    def _needs_calc_bars_probe(self) -> bool:
        """Whether a ``request.security`` call of the script may limit its calculation.

        The security transformer marks every non-LTF call with a
        ``calc_bars_count`` (``has_calc_bars``), in the script or in a library it
        imports, and the static ones of a module with such a call (``static``, see
        :mod:`~pynecore.transformers.security_reach`). Such a call matters before
        the first bar in two ways, both depending on values only a run knows, the
        feed the call resolves to and the count itself (Pine "simple" values): a
        static one limits the whole script when it names the chart's own feed,
        and the static requests on a feed make the one series every call reading
        it shares, wherever and whenever those calls run (see
        :meth:`_calc_window_keep`). The probe runs only where the run knows the
        chart bars a count counts back from (:meth:`_calc_window_known`); elsewhere
        no count cuts a context's feed either.
        """
        from . import script
        modules = self._security_modules(script.imported_libraries(self.script_module))
        return (any(ctx.get('has_calc_bars')
                    for module in modules
                    for ctx in (getattr(module, '__security_contexts__', None) or {}).values())
                and self._calc_window_known())

    def _probe_calc_bars(self) -> None:
        """Find the ``calc_bars_count`` the script's security calls impose.

        TradingView decides which calls it knows before the first bar from where
        they stand (see :mod:`~pynecore.transformers.security_reach`): a STATIC
        call, one some path from the script entry reaches unguarded or under a
        series guard, has its request registered before any bar runs, whether it
        runs then, later or never; a DYNAMIC call, one reached through simple
        guards only (inputs, ``timeframe.isintraday``), registers nothing.
        MEASURED (CAPITALCOM:EURUSD 30, 2026-12-09, TV probes q1..q11, L1..L25,
        W1..W11).

        TradingView limits the WHOLE script to the last N chart bars when a static
        ``request.security`` call with ``calc_bars_count = N`` resolves to the
        chart's own symbol and timeframe, even when it never runs (``if close <
        0``): ``bar_index`` is 0 on the first calculated bar and every other
        context is cut, exactly as with a declared ``calc_bars_count = N``.
        Several such calls: the largest N (BINANCE:BTCUSDT 30, 2026-12-08). A
        dynamic one limits nothing, whether it runs or not.

        A feed's series covers the widest static request on it (see
        :meth:`_calc_window_keep`) however the static calls are guarded and
        however late they run. MEASURED (CAPITALCOM:EURUSD 30, 2026-12-08, two
        ``request.security(syminfo.tickerid, "240", bar_index, ...)`` calls, each in
        its own series ``if``): counts 42 and 500 give both calls the last 500
        "240" bars whether the 500 call runs on every bar, only from bar 1001 or
        never, and so they do when the 500 call takes its timeframe from an input,
        stands in a function or takes its count from a value computed in the body;
        a 42 call beside one without a count gives both all 3012 bars; a 500 call
        in a function nothing calls changes nothing. A dynamic call reads the feed
        as the static requests made it, and when none names the feed, as the first
        dynamic call that ran created it with its own request (see
        :meth:`_probe_reads`).

        The feeds and the counts are only known once the script runs, so the run
        is made twice: this probe executes bars with every output muted (no
        writer, no plot, log, alert or order) and ends through the run's own
        teardown, then the real run starts from scratch with the count in
        :attr:`~ScriptRunner._calc_bars_from_calls`, the request of every static
        call in :attr:`~ScriptRunner._probe_feed_requests` and the first dynamic
        request of every other feed in :attr:`~ScriptRunner._probe_dynamic_first`.
        The bars the probe consumed (the sub-timeframe bars under ``--timeframe``)
        are fed to the real run again.

        What the probe registers, of the static calls (``static`` contexts, and a
        library's joined with how the script reaches it, :meth:`_static_contexts`):

        * a call whose feed and count are both known at module level (literal
          symbol, timeframe and count, ``calc_bars_count`` in its context): before
          the first bar, whether it ever runs or not;
        * one the script entry registers ahead of the statement holding it
          (``__sec_register__``, see the security transformer's
          ``_plan_registrations``): its symbol, timeframe and count are bound
          before that statement, as in an ``if close < 0`` with an input
          timeframe, so the probe has it on the first bar whether it runs or not;
        * any other one at its own first signal, with the count that signal
          passes. The security transformer signals a call at the top of the
          function it stands in whenever its feed is known at module level and its
          arguments are Pine "simple" chains, so in the script entry most calls
          signal on the first bar, taken or not. The probe goes on bar after bar
          until every such call has signalled or been registered, or the data ends.

        So the probe is one bar long unless a static call waits for a later bar:
        one whose request is only known by running the statement holding it (a
        count computed inside its own ``if``), or a call in a function whose only
        calls are not in the entry's statements alone.

        What it cannot register is the request of such a static call that never
        runs: TradingView registers it; here it widens nothing, and the probe has
        run the whole history waiting for it. The probe's security values are
        real, but a context of a feed an awaited call has not widened yet holds
        the narrower window there, so a call guarded by such a value may run in
        the real run and never in the probe (inferred, not measured).

        The probe never raises: an error and what its bar logged and plotted
        before it are the real run's to report. TradingView knows the count
        before any bar runs, so an error on a bar outside the window it limits
        to is never reached there. MEASURED (CAPITALCOM:EURUSD 30, 2026-12-08,
        ``calc_bars_count = 42``, ``runtime.error`` on every bar older than 30
        days): 42 bars and no error, with the error both before and after the
        call. A probe bar that raises ends the probe with the requests signalled
        before the error, and the chart's LAST bar, inside every window, is
        probed alone on a fresh run for the rest; the larger count wins. A call
        still awaited when the error comes widens nothing.
        """
        magnified = self._magnifier_iter is not None
        source = iter(self._magnifier_iter if magnified else self.ohlcv_iter)
        consumed: list[OHLCV] = []

        def recording() -> Iterator[OHLCV]:
            for item in source:
                consumed.append(item)
                yield item

        def feed(bars: Iterator[OHLCV]) -> None:
            if magnified:
                self._magnifier_iter = bars
            else:
                self.ohlcv_iter = bars

        writers = (self.plot_writer, self.viz_writer, self.strat_writer, self.trades_writer)
        self.plot_writer = self.viz_writer = self.strat_writer = self.trades_writer = None
        feed(recording())
        self._calc_bars_from_calls = 0
        self._probe_feed_requests = {}
        self._probe_dynamic_first = {}
        try:
            # Any error at all: the real run raises it again, unmuted
            # noinspection PyBroadException
            try:
                for _ in self._run_iter(_probe=True):
                    pass
            except Exception:
                consumed.extend(source)
                feed(iter(consumed))
                self._probe_last_bar = True
                # noinspection PyBroadException
                try:
                    for _ in self._run_iter(_probe=True):
                        pass
                except Exception:
                    pass
                finally:
                    self._probe_last_bar = False
        finally:
            self.plot_writer, self.viz_writer, self.strat_writer, self.trades_writer = writers
            feed(itertools.chain(consumed, source))
            self.first_price = None
            self.last_price = None

    # noinspection PyProtectedMember
    def _run_iter(self, on_progress: Callable[[datetime], None] | None = None,
                  on_tick: Callable[[OHLCV], None] | None = None,
                  yield_ticks: bool = False, *, _probe: bool = False) \
            -> Generator[tuple[OHLCV, dict[str, Any]] | tuple[OHLCV, dict[str, Any], list['Trade']],
                         None, None]:
        """
        Run the script on the data, see :meth:`run_iter`

        :param on_progress: Callback to call on every iteration
        :param on_tick: Optional per-update live callback (see :meth:`run`).
        :param yield_ticks: Also yield the forming bar's results (see :meth:`run_iter`).
        :param _probe: Run muted bars for :meth:`_probe_calc_bars`, until every awaited
            call has signalled
        :return: Iterator over the per-bar results, in the runner's own (reused) containers
        """
        from .. import lib
        from ..lib import _parse_timezone, barstate, request, string
        from pynecore.core import instance_state
        from . import script

        if not _probe and self._needs_calc_bars_probe():
            self._probe_calc_bars()

        # Run-scoped like the rest of the lib state: ``_reset_lib_vars`` clears them at the end
        lib._is_live = self._live
        request._use_events_of(self._events_dir)
        lib._strategy_suppressed = (self._live and not self._live_history_trades) or _probe

        is_strat = self.script.script_type == script_type.strategy

        # Script-level higher timeframe. The body then runs once per completed HTF
        # bar; the timeframe the script executes on is what every security context
        # compares itself against (``timeframe.period`` reports it too), so an inner
        # ``request.security(syminfo.tickerid, timeframe.period, x)`` is the
        # same-context no-op it is on TradingView.
        stf = self._script_timeframe
        run_tf = stf.timeframe if stf is not None else str(self.syminfo.period)
        if stf is not None:
            if lib._is_live:
                raise InvalidOptionError(
                    option='--live', why=f"the script timeframe {stf.timeframe} does not run "
                                         f"live: its developing bar is not executed")

        # Reset bar_index — pre-increment scheme starts at -1.
        self.bar_index = -1
        # Drop function instances left over from a previous run
        instance_state.reset()

        # Set script data
        lib._script = self.script  # Store script object in lib
        # Re-publish for this run: the ``@script.*`` decorator set it at import, and a
        # second script imported since would have overwritten it.
        lib._script_timeframe = self.script.timeframe
        # The loader applied the script's bool na choice at import; a module imported
        # earlier (another script ran since) needs it re-applied for this run
        set_bool_na(self.script.na_bool)

        # Broker mode: refuse to start if the script needs capabilities the
        # exchange doesn't offer. Fail fast — never on the first bar.
        if self._broker_plugin is not None:
            from pynecore.core.broker.validation import validate_at_startup
            from pynecore.core.broker.exceptions import AuthenticationError
            caps = self._broker_plugin.get_capabilities()
            reqs = getattr(self.script, '_broker_requirements', None)
            if reqs is not None:
                pyramiding = int(getattr(self.script, 'pyramiding', 1) or 1)
                errors = validate_at_startup(reqs, caps, pyramiding=pyramiding)
                if errors:
                    raise ProviderUnavailableError(
                        provider=self._broker_name(),
                        why="the exchange does not meet the script's requirements: "
                            + "; ".join(error.rstrip('.') for error in errors))

            # Auth check: fail fast on bad credentials rather than on the
            # first order attempt. A single get_balance() call is cheap and
            # every exchange supports it. An AuthenticationError here is
            # terminal — reconnect can never recover wrong keys.
            coro = self._broker_plugin.get_balance()
            try:
                if self._broker_event_loop is None:
                    balance = asyncio.run(coro)
                else:
                    balance = asyncio.run_coroutine_threadsafe(
                        coro, self._broker_event_loop,
                    ).result(timeout=30.0)
            except AuthenticationError as exc:
                raise ProviderUnavailableError(
                    provider=self._broker_name(),
                    why=f"the authentication failed at startup ({exc.reason})") from exc

            # Confirm demo/live authentication and account identity at INFO
            # without dumping every asset balance into the durable transcript.
            # A multi-asset account prints its complete equity mapping here,
            # which is noise for the operator and needlessly exposes the full
            # balance sheet; the detailed snapshot stays available at DEBUG.
            broker_info(
                "authenticated: plugin=%s account=%s",
                type(self._broker_plugin).__name__,
                self._broker_plugin.account_id,
            )
            broker_debug("account equity snapshot: %s", balance)
            self.broker_balance = balance

        # Update syminfo lib properties if needed
        if not self.update_syminfo_every_run:
            _set_lib_syminfo_properties(self.syminfo)
            self.tz = _parse_timezone(lib.syminfo.timezone)

        # Open plot writer if we have one
        if self.plot_writer:
            self.plot_writer.open()

        # Open the viz writer and emit the header (syminfo/script are set up above)
        if self.viz_writer is not None:
            self.viz_writer.open()
            self.viz_writer.write_header(self.script, lib.syminfo, self.viz_journal)

        # If the script is a strategy, we open strategy output files too
        if is_strat:
            # Open trade writer if we have one
            if self.trades_writer:
                self.trades_writer.open()

        # Clear plot data
        lib._plot_data.clear()
        # Reset plot-family metadata, dynamic channels and drawing registries for
        # this run. Deliberately NOT in ``_reset_lib_vars`` so post-run programmatic
        # access to ``plot_meta`` / ``drawings()`` keeps working.
        viz.reset_state()

        # Trade counter. Lives on the runner, not in this frame: the bar-magnifier
        # path runs its chart bars in ``_run_iter_magnified`` while the open-trade
        # export below stays here, and two frame-local counters would number the
        # open trades from 1 again, colliding with the closed ones.
        self._trade_num = 0

        # Broker mode watermark: how many entries of the append-only
        # ``BrokerPosition.new_closed_trades`` have already been flushed to the
        # trades CSV. Unlike ``SimPosition`` (which rebuilds ``new_closed_trades``
        # per bar), the broker position never clears the list, so the per-bar
        # writer must only emit the freshly-appended tail — and the shutdown path
        # must flush any trades closed after the last bar-close write (e.g. an
        # intra-bar close right before a graceful shutdown).
        broker_trades_closed_written = 0

        # Position shortcut — ``SimPosition`` in backtest, ``BrokerPosition``
        # in broker mode, ``None`` for indicators
        position = self.script.position

        # Run invariants, hoisted out of the per-bar sites below. The sync engine
        # is fixed in ``__init__`` and never reassigned, so a bar re-deriving it
        # only pays for the property call. ``sim_position`` is the same object as
        # ``position`` — the cast is what the simulator-only call sites need, and
        # it costs nothing once.
        broker_mode: bool = self._order_sync_engine is not None
        sim_position = cast('SimPosition', position)
        # The live tracker, shown every new bar (``BrokerPosition.observe_bar``):
        # its closed-trade window ages out, and its restored trades take this
        # run's bar numbering bar by bar while it waits for them.
        broker_position = cast('BrokerPosition', position) if broker_mode else None

        # --- Security contexts setup ---
        # Imported library modules can call request.security() too: merge their
        # contexts (sec ids carry a module hash, so they cannot collide) and
        # remember every module that needs the security protocol injected
        libraries = script.imported_libraries(self.script_module)
        sec_modules = self._security_modules(libraries)
        _merged_contexts: dict[str, dict] = {}
        for _sec_mod in sec_modules:
            _mod_contexts: dict[str, dict] | None = getattr(_sec_mod, '__security_contexts__', None)
            if _mod_contexts:
                _merged_contexts.update(_mod_contexts)
        # Pine reads an empty symbol as the chart's own instrument -- the rule
        # symmetric to an empty timeframe meaning the chart's timeframe. Resolve
        # it once here so every consumer (same-context detection, same-symbol vs
        # cross-symbol classification, data resolution) sees a real symbol; a
        # bare '' would be classified as another instrument by all of them. The
        # replacement is a copy, leaving the script module's own dict untouched.
        _chart_tickerid = f"{self.syminfo.prefix}:{self.syminfo.ticker}"
        for _sec_id, _sec_ctx in _merged_contexts.items():
            if _sec_ctx.get('symbol') == '':
                _merged_contexts[_sec_id] = {**_sec_ctx, 'symbol': _chart_tickerid}
        sec_contexts: dict[str, dict] | None = _merged_contexts or None
        sec_processes: 'dict[str, BaseProcess]' = {}
        # Abnormally died children, filled by ``watch_security_child`` with how
        # each died — lets the chart's per-bar waits stay UNTIMED (see
        # ``_wait_with_liveness``)
        sec_failed_children: 'dict[str, str | PyneError]' = {}
        sec_resample_dirs: 'list[str]' = []  # per-run temp dirs for HTF feed resampling
        sec_cleanup_fn: Callable[[], None] | None = None
        # Parent ends of the per-child registry pipes, closed at teardown.
        sec_registry_pipes: 'dict[str, Connection]' = {}
        sec_states = None
        # The contexts served by the chart itself, once security setup made the set
        same_context_ids: set[str] = set()
        # What the probe of :meth:`_probe_calc_bars` learns of the calls: the
        # count each context's own first signal passed, the request the entry
        # registered ahead of a call, the static contexts, the ones among them
        # whose request only one of those tells, the count of each static context
        # a registration names the chart's own feed for, and the recording of
        # them into :attr:`~ScriptRunner._probe_feed_requests` after every probed bar
        probe_signals: dict[str, Any] = {}
        probe_registered: dict[str, tuple[Any, Any, Any]] = {}
        probe_static: set[str] = set()
        probe_awaited: set[str] = set()
        probe_same: dict[str, int | None] = {}
        probe_record: Callable[[], None] | None = None
        sec_sync_block = None
        sec_result_blocks = None
        sec_result_locks = None
        sec_ring_conditions = None

        # --- Currency rate provider (default) ---
        # Always install a provider so ``request.currency_rate()`` works
        # without a ``request.security()`` context — e.g. when the chart
        # symbol itself is a currency pair (``lib.close`` is the rate) or
        # when only legacy file-backed rate sources are supplied via
        # ``security_data``. Replaced below inside the ``if sec_contexts``
        # branch with a provider that also reads sec ResultBlocks.
        from .currency import CurrencyRateProvider
        _legacy_file_paths: dict[str, str | Path] = {}
        for _key, _val in self._security_data.items():
            if isinstance(_val, (str, Path)):
                _legacy_file_paths[_key] = _val
        request._currency_provider = CurrencyRateProvider(
            security_data=_legacy_file_paths,
            chart_syminfo=self.syminfo,
        )

        # Root keys of this run, discarded in the finally block (declared before
        # the try so the cleanup is safe on any early failure)
        root_keys: list[str] = []

        try:
            # Root state vectors of the entry points driven directly by the
            # runner: a state-carrying main takes the hidden __state__ argument,
            # a stateless one is called as-is. Keys are qualified per function so
            # two entry points never collide on one root. Duplicate registrations
            # of the same function object (a library script run directly registers
            # its own main as a library too) share one bound entry; a stale
            # same-name duplicate (module re-imported under the same name) gets a
            # suffixed key and keeps its own state, like its own module globals
            # did before the slot-state scheme.
            main_func = self.script_module.main
            bound_entries: dict[int, Callable[[], Any]] = {}
            seen_keys: set[str] = set()
            for entry_func in [main_func] + [f for _title, f in libraries]:
                if id(entry_func) in bound_entries:
                    continue
                entry_layout = getattr(entry_func, '__pyne_layout__', None)
                if entry_layout is None:
                    bound_entries[id(entry_func)] = entry_func
                    continue
                root_key = f'{entry_func.__module__}.{entry_func.__qualname__}'
                if root_key in seen_keys:
                    root_key = f'{root_key}#{len(root_keys)}'
                seen_keys.add(root_key)
                root_keys.append(root_key)
                bound_entries[id(entry_func)] = partial(
                    entry_func, instance_state.create_root(root_key, entry_layout))
            na_bool = self.script.na_bool

            def _in_bool_mode(entry: Callable[[], Any]) -> Callable[[], Any]:
                # The bool na mode is process-wide: re-apply it on every entry
                # (library mains included) so a script interleaved with another
                # one's run keeps its own semantics
                def run_entry():
                    set_bool_na(na_bool)
                    return entry()
                return run_entry

            run_main = _in_bool_mode(bound_entries[id(main_func)])
            # A library file run directly as the script registers its main as a
            # library entry too — run it once per bar, not twice
            lib_mains = [_in_bool_mode(bound_entries[id(f)])
                         for _title, f in libraries if id(f) != id(main_func)]

            if sec_contexts:
                import os
                resolved_configs = {
                    str(Path(module.__file__).resolve()): module.main.script.resolved_config(module.main)
                    for module in sec_modules
                }
                max_security = int(os.environ.get('PYNESYS_MAX_SECURITY_CONTEXTS', '64'))
                if len(sec_contexts) > max_security:
                    raise ResourceLimitError(limit=max_security,
                                             resource='request.security contexts')

                from .security import (
                    setup_security_states, create_chart_protocol,
                    inject_protocol, cleanup_shared_memory, Lookahead,
                    load_htf_bar_opens, load_ltf_first_ms, watch_security_child,
                    batch_eligible, plan_historical_batch,
                    dev_batch_eligible, prepare_developing_batch, dev_skip_active,
                    request_register_fn,
                )
                from .security_shm import create_ring_conditions
                from .security_process import run_security_process
                from .security_mp import mp_context, preload_in_forkserver, child_run_env

                # Before the first ``Process()``, which is what starts the
                # forkserver. The module name comes off the entry point so it
                # cannot drift from the import above.
                preload_in_forkserver(run_security_process.__module__)

                # Detect same-context: symbol+TF identical to chart. Pine names the
                # chart instrument either bare (``syminfo.ticker``) or exchange
                # qualified (``syminfo.tickerid``, the form a literal
                # ``"BINANCE:BTCUSDT"`` also takes) — both must short-circuit, or a
                # request for the chart's own bars would go looking for a data file.
                chart_ticker = lib.syminfo._ticker
                # The timeframe the BODY runs on — the script timeframe when the
                # declaration carries one, else the chart's own.
                chart_tf = run_tf
                # '' is the chart's own instrument in Pine, so a runtime-deferred
                # empty symbol short-circuits here too
                own_symbols = {'', chart_ticker, lib.syminfo.tickerid}
                # The bare chart ticker mapped to a data file of another listing
                # is that listing (``_bare_ticker_names_other_listing``), a
                # chart-type marked one included
                from ..lib.ticker import _split_chart_type
                other_listing_ids: set[str] = set()
                for sec_id, ctx in sec_contexts.items():
                    sym = ctx.get('symbol')
                    tf_val = ctx.get('timeframe', chart_tf)
                    if tf_val == '':
                        # An empty string selects the chart's timeframe (Pine semantics)
                        tf_val = chart_tf
                    tf = str(tf_val)
                    if (sym is not None and tf_val is not None
                            and self._bare_ticker_names_other_listing(
                                _split_chart_type(str(sym))[0], tf)):
                        other_listing_ids.add(sec_id)
                        continue
                    if (sym is not None and str(sym) in own_symbols
                            and _same_timeframe(tf, chart_tf)):
                        same_context_ids.add(sec_id)

                # An LTF request above the body's timeframe has no process and
                # answers na, or stops the run here (see
                # ``_ltf_timeframe_too_high``). A runtime-only timeframe is
                # checked as it resolves, in ``_deferred_resolve``.
                invalid_ltf_ids: set[str] = set()
                for sec_id, ctx in sec_contexts.items():
                    tf_val = ctx.get('timeframe', chart_tf)
                    if (not ctx.get('is_ltf') or sec_id in same_context_ids
                            or tf_val is None):
                        continue
                    tf = str(tf_val) or chart_tf
                    if _ltf_timeframe_too_high(tf, chart_tf):
                        if not ctx.get('ignore_invalid_timeframe'):
                            raise _ltf_timeframe_error(tf, chart_tf)
                        invalid_ltf_ids.add(sec_id)

                # Separate static and deferred contexts. The security transformer
                # stores None for symbol/timeframe expressions that are not
                # evaluable at module level (inputs, function parameters), so a
                # context with either of them None must wait for the runtime
                # ``__sec_signal__`` values instead of being resolved eagerly.
                # Same-context ids are excluded from both (no process needed)
                static_contexts = {}
                deferred_sec_ids: set[str] = set()
                for sec_id, ctx in sec_contexts.items():
                    if sec_id in same_context_ids or sec_id in invalid_ltf_ids:
                        continue
                    if ctx.get('symbol') is not None and ctx.get('timeframe', '') is not None:
                        static_contexts[sec_id] = ctx
                    else:
                        deferred_sec_ids.add(sec_id)

                # Resolve OHLCV paths for static contexts only
                sec_ohlcv_paths = (
                    self._resolve_security_data(static_contexts) if static_contexts else {}
                )
                # Pre-fetch syminfo for every live-mode PluginSymbol entry
                # from the chart process, so the chart-side currency-rate
                # plumbing sees ``(basecurrency, currency)`` before any
                # subprocess starts, and the subprocess can skip its own
                # ``update_symbol_info()`` REST call. Pass ``sec_contexts``
                # so failures on ``ignore_invalid_symbol=True`` contexts
                # downgrade to None instead of aborting startup.
                sec_ohlcv_paths = self._prefetch_sec_syminfos(
                    sec_ohlcv_paths, sec_contexts=sec_contexts,
                )

                # Auto-spawn rate-source contexts for ``currency=X`` requests
                # that no existing context already covers. Mutates
                # ``sec_contexts`` / ``static_contexts`` / ``sec_ohlcv_paths``
                # in place so the rest of the setup treats the new entries
                # like any other PluginSymbol context.
                self._autospawn_rate_sources(
                    sec_contexts, static_contexts, sec_ohlcv_paths, chart_tf,
                )

                # Track ignored sec_ids (ignore_invalid_symbol=True, no data)
                ignored_sec_ids: set[str] = set()
                for sec_id, path in sec_ohlcv_paths.items():
                    if path is None:
                        ignored_sec_ids.add(sec_id)

                # No-process IDs: both same-context and ignored. Kept mutable
                # so the deferred-resolve callback can append late-discovered
                # ignored symbols (``ignore_invalid_symbol=True`` whose live
                # syminfo lookup fails) — without that, the chart-side
                # ``__sec_signal__`` would wait on a process that was never
                # spawned. ``create_chart_protocol`` captures by reference.
                no_process_ids: set[str] = set(same_context_ids | ignored_sec_ids
                                               | invalid_ltf_ids)

                sec_states, sec_sync_block, sec_result_blocks = setup_security_states(
                    sec_contexts, chart_tf, self.tz, chart_symbol=chart_ticker,
                    chart_syminfo=self.syminfo, sec_syminfos=self._sec_syminfos,
                    other_listing_ids=other_listing_ids,
                )

                # Tag static (module-level) chart-type contexts so the child
                # applies the per-bar transform. Deferred contexts (symbol only
                # known at runtime) are tagged in ``_deferred_resolve`` instead.
                for _sid, _ctx in static_contexts.items():
                    _, _ct = _split_chart_type(str(_ctx.get('symbol', '')))
                    if _ct is not None:
                        sec_states[_sid].chart_type = _ct
                        sec_states[_sid].chart_type_warmup = \
                            self._chart_type_warmup.get(_sid)

                # Currency rate provider — built after the SyncBlock exists so
                # security-context lookups can read the latest pickled close
                # from the matching ``ResultBlock``. Only **rate-source**
                # sec contexts are exposed as FX pairs: arbitrary user
                # ``request.security()`` expressions are not assumed to
                # yield close, so reading their ResultBlock as an exchange
                # rate would silently misuse indicator values as FX rates.
                legacy_file_paths: dict[str, str | Path] = {}
                for _key, _val in self._security_data.items():
                    if isinstance(_val, (str, Path)):
                        legacy_file_paths[_key] = _val
                rate_source_syminfos: dict[str, SymInfo] = {}
                for _sid, _ps in sec_ohlcv_paths.items():
                    if (isinstance(_ps, PluginSymbol) and _ps.is_rate_source
                            and _ps.syminfo is not None):
                        rate_source_syminfos[_sid] = _ps.syminfo
                request._currency_provider = CurrencyRateProvider(
                    security_data=legacy_file_paths,
                    chart_syminfo=self.syminfo,
                    sec_syminfos=rate_source_syminfos,
                    sync_block=sec_sync_block,
                )

                all_sec_ids = list(sec_contexts.keys())
                script_path_str = str(self._script_path.resolve())
                sec_result_locks = {
                    sid: state.result_lock for sid, state in sec_states.items()
                }
                # Contexts whose gaps mode only arrives with their first signal
                runtime_gaps_ids = frozenset(
                    sid for sid, state in sec_states.items() if state.gaps_pending)
                # One condition per context — for EVERY sid in
                # ``__security_contexts__``, including the ones whose symbol or
                # timeframe only resolves at runtime. The sid set is static
                # (the transformer assigns it at compile time), so creating them
                # all here means a lazily spawned context's condition, like its
                # SyncBlock slot and its watermark row, already exists when a
                # consumer spawned earlier first waits on it. Shared with every
                # child through the spawn argument tuple: a producer notifies
                # its own, its consumers wait on it.
                sec_ring_conditions = create_ring_conditions(all_sec_ids)
                # Who consumes whom — the inverse of the transitive ``depends``.
                # Static for the same reason: ``depends`` is compile-time, so
                # this mapping is complete from the start and needs no rebuild
                # when a runtime-resolved context finally materializes. A
                # context nobody consumes publishes no ring at all; the
                # consumers of one that does bound its GC watermark.
                sec_consumers: dict[str, list[str]] = {sid: [] for sid in all_sec_ids}
                for _cid, _cstate in sec_states.items():
                    for _pid in _cstate.depends:
                        if _pid in sec_consumers and _cid not in sec_consumers[_pid]:
                            sec_consumers[_pid].append(_cid)

                # One child per context GROUP (see ``_merge_group`` below and
                # ``create_chart_protocol``). Both maps are filled by the chart
                # protocol at the group's start and read back here.
                from .import_hook import security_merge_disabled
                _merge_disabled = security_merge_disabled()
                _cyclic_groups = _security_cyclic_groups(
                    sec_contexts, sec_states)
                sec_merge_primary: dict[str, str] = {}
                sec_merge_members: dict[str, list[str]] = {}

                # Parent end of each child's registry pipe, by sec_id. A
                # context whose symbol/timeframe only exist at runtime (an
                # inline ``__sec_signal__`` with a computed symbol) is resolved
                # AFTER its consumers were spawned, so its record cannot be in
                # their spawn snapshot — it is pushed down these pipes instead.
                def _sec_record(_sid: str) -> dict:
                    """One context's peer record, as children see it."""
                    _st = sec_states[_sid]  # noqa - non-None inside if sec_contexts
                    return {
                        'timeframe': _st.timeframe,
                        'calendar': _st.calendar,
                        'is_dwm': _st.is_dwm,
                        'is_ltf': _st.is_ltf,
                        # A live-streamed lower-timeframe array publishes whole
                        # chart-bar windows instead of per-intrabar ring
                        # entries, so it cannot be paired with a consumer's own
                        # period and answers with the default.
                        'ltf_live_stream': _st.ltf_live_stream,
                        'plain_ltf': _st.plain_ltf,
                        'gaps_on': _st.gaps_on,
                        'depends': _st.depends,
                        'in_loop': _st.in_loop,
                        'late_reads': _st.late_reads,
                        # A context with no process publishes nothing, so a
                        # consumer must answer with the default at once instead
                        # of waiting for a frontier that never moves. The
                        # chart's own same-context sid DOES produce — the chart
                        # writes its ring itself.
                        'has_producer': (_sid not in no_process_ids
                                         or _sid in same_context_ids),
                        # A runtime-resolved context with no feed behind it:
                        # the ``(symbol, timeframe)`` its first REAL read raises
                        # the error of, on the chart and in a consumer child
                        # alike. ``None`` when the context is provisioned.
                        'missing_data': self._missing_sec_data.get(_sid),
                        # An LTF request above the script's timeframe: every
                        # read answers na
                        'invalid_timeframe': _sid in invalid_ltf_ids,
                    }

                def _sec_registry() -> dict:
                    """Peer records for the children spawned from now on.

                    A context still waiting for its runtime symbol/timeframe or
                    gaps mode is OMITTED, not guessed: "absent" is what tells a consumer to
                    wait for the record rather than pair against a placeholder.
                    Everything already resolved is included, so a child spawned
                    later starts with as much as the chart knows.
                    """
                    return {_sid: _sec_record(_sid) for _sid in sec_states  # noqa
                            if _sid not in deferred_sec_ids
                            and not sec_states[_sid].gaps_pending}  # noqa

                def _publish_sec_record(_sid: str) -> None:
                    """Push one freshly resolved context's record to every child.

                    Called the moment the chart learns what a runtime-resolved
                    context IS — spawned, downgraded to the chart's own context,
                    or left without a process at all. Deadlock-freedom: a
                    consumer X only ever blocks on a peer P at P's OWN call
                    site. If X's site precedes P's, the chart is not waiting on
                    X when it reaches P's signal (X released the chart at its
                    write); if P's site precedes X's, the chart already ran P's
                    signal before X's round. Either way the chart resolves P and
                    sends this record, so the wait ends.
                    """
                    record = {_sid: _sec_record(_sid)}
                    for _target, _pipe in list(sec_registry_pipes.items()):
                        try:
                            _pipe.send(record)
                        except (BrokenPipeError, OSError):
                            # The child is gone; its death is handled by the
                            # liveness watcher, not here.
                            sec_registry_pipes.pop(_target, None)

                # A batch round needs a chart end to plan against and a chart
                # that never leaves the historical phase: live rounds take the
                # per-bar transports over from where history ended.
                _batch_allowed = (not lib._is_live) and self.last_bar_time is not None

                # A DEVELOPING batch additionally needs the chart's bar stream
                # to be re-walkable and to be exactly what the loop runs: the
                # child reproduces every push the per-bar path would make from
                # those bars, out of the window ``ohlcv_iter`` itself came from.
                # The bar magnifier replaces the stream with its aggregate, so
                # the window no longer describes the loop's bars; live mode is
                # excluded by ``_batch_allowed``. A script-level timeframe runs
                # ``main()`` once per HTF bar rather than per chart bar, and
                # ``calc_bars_count`` skips a prefix of them entirely — in both
                # cases the signals the loop emits are not this stream's bars.
                # ``calc_on_order_fills`` and ``calc_on_every_history_tick`` run
                # the body again inside one historical candle, with the bar built
                # up to a path node: the sequence holds ONE round per chart bar,
                # so a re-execution would consume the next bar's round and read a
                # value computed from the completed candle.
                _dev_batch_allowed = (
                    _batch_allowed
                    and self._chart_bar_window is not None
                    and self.last_bar_index is not None
                    and self._magnifier_iter is None
                    and stf is None
                    and not self._calc_bars_count()
                    and not getattr(self.script, 'calc_on_order_fills', False)
                    and not getattr(self.script, 'calc_on_every_history_tick', False)
                )

                # Everything ``_prepare_security_context`` derived, by sid: the
                # (possibly re-resampled) data source and the ring pre-sizing a
                # batch plan asks for. The preparation runs at the context's
                # FIRST SIGNAL and the spawn only at its first READ, so the two
                # halves have to hand their result over through this map.
                _sec_prepared: dict[str, tuple] = {}
                # The bars each feed is cut to, fixed by the first context
                # prepared on it (:meth:`_calc_window_keep`)
                _feed_windows: dict[tuple, tuple[int, bool]] = {}

                def _feed_key(sid: str, data_source) -> tuple:
                    """The feed a resolved context reads: its data as resolved,
                    before any per-run resample or cut, its timeframe and its
                    chart type (see :meth:`_calc_window_keep`)."""
                    _state = sec_states[sid]  # noqa - non-None inside if sec_contexts
                    return str(data_source), str(_state.timeframe), _state.chart_type

                if _probe:
                    # A static call whose feed and count are both known at
                    # module level is registered before the first bar, as
                    # TradingView registers it, however late it runs, or whether
                    # it runs at all. Every other static call is awaited: only
                    # its own signal or a registration of its request in the
                    # entry tells its request. A dynamic call registers nothing.
                    probe_recorded: set[str] = set()
                    probe_static.update(self._static_contexts(sec_modules))
                    for _sid, _ctx in sec_contexts.items():
                        if _sid not in probe_static:
                            continue
                        if (_sid in deferred_sec_ids
                                or (_ctx.get('has_calc_bars') and 'calc_bars_count' not in _ctx)):
                            probe_awaited.add(_sid)
                            continue
                        probe_recorded.add(_sid)
                        _path = sec_ohlcv_paths.get(_sid)
                        if _path is not None and _sid not in no_process_ids:
                            self._probe_feed_requests.setdefault(
                                _feed_key(_sid, _path), []).append(
                                self._calc_bars_request(_ctx.get('calc_bars_count')))

                    def _registered_feed(sid: str, symbol: Any, timeframe: Any) -> tuple | None:
                        """The feed a registered request names (see ``_feed_key``),
                        found as the context's own resolution would find it but
                        without resolving it: nothing is prepared or recorded for
                        a call that may never run (a feed without data is still
                        logged, as the context's own resolution logs it).

                        :return: The feed, None for one the chart serves itself,
                            one without data and a request without a symbol.
                        """
                        if sid not in deferred_sec_ids:
                            _rpath = sec_ohlcv_paths.get(sid)
                            if _rpath is None or sid in no_process_ids:
                                return None
                            return _feed_key(sid, _rpath)
                        if symbol is None:
                            return None
                        _sym, _tf = str(symbol), str(timeframe) if timeframe is not None else None
                        _base, _chart_type, _resolved_tf, _other, _kind = _runtime_feed(
                            sid, _sym, _tf)
                        if _kind != 'feed':
                            return None
                        _missing = dict(self._missing_sec_data)
                        _warmup = dict(self._chart_type_warmup)
                        try:
                            _rpath = self._resolve_security_data({sid: {
                                'symbol': _sym, 'timeframe': _resolved_tf,
                                'ignore_invalid_symbol': cast('dict[str, dict]', sec_contexts)[
                                    sid].get('ignore_invalid_symbol', False),
                            }}, defer_missing=True)[sid]
                        except InvalidDataError:
                            return None
                        finally:
                            self._missing_sec_data.clear()
                            self._missing_sec_data.update(_missing)
                            self._chart_type_warmup.clear()
                            self._chart_type_warmup.update(_warmup)
                        if _rpath is None or isinstance(_rpath, PluginSymbol):
                            return None
                        return str(_rpath), str(_resolved_tf), _chart_type

                    def _record_probe_requests() -> None:
                        """Record the request of every static context signalled
                        or registered since the last call, on the feed it resolved
                        to. A context the chart serves itself and one without a
                        feed have none; a registration naming the chart's own
                        feed is kept for the script's limit, unless a
                        lower-timeframe call made it."""
                        for _rsid, _count in probe_signals.items():
                            if _rsid in probe_recorded or _rsid not in probe_static:
                                continue
                            probe_recorded.add(_rsid)
                            _rpath = sec_ohlcv_paths.get(_rsid)
                            if _rpath is None or _rsid in no_process_ids:
                                continue
                            self._probe_feed_requests.setdefault(
                                _feed_key(_rsid, _rpath), []).append(
                                self._calc_bars_request(_count))
                        for _rsid, (_symbol, _timeframe, _count) in probe_registered.items():
                            if _rsid in probe_recorded or _rsid not in probe_static:
                                continue
                            probe_recorded.add(_rsid)
                            if (_rsid in deferred_sec_ids and _symbol is not None
                                    and _runtime_feed(_rsid, str(_symbol), None if _timeframe is None
                                                      else str(_timeframe))[4] == 'same'):
                                if not cast('dict[str, dict]', sec_contexts)[_rsid].get('is_ltf'):
                                    probe_same[_rsid] = self._calc_bars_request(_count)
                                continue
                            _feed = _registered_feed(_rsid, _symbol, _timeframe)
                            if _feed is not None:
                                self._probe_feed_requests.setdefault(_feed, []).append(
                                    self._calc_bars_request(_count))

                    probe_record = _record_probe_requests

                # noinspection PyProtectedMember
                def _prepare_security_context(sid: str, data_source) -> tuple:
                    """Derive everything the CHART needs before this context's
                    first signal — without starting its child process.

                    ``load_htf_bar_opens`` fills the real bar grid every
                    chart-side target computation reads, and the batch plan that
                    follows from it decides whether the context runs per bar or
                    as one round. Both must therefore be in place from the
                    context's very first signal, while the child process itself
                    is only needed once the chart actually READS the context
                    (see ``_start`` in :func:`~pynecore.core.security.create_chart_protocol`).

                    Idempotent: the result is cached per sid.

                    :param sid: The context's id.
                    :param data_source: Its resolved OHLCV path or PluginSymbol.
                    :return: ``(data_source, chart_ring_capacity,
                        chart_ring_arena, dev_batch_spec)``.
                    """
                    prepared = _sec_prepared.get(sid)
                    if prepared is not None:
                        return prepared
                    sec_state = sec_states[sid]  # noqa - guaranteed non-None inside if sec_contexts
                    # THE single decision point of the developing-round skip.
                    # Everything it is conditioned on is final once a context is
                    # prepared — its lookahead mode and the feed it resolved to —
                    # and the developing batch armed below plans the very rounds
                    # the skip removes, so it has to be decided here, before the
                    # spec is built. Every path leads through this function: the
                    # static first signal (``_lazy_prepare``), the deferred
                    # resolver, the lazy spawn and an adopted group member.
                    sec_state.dev_skip = dev_skip_active(
                        sec_state, sid, has_consumers=bool(sec_consumers.get(sid)))
                    _chart_ring_capacity = 0
                    _chart_ring_arena = 0
                    # Chart-type request (``ticker.heikinashi()``): the child
                    # applies the per-bar transform (backtest and live alike), so
                    # there is no live-mode restriction. An LTF (sub-bar) chart
                    # type would need per-intrabar transformation that the
                    # child-side per-period step does not do — reject it clearly.
                    if sec_state.chart_type is not None and sec_state.is_ltf:
                        raise NotAvailableError(
                            function=f"request.security_lower_tf with "
                                     f"ticker.{sec_state.chart_type}")
                    # D/W/M HTF contexts confirm boundaries by walking the
                    # child's actual bar opens (correct for sparse series).
                    # Backtest only: a file-backed child realizes the real
                    # trading calendar; a live PluginSymbol stream has no static
                    # file to walk.
                    if not isinstance(data_source, PluginSymbol):
                        # Context fed a FINER base feed: pre-resample to the
                        # security timeframe so the child exposes one AGGREGATED
                        # bar per period (TradingView's "resampled from the chart
                        # base data") instead of a single raw sub-bar. No-op for a
                        # feed already at/above the security TF; never for LTF
                        # (needs sub-bars). Same-TF contexts reaching here are
                        # ALWAYS cross-symbol (a same-symbol+same-TF context is a
                        # no-child ``same_context``), so a finer feed for them
                        # must be aggregated to the chart TF too, or the child
                        # would expose a raw sub-bar where TradingView resamples.
                        # The feed as resolved, before any per-run resample or cut
                        _feed_path = str(data_source)
                        if not sec_state.is_ltf:
                            data_source = _resample_finer_security_feed(
                                str(data_source), str(sec_state.timeframe),
                                sec_resample_dirs)
                        # ``calc_bars_count`` limits every context to its own last
                        # bars too, so the child, the bar grid and the batch plan
                        # below all have to see the cut feed. A script timeframe
                        # counts HTF bars instead, which nothing has measured yet.
                        # MEASURED (BINANCE:BTCUSDT 30, 2026-12-08, no script limit,
                        # every call with ``calc_bars_count = 42``): an ETHUSDT "30"
                        # context plots ``bar_index`` 0..41 on the last 42 chart bars
                        # and its ``ta.sma(close, 5)`` warms on the fifth, the chart
                        # symbol's "60" context holds values on the last 82 chart
                        # bars. A lower-timeframe context keeps the last intrabars
                        # its feed's calls count (:meth:`_ltf_window_keep`).
                        _calc_bars_count = self._calc_bars_count()
                        if self._calc_window_known():
                            _ctx_sec = _try_in_seconds(str(sec_state.timeframe))
                            _chart_sec = _try_in_seconds(chart_tf)
                            _script_keep = (max(1, _calc_bars_count * _chart_sec // _ctx_sec)
                                            if _calc_bars_count > 0 and _ctx_sec and _chart_sec
                                            else 0)
                            # The static requests the probe found on the feed, else
                            # the request of the dynamic call that ran on it first,
                            # else this context's own: it creates the feed
                            _feed = _feed_key(sid, _feed_path)
                            _window_key = (_feed, sec_state.is_ltf)
                            _kept = _feed_windows.get(_window_key)
                            if _kept is None:
                                _requests = self._probe_feed_requests.get(_feed)
                                if not _requests:
                                    _requests = [self._probe_dynamic_first[_feed]
                                                 if _feed in self._probe_dynamic_first
                                                 else sec_state.calc_bars_count]
                                _kept = (self._ltf_window_keep(_requests, _script_keep)
                                         if sec_state.is_ltf
                                         else (self._calc_window_keep(_requests, _script_keep),
                                               False))
                                _feed_windows[_window_key] = _kept
                            _keep, _counted = _kept
                            if _keep:
                                # A counted lower-timeframe window ends with the last
                                # intrabar of the chart's last bar
                                _anchor_ms = int(self.last_bar_time)
                                if _counted and _chart_sec:
                                    _anchor_ms += _chart_sec * 1000 - 1
                                data_source = _calc_window_security_feed(
                                    str(data_source), str(sec_state.timeframe),
                                    str(sec_state.timeframe), _keep,
                                    _anchor_ms, sec_resample_dirs)
                        load_htf_bar_opens(sec_state, str(data_source))
                        load_ltf_first_ms(sec_state, str(data_source))
                        # Historical BATCH round: the chart drives this context
                        # once for its whole historical phase and pairs the
                        # values out of the child's ring, instead of a wake-up
                        # round trip per chart bar. Decided HERE because the
                        # child has to allocate that ring at spawn — the plan
                        # needs the real bars ``load_htf_bar_opens`` just read.
                        if (_batch_allowed
                                and batch_eligible(sec_state, sid,
                                                   is_live=lib._is_live)
                                and plan_historical_batch(
                                    sec_state, int(self.last_bar_time or 0))):
                            _chart_ring_capacity = sec_state.batch_capacity
                            _chart_ring_arena = sec_state.batch_arena
                        elif (_dev_batch_allowed
                                and dev_batch_eligible(
                                    sec_state, sid, is_live=lib._is_live,
                                    has_consumers=bool(sec_consumers.get(sid)))
                                and prepare_developing_batch(
                                    sec_state, self._dev_batch_spec(sec_state),
                                    int(self.last_bar_index) + 1)):
                            # Historical DEVELOPING batch: the chart's own bars
                            # decide every push this context would have received,
                            # so the child reproduces the whole sequence from the
                            # chart's own bar window and replays it while running
                            # ahead of the chart.
                            _chart_ring_capacity = sec_state.batch_capacity
                            _chart_ring_arena = sec_state.batch_arena
                    elif sec_state.is_ltf:
                        # Live streaming LTF: no static first bar to load, so the
                        # subprocess pulls intrabars from its own streamer and
                        # ``__sec_signal__`` drives the LTF-window path for every
                        # round (warmup replay and live alike).
                        sec_state.ltf_live_stream = True
                    prepared = (data_source, _chart_ring_capacity, _chart_ring_arena,
                                sec_state.dev_batch_spec)
                    _sec_prepared[sid] = prepared
                    return prepared

                def _merge_group(sid: str) -> 'list[str] | None':
                    """Which contexts may share ONE child process with ``sid``."""
                    return _security_merge_group(
                        sid, all_sec_ids,
                        cast('dict[str, dict]', sec_contexts),
                        sec_states,  # noqa - non-None inside if sec_contexts
                        _sec_prepared, sec_processes, no_process_ids,
                        deferred_sec_ids, sec_ohlcv_paths,
                        self._missing_sec_data, _merge_disabled,
                        _cyclic_groups)

                def _spawn_security_process(sid: str, data_source,
                                            members: 'list[str] | None' = None):
                    """Start the child process of this context (preparing it first).

                    With ``members`` the child serves the whole group: ``sid`` is
                    its primary and the only slot the chart schedules, while the
                    per-context arguments below travel as maps so each member
                    keeps its own result block, ring, events and fast path.
                    """
                    sec_state = sec_states[sid]  # noqa - guaranteed non-None inside if sec_contexts
                    (data_source, _chart_ring_capacity, _chart_ring_arena,
                     _dev_batch_spec) = _prepare_security_context(sid, data_source)
                    (served, _ohlcv_fields, _ohlcv_tuple, _slice_main,
                     _capacities, _arenas, _ready_events, _done_events,
                     _member_consumers, _watch_events) = _security_spawn_maps(
                        sid, members, cast('dict[str, dict]', sec_contexts),
                        sec_states,  # noqa - non-None inside if sec_contexts
                        _sec_prepared, sec_consumers,
                        _chart_ring_capacity, _chart_ring_arena)
                    _registry_parent_conn, _registry_child_conn = mp_context.Pipe()
                    sec_registry_pipes[sid] = _registry_parent_conn
                    # The child reports the exception that ends it here, for the
                    # death watcher to put into the chart's error
                    _failure_read_conn, _failure_write_conn = mp_context.Pipe(duplex=False)
                    # A profiled run profiles the child too: it sends what it measured
                    # through a pipe of its own as it stops
                    _profile_conn = None
                    if self._profiler is not None:
                        _profile_conn = cast('RunProfiler', self._profiler).open_context(
                            sec_state.timeframe,
                            data_source.symbol if isinstance(data_source, PluginSymbol)
                            else Path(data_source).name)
                    proc = mp_context.Process(
                        target=run_security_process,
                        args=(
                            served,
                            script_path_str,
                            data_source,
                            sec_sync_block.name,  # noqa
                            all_sec_ids,
                            _ready_events,
                            sec_state.advance_event,
                            _done_events,
                            sec_state.stop_event,
                            sec_state.is_ltf,
                            sec_result_locks,
                            _ohlcv_fields,
                            _ohlcv_tuple,
                            _slice_main,
                            sec_state.chart_type,
                            chart_tf,
                            sec_state.plain_ltf,
                            sec_state.chart_type_warmup,
                            _sec_registry(),
                            sec_state.chart_calendar,
                            sec_ring_conditions,
                            _member_consumers,
                            _registry_child_conn,
                            _capacities,
                            _arenas,
                            None,  # Input overrides are included in resolved_configs.
                            None,  # Setting overrides are included in resolved_configs.
                            _dev_batch_spec,
                        ),
                        # Read per spawn: the forkserver froze its own copy of
                        # the environment at the first child and a replay may
                        # have re-pinned ``timenow`` since. Kept out of ``args``
                        # because that tuple describes the CONTEXT, and its tail
                        # is what identifies a planned developing batch.
                        kwargs={'run_env': child_run_env(self._events_dir), 'resolved_configs': resolved_configs,
                                'profile_conn': _profile_conn,
                                'failure_conn': _failure_write_conn},
                        daemon=True,
                    )
                    proc.start()
                    # The child owns its end now; keeping the parent's copy of
                    # it open would stop the child from ever seeing EOF.
                    _registry_child_conn.close()
                    _failure_write_conn.close()
                    if _profile_conn is not None:
                        _profile_conn.close()
                    # Tell the children spawned EARLIER what this context is.
                    # Their snapshots either omitted it (runtime-resolved) or
                    # predate ``load_htf_bar_opens``, which is what fills the
                    # calendar the as-of extension needs.
                    for m in served:
                        sec_processes[m] = proc
                        _publish_sec_record(m)
                    # ONE watcher for the whole group, with EVERY member's waits
                    # among the events it releases: a death raises out of any
                    # chart wait, whichever member it was waiting on.
                    watch_security_child(
                        sid, proc, sec_failed_children,
                        _watch_events,
                        tuple(st.stop_event for st in sec_states.values()),  # noqa
                        _failure_read_conn,
                    )

                def _runtime_feed(sid: str, symbol: str,
                                  timeframe: str | None) -> tuple[str, str | None, str, bool, str]:
                    """How a context resolves from a runtime symbol and timeframe.

                    The decisions of ``_deferred_resolve``, with no side
                    effect, so a registered request (see :meth:`_probe_calc_bars`)
                    names the same feed the context's own resolution does.

                    :param sid: The context's id.
                    :param symbol: The symbol, with any chart-type marker.
                    :param timeframe: The timeframe, empty or None for the chart's.
                    :return: ``(base symbol, chart type, timeframe, other listing,
                        kind)``, the kind ``'invalid_ltf'`` for a lower-timeframe
                        request above the body's timeframe, ``'same'`` for the
                        chart's own symbol and timeframe, ``'feed'`` otherwise.
                    """
                    # Strip any chart-type marker (``ticker.heikinashi()``) so the
                    # same-context / same-symbol decisions run on the base symbol.
                    base_symbol, chart_type = _split_chart_type(symbol)
                    resolved_tf = timeframe if timeframe else run_tf
                    if sec_states[sid].is_ltf and _ltf_timeframe_too_high(resolved_tf, run_tf):  # noqa
                        return base_symbol, chart_type, resolved_tf, False, 'invalid_ltf'
                    # The context may turn out to be the chart's own symbol and
                    # timeframe: no subprocess and no data file is needed, the
                    # inline same-context write/read path serves it. A chart-type
                    # request (Heikin Ashi) is excluded — it always needs a
                    # subprocess that applies the per-bar transform.
                    other_listing = self._bare_ticker_names_other_listing(
                        str(base_symbol), resolved_tf)
                    if (chart_type is None and chart_ticker is not None
                            and str(base_symbol) in own_symbols and not other_listing
                            and _same_timeframe(resolved_tf, run_tf)):
                        return base_symbol, chart_type, resolved_tf, other_listing, 'same'
                    return base_symbol, chart_type, resolved_tf, other_listing, 'feed'

                # Callback for lazy resolution of deferred security contexts
                # noinspection PyProtectedMember
                def _deferred_resolve(sid: str, symbol: str, timeframe: str | None):
                    if sid not in deferred_sec_ids:
                        return
                    deferred_sec_ids.discard(sid)
                    # ``symbol`` keeps any chart-type marker for
                    # ``_resolve_security_data`` (which needs it to route a
                    # same-symbol request to the chart feed); the chart type is
                    # recorded so the child transforms per bar.
                    base_symbol, chart_type, resolved_tf, other_listing, kind = _runtime_feed(
                        sid, symbol, timeframe)
                    current_chart_tf = run_tf
                    _state = sec_states[sid]  # noqa - guaranteed non-None inside if sec_contexts
                    if kind == 'invalid_ltf':
                        if not cast('dict[str, dict]', sec_contexts)[sid].get(
                                'ignore_invalid_timeframe'):
                            raise _ltf_timeframe_error(resolved_tf, current_chart_tf)
                        _state.timeframe = resolved_tf
                        invalid_ltf_ids.add(sid)
                        no_process_ids.add(sid)
                        _publish_sec_record(sid)
                        return
                    if kind == 'same':
                        _state.timeframe = resolved_tf
                        _state.same_timeframe = True
                        _state.resampler = None
                        same_context_ids.add(sid)
                        no_process_ids.add(sid)
                        _publish_sec_record(sid)
                        return
                    # Update SecurityState with correct timeframe info
                    sec_state = sec_states[sid]  # noqa - guaranteed non-None inside if sec_contexts
                    sec_state.chart_type = chart_type
                    sec_state.timeframe = resolved_tf
                    same_tf = _same_timeframe(resolved_tf, current_chart_tf)
                    sec_state.same_timeframe = same_tf
                    # Plain security resolving to a timeframe FINER than the
                    # chart's: scalar LTF merge (last/first intrabar of the
                    # chart bar) — no resampler, no HTF machinery.
                    plain_ltf = False
                    if not same_tf and not sec_state.is_ltf:
                        from ..lib import timeframe as tf_module
                        sec_seconds = tf_module._in_seconds(resolved_tf)
                        chart_seconds = tf_module._in_seconds(current_chart_tf)
                        plain_ltf = 0 < sec_seconds < chart_seconds
                    sec_state.plain_ltf = plain_ltf
                    sec_state.plain_ltf_span_ms = (
                        sec_seconds * 1000 if plain_ltf else 0)  # noqa - bound above when plain_ltf
                    if same_tf or plain_ltf:
                        sec_state.resampler = None
                    elif sec_state.resampler is None:
                        from .resampler import Resampler
                        sec_state.resampler = Resampler.get_resampler(resolved_tf)
                    # Resolve the OHLCV source and prefetch the security's own
                    # syminfo BEFORE the session-anchor decision below, so the
                    # anchor reads ``self._sec_syminfos[sid]`` (the security
                    # symbol's session) instead of falling back to the chart
                    # syminfo. For a cross-symbol HTF in a different exchange
                    # session this is what keeps the HTF grid aligned to the
                    # security's session open.
                    resolve_ctx = {
                        'symbol': symbol,
                        'timeframe': resolved_tf,
                        'ignore_invalid_symbol': cast('dict[str, dict]', sec_contexts)[sid].get(
                            'ignore_invalid_symbol', False
                        ),
                    }
                    resolved = self._resolve_security_data(
                        {sid: resolve_ctx}, defer_missing=True)
                    resolved = self._prefetch_sec_syminfos(
                        resolved, sec_contexts={sid: resolve_ctx},
                    )
                    resolved_path = resolved[sid]
                    sec_ohlcv_paths[sid] = resolved_path
                    sec_state.chart_type_warmup = self._chart_type_warmup.get(sid)
                    # Now that the real symbol/timeframe are known, redo the
                    # session-anchor decision (the placeholder TF at setup may
                    # have been the chart TF, and the syminfo may only now be
                    # resolved).
                    if same_tf or plain_ltf:
                        sec_state.session_starts = None
                        sec_state.session_tz = None
                        sec_state.session_opening_hours = None
                        sec_state.session_corrections = None
                    else:
                        from .security import resolve_session_anchor
                        si = self._sec_syminfos.get(sid) or self.syminfo
                        (sec_state.session_starts, sec_state.session_tz,
                         sec_state.session_opening_hours,
                         sec_state.session_corrections) = (
                            resolve_session_anchor(si, resolved_tf, self.tz))
                    if plain_ltf and sec_state.chart_resampler is None:
                        # Single-period civil D/W/M chart: the LTF target needs
                        # the chart bar's civil period end (setup only attaches
                        # this for static ``is_ltf`` contexts).
                        from ..lib import timeframe as tf_module
                        from .resampler import Resampler
                        chart_mod, chart_mult = tf_module._process_tf(current_chart_tf)
                        if chart_mod in ('D', 'W', 'M') and chart_mult == 1:
                            sec_state.chart_resampler = (
                                Resampler.get_resampler(current_chart_tf))
                            sec_state.chart_dwm_modifier = chart_mod
                    # Now that the real symbol/timeframe are known, decide
                    # whether the live HTF transport applies. ``setup_security_states``
                    # built the aggregator under the assumption ``sym is None``
                    # ⇒ same-symbol; reverse that decision if the resolved symbol
                    # is cross-symbol, or attach one if the timeframe just
                    # promoted from chart-TF to HTF.
                    # Every spelling of the chart instrument (bare, exchange
                    # qualified, empty) is the same instrument, so all of them
                    # keep the chart-side HTF transport
                    is_same_symbol = (chart_ticker is None
                                      or (str(base_symbol) in own_symbols
                                          and not other_listing))
                    needs_aggregator = (not same_tf) and (not plain_ltf) and is_same_symbol
                    if needs_aggregator and sec_state.htf_aggregator is None:
                        from .htf_aggregator import HTFAggregator
                        sec_state.htf_aggregator = HTFAggregator(
                            resolved_tf, self.tz,
                            session_starts=sec_state.session_starts,
                            chart_span_ms=(sec_state.chart_off + 1
                                           if sec_state.chart_off else 0),
                            grid_mode=self._sec_grid_mode(sid),
                            corrections=sec_state.session_corrections)
                    elif not needs_aggregator and sec_state.htf_aggregator is not None:
                        sec_state.htf_aggregator = None
                    elif (needs_aggregator
                          and sec_state.htf_aggregator is not None
                          and sec_state.htf_aggregator.timeframe != resolved_tf):
                        # Timeframe resolved to something different from the
                        # placeholder used at setup — rebuild for the right TF.
                        from .htf_aggregator import HTFAggregator
                        sec_state.htf_aggregator = HTFAggregator(
                            resolved_tf, self.tz,
                            session_starts=sec_state.session_starts,
                            chart_span_ms=(sec_state.chart_off + 1
                                           if sec_state.chart_off else 0),
                            grid_mode=self._sec_grid_mode(sid),
                            corrections=sec_state.session_corrections)
                    # Cross-symbol HTF + lookahead_on: developing bar cannot be
                    # aggregated from chart OHLCV (wrong instrument). Chart-side
                    # read returns ``na`` for every chart bar inside an open HTF
                    # period; the subprocess still advances on closed cross-symbol
                    # HTF bars, so close[1] at the period boundary delivers the
                    # just-closed close.
                    sec_state.na_on_developing = (
                            (not same_tf)
                            and (not plain_ltf)
                            and (not is_same_symbol)
                            and sec_state.lookahead is Lookahead.ON
                            and not ALLOW_LOOKAHEAD
                    )
                    # OHLCV source and syminfo were resolved above; prepare the
                    # context (or mark it as no-process when the symbol was
                    # downgraded to ``None``). The child process itself starts at
                    # the context's first READ, like a static one's — but its
                    # peer record goes out NOW: a consumer child blocked on this
                    # context's record must be released by the resolution, not by
                    # a spawn that may never happen.
                    if resolved_path is not None:
                        _prepare_security_context(sid, resolved_path)
                        _publish_sec_record(sid)
                    else:
                        # Either ``ignore_invalid_symbol=True`` downgraded the
                        # live syminfo lookup to ``None``, or no feed was found
                        # for the resolved symbol at all (``defer_missing``).
                        # Mark the sid as no-process so ``__sec_signal__``
                        # short-circuits instead of waiting on a child that was
                        # never spawned; an unprovisioned context raises at its
                        # first read instead.
                        no_process_ids.add(sid)
                        _publish_sec_record(sid)

                # First-signal callback for static contexts: prepare the bar grid
                # and the batch plan the chart-side target computation needs from
                # this bar on, but do NOT start a child yet.
                def _lazy_prepare(sid: str):
                    resolved_path = sec_ohlcv_paths.get(sid)
                    if (resolved_path is not None and sid not in no_process_ids
                            and sid not in sec_processes):
                        _prepare_security_context(sid, resolved_path)
                    if sid in runtime_gaps_ids:
                        # Left out of the registry until its gaps mode arrived
                        # (see ``_sec_registry``): a child spawned earlier waits
                        # for this record instead of pairing with ``gaps_off``.
                        _publish_sec_record(sid)

                # First-read callback for static contexts. The ``sec_processes``
                # check makes it safe to call after the deferred resolver too —
                # a deferred context spawns its process inside ``_deferred_resolve``,
                # and spawning it again would leak a duplicate child.
                def _lazy_spawn(sid: str, members: 'list[str] | None' = None):
                    resolved_path = sec_ohlcv_paths.get(sid)
                    if (resolved_path is not None and sid not in no_process_ids
                            and sid not in sec_processes):
                        _spawn_security_process(sid, resolved_path, members)

                # Eager-spawn auto-rate-source contexts. These hidden
                # ``__auto_rate_*`` sec_ids carry the FX feed for
                # ``request.security(..., currency=...)`` requests; no Pine
                # statement calls ``__sec_signal__`` for them, so the lazy
                # path never fires. Without an immediate spawn the
                # subprocess never starts, its :class:`ResultBlock` stays
                # empty, and ``CurrencyRateProvider`` reads ``NaN`` for
                # every conversion.
                for _sid, _ps in sec_ohlcv_paths.items():
                    if (isinstance(_ps, PluginSymbol) and _ps.is_rate_source
                            and _sid not in no_process_ids):
                        _spawn_security_process(_sid, _ps)

                # Build currency conversion map from security contexts.
                # Live-mode PluginSymbol sources expose syminfo via the
                # chart-side prefetch (``self._sec_syminfos``); file-mode
                # sources still load it from the sibling ``.toml``.
                currency_conversions: dict[str, tuple[str, str]] = {}
                for sec_id, ctx in sec_contexts.items():
                    target_cur = ctx.get('currency')
                    if target_cur is None:
                        continue
                    target_cur_str = str(target_cur)
                    if not target_cur_str or target_cur_str.lower() in ('', 'na', 'nan'):
                        continue
                    sec_si = self._sec_syminfos.get(sec_id)
                    if sec_si is None:
                        ohlcv_path = sec_ohlcv_paths.get(sec_id)
                        if isinstance(ohlcv_path, str):
                            sec_toml = Path(ohlcv_path).with_suffix('.toml')
                            if sec_toml.exists():
                                sec_si = SymInfo.load_toml(sec_toml)
                    if sec_si is not None and sec_si.currency:
                        currency_conversions[sec_id] = (sec_si.currency, target_cur_str)

                # Passed BY REFERENCE (like ``no_process_ids``): the deferred-resolve
                # callback can discover late that a context is the chart's own
                # symbol+timeframe and append it, and every consumer — the protocol
                # closures and the modules' ``__same_context__`` — must see that
                same_ctx_ref = same_context_ids
                # Collect hidden ``__auto_rate_*`` sec_ids so the chart
                # loop can tick their subprocesses each bar — no Pine call
                # signals them, and without per-bar advance their
                # ResultBlock stays empty and ``CurrencyRateProvider``
                # returns NaN for every conversion.
                auto_rate_sec_ids = frozenset(
                    sid for sid, ps in sec_ohlcv_paths.items()
                    if isinstance(ps, PluginSymbol) and ps.is_rate_source
                    and sid not in no_process_ids
                )
                (signal_fn, write_fn, read_fn, wait_fn,
                 sec_cleanup_fn, signal_rate_sources_fn,
                 sec_begin_bar_fn, sec_end_bar_fn) = create_chart_protocol(
                    sec_states, sec_sync_block,
                    deferred_resolve_fn=_deferred_resolve if deferred_sec_ids else None,
                    # Both are unconditional: they key off ``sec_ohlcv_paths``,
                    # which a static context fills at setup and a deferred one
                    # at its own resolution, and no-op for anything else.
                    prepare_fn=_lazy_prepare,
                    lazy_spawn_fn=_lazy_spawn,
                    same_context_ids=same_ctx_ref,
                    no_process_ids=no_process_ids,
                    unresolved_ids=deferred_sec_ids,
                    missing_data_ids=self._missing_sec_data,
                    # Unconditional: ``same_context_ids`` can gain members AFTER setup
                    # (a deferred context resolving to the chart's own symbol+TF), and
                    # ``__sec_write__`` no-ops on ``result_blocks=None`` — gating on the
                    # set being non-empty here would leave such a context's
                    # ``data_ready`` forever unset and deadlock its ``__sec_read__``.
                    result_blocks=sec_result_blocks,
                    currency_conversions=currency_conversions or None,
                    sec_processes=sec_processes,
                    auto_rate_sec_ids=auto_rate_sec_ids,
                    failed_children=sec_failed_children,
                    ring_conditions=sec_ring_conditions,
                    consumers_by_sid=sec_consumers,
                    merge_group_fn=_merge_group,
                    merge_primary=sec_merge_primary,
                    merge_members=sec_merge_members,
                    invalid_ltf_ids=invalid_ltf_ids,
                    first_signal_fn=probe_signals.setdefault if _probe else None,
                )
                self._sec_begin_bar_fn = sec_begin_bar_fn
                self._sec_end_bar_fn = sec_end_bar_fn
                if _probe:
                    read_fn = self._probe_reads(read_fn, probe_static, sec_states,
                                                sec_ohlcv_paths, no_process_ids,
                                                same_ctx_ref, _feed_key)
                for _sec_mod in sec_modules:
                    inject_protocol(_sec_mod, signal_fn, write_fn, read_fn, wait_fn,
                                    same_context=same_ctx_ref,
                                    register_fn=(request_register_fn(probe_registered)
                                                 if _probe else None))
                self._signal_rate_sources_fn = signal_rate_sources_fn

            # Initialize calc_on_order_fills snapshot (for COOF or live mode).
            var_snapshot: instance_state.RootVarSnapshot | None = None
            is_live = lib._is_live
            # Indicators always run on every tick; strategies only if calc_on_every_tick
            run_on_every_tick = not is_strat or self.script.calc_on_every_tick
            # MEASURED — `process_orders_on_close=True` does NOT disable COOF: on the
            # bar where a resting exit fills, the body runs at the fill's node AND
            # again at the close, so a market entry placed on that bar fills TWICE,
            # once at the node price and once at the close (BINANCE:BTCUSDT 30m,
            # 41 vs 40 trades against the same script with COOF off).
            coof_active = is_strat and self.script.calc_on_order_fills
            # `calc_on_every_history_tick` runs the body at every node of the
            # emulator's assumed path of a HISTORICAL bar instead of once at its
            # close. It subsumes `calc_on_order_fills`: every fill already has a
            # pass standing on it, and TV adds no further execution when both are
            # set. `process_orders_on_close` does NOT disable it (measured
            # 2026-08-18 on BINANCE:BTCUSDT 60m), nor COOF.
            ceht_active = is_strat and self.script.calc_on_every_history_tick
            # Companion to the var snapshot: a discarded re-execution advances
            # the function instances' internal state too (``ta.tr``'s previous
            # close and friends), and the committed run must see the bar-start
            # state — dropping the instances via ``reset()`` loses their
            # history instead (see ``RootChildSnapshot``).
            child_snapshot: instance_state.RootChildSnapshot | None = None
            if coof_active or ceht_active:
                var_snapshot = instance_state.RootVarSnapshot(root_keys)
                child_snapshot = instance_state.RootChildSnapshot(root_keys)
            elif is_live:
                # Not only for every-tick execution: the live feed also continues
                # the last warmup bar under its own timestamp, and that bar's
                # warmup run has to be rolled back like any other discarded one.
                var_snapshot = instance_state.RootVarSnapshot(root_keys)
                child_snapshot = instance_state.RootChildSnapshot(root_keys)
            # Rolled back wherever ``var_snapshot`` is, but never gated on
            # ``has_vars``: a script with no var slots still draws.
            drawing_snapshot = DrawingSnapshot()

            def _probe_bar_done() -> bool:
                """Take in what a probed bar signalled; whether the probe may end.

                Called after every probed bar, also one that raised. The first bar
                signals every context reached on every bar, one that raises those
                before the error. The probe goes on, muted as on its first bar, until
                every awaited context has signalled or had its request registered
                (see :meth:`_probe_calc_bars`).
                """
                probed_states = sec_states or {}
                probed_contexts = sec_contexts or {}
                for probed_sid in probe_static:
                    # A lower-timeframe call's count cuts its own feed only. MEASURED
                    # (CAPITALCOM:EURUSD 30, 2026-12-19): beside a "1" call with
                    # ``calc_bars_count = 60`` every one of the 24480 chart bars
                    # calculated.
                    if (not probed_contexts[probed_sid].get('has_calc_bars')
                            or probed_contexts[probed_sid].get('is_ltf')):
                        continue
                    if probed_sid in same_context_ids:
                        probed_count = probed_states[probed_sid].calc_bars_count
                        if probed_count is None:
                            probed_count = self._calc_bars_request(
                                probe_registered[probed_sid][2] if probed_sid in probe_registered
                                else probed_contexts[probed_sid].get('calc_bars_count'))
                    else:
                        probed_count = probe_same.get(probed_sid)
                    self._calc_bars_from_calls = max(self._calc_bars_from_calls,
                                                     probed_count or 0)
                if probe_record is not None:
                    probe_record()
                return all(probed_sid in probe_signals or probed_sid in probe_registered
                           for probed_sid in probe_awaited)

            # --timeframe mode: magnifier_iter provides sub-TF data
            if self._magnifier_iter is not None:
                if is_strat and self.script.use_bar_magnifier:
                    # Bar magnifier: accurate order fills at sub-bar resolution
                    yield from self._run_iter_magnified(
                        lib, barstate, position, run_main, lib_mains, var_snapshot,
                        drawing_snapshot, is_strat=is_strat, on_progress=on_progress,
                        string=string, child_snapshot=child_snapshot,
                        probe_bar_done=_probe_bar_done if _probe else None,
                    )
                    return
                else:
                    # On-the-fly aggregation: aggregate sub-TF to chart TF
                    self.ohlcv_iter = (w.aggregated
                                       for w in self._bar_magnifier(self._magnifier_iter))

            # --- Helper closures for DRY ---
            signal_rate_sources_fn = self._signal_rate_sources_fn
            sec_begin_bar_fn = self._sec_begin_bar_fn
            sec_end_bar_fn = self._sec_end_bar_fn

            # noinspection PyProtectedMember
            def _run_libs_and_main():
                try:
                    if sec_begin_bar_fn is not None:
                        sec_begin_bar_fn(lib._time, lib._next_time,
                                         bool(barstate.isconfirmed))
                    # Broker mode only: open a fresh order-evaluation scope before
                    # any strategy.close() runs, so two same-bar closes net into one
                    # order while a calc_on_every_tick re-issue replaces rather than
                    # doubles the pending close (see BrokerPosition.begin_evaluation).
                    if self._order_sync_engine is not None:
                        position.begin_evaluation()
                    # Advance hidden ``__auto_rate_*`` subprocesses before
                    # libraries/main run so any ``request.currency_rate`` /
                    # ``currency=`` conversion looks up a freshly-written
                    # close from the rate-source ResultBlock instead of NaN.
                    if signal_rate_sources_fn is not None:
                        signal_rate_sources_fn()
                    lib._lib_semaphore = True
                    lib._in_lib_main = True
                    try:
                        for run_lib_main in lib_mains:
                            run_lib_main()
                    except Exception as failure:
                        error = located(failure, int(lib.bar_index), lib._time)
                        if error is failure:
                            raise
                        raise error from None
                    finally:
                        lib._in_lib_main = False
                        # The probe runs the script as muted as a library
                        lib._lib_semaphore = _probe
                    try:
                        r = run_main()
                    except Exception as failure:
                        error = located(failure, int(lib.bar_index), lib._time)
                        if error is failure:
                            raise
                        raise error from None
                    finally:
                        if sec_end_bar_fn is not None:
                            sec_end_bar_fn()
                except PyneError as failure:
                    # A security context's error a hook hands over (a child that
                    # stopped while the end hook drained it) is reported on this bar
                    located(failure, int(lib.bar_index), lib._time)
                    raise
                if r is not None:
                    if not isinstance(r, dict):
                        raise self._main_result_error()
                    lib._plot_data.update(r)

            # noinspection PyProtectedMember
            def _write_plot_row(row_candle, values):
                """Write one output row of the plot CSV.

                :param row_candle: The bar the row is keyed by — a CHART bar in
                    script-timeframe mode, the executed bar otherwise.
                :param values: Plot values for this row.
                """
                if not self.plot_writer or not values:
                    return
                ef = {} if row_candle.extra_fields is None else dict(row_candle.extra_fields)
                ef.update(values)
                self.plot_writer.write_ohlcv(row_candle._replace(extra_fields=ef))

            # noinspection PyProtectedMember
            def _write_bar_output(bar_candle):
                nonlocal broker_trades_closed_written
                _write_plot_row(bar_candle, lib._plot_data)

                self._write_viz_bar()

                if is_strat and self.trades_writer and position:
                    # ``SimPosition`` rebuilds ``new_closed_trades`` every bar, so
                    # the whole list is this bar's closes. ``BrokerPosition`` never
                    # clears it (it is the session-wide closed-trade log), so slice
                    # off only the tail appended since the last write to avoid
                    # re-emitting every prior trade on each subsequent bar.
                    if broker_mode:
                        new_trades = position.new_closed_trades[broker_trades_closed_written:]
                        broker_trades_closed_written = len(position.new_closed_trades)
                    else:
                        new_trades = position.new_closed_trades
                    for closed_trade in new_trades:
                        self._trade_num += 1
                        self.trades_writer.write(
                            self._trade_num, closed_trade.entry_bar_index,
                            "Entry long" if closed_trade.size > 0 else "Entry short",
                            closed_trade.entry_comment if closed_trade.entry_comment else closed_trade.entry_id,
                            string.format_time(closed_trade.entry_time),  # type: ignore
                            closed_trade.entry_price, abs(closed_trade.size), closed_trade.profit,
                            f"{closed_trade.profit_percent:.2f}", closed_trade.cum_profit,
                            f"{closed_trade.cum_profit_percent:.2f}", closed_trade.max_runup,
                            f"{closed_trade.max_runup_percent:.2f}", closed_trade.max_drawdown,
                            f"{closed_trade.max_drawdown_percent:.2f}",
                        )
                        self.trades_writer.write(
                            self._trade_num, closed_trade.exit_bar_index,
                            "Exit long" if closed_trade.size > 0 else "Exit short",
                            closed_trade.exit_comment if closed_trade.exit_comment else closed_trade.exit_id,
                            string.format_time(closed_trade.exit_time),  # type: ignore
                            closed_trade.exit_price, abs(closed_trade.size), closed_trade.profit,
                            f"{closed_trade.profit_percent:.2f}", closed_trade.cum_profit,
                            f"{closed_trade.cum_profit_percent:.2f}", closed_trade.max_runup,
                            f"{closed_trade.max_runup_percent:.2f}", closed_trade.max_drawdown,
                            f"{closed_trade.max_drawdown_percent:.2f}",
                        )

            # noinspection PyProtectedMember
            def _coof_loop():
                """COOF re-execution loop: process orders, re-execute on fills."""
                # Broker mode: no synchronous fill-driven re-execution — exchange
                # fills arrive asynchronously and are routed on the next sync.
                # ``var_snapshot`` also exists for a live every-tick script that
                # has calc_on_order_fills off, so the flag — not the snapshot —
                # decides whether a fill re-runs the body.
                if broker_mode or not coof_active:
                    self._process_orders(position)
                    return
                sim = sim_position
                old_fills = sim._fill_counter
                sim._coof_cursor = -1
                sim.process_orders(coof=True)
                new_fills = sim._fill_counter
                if new_fills <= old_fills:
                    return
                # ``process_orders`` clears ``new_closed_trades`` on entry — it is
                # this BAR's closes, not this pass's — so each pass's closes are
                # collected before the next pass wipes them, and the whole bar is
                # put back at the end for the writers and the yielded value.
                bar_closed_trades = list(sim.new_closed_trades)
                # Nothing of this bar's body has run yet, so the drawings and the
                # function instances are still exactly what the bar started with.
                # Saving here and not at the call site keeps a bar without a fill
                # free of the cost.
                drawing_snapshot.save()
                child_snapshot.save()  # type: ignore[union-attr]
                # The first re-execution stands where the fill that triggered it
                # happened; each further one moves at least one node along, since
                # a pass that fills where it already stands cannot leave the
                # emulator there for the next. Past the second extreme only the
                # closing leg is left, which belongs to the definitive execution
                # below — that is what ends the loop, no arbitrary cap needed.
                # A re-executing body stands mid-bar, so it must see the bar as
                # built up to its node — not the completed bar's extremes, which
                # are still in the future at nodes 0..2. The emulator decides on
                # the tick grid which extreme it walks first; the visible bar
                # follows that same decision so the two cannot disagree.
                bar_prices = (lib.open, lib.high, lib.low, lib.close, lib.volume)
                near_is_high = sim._path_price(1) == sim.h
                cursor = sim._path_node
                while new_fills > old_fills and cursor <= _LAST_PATH_NODE:
                    if var_snapshot.has_vars:  # type: ignore
                        var_snapshot.restore()  # type: ignore
                    _drop_discarded_run(drawing_snapshot)
                    child_snapshot.restore()  # type: ignore[union-attr]
                    # The cursor is set BEFORE the body: it selects the point of
                    # the bar the emulator stands at, which prices both what this
                    # body sizes and what its orders fill at below.
                    sim._coof_cursor = cursor
                    sim._mark_to_last_fill()
                    _set_path_bar(lib, cursor, bar_prices, near_is_high)
                    _run_libs_and_main()
                    # Restore BEFORE processing orders: ``process_orders`` re-reads
                    # the bar's OHLC from these globals, and a truncated bar would
                    # hide the rest of the path from the emulator.
                    _set_path_bar(lib, 3, bar_prices, near_is_high)
                    old_fills = new_fills
                    sim.process_orders(coof=True)
                    bar_closed_trades.extend(sim.new_closed_trades)
                    new_fills = sim._fill_counter
                    cursor = max(cursor + 1, sim._path_node)
                sim._coof_cursor = -1
                sim.new_closed_trades[:] = bar_closed_trades
                # The real execution of this bar follows — it must see the
                # bar-start instance state, not the discarded runs' advances.
                _drop_discarded_run(drawing_snapshot)
                child_snapshot.restore()  # type: ignore[union-attr]

            # noinspection PyProtectedMember
            def _ceht_loop():
                """CEHT: run the body at every node of the bar's assumed path."""
                # Broker mode has no assumed path — real exchange ticks drive
                # execution there, and fills arrive asynchronously.
                if broker_mode or not ceht_active:
                    self._process_orders(position)
                    return
                sim = sim_position
                sim._coof_cursor = -1
                sim.process_orders()
                # ``process_orders`` clears ``new_closed_trades`` on entry — it is
                # this BAR's closes, not this pass's — so each pass's closes are
                # collected before the next pass wipes them (see ``_coof_loop``).
                bar_closed_trades = list(sim.new_closed_trades)
                drawing_snapshot.save()
                child_snapshot.save()  # type: ignore[union-attr]
                # Unlike COOF, the passes do not depend on a fill: the body runs
                # at nodes 0..2 whatever the emulator did, and the bar's
                # definitive execution at node 3 follows at the call site.
                bar_prices = (lib.open, lib.high, lib.low, lib.close, lib.volume)
                near_is_high = sim._path_price(1) == sim.h
                for cursor in range(_LAST_PATH_NODE + 1):
                    if var_snapshot.has_vars:  # type: ignore
                        var_snapshot.restore()  # type: ignore
                    _drop_discarded_run(drawing_snapshot)
                    child_snapshot.restore()  # type: ignore[union-attr]
                    # Set BEFORE the body: the cursor prices both what this body
                    # sizes and what its orders fill at (see ``_coof_loop``).
                    sim._coof_cursor = cursor
                    sim._mark_to_last_fill()
                    _set_path_bar(lib, cursor, bar_prices, near_is_high)
                    _run_libs_and_main()
                    # Restore BEFORE processing orders: ``process_orders``
                    # re-reads the bar's OHLC from these globals.
                    _set_path_bar(lib, 3, bar_prices, near_is_high)
                    sim.process_orders()
                    bar_closed_trades.extend(sim.new_closed_trades)
                sim._coof_cursor = -1
                sim.new_closed_trades[:] = bar_closed_trades
                # The real execution of this bar follows — it must see the
                # bar-start instance state, not the discarded runs' advances.
                _drop_discarded_run(drawing_snapshot)
                child_snapshot.restore()  # type: ignore[union-attr]

            # noinspection PyProtectedMember
            def _coof_magnified_loop(sub_bars_list, aggregated_candle):
                """COOF re-execution loop with magnified order processing."""
                if broker_mode:
                    self._process_orders(position)
                    return
                if not coof_active:  # see _coof_loop
                    self._process_orders_magnified(position, sub_bars_list, aggregated_candle)
                    return
                sim = sim_position
                old_fills = sim._fill_counter
                sim.process_orders_magnified(sub_bars_list, aggregated_candle)
                new_fills = sim._fill_counter
                if new_fills <= old_fills:
                    return
                bar_closed_trades = list(sim.new_closed_trades)  # see _coof_loop
                drawing_snapshot.save()  # see _coof_loop
                child_snapshot.save()  # type: ignore[union-attr]
                re_executions = 0
                max_re_executions = _max_coof_re_executions(len(sub_bars_list))
                while new_fills > old_fills and re_executions < max_re_executions:
                    if var_snapshot.has_vars:  # type: ignore
                        var_snapshot.restore()  # type: ignore
                    _drop_discarded_run(drawing_snapshot)
                    child_snapshot.restore()  # type: ignore[union-attr]
                    sim._mark_to_last_fill()
                    _run_libs_and_main()
                    re_executions += 1
                    old_fills = new_fills
                    # Resume where the fill that triggered this pass happened: the
                    # sub-bars before it are already behind the orders this body
                    # just placed, and offering them would fill in the past.
                    sim.process_orders_magnified(sub_bars_list, aggregated_candle,
                                                 sim._path_node)
                    bar_closed_trades.extend(sim.new_closed_trades)
                    new_fills = sim._fill_counter
                sim.new_closed_trades[:] = bar_closed_trades
                _drop_discarded_run(drawing_snapshot)
                child_snapshot.restore()  # type: ignore[union-attr]

            # --- Peek-ahead pattern: historical bars ---
            # LIVE_TRANSITION doubles as end-of-data sentinel → next() always returns OHLCV
            ohlcv_iterator = iter(self.ohlcv_iter)
            next_item = next(ohlcv_iterator, LIVE_TRANSITION)
            first_live_update: OHLCV | None = None
            # Tracks the last warmup-bar timestamp so the live loop can tell
            # whether the first live update is a new bar or an intra-bar
            # tick of the warmup's last bar (e.g. the still-open bar that
            # ``download_ohlcv`` brought in as historical).
            last_warmup_timestamp: int | None = None
            warmup_bars_processed = 0
            # Script-timeframe mode: the HTF bar grid is derived from the chart's
            # first bar, which only the loop knows.
            htf_prepared = False

            # calc_bars_count: Pine restricts calculation to the last N chart
            # bars. Earlier bars are not calculated at all: the script runs as if
            # its history BEGAN at the first calculated bar. MEASURED
            # (BINANCE:BTCUSDT@30, a 30162-bar chart, calc_bars_count 500 and
            # 1500): bar_index is 0 on the first calculated bar, last_bar_index is
            # N - 1 on every one, and ``ta.highest(20)`` stays na for its first 19
            # bars. 0 (or a value that covers the whole history) calculates every
            # bar.
            calc_bars_count = self._calc_bars_count()
            # A feed of unknown length has no last N bars to restrict to
            calc_start = (self.last_bar_index + 1 - calc_bars_count
                          if calc_bars_count > 0 and self.last_bar_index is not None else 0)
            series_index = -1

            if is_live and self._broker_plugin is not None:
                broker_info("warmup phase started — replaying historical bars")

            while next_item is not LIVE_TRANSITION:
                candle = next_item
                next_item = next(ohlcv_iterator, LIVE_TRANSITION)
                # A later version of the same bar comes from the catch-up drain,
                # which delivers closed bars only
                caught_up_close = False
                # Live warmup: the downloaded history may end with the still-forming
                # bar, and the catch-up drain then delivers that same bar's true
                # close. Both are one bar, so only the latest version runs: running
                # both would advance ``bar_index`` twice and let the partial run
                # place orders that fill on the bar's earlier prices.
                if is_live:
                    while (next_item is not LIVE_TRANSITION
                           and next_item.timestamp == candle.timestamp):
                        candle = next_item
                        next_item = next(ohlcv_iterator, LIVE_TRANSITION)
                        caught_up_close = True
                    self._observe_history_bar(candle)

                # The bar the live feed goes on forming (see the order suppression
                # below): the downloaded history's partial last bar, which no catch-up
                # close replaced.
                forming_tail = (is_live and next_item is LIVE_TRANSITION
                                and not caught_up_close
                                and self._downloaded_partial(candle))
                # Whether the NEXT bar is that forming tail, which makes this one the
                # last confirmed history bar. Only a partial next bar needs the item
                # after it, so the extra peek happens at the end of the history at most.
                next_is_forming_tail = False
                if (is_live and next_item is not LIVE_TRANSITION
                        and self._downloaded_partial(next_item)):
                    after_next = next(ohlcv_iterator, LIVE_TRANSITION)
                    next_is_forming_tail = after_next is LIVE_TRANSITION
                    ohlcv_iterator = itertools.chain([after_next], ohlcv_iterator)

                # --- Script-level higher timeframe ---
                # The body runs once per COMPLETED HTF bar, on the chart bar whose
                # close instant reaches the period end. Every other chart bar only
                # carries an output row: ``na`` with ``timeframe_gaps=true``, the
                # last confirmed value with ``timeframe_gaps=false``.
                exec_candle = candle
                if stf is not None:
                    if not htf_prepared:
                        htf_prepared = True
                        stf.prepare(candle.timestamp, self.last_bar_time,
                                    self._chart_bar_times(candle.timestamp,
                                                          self.last_bar_time))
                        # calc_bars_count counts the SCRIPT's bars, which are HTF
                        # bars here — the window can only be placed once the HTF
                        # series length is known.
                        if calc_bars_count > 0 and stf.last_bar_index is not None:
                            calc_start = stf.last_bar_index + 1 - calc_bars_count
                    htf_candle = stf.feed(candle, next_item is LIVE_TRANSITION)
                    if htf_candle is None:
                        gap_values = stf.gap_values
                        if gap_values is not None:
                            _write_plot_row(candle, gap_values)
                            yield candle, gap_values
                        if on_progress:
                            on_progress(datetime.fromtimestamp(
                                candle.timestamp / 1000, self.tz).replace(tzinfo=None))
                        continue
                    exec_candle = htf_candle

                # Skip bars before the calc_bars_count window: feed no series,
                # run no main, process no orders and emit no output for
                # uncalculated history, which bar_index does not count either.
                series_index += 1
                if series_index < calc_start:
                    continue
                # Pre-increment: bar_index becomes the index of the bar we
                # are about to process (first bar -> 0).
                self.bar_index += 1
                last_warmup_timestamp = candle.timestamp
                warmup_bars_processed += 1

                # Update syminfo lib properties if needed
                if self.update_syminfo_every_run:
                    _set_lib_syminfo_properties(self.syminfo)
                    self.tz = _parse_timezone(lib.syminfo.timezone)

                # Last bar detection
                if is_live:
                    # The history's last bar is the dataset's last bar until the
                    # first live update arrives, which can be a whole bar away (or
                    # a weekend, on a closed market): ``if barstate.islast`` blocks
                    # (tables, labels on the last bar) run on it at once.
                    barstate.islast = (next_item is LIVE_TRANSITION)
                    # The last CONFIRMED history bar: the one before a forming tail
                    barstate.islastconfirmedhistory = (
                        next_is_forming_tail
                        or (next_item is LIVE_TRANSITION and not forming_tail))
                elif stf is not None:
                    # The script's last bar is the last HTF bar that COMPLETES
                    # inside the chart feed — not the chart's own last bar, which
                    # usually falls inside a still-developing period.
                    barstate.islast = stf.is_last
                else:
                    barstate.islast = (next_item is LIVE_TRANSITION)

                # Every historical bar is a new bar: Pine computes history once
                # per bar, so ``barstate.isnew`` is true on all of them (measured
                # on CAPITALCOM:GOLD@60 — 1.0 on every history bar, 0.0 only on
                # the still-forming realtime bar). The live loop below sets the
                # flag itself, per tick.
                barstate.isnew = True

                # Update lib properties
                last_index = self.last_bar_index if stf is None else stf.last_bar_index
                if last_index is not None and calc_start > 0:
                    last_index -= calc_start
                _set_lib_properties(
                    exec_candle, self.bar_index, self.tz, last_index,
                    (self.last_bar_time if stf is None else stf.last_bar_time),
                )
                if broker_position is not None:
                    broker_position.observe_bar(self.bar_index, exec_candle.timestamp)
                # The peek the last-bar detection above already holds: HTF
                # security confirmation reads it to recognize a session that
                # ended EARLY (see ``core/security.py::_get_confirmed_time``).
                if stf is not None:
                    lib._next_time = stf.next_period_start(
                        None if next_item is LIVE_TRANSITION else next_item.timestamp)
                else:
                    lib._next_time = (0 if next_item is LIVE_TRANSITION
                                      else next_item.timestamp)

                # Store first price for buy & hold calculation
                if self.first_price is None:
                    self.first_price = lib.close  # type: ignore
                self.last_price = lib.close  # type: ignore

                # Trading on the warmup bars: the last one may be the bar the live
                # feed goes on forming (``download_ohlcv`` returns the still-open
                # current bar). Its run is discarded when the live updates continue
                # it, but an order it placed would stay in the book and fill on the
                # bar's earlier prices. The transition lifts the suppression.
                # Whether it is partial is decided by the time of the download: a
                # period that ended during the warmup does not complete the
                # downloaded data. A bar the catch-up closed, or one after the
                # downloaded history, came from the stream complete.
                # Order processing is what normally empties the per-bar closed-trade
                # buffer, so the skipped bar clears it itself: otherwise it would
                # yield and export the previous bar's closes a second time.
                if forming_tail and not lib._strategy_suppressed:
                    lib._strategy_suppressed = True
                    if is_strat and position:
                        position.new_closed_trades.clear()
                # The same partial bar is not confirmed either: its period has not
                # ended, so a ``request.security`` context must read it as of the
                # download, like a realtime tick, instead of confirming the
                # context bars its scheduled close would reach. MEASURED live on
                # BINANCE:BTC/USDT@60: a lookahead_off ``"240"`` context exposed the
                # forming 12:00-16:00 bar's download-time close as closed on the
                # 15:00 bar, and its realtime ticks kept reading it.
                barstate.isconfirmed = not forming_tail

                # Intra-bar re-execution path: snapshot, process orders, run the
                # body again per node (CEHT) or per fill (COOF)
                if var_snapshot and position and not lib._strategy_suppressed:
                    if var_snapshot.has_vars:
                        var_snapshot.save()
                    # CEHT is a HISTORICAL-bar feature; the live loop below keeps
                    # the COOF path, driven by `calc_on_every_tick` instead.
                    if ceht_active:
                        _ceht_loop()
                    else:
                        _coof_loop()
                    if var_snapshot.has_vars:
                        var_snapshot.restore()
                elif is_strat and position and not lib._strategy_suppressed:
                    self._process_orders(position)

                # The first live update usually carries this bar's timestamp
                # (``download_ohlcv`` returns the still-open current bar), so the
                # live loop treats its own runs as re-executions of this bar and
                # rolls back to the state before it. The live branches snapshot
                # only when a new bar opens, so this one has to be taken here.
                if is_live and next_item is LIVE_TRANSITION:
                    if var_snapshot and var_snapshot.has_vars:
                        var_snapshot.save()
                    drawing_snapshot.save()
                    if child_snapshot:
                        child_snapshot.save()

                if _probe:
                    try:
                        _run_libs_and_main()
                    finally:
                        probe_done = _probe_bar_done()
                    if probe_done:
                        return
                else:
                    # Execute libraries + script
                    _run_libs_and_main()

                # Fill strategy.close(_all)(immediately=true) orders enqueued during
                # the body, at this bar's close — after the body so position series
                # stayed constant for the rest of the bar. Simulator-only.
                if (is_strat and position and not broker_mode
                        and not lib._strategy_suppressed):
                    sim_position.settle_immediate_closes()

                # Process deferred margin calls. The bar-close margin check judges
                # the position the bar's price walk left behind, so it runs before
                # the on-close fills: a position opened AT the close is first
                # checked at the next bar's open. MEASURED (BINANCE:BTCUSDT 30m,
                # TP/SL Toolkit [AxeAlgo], 1173 margin calls): an on-close entry
                # 4.56 USD over its margin is trimmed by 0.00016 at the next open,
                # never on its own fill bar.
                if is_strat and position and not lib._strategy_suppressed:
                    self._process_deferred_margin_call(position)

                # Pine `process_orders_on_close=true` — extra fill attempt at the bar
                # close for current-bar orders, before the next bar's open arrives.
                # This is the definitive execution's own pass: a COOF re-run earlier in
                # the bar already filled at its node, and the body re-placed the order.
                # Simulator-only; in broker mode the exchange owns fill timing.
                if (is_strat and position and not broker_mode
                        and not lib._strategy_suppressed
                        and self.script.process_orders_on_close):
                    sim_position.process_orders_at_close()

                # Write output — in script-timeframe mode the row stays keyed by
                # the CHART bar that closed this HTF bar, so the output grid is the
                # chart's and gap bars can be filled around it.
                _write_bar_output(candle)
                if stf is not None:
                    stf.remember(lib._plot_data)

                # Yield
                if not is_strat:
                    yield candle, lib._plot_data
                elif position:
                    yield candle, lib._plot_data, position.new_closed_trades

                lib._plot_data.clear()
                lib._viz_dyn.clear()
                lib._viz_seq.clear()
                lib._plot_ids.clear()

                if on_progress and lib._datetime is not None:
                    on_progress(lib._datetime.replace(tzinfo=None))

                barstate.isfirst = False

            if is_live and self._broker_plugin is not None:
                broker_info(
                    "warmup phase complete — %d bar(s) processed",
                    warmup_bars_processed,
                )

            # --- Live mode: transition and intra-bar loop ---
            # Flip the historical→live flags and emit the transition log
            # **before** blocking on the first WS bar. Otherwise the log
            # appears to fire only when the first live update arrives,
            # which can be a full period later (or never if the WS push
            # for the boundary bar is dedup-eaten upstream) — making the
            # transition look gated on data instead of on the warmup
            # boundary it actually represents.
            if next_item is LIVE_TRANSITION and is_live:
                barstate.ishistory = False
                barstate.isrealtime = True
                barstate.islastconfirmedhistory = False
                lib._strategy_suppressed = False

                # Promote ``request.security()`` contexts into live mode so
                # ``lookahead_on`` switches to the developing-bar transport
                # (see ``security.SecurityState.is_live``).
                if sec_states is not None:
                    for _sec_state in sec_states.values():
                        _sec_state.is_live = True

                if broker_mode:
                    # ``bar_index`` and ``lib._time`` are still pointing at
                    # the last warmup bar (e.g. 499) — this log line marks
                    # the transition AT that boundary; the next live bar
                    # arrival will pre-increment to 500.
                    broker_info("live trading active")

                # Flush output at transition point.
                if self.plot_writer:
                    self.plot_writer.flush()
                if self.trades_writer:
                    self.trades_writer.flush()

                first_live_update = next(ohlcv_iterator, None)

            if first_live_update is not None:
                # Seed with the last warmup bar's timestamp so that an
                # incoming live update with the same timestamp (common when
                # ``download_ohlcv`` returned the still-open current bar)
                # is recognised as a continuation of the last warmup bar
                # instead of a fresh one.
                last_bar_timestamp: int | None = last_warmup_timestamp
                # Timestamp of the most recent bar the LIVE stream closed.
                # Deliberately not seeded from the warmup: the last warmup bar
                # may be the still-open current one ``download_ohlcv``
                # returned, which the first live update legitimately refines
                # under the same timestamp.
                last_confirmed_timestamp: int | None = None
                warned_about_stale_tick = False
                warned_about_late_tick = False
                sub_bars: list[OHLCV] = []
                # The warmup loop just executed that bar, so an update continuing
                # it has a run to discard.
                bar_executed = True
                # Paper trading with a body that runs on every tick fills on every
                # tick too: an order placed on one tick fills on the next one, and
                # the body sees the fills of the tick it runs on. Broker mode syncs
                # the exchange on every tick instead.
                paper_ticks = (is_strat and position is not None and not broker_mode
                               and run_on_every_tick)
                prev_live_update: OHLCV | None = None
                # Closed trades of the current bar already narrated by [SIM] lines
                sim_logged_closed = 0
                # A closed bar the stream delivers late (an outage, a slow reconnect)
                # is replayed history: the script computes on it like on a warmup bar
                # but does not trade, under the warmup's own condition. A burst of
                # them keeps the latch closed until the first fresh update. An
                # intra-bar update processed past its slot's close deadline (a
                # lagging consumer's backlog) is no live edge either. ``None`` when
                # the latch does not apply (an indicator, paper trading on the
                # history) or the timeframe has no fixed period.
                catch_up_tf = (str(self.syminfo.period)
                               if is_strat and not self._live_history_trades
                               and _try_in_seconds(str(self.syminfo.period)) else None)
                live_clock = self._live_clock

                # noinspection PyProtectedMember
                def _latch_catch_up(update: OHLCV, latch_tf: str) -> None:
                    """Close or open the trade latch by how late ``update`` is processed.

                    :param update: The live update about to run.
                    :param latch_tf: The chart timeframe the latch measures lateness on.
                    """
                    rule = is_catch_up if update.is_closed else is_stale_update
                    late = rule(update.timestamp, latch_tf, live_clock())
                    if late == lib._strategy_suppressed:
                        return
                    lib._strategy_suppressed = late
                    if late:
                        broker_info("catch-up %s ts=%d: the strategy computes on it "
                                    "without trading",
                                    "bar" if update.is_closed else "update",
                                    update.timestamp)
                    else:
                        broker_info("live edge reached at ts=%d — trading resumes",
                                    update.timestamp)

                live_stream = itertools.chain([first_live_update], ohlcv_iterator)
                for bar_update in live_stream:
                    candle = bar_update
                    is_new_bar = (candle.timestamp != last_bar_timestamp)

                    # A non-closed update under an ALREADY-CLOSED bar's
                    # timestamp carries a price from the NEXT period wearing
                    # the previous period's clothes. Some feeds emit exactly
                    # that: they push the close, then keep sending quote
                    # updates against the same slot instead of opening the
                    # next one. Executing it would re-run the confirmed bar
                    # and overwrite its OHLC, so every series derived from
                    # that bar — an EMA, an ATR, the ``close[1]`` a crossover
                    # compares against — would end up built from a tick that
                    # belongs to a later bar. The bar is settled: feed the UI
                    # hook (the price itself is current and the callback owns
                    # no series state) and drop the update. Warned once per
                    # run — the provider is mis-stamping its intra-bar
                    # updates, and silently dropping them would turn a feed
                    # defect into "the strategy just runs less often".
                    if (not candle.is_closed
                            and last_confirmed_timestamp is not None
                            and candle.timestamp <= last_confirmed_timestamp):
                        if not warned_about_stale_tick:
                            warned_about_stale_tick = True
                            broker_warning(
                                "feed sends intra-bar updates under the "
                                "timestamp of the bar it already closed "
                                "(ts=%d); dropping them so the confirmed bar "
                                "keeps its own OHLC — the strategy runs on "
                                "bar closes only until the provider stamps "
                                "them with the forming bar's slot",
                                candle.timestamp,
                            )
                        if on_tick is not None:
                            on_tick(candle)
                        continue

                    # A CLOSED bar at or before the last one the live stream
                    # closed is history arriving a second time. A reconnect
                    # backfill is the usual source: the provider replays the
                    # window it missed and re-serves bars this run already
                    # executed, sometimes after a newer one has landed. Pine's
                    # model is strictly monotonic — ``time`` never moves
                    # backwards — so running it would rebuild every series
                    # from a bar that is behind the ones already folded in,
                    # and the strategy would see its own history change under
                    # it. The bar cannot be executed out of order at all, so
                    # drop it and say so: a provider re-serving settled bars
                    # is a feed defect, and swallowing it quietly would leave
                    # a genuinely skipped bar looking exactly the same.
                    if (candle.is_closed
                            and last_confirmed_timestamp is not None
                            and candle.timestamp <= last_confirmed_timestamp):
                        broker_warning(
                            "feed re-served an already-closed bar (ts=%d) "
                            "after closing ts=%d — dropped: replaying it "
                            "would move the strategy's clock backwards and "
                            "rebuild its series from settled history",
                            candle.timestamp, last_confirmed_timestamp,
                        )
                        continue
                    # The same invariant against the FORMING bar: a feed that
                    # opens the next period from its first tick before the
                    # previous period's close lands delivers the closed bar
                    # behind the bar already on the clock. It is not history
                    # replayed — it is a real bar arriving out of order — but
                    # the strategy has already moved on, and Pine's ``time``
                    # never runs backwards. A late intra-bar update of that
                    # older period is dropped for the same reason: taken as a
                    # new bar it would advance ``bar_index`` under a timestamp
                    # behind the one already on the clock. Warned once per run,
                    # like the stale ticks above.
                    if (last_bar_timestamp is not None
                            and candle.timestamp < last_bar_timestamp):
                        if candle.is_closed:
                            broker_warning(
                                "feed closed bar ts=%d behind the bar already "
                                "open at ts=%d — dropped: executing it would move "
                                "the strategy's clock backwards; the provider is "
                                "opening the next period ahead of the previous "
                                "period's close",
                                candle.timestamp, last_bar_timestamp,
                            )
                        elif not warned_about_late_tick:
                            warned_about_late_tick = True
                            broker_warning(
                                "feed sends intra-bar updates for ts=%d behind "
                                "the bar already open at ts=%d; dropping them: "
                                "executing one would move the strategy's clock "
                                "backwards",
                                candle.timestamp, last_bar_timestamp,
                            )
                        continue

                    if is_new_bar:
                        # Pre-increment on bar open; intra-bar ticks for the
                        # same bar reuse the index already assigned here.
                        self.bar_index += 1

                    barstate.islast = True
                    barstate.isconfirmed = bar_update.is_closed
                    barstate.isnew = is_new_bar

                    _set_lib_properties(candle, self.bar_index, self.tz)
                    if is_new_bar and broker_position is not None:
                        broker_position.observe_bar(self.bar_index, candle.timestamp)
                    # Live: no next bar exists, so HTF confirmation keeps the
                    # session schedule instead of the chart-grid peek.
                    lib._next_time = 0

                    if self.first_price is None:
                        self.first_price = lib.close  # type: ignore
                    self.last_price = lib.close  # type: ignore

                    # Fire per-update tick hook (bid/ask spinner, other UI).
                    if on_tick is not None:
                        on_tick(candle)

                    tick_prev = prev_live_update
                    prev_live_update = candle

                    if is_new_bar and not bar_update.is_closed:
                        # ── Bar open (first intra-bar tick) ──
                        sub_bars = [candle]
                        bar_executed = False
                        # A timestamp is snapshotted once, here, and that snapshot
                        # has to outlive the bar's close: providers keep emitting
                        # non-closed updates under a closed bar's timestamp until
                        # the next one opens (only duplicate *closed* bars are
                        # filtered upstream), and such an update re-executes the
                        # bar. Unconditional, because the standing snapshot may be
                        # the one taken before the last warmup bar's body, which
                        # this new bar must not roll back to.
                        if var_snapshot and var_snapshot.has_vars:
                            var_snapshot.save()
                        drawing_snapshot.save()
                        if child_snapshot:
                            child_snapshot.save()
                        # The previous bar's close may never have come, leaving its
                        # last intra-bar run's outputs behind. Their claimed plot ids
                        # would number this bar's titles (``Plot 1``) as new sites.
                        lib._plot_data.clear()
                        lib._viz_dyn.clear()
                        lib._viz_seq.clear()
                        lib._plot_ids.clear()
                        if catch_up_tf:
                            _latch_catch_up(candle, catch_up_tf)
                        if run_on_every_tick:
                            # Broker sync runs before the script so orders queued by the
                            # previous tick dispatch now, and async fills from watch_orders
                            # become visible to this script run via record_fill.
                            if is_strat and position and broker_mode \
                                    and not lib._strategy_suppressed:
                                self._process_orders(position)
                                cast('BrokerPosition', position).update_unrealized_pnl(float(lib.close))
                            if paper_ticks:
                                sim_position.process_orders_live_tick(tick_prev, candle)
                                self._log_sim_fills(position)
                                sim_logged_closed = len(sim_position.new_closed_trades)
                            _run_libs_and_main()
                            if paper_ticks:
                                sim_position.settle_immediate_closes()
                            bar_executed = True
                        if yield_ticks:
                            yield _tick_result(candle, run_on_every_tick, is_strat, position)
                        last_bar_timestamp = candle.timestamp

                    elif not bar_update.is_closed:
                        # ── Subsequent intra-bar tick ──
                        sub_bars.append(candle)
                        if catch_up_tf:
                            _latch_catch_up(candle, catch_up_tf)
                        if run_on_every_tick:
                            if var_snapshot and var_snapshot.has_vars:
                                var_snapshot.restore()
                            _drop_discarded_run(drawing_snapshot)
                            if child_snapshot:
                                child_snapshot.restore()
                            if is_strat and position and broker_mode \
                                    and not lib._strategy_suppressed:
                                self._process_orders(position)
                                cast('BrokerPosition', position).update_unrealized_pnl(float(lib.close))
                            if paper_ticks:
                                sim_position.process_orders_live_tick(tick_prev, candle)
                                self._log_sim_fills(position, sim_logged_closed)
                                sim_logged_closed = len(sim_position.new_closed_trades)
                            _run_libs_and_main()
                            if paper_ticks:
                                sim_position.settle_immediate_closes()
                            bar_executed = True
                        if yield_ticks:
                            yield _tick_result(candle, run_on_every_tick, is_strat, position)

                    elif bar_update.is_closed:
                        # ── Bar close ──
                        last_confirmed_timestamp = candle.timestamp
                        if catch_up_tf:
                            _latch_catch_up(candle, catch_up_tf)
                        if is_new_bar:
                            sub_bars = []
                            if var_snapshot and var_snapshot.has_vars:
                                var_snapshot.save()
                            drawing_snapshot.save()
                            if child_snapshot:
                                child_snapshot.save()
                        else:
                            sub_bars.append(candle)
                            # Not ``run_on_every_tick``: without it the only run to
                            # discard here is the warmup's own execution of this bar,
                            # which the live feed is now continuing. The rollback
                            # must not fire when nothing has run.
                            if bar_executed:
                                if var_snapshot and var_snapshot.has_vars:
                                    var_snapshot.restore()
                                _drop_discarded_run(drawing_snapshot)
                                if child_snapshot:
                                    child_snapshot.restore()

                        # Strategy not running on ticks: bar close is first execution
                        if not run_on_every_tick:
                            barstate.isnew = True

                        # Per-bar OHLCV log (live mode; opt-out via --no-log-ohlcv).
                        # Logged at bar close *before* strategy processing so
                        # the on-screen log order — `[OHLCV] ... → [BROKER]
                        # dispatching ENTRY ... → [BROKER] fill ...` — matches
                        # the actual event order. Logging after the strategy
                        # ran would make orders appear before the bar that
                        # caused them.
                        if self._log_ohlcv:
                            # The bar's own ask side when the feed quotes it, otherwise
                            # the live quote snapshot a plugin attaches as an extra field.
                            candle_ask = candle.ask
                            if candle_ask is not None and candle_ask.close == candle_ask.close:
                                spread = candle_ask.close - candle.close
                            else:
                                spread = (candle.extra_fields or {}).get('spread')
                            d = self._price_decimals
                            if spread is not None:
                                ohlcv_info(
                                    "O=%.*f H=%.*f L=%.*f C=%.*f "
                                    "spread=%.*f V=%.0f",
                                    d, candle.open, d, candle.high,
                                    d, candle.low, d, candle.close,
                                    d, spread,
                                    candle.volume,
                                )
                            else:
                                ohlcv_info(
                                    "O=%.*f H=%.*f L=%.*f C=%.*f V=%.0f",
                                    d, candle.open, d, candle.high,
                                    d, candle.low, d, candle.close,
                                    candle.volume,
                                )

                        if broker_mode:
                            # Broker mode: run the script FIRST (this bar's
                            # close queues new orders) and THEN sync the
                            # exchange so dispatch happens *on the same bar*.
                            # Calling sync first would dispatch the previous
                            # close's queue here, adding one full bar of
                            # stale latency to every entry/exit. TV live
                            # semantics: a market order placed at bar close
                            # fills near the next bar's open price (sub-second
                            # in practice). Pine sub-bar magnification and
                            # synchronous COOF re-execution don't apply —
                            # the exchange is the source of truth.
                            #
                            # Async fills (from ``watch_orders``) are
                            # drained *before* the script so the new bar's
                            # script sees the updated ``position.size``
                            # immediately rather than one bar later.
                            if self._order_sync_engine is not None:
                                try:
                                    cast('OrderSyncEngine', self._order_sync_engine) \
                                        .apply_async_events()
                                except ExchangeConnectionError as e:
                                    # A recoverable broker loss surfaced while
                                    # draining async fills (e.g. a deferred entry
                                    # re-dispatch after a failed re-auth). Skip the
                                    # drain this bar; the next bar retries.
                                    broker_warning(
                                        "async event apply skipped after "
                                        "connection error: %s — retrying next bar",
                                        e,
                                    )
                            # Risk management hooks (broker-side parity with
                            # the sim's ``process_orders`` rollover/halt block):
                            # mark-to-market the open P&L so the equity-based
                            # drawdown / intraday-loss predicates use a fresh
                            # price; roll over the day counters before the
                            # script runs (so a day-rollover halt prevents a
                            # new entry from queueing); and enforce post-bar
                            # rules before the sync so the queued risk-close
                            # ships in the same dispatch cycle.
                            #
                            # A catch-up bar leaves the venue untouched: the fills
                            # drained above are booked, the open trades are marked
                            # to its close for the script, and everything else
                            # (risk rules, restart settle, sync) waits for the first
                            # fresh bar, as on a warmup bar. The Pine order book is
                            # event-driven, so the orders of the last fresh bar
                            # stay in it and that bar's sync finds them unchanged.
                            suppressed = lib._strategy_suppressed
                            if is_strat and position:
                                bpos = cast('BrokerPosition', position)
                                bpos.update_unrealized_pnl(float(lib.close))
                                if not suppressed:
                                    # noinspection PyProtectedMember
                                    bpos._handle_bar_open_risk()
                            lib._plot_data.clear()
                            lib._viz_dyn.clear()
                            lib._viz_seq.clear()
                            lib._plot_ids.clear()
                            # Restart settle: this branch runs the script BEFORE
                            # sync (so a bar-close order dispatches same-bar), but
                            # on the first bar after a restart the Pine order book
                            # is still empty — a first-bar strategy.cancel/exit
                            # would no-op against empty exit_orders and then be
                            # overwritten by the reconstruction inside the
                            # post-script sync. Reconstruct here, before the
                            # script, so its mutation takes effect. Idempotent:
                            # returns immediately once the one-time reconstruct
                            # has latched, so steady-state bars pay nothing.
                            if is_strat and position and not suppressed \
                                    and self._order_sync_engine is not None:
                                self._settle_restart_before_script(
                                    cast('OrderSyncEngine', self._order_sync_engine),
                                    int(lib.last_bar_time))
                            _run_libs_and_main()
                            if is_strat and position and not suppressed:
                                # noinspection PyProtectedMember
                                cast('BrokerPosition', position)._enforce_post_bar_risk()
                                self._process_orders(position)
                        else:
                            # Backtest: simulator first (fills the previous
                            # close's queue at this bar's open price), then
                            # script executes at this bar's close.
                            # ``has_vars`` gates the variable rollback only: a
                            # script with no var slots still has to re-execute
                            # its body on a fill, exactly like the historical
                            # path does.
                            closed_from = 0
                            if is_strat and position:
                                if paper_ticks and not is_new_bar:
                                    # The bar's earlier ticks are filled already: only
                                    # the closing update is left. The body ran on
                                    # every tick right after its fills, so there is
                                    # no calc_on_order_fills re-execution to make up.
                                    sim_position.process_orders_live_tick(tick_prev, candle)
                                    closed_from = sim_logged_closed
                                elif sub_bars:
                                    if var_snapshot:
                                        _coof_magnified_loop(sub_bars, candle)
                                        if var_snapshot.has_vars:
                                            var_snapshot.restore()
                                    else:
                                        self._process_orders_magnified(position, sub_bars, candle)
                                else:
                                    if var_snapshot:
                                        _coof_loop()
                                        if var_snapshot.has_vars:
                                            var_snapshot.restore()
                                    else:
                                        self._process_orders(position)

                            # Paper-trading narration: the simulator just
                            # filled the previous bar's queued orders — log
                            # them so live sim mode has the same per-fill
                            # visibility as broker mode's ``[BROKER]`` lines.
                            if is_strat and position:
                                self._log_sim_fills(position, closed_from)

                            lib._plot_data.clear()
                            lib._viz_dyn.clear()
                            lib._viz_seq.clear()
                            lib._plot_ids.clear()
                            _run_libs_and_main()

                            # Fill immediate closes enqueued during the body, at
                            # this bar's close — after the body (backtest/paper).
                            if is_strat and position and not lib._strategy_suppressed:
                                cast('SimPosition', position).settle_immediate_closes()

                        if is_strat and position:
                            self._process_deferred_margin_call(position)

                        # Pine ``process_orders_on_close=true``: the orders this close
                        # placed get a fill attempt at the close, as on a historical bar.
                        if (is_strat and position and not broker_mode
                                and not lib._strategy_suppressed
                                and self.script.process_orders_on_close):
                            closed_before = len(sim_position.new_closed_trades)
                            sim_position.process_orders_at_close()
                            self._log_sim_fills(position, closed_before)

                        # A late update repeating this timestamp finds a run to
                        # discard; a new bar clears the flag again.
                        bar_executed = True

                        # Output (only on closed bars)
                        _write_bar_output(candle)

                        if not is_strat:
                            yield candle, lib._plot_data
                        elif position:
                            yield candle, lib._plot_data, position.new_closed_trades

                        lib._plot_data.clear()
                        lib._viz_dyn.clear()
                        lib._viz_seq.clear()
                        lib._plot_ids.clear()

                        last_bar_timestamp = candle.timestamp
                        barstate.isfirst = False

                        # Live strategy stats: rewrite stats file after each bar
                        if is_strat and self.strat_writer and position:
                            self._write_live_strategy_stats(position)

                        if on_progress and lib._datetime is not None:
                            on_progress(lib._datetime.replace(tzinfo=None))

            elif on_progress:
                on_progress(datetime.max)

        except GeneratorExit:
            pass

        except KeyboardInterrupt:
            self.settle_broker_stop()
            raise

        finally:  # Python reference counter will close this even if the iterator is not exhausted
            if is_strat and position:
                # Broker mode: flush trades that closed after the last bar-close
                # write (e.g. an intra-bar close settled right before a graceful
                # shutdown). ``_write_bar_output`` runs only on closed bars, so
                # without this the closing rows of such a trade would be lost even
                # though the strategy statistics already count it as closed.
                if self.trades_writer and broker_mode:
                    pending_closed = position.new_closed_trades[broker_trades_closed_written:]
                    broker_trades_closed_written = len(position.new_closed_trades)
                    for t in pending_closed:
                        self._trade_num += 1
                        self.trades_writer.write(
                            self._trade_num, t.entry_bar_index,
                            "Entry long" if t.size > 0 else "Entry short",
                            t.entry_comment if t.entry_comment else t.entry_id,
                            string.format_time(t.entry_time),  # type: ignore
                            t.entry_price, abs(t.size), t.profit,
                            f"{t.profit_percent:.2f}", t.cum_profit,
                            f"{t.cum_profit_percent:.2f}", t.max_runup,
                            f"{t.max_runup_percent:.2f}", t.max_drawdown,
                            f"{t.max_drawdown_percent:.2f}",
                        )
                        self.trades_writer.write(
                            self._trade_num, t.exit_bar_index,
                            "Exit long" if t.size > 0 else "Exit short",
                            t.exit_comment if t.exit_comment else t.exit_id,
                            string.format_time(t.exit_time),  # type: ignore
                            t.exit_price, abs(t.size), t.profit,
                            f"{t.profit_percent:.2f}", t.cum_profit,
                            f"{t.cum_profit_percent:.2f}", t.max_runup,
                            f"{t.max_runup_percent:.2f}", t.max_drawdown,
                            f"{t.max_drawdown_percent:.2f}",
                        )

                # Export remaining open trades before closing
                if self.trades_writer and position.open_trades:
                    for trade in position.open_trades:
                        self._trade_num += 1  # Continue numbering from closed trades
                        # Export the entry part
                        self.trades_writer.write(
                            self._trade_num,
                            trade.entry_bar_index,
                            "Entry long" if trade.size > 0 else "Entry short",
                            trade.entry_id,
                            string.format_time(trade.entry_time),  # type: ignore
                            trade.entry_price,
                            abs(trade.size),
                            0.0,  # No profit yet for open trades
                            "0.00",  # No profit percent yet
                            0.0,  # No cumulative profit change
                            "0.00",  # No cumulative profit percent change
                            0.0,  # No max runup yet
                            "0.00",  # No max runup percent yet
                            0.0,  # No max drawdown yet
                            "0.00",  # No max drawdown percent yet
                        )

                        # Export the exit part with "Open" signal (TradingView compatibility)
                        # This simulates automatic closing at the end of backtest
                        # Use the last price from the iteration
                        exit_price = self.last_price

                        if exit_price is not None:
                            # Calculate profit/loss using the same formula as Position._fill_order
                            # For closing, size is negative of the position.
                            # `* syminfo.pointvalue` converts price-delta to account-currency
                            # so the synthetic "Open" exit reports USD consistently with closed
                            # trades on futures (pv != 1). For pv = 1 this is a no-op.
                            pv = self.syminfo.pointvalue
                            closing_size = -trade.size
                            pnl = -closing_size * (exit_price - trade.entry_price) * pv
                            entry_value = abs(trade.size) * trade.entry_price * pv
                            pnl_percent = (pnl / entry_value) * 100 if entry_value != 0 else 0

                            self.trades_writer.write(
                                self._trade_num,
                                self.bar_index,  # Last bar index processed
                                "Exit long" if trade.size > 0 else "Exit short",
                                "Open",  # TradingView uses "Open" signal for automatic closes
                                string.format_time(lib._time),  # type: ignore
                                exit_price,
                                abs(trade.size),
                                pnl,
                                f"{pnl_percent:.2f}",
                                pnl,  # Same as profit for last trade
                                f"{pnl_percent:.2f}",
                                max(0.0, pnl),  # Runup
                                f"{max(0, pnl_percent):.2f}",
                                max(0.0, -pnl),  # Drawdown
                                f"{max(0, -pnl_percent):.2f}",
                            )

                # Write strategy statistics
                if self.strat_writer and position:
                    try:
                        # Open strat writer and write statistics
                        self.strat_writer.open()

                        # Calculate comprehensive statistics
                        stats = calculate_strategy_statistics(
                            position,
                            self.script.initial_capital,
                            self.first_price,
                            self.last_price,
                            risk_free_rate=self.script.risk_free_rate,
                        )

                        write_strategy_statistics_csv(stats, self.strat_writer)
                        self.strat_writer.close()

                    finally:
                        # Close strat writer
                        self.strat_writer.close()

            # Close the plot writer
            if self.plot_writer:
                self.plot_writer.close()
            # Close the trade writer
            if self.trades_writer:
                self.trades_writer.close()

            # Shutdown security infrastructure. Same-context and ignored contexts
            # allocate shared memory even when no child process is needed.
            if sec_states is not None:
                for state in sec_states.values():
                    state.stop_event.set()
                    state.advance_event.set()  # wake up if waiting
                for _conn in sec_registry_pipes.values():
                    # A child still blocked on the registry pipe leaves on
                    # ``stop_event``; closing the parent ends is resource
                    # hygiene, and gives it an EOF either way.
                    _conn.close()
                sec_registry_pipes.clear()
                # A stopping child sends its profile before it exits
                if self._profiler is not None:
                    cast('RunProfiler', self._profiler).collect_contexts()
                _join_security_processes(sec_processes)
                if callable(sec_cleanup_fn):
                    sec_cleanup_fn: Callable
                    sec_cleanup_fn()
                from .security import cleanup_shared_memory, remove_protocol
                if sec_sync_block is not None and sec_result_blocks is not None:
                    cleanup_shared_memory(sec_sync_block, sec_result_blocks)
                # The protocol closures hold every ``SecurityState`` and with it
                # the run's OS semaphores; left in the module globals they would
                # outlive the run until the module's next run rebinds them.
                for _sec_mod in sec_modules:
                    remove_protocol(_sec_mod)
                # The chart protocol and this run's nested helpers reference each
                # other, so the containers they close over are cyclic garbage that
                # only a full GC pass frees — with every OS semaphore inside. A
                # process running many scripts would exhaust the system-wide
                # named-semaphore limit before that pass comes; empty them now.
                sec_states.clear()
                if sec_result_locks is not None:
                    sec_result_locks.clear()
                if sec_ring_conditions is not None:
                    sec_ring_conditions.clear()
                self._signal_rate_sources_fn = None
                self._sec_begin_bar_fn = None
                self._sec_end_bar_fn = None

            # Remove temp dirs created for HTF security-feed resampling.
            if sec_resample_dirs:
                for _tmp_dir in sec_resample_dirs:
                    shutil.rmtree(_tmp_dir, ignore_errors=True)

            # Cancel the broker tasks start_broker scheduled. Done before loop
            # teardown so the watch_orders generator gets a chance to clean up
            # its HTTP session.
            self._stop_broker_tasks()

            # Finalize the viz writer: a full drawings snapshot, then the end
            # record. Drawing registries are still populated here (they are only
            # reset at run-start), so the snapshot reflects the final state.
            # Guard against an exception before the writer was ever opened.
            if self.viz_writer is not None and self.viz_writer.is_open:
                try:
                    self.viz_writer.write_drawings_snapshot()
                    self.viz_writer.write_end(self.viz_writer.bars)
                finally:
                    self.viz_writer.close()

            # Reset library variables
            _reset_lib_vars()
            # Drop function instances and this run's root vectors
            instance_state.reset()
            for root_key in root_keys:
                instance_state.discard_root(root_key)

    # noinspection PyProtectedMember,PyShadowingNames
    def _run_iter_magnified(self, lib, barstate, position, run_main, lib_mains, var_snapshot,
                            drawing_snapshot, is_strat, on_progress, string,
                            child_snapshot=None, probe_bar_done=None):
        """
        Magnified bar iteration: iterate sub-TF windows, process orders at sub-bar
        resolution, execute script once per chart bar — or, under
        ``calc_on_every_history_tick``, once at the end of every sub-bar.

        A ``calc_bars_count`` window skips the chart bars before it, as the plain
        history loop does. With ``probe_bar_done`` the run is the muted probe of
        :meth:`_probe_calc_bars`: it ends after the first bar the callback lets it.
        """
        probe = probe_bar_done is not None
        ceht_active = is_strat and self.script.calc_on_every_history_tick

        sec_begin_bar_fn = self._sec_begin_bar_fn
        sec_end_bar_fn = self._sec_end_bar_fn

        # noinspection PyProtectedMember
        def _run_libs_and_main():
            """Run the libraries and ``main()`` inside the security bar cycle.

            Every execution of the ordinary loop is wrapped in the security
            begin/end hooks, and the magnified loop's executions — the bar's own
            and every discarded order-fill / history-tick re-execution — need
            them just as much: the hooks fix the round's chart bar and close out
            whatever the body left pending, so running without them freezes
            merged groups and leaves rounds in flight.
            """
            try:
                if sec_begin_bar_fn is not None:
                    sec_begin_bar_fn(lib._time, lib._next_time,
                                     bool(barstate.isconfirmed))
                lib._lib_semaphore = True
                lib._in_lib_main = True
                try:
                    for run_lib_main in lib_mains:
                        run_lib_main()
                except Exception as e:
                    error = located(e, int(lib.bar_index), lib._time)
                    if error is e:
                        raise
                    raise error from None
                finally:
                    lib._in_lib_main = False
                    # The probe runs the script as muted as a library
                    lib._lib_semaphore = probe
                try:
                    return run_main()
                except Exception as e:
                    error = located(e, int(lib.bar_index), lib._time)
                    if error is e:
                        raise
                    raise error from None
                finally:
                    if sec_end_bar_fn is not None:
                        sec_end_bar_fn()
            except PyneError as e:
                # A security context's error a hook hands over (a child that
                # stopped while the end hook drained it) is reported on this bar
                located(e, int(lib.bar_index), lib._time)
                raise

        assert self._magnifier_iter is not None
        # See the plain history loop: the chart bars before the window are not
        # calculated at all, and ``bar_index`` restarts on the first one
        calc_bars_count = self._calc_bars_count()
        calc_start = (self.last_bar_index + 1 - calc_bars_count
                      if calc_bars_count > 0 and self.last_bar_index is not None else 0)
        last_index = self.last_bar_index
        if last_index is not None and calc_start > 0:
            last_index -= calc_start
        series_index = -1

        for window in self._bar_magnifier(self._magnifier_iter):
            series_index += 1
            if series_index < calc_start:
                continue
            # Pre-increment: bar_index becomes the index of the current
            # aggregated chart bar.
            self.bar_index += 1

            barstate.islast = window.is_last_window
            # See the plain history loop: every historical bar is a new bar.
            barstate.isnew = True

            # Set lib OHLCV to the aggregated chart-bar values (what the script sees)
            _set_lib_properties(window.aggregated, self.bar_index, self.tz, last_index,
                                self.last_bar_time)
            lib._next_time = window.next_time

            # Store first price for buy & hold calculation
            if self.first_price is None:
                self.first_price = lib.close  # type: ignore

            # Update last price
            self.last_price = lib.close  # type: ignore

            # Process orders against each sub-bar for accurate fills
            if ceht_active and var_snapshot and position:
                if var_snapshot.has_vars:
                    var_snapshot.save()
                position.process_orders_magnified(window.sub_bars, window.aggregated)
                # See ``_coof_loop`` for why the bar's closes are collected here.
                bar_closed_trades = list(position.new_closed_trades)
                drawing_snapshot.save()
                if child_snapshot:
                    child_snapshot.save()
                # With real sub-bars the assumed 4-node path is redundant: each
                # sub-bar IS a point the chart bar provably passed through, so a
                # pass stands at the end of each one and reads the chart bar
                # aggregated only that far. The last sub-bar ends at the chart
                # bar's own close — that point is the definitive execution below.
                agg = window.aggregated
                bar_prices = (lib.open, lib.high, lib.low, lib.close, lib.volume)
                hi, lo, vol = float('-inf'), float('inf'), 0.0
                for idx in range(len(window.sub_bars) - 1):
                    sub_bar = window.sub_bars[idx]
                    hi = max(hi, sub_bar.high)
                    lo = min(lo, sub_bar.low)
                    vol += sub_bar.volume
                    sub_close = sub_bar.close
                    if var_snapshot.has_vars:
                        var_snapshot.restore()
                    _drop_discarded_run(drawing_snapshot)
                    if child_snapshot:
                        child_snapshot.restore()
                    position._mark_to_last_fill(sub_close)
                    _set_partial_bar(lib, bar_prices[0], hi, lo, sub_close, vol)
                    _run_libs_and_main()
                    # Restore BEFORE processing orders: the emulator re-reads the
                    # bar's OHLC, and a truncated bar would hide the rest of it.
                    _set_partial_bar(lib, *bar_prices)
                    position.process_orders_magnified(window.sub_bars, agg, idx)
                    bar_closed_trades.extend(position.new_closed_trades)
                position.new_closed_trades[:] = bar_closed_trades
                # The real execution of this bar follows — it must see the
                # bar-start instance state, not the discarded runs' advances.
                _drop_discarded_run(drawing_snapshot)
                if child_snapshot:
                    child_snapshot.restore()
                if var_snapshot.has_vars:
                    var_snapshot.restore()
            elif var_snapshot and position:
                if var_snapshot.has_vars:
                    var_snapshot.save()

                old_fills = position._fill_counter
                position.process_orders_magnified(window.sub_bars, window.aggregated)
                new_fills = position._fill_counter

                # Nothing of this bar's body has run yet, so the drawings are
                # still exactly what the bar started with; saving only when a
                # fill arrived keeps an ordinary bar free of the cost.
                re_executed = new_fills > old_fills
                if re_executed:
                    drawing_snapshot.save()
                    if child_snapshot:
                        child_snapshot.save()
                # ``process_orders_magnified`` clears ``new_closed_trades`` on
                # entry — it is this BAR's closes, not this pass's — so each
                # pass's closes are collected before the next pass wipes them,
                # and the whole bar is put back for the yielded value and the
                # trade writer below (see ``_coof_magnified_loop``).
                bar_closed_trades = list(position.new_closed_trades) if re_executed else []
                re_executions = 0
                max_re_executions = _max_coof_re_executions(len(window.sub_bars))
                while new_fills > old_fills and re_executions < max_re_executions:
                    if var_snapshot.has_vars:
                        var_snapshot.restore()
                    _drop_discarded_run(drawing_snapshot)
                    if child_snapshot:
                        child_snapshot.restore()
                    position._mark_to_last_fill()
                    _run_libs_and_main()
                    re_executions += 1
                    old_fills = new_fills
                    # Resume at the triggering fill's sub-bar (see
                    # ``_coof_magnified_loop``).
                    position.process_orders_magnified(window.sub_bars, window.aggregated,
                                                      position._path_node)
                    bar_closed_trades.extend(position.new_closed_trades)
                    new_fills = position._fill_counter

                if var_snapshot.has_vars:
                    var_snapshot.restore()
                if re_executed:
                    position.new_closed_trades[:] = bar_closed_trades
                    _drop_discarded_run(drawing_snapshot)
                    if child_snapshot:
                        child_snapshot.restore()
            elif position:
                position.process_orders_magnified(window.sub_bars, window.aggregated)

            # Run the libraries and the script
            if probe:
                try:
                    res = _run_libs_and_main()
                finally:
                    probe_done = probe_bar_done()
                if probe_done:
                    return
            else:
                res = _run_libs_and_main()

            # Fill immediate closes enqueued during the body, at this bar's close —
            # after the body (magnified is backtest-only, position is SimPosition).
            if position:
                position.settle_immediate_closes()

            # Process deferred margin calls (after script runs, before the on-close
            # fills: a position opened at the close is first checked at the next open)
            if position:
                position.process_deferred_margin_call()

            # Pine `process_orders_on_close=true` — extra fill attempt at the bar
            # close for current-bar orders, after any COOF re-run has already filled
            # at its own node earlier in the bar.
            if position and self.script.process_orders_on_close:
                position.process_orders_at_close()

            # Update plot data with the results
            if res is not None:
                if not isinstance(res, dict):
                    raise self._main_result_error()
                lib._plot_data.update(res)

            # Write plot data to CSV if we have a writer
            if self.plot_writer and lib._plot_data:
                extra_fields = {} if window.aggregated.extra_fields is None \
                    else dict(window.aggregated.extra_fields)
                extra_fields.update(lib._plot_data)
                updated_candle = window.aggregated._replace(extra_fields=extra_fields)
                self.plot_writer.write_ohlcv(updated_candle)

            # Write visual data (plot styles + drawings) for this aggregated bar
            self._write_viz_bar()

            # Yield results
            if not is_strat:
                yield window.aggregated, lib._plot_data
            elif position:
                yield window.aggregated, lib._plot_data, position.new_closed_trades

            # Save trade data
            if is_strat and self.trades_writer and position:
                for trade in position.new_closed_trades:
                    self._trade_num += 1
                    self.trades_writer.write(
                        self._trade_num,
                        trade.entry_bar_index,
                        "Entry long" if trade.size > 0 else "Entry short",
                        trade.entry_comment if trade.entry_comment else trade.entry_id,
                        string.format_time(trade.entry_time),  # type: ignore
                        trade.entry_price,
                        abs(trade.size),
                        trade.profit,
                        f"{trade.profit_percent:.2f}",
                        trade.cum_profit,
                        f"{trade.cum_profit_percent:.2f}",
                        trade.max_runup,
                        f"{trade.max_runup_percent:.2f}",
                        trade.max_drawdown,
                        f"{trade.max_drawdown_percent:.2f}",
                    )
                    self.trades_writer.write(
                        self._trade_num,
                        trade.exit_bar_index,
                        "Exit long" if trade.size > 0 else "Exit short",
                        trade.exit_comment if trade.exit_comment else trade.exit_id,
                        string.format_time(trade.exit_time),  # type: ignore
                        trade.exit_price,
                        abs(trade.size),
                        trade.profit,
                        f"{trade.profit_percent:.2f}",
                        trade.cum_profit,
                        f"{trade.cum_profit_percent:.2f}",
                        trade.max_runup,
                        f"{trade.max_runup_percent:.2f}",
                        trade.max_drawdown,
                        f"{trade.max_drawdown_percent:.2f}",
                    )

            # Clear plot data
            lib._plot_data.clear()
            lib._viz_dyn.clear()
            lib._viz_seq.clear()
            lib._plot_ids.clear()

            # Call the progress callback
            if on_progress and lib._datetime is not None:
                on_progress(lib._datetime.replace(tzinfo=None))

            # It is no longer the first bar
            barstate.isfirst = False

        if on_progress:
            on_progress(datetime.max)

    def list_data_requirements(
            self, *, chart_symbol: str, chart_tf: str,
            security_keys: set[str] | None = None,
    ) -> DataRequirements:
        """Statically classify the script's external data dependencies.

        Merges ``__security_contexts__`` from the main script module and every
        registered library module, then buckets each context the same way
        :meth:`run_iter` does (same-context vs. static vs. deferred) without
        spawning processes, opening data files, or calling
        :meth:`_resolve_security_data` (which would raise on unmapped backtest
        contexts). It only inspects whether a matching ``--security`` key is
        present, so it never raises.

        :param chart_symbol: The chart's ``PREFIX:TICKER`` (matches what
            ``_set_lib_syminfo_properties`` stores in ``lib.syminfo.tickerid``).
        :param chart_tf: The chart's timeframe (``lib.syminfo.period``).
        :param security_keys: The keys of the user-provided ``--security``
            mappings, used to flag which contexts already have a data file.
        :return: A :class:`DataRequirements` with the four classified buckets.
        """
        from . import script

        keys = security_keys or set()

        # Merge contexts from the script module and every library module it
        # imports — sec ids carry a module hash so they cannot collide. Track
        # which ids came from a library so the report can flag them.
        merged: dict[str, tuple[dict, bool]] = {}

        def _absorb(mod: ModuleType, from_lib: bool) -> None:
            ctxs: dict[str, dict] | None = getattr(mod, '__security_contexts__', None)
            if ctxs:
                for _sid, _ctx in ctxs.items():
                    merged[_sid] = (_ctx, from_lib)

        _absorb(self.script_module, False)
        for _lib_title, _lib_main in script.imported_libraries(self.script_module):
            _mod_name = getattr(_lib_main, '__module__', '')
            if _mod_name not in sys.modules:
                continue
            _lib_mod = sys.modules[_mod_name]
            if _lib_mod is not self.script_module:
                _absorb(_lib_mod, True)

        chart_main: list[SecurityRequirement] = []
        same_symbol_other_tf: list[SecurityRequirement] = []
        cross_symbol: list[SecurityRequirement] = []
        dynamic: list[SecurityRequirement] = []
        # Every spelling of the chart instrument is the chart's, as ``run_iter``
        # decides: bare (``syminfo.ticker``), exchange qualified and empty
        chart_spellings = {'', chart_symbol, chart_symbol.partition(':')[2] or chart_symbol}

        for sec_id, (ctx, from_library) in merged.items():
            sym = ctx.get('symbol')
            tf_val = ctx.get('timeframe', chart_tf)
            # An empty-string timeframe selects the chart's timeframe (Pine
            # semantics); a None timeframe stays runtime-deferred.
            if tf_val == '':
                tf_val = chart_tf
            is_ltf = bool(ctx.get('is_ltf'))
            ignore_invalid = bool(ctx.get('ignore_invalid_symbol'))
            if (is_ltf and tf_val is not None and ctx.get('ignore_invalid_timeframe')
                    and _ltf_timeframe_too_high(str(tf_val), chart_tf)):
                # Answers na and reads no feed (see ``_ltf_timeframe_too_high``)
                continue

            if sym is None or tf_val is None:
                dynamic.append(SecurityRequirement(
                    sec_id=sec_id, symbol=None if sym is None else str(sym),
                    timeframe=None if tf_val is None else str(tf_val),
                    is_ltf=is_ltf, ignore_invalid_symbol=ignore_invalid,
                    from_library=from_library, has_security_mapping=False,
                ))
                continue

            sym_str = str(sym)
            tf_str = str(tf_val)
            if (sym_str in chart_spellings
                    and not self._bare_ticker_names_other_listing(sym_str, tf_str)):
                sym_str = chart_symbol
            # Mirror _resolve_security_data's key precedence: "SYMBOL:TF",
            # then "SYMBOL", then "TF".
            has_mapping = (
                    f"{sym_str}:{tf_str}" in keys
                    or sym_str in keys
                    or tf_str in keys
            )
            is_cross_symbol = sym_str != chart_symbol
            # Global map + derived-file status are only meaningful for
            # cross-symbol requirements (same-symbol feeds resample from the
            # chart data). Only compute the disk-scan for those.
            map_fields = (self._describe_global_map(sym_str, tf_str)
                          if is_cross_symbol else {})
            req = SecurityRequirement(
                sec_id=sec_id, symbol=sym_str, timeframe=tf_str, is_ltf=is_ltf,
                ignore_invalid_symbol=ignore_invalid, from_library=from_library,
                has_security_mapping=has_mapping,
                derived_from_chart=_derives_from_chart_feed(
                    sym_str, tf_str, is_ltf, chart_symbol, chart_tf),
                **map_fields,
            )
            if sym_str == chart_symbol and tf_str == chart_tf:
                chart_main.append(req)
            elif sym_str == chart_symbol:
                same_symbol_other_tf.append(req)
            else:
                cross_symbol.append(req)

        def _sort_key(r: SecurityRequirement) -> tuple[str, str]:
            return r.symbol or '', r.timeframe or ''

        return DataRequirements(
            chart_symbol=chart_symbol, chart_tf=chart_tf,
            chart_main=sorted(chart_main, key=_sort_key),
            same_symbol_other_tf=sorted(same_symbol_other_tf, key=_sort_key),
            cross_symbol=sorted(cross_symbol, key=_sort_key),
            dynamic=sorted(dynamic, key=_sort_key),
        )

    def _data_dir(self) -> 'Path | None':
        """Return the workdir data directory, if derivable.

        Backtest: the parent of the chart's own ``.ohlcv`` file. Live: the
        chart provider's OHLCV dir. ``None`` when neither is available.
        """
        if self._chart_data_path is not None:
            return Path(self._chart_data_path).parent
        return self._chart_ohlcv_dir()

    def _describe_global_map(self, symbol: str, timeframe: str) -> dict:
        """Build the global-map report fields for one cross-symbol requirement.

        Returns a kwargs dict for :class:`SecurityRequirement`: the global-map
        hit (provider + native symbol), the derived ``.ohlcv`` file and whether
        it exists, a ready-to-run download suggestion for a mapped-but-missing
        file, and — as a fallback when unmapped — existing data-dir files whose
        ticker matches (ignoring the exchange prefix).
        """
        data_dir = self._data_dir()
        mapped = self._symbol_map.resolve(symbol, timeframe or None)
        if mapped is None:
            return {'file_suggestions': self._scan_ticker_suggestions(symbol, data_dir)}
        expected = self._mapped_ohlcv_path(mapped, timeframe, data_dir)
        exists = bool(expected is not None and expected.exists())
        download_suggestion = None
        if expected is not None and not exists:
            download_suggestion = (
                f"pyne data download "
                f"'{mapped.provider}:{mapped.native_symbol}@{timeframe}'"
            )
        return {
            'has_global_map': True,
            'mapped_provider': mapped.provider,
            'mapped_native_symbol': mapped.native_symbol,
            'mapped_file': str(expected) if expected is not None else None,
            'mapped_file_exists': exists,
            'download_suggestion': download_suggestion,
        }

    @staticmethod
    def _mapped_ohlcv_path(mapped: 'MappedSymbol', timeframe: str,
                           data_dir: 'Path | None') -> 'Path | None':
        """Derive the expected ``.ohlcv`` path for a global-map hit.

        Uses the mapped provider's own ``get_ohlcv_path`` (a classmethod, so
        per-provider naming overrides are honored). Returns ``None`` when the
        data dir is unknown or the provider plugin cannot be loaded.
        """
        if data_dir is None:
            return None
        from .plugin import load_plugin
        from .plugin.provider import ProviderPlugin
        # noinspection PyBroadException
        try:
            provider_cls = load_plugin(mapped.provider)
        except Exception:  # noqa: BLE001 - unknown/uninstalled provider
            return None
        if not (isinstance(provider_cls, type) and issubclass(provider_cls, ProviderPlugin)):
            return None
        return provider_cls.get_ohlcv_path(
            mapped.native_symbol, timeframe, data_dir,
            provider_name=mapped.provider)

    @staticmethod
    def _scan_ticker_suggestions(symbol: str, data_dir: 'Path | None') -> list[str]:
        """Return existing ``.ohlcv`` stems whose ticker matches ``symbol``.

        Scans the data dir's sibling syminfo ``.toml`` files and matches on
        ``[symbol].ticker`` ignoring the exchange prefix (case-insensitive), so
        e.g. ``NASDAQ:AAPL`` suggests a ``capitalcom_AAPL_1D.ohlcv`` file whose
        toml records ticker ``AAPL``.
        """
        if data_dir is None or not data_dir.is_dir():
            return []
        want = symbol.rsplit(':', 1)[-1].strip().upper()
        if not want:
            return []
        out: list[str] = []
        toml_paths: list[Path] = sorted(data_dir.glob('*.toml'))
        for toml_path in toml_paths:
            ohlcv_path = toml_path.with_suffix('.ohlcv')
            if not ohlcv_path.exists():
                continue
            try:
                with open(toml_path, 'rb') as f:
                    data = tomllib.load(f)
            except (OSError, tomllib.TOMLDecodeError):
                continue
            sym = data.get('symbol')
            if not isinstance(sym, dict):
                continue
            ticker = sym.get('ticker')
            if isinstance(ticker, str) and ticker.strip().upper() == want:
                out.append(ohlcv_path.stem)
        return out

    def _bare_ticker_names_other_listing(self, symbol: str, timeframe: str | None) -> bool:
        """
        Whether the chart's bare ticker, as a security symbol, names another listing.

        TradingView resolves a bare ticker (``syminfo.ticker``) through its own
        symbol search, to the instrument's default listing, which need not be the
        chart's exchange: ``request.security(syminfo.ticker, "D", ...)`` on a
        CAPITALCOM:EURUSD chart reads FX_IDC:EURUSD (measured on 24020 of 24020
        bars). PyneCore cannot search TradingView's listings, so it reads the bare
        chart ticker as the chart's own instrument, unless a ``--security`` mapping
        keyed by the bare spelling (``EURUSD:D`` or ``EURUSD``) is a data file whose
        own syminfo names another listing. Such a context is then that listing,
        served from the file like any other symbol. A mapping without a syminfo
        file, a live :class:`PluginSymbol`, or a file of the chart's own listing
        keeps the chart reading.

        :param symbol: The context's symbol, without a chart-type marker.
        :param timeframe: The context's timeframe; ``None`` or empty selects the
                          chart's own, as it does for the context.
        :return: ``True`` when the bare chart ticker is mapped to another listing.
        """
        ticker = self.syminfo.ticker
        if not ticker or symbol != ticker:
            return False
        entry = self._security_data.get(f"{symbol}:{timeframe or self.syminfo.period}")
        if entry is None:
            entry = self._security_data.get(symbol)
        if entry is None or isinstance(entry, PluginSymbol):
            return False
        toml_path = with_data_extension(entry, '.toml')
        if not toml_path.exists():
            return False
        mapped = SymInfo.load_toml(toml_path)
        return (mapped.prefix, mapped.ticker) != (self.syminfo.prefix, ticker)

    def _resolve_security_data(
            self, contexts: dict, *, defer_missing: bool = False,
    ) -> 'dict[str, str | PluginSymbol | None]':
        """
        Resolve a data source for each security context.

        Walks the user-provided ``security_data`` dictionary first, matching
        on ``"SYMBOL:TF"``, then ``"SYMBOL"``, then ``"TF"`` keys. Falls
        through to two mode-specific behaviours when no explicit mapping
        exists:

        - **Live mode** (chart provider available): builds a
          :class:`PluginSymbol` for the security subprocess by translating
          the Pine-style symbol through ``chart_provider_instance.resolve_symbol``
          (which consults the plugin's ``config.symbol_map`` TOML table
          first, falling back to ``normalize_symbol``).
        - **Backtest mode** (no chart provider): raises ``SecurityDataMissingError`` —
          a security context cannot be resolved without either an explicit
          ``--security`` file mapping or ``ignore_invalid_symbol``.

        :param contexts: The ``__security_contexts__`` dict from the script module
        :param defer_missing: Tolerate a missing feed instead of raising: the
                              context resolves to ``None``, a warning names it,
                              and its ``(symbol, timeframe)`` is stored on
                              ``self._missing_sec_data`` for its first read.
        :return: Dict mapping sec_id to an OHLCV file path (``str``), a
                 :class:`PluginSymbol` for live-mode subprocesses, or
                 ``None`` when the context was opted out via
                 ``ignore_invalid_symbol``.
        :raises SecurityDataMissingError: If no data found and ignore_invalid_symbol is not True
        """
        from .security import SECURITY_TRACE_ENV

        traced = bool(os.environ.get(SECURITY_TRACE_ENV, "").strip())

        from dataclasses import replace as dc_replace
        # noinspection PyProtectedMember
        from ..lib.ticker import _split_chart_type
        result: dict[str, str | PluginSymbol | None] = {}
        for sec_id, ctx in contexts.items():
            # Strip any chart-type marker (``ticker.heikinashi()``) so the data
            # source resolves on the base symbol; the child applies the transform
            # per bar from ``SecurityState.chart_type``.
            symbol, chart_type = _split_chart_type(str(ctx.get('symbol', '')))
            timeframe = str(ctx.get('timeframe', ''))
            # A runtime-deferred symbol may still arrive empty, which Pine reads
            # as the chart's own instrument (static contexts are normalized when
            # they are merged), and the chart's bare name (``syminfo.ticker``)
            # is that instrument too, unless its own mapping names another
            # listing: both look up the qualified keys
            if not symbol or (symbol == self.syminfo.ticker
                              and not self._bare_ticker_names_other_listing(symbol, timeframe)):
                symbol = f"{self.syminfo.prefix}:{self.syminfo.ticker}"
            chart_tf = str(self.syminfo.period)
            # The chart's own symbol at a coarser intraday timeframe whose periods
            # end inside a chart bar: the chart feed cannot form it
            splits_chart_bars = bool(
                symbol == f"{self.syminfo.prefix}:{self.syminfo.ticker}"
                and not ctx.get('is_ltf') and timeframe
                and not _chart_bars_tile_period(timeframe, chart_tf)
                and (_try_in_seconds(timeframe) or 0) > (_try_in_seconds(chart_tf) or 0))

            entry: str | Path | PluginSymbol | None = None
            map_hint = ''
            # Try exact "SYMBOL:TF" match, then symbol-only, then TF-only.
            key = f"{symbol}:{timeframe}"
            if key in self._security_data:
                entry = self._security_data[key]
            elif symbol in self._security_data:
                entry = self._security_data[symbol]
            elif timeframe in self._security_data:
                entry = self._security_data[timeframe]

            # A chart-type context (``ticker.heikinashi()``) the CHART feed
            # itself serves: a mapped file is not its data source. The chart
            # drives such a context bar by bar and TradingView computes it on
            # that same aggregation — measured on BINANCE:BTCUSDT@30, where a
            # ``"120"`` Heikin Ashi context opens at ``bar_index`` 0 on the
            # chart's first bar, exactly like the plain ``"120"`` one. What the
            # file adds is the bars BEFORE the chart's first: the transform's
            # recurrence carries over them (the same measurement reads the
            # context's first ``open`` as the carried value, not ``(o + c) / 2``),
            # and an aggregation of the chart window alone cannot reconstruct it.
            # A context AT the chart's own resolution is excluded: the chart feed
            # is already the whole series there, so a mapping can only mean the
            # data itself.
            if (entry is not None and not isinstance(entry, PluginSymbol)
                    and chart_type is not None
                    and self._chart_provider_instance is None
                    and self._chart_data_path is not None
                    and symbol == f"{self.syminfo.prefix}:{self.syminfo.ticker}"
                    and timeframe and timeframe != str(self.syminfo.period)
                    and _derives_from_chart_feed(
                        symbol, timeframe, bool(ctx.get('is_ltf')),
                        f"{self.syminfo.prefix}:{self.syminfo.ticker}",
                        str(self.syminfo.period))):
                self._chart_type_warmup[sec_id] = str(self._ensure_ohlcv_ext(entry))
                result[sec_id] = str(self._chart_data_path)
                continue
            if isinstance(entry, PluginSymbol):
                if entry.time_from is None and self._time_from is not None:
                    entry = dc_replace(entry, time_from=self._time_from)
                result[sec_id] = cast('PluginSymbol', entry)
                continue
            if entry is not None:
                data_path = self._ensure_ohlcv_ext(entry)
                if (symbol == f"{self.syminfo.prefix}:{self.syminfo.ticker}"
                        and timeframe and not ctx.get('is_ltf')):
                    _refuse_coarser_own_symbol_feed(data_path, timeframe)
                result[sec_id] = data_path
                continue

            # Chart-type request (Heikin Ashi) on the chart's own symbol with no
            # explicit ``--security`` mapping (backtest): use the chart's own feed
            # as the source; the child applies the HA transform per bar. In live
            # mode ``_chart_provider_instance`` is set, so this falls through to
            # the chart-provider branch, which yields a ``PluginSymbol`` the child
            # streams and transforms the same way. A context whose periods end
            # inside a chart bar needs its own data like the plain one does.
            if (chart_type is not None
                    and self._chart_provider_instance is None
                    and self._chart_data_path is not None
                    and symbol == f"{self.syminfo.prefix}:{self.syminfo.ticker}"
                    and not splits_chart_bars):
                if timeframe and timeframe != str(self.syminfo.period):
                    # At the chart's own resolution the chart feed IS the source
                    # TradingView transforms too. At any other resolution TV reads
                    # that resolution's OWN feed, which starts years before the
                    # chart does, so its Heikin Ashi recursion (``ha_open`` carries
                    # forward from the previous bar) is already warm on the chart's
                    # first bar. Derived from the chart feed the recursion seeds
                    # cold there instead, and the transient decays over the first
                    # hundreds of bars. Name the resolved context so the difference
                    # is visible, and so tooling can provision the feed.
                    logger.warning(
                        f"Chart-type security context (symbol={symbol!r}, "
                        f"timeframe={timeframe!r}, type={chart_type!r}) derived "
                        f"from the chart feed: no OHLCV data was provided for it, "
                        f"so the transform starts cold at the chart's first bar"
                    )
                result[sec_id] = str(self._chart_data_path)
                continue

            # The chart's own symbol at a COARSER intraday timeframe: serve it
            # from the chart's own feed, which ``_spawn_security_process``
            # aggregates to the context resolution. This is what TradingView
            # itself does (see :func:`_derives_from_chart_feed`), so the context
            # needs no separate file and no warmup guesswork. A finer (LTF)
            # request still falls through to the "no data" error — it needs
            # sub-bars the chart feed does not contain — and so does a D/W/M
            # context, which reads a different feed with its own deep history.
            # The chart's own symbol AT the chart timeframe never reaches here;
            # ``_deferred_resolve`` short-circuits it to the inline same-context
            # path.
            if (self._chart_provider_instance is None
                    and self._chart_data_path is not None
                    and _derives_from_chart_feed(
                        symbol, timeframe, bool(ctx.get('is_ltf')),
                        f"{self.syminfo.prefix}:{self.syminfo.ticker}",
                        str(self.syminfo.period))):
                result[sec_id] = str(self._chart_data_path)
                continue

            # Global workdir symbol_map.toml (backtest): translate the
            # TradingView-style symbol to a provider-native one and derive the
            # expected ``.ohlcv`` file. This overrides the identity live-provider
            # fallback but is itself overridden by an explicit ``--security``
            # mapping and by the chart-symbol branch above. The chart's own symbol
            # is excluded: Pine guarantees such a context is the same instrument as
            # the chart, so routing it through the map would serve another venue's
            # prices for it.
            if (self._chart_provider_instance is None
                    and symbol != f"{self.syminfo.prefix}:{self.syminfo.ticker}"):
                mapped = self._symbol_map.resolve(symbol, timeframe or None)
                if mapped is not None:
                    tf_for_file = timeframe or str(self.syminfo.period)
                    expected = self._mapped_ohlcv_path(mapped, tf_for_file, self._data_dir())
                    if expected is not None and expected.exists():
                        result[sec_id] = str(expected)
                        continue
                    if expected is not None:
                        # A map entry whose file is missing is a warning beside the
                        # coded error below, never an error of its own: raising here
                        # would replace the code callers match on to discover contexts.
                        map_hint = (
                            f"{symbol!r} @ {tf_for_file!r} is mapped to "
                            f"{mapped.provider}:{mapped.native_symbol!r} by "
                            f"config/symbol_map.toml, but the derived data file "
                            f"{expected.name} was not found in {expected.parent}. "
                            f"Download it with: pyne data download "
                            f"'{mapped.provider}:{mapped.native_symbol}@{tf_for_file}'"
                        )

            # No explicit mapping — fall back to chart-provider resolution
            # in live mode.
            if self._chart_provider_instance is not None and self._chart_provider_name:
                # The chart's own symbol is the chart's instrument: its
                # ``PREFIX:TICKER`` is no symbol the provider knows (ccxt's
                # ``BINANCE:BTCUSDT`` names the spot and the perpetual market alike)
                chart_native = getattr(self._chart_provider_instance, 'provider_symbol', None)
                if chart_native and symbol == f"{self.syminfo.prefix}:{self.syminfo.ticker}":
                    native_symbol = chart_native
                else:
                    native_symbol = self._chart_provider_instance.resolve_symbol(symbol)
                result[sec_id] = PluginSymbol(
                    provider_name=self._chart_provider_name,
                    symbol=native_symbol,
                    timeframe=timeframe,
                    config=getattr(self._chart_provider_instance, 'config', None),
                    time_from=self._time_from,
                    ohlcv_dir=self._chart_ohlcv_dir(),
                )
                continue

            # No data found — check if ignore_invalid_symbol is set
            if ctx.get('ignore_invalid_symbol'):
                # The context silently becomes an all-``na`` series, so the run
                # completes and every value derived from it is wrong without a
                # single error. Name the resolved context so the omission is
                # visible (and discoverable by tooling that provisions data).
                logger.warning(
                    f"Ignored security context (symbol={symbol!r}, "
                    f"timeframe={timeframe!r}): no OHLCV data found and "
                    f"ignore_invalid_symbol=true, the context reads na"
                )
                result[sec_id] = None
                continue

            if splits_chart_bars:
                # The same instrument as the chart, so the missing feed surprises:
                # name why the chart data cannot stand in for it
                map_hint = (
                    f"{symbol!r} @ {timeframe!r} is the chart's own symbol, but a "
                    f"{timeframe} period does not consist of whole {chart_tf} chart "
                    f"bars, so the chart data cannot form it. Give its data with "
                    f"--security, at {timeframe} or at a finer timeframe that divides "
                    f"it (PyneCore aggregates that)"
                )
            if map_hint:
                logger.warning(map_hint)
            if defer_missing or traced:
                # A runtime-resolved context signals every bar even when it
                # stands in a branch that is never taken (a ternary evaluates
                # both branches in Pine), so resolution alone is no demand for
                # data. Keep the run going and let the first real read raise.
                # A traced run defers every context the same way: its reads
                # log the missing feed and answer na (see ``core/security.py``).
                logger.warning(
                    f"Unprovisioned security context (symbol={symbol!r}, "
                    f"timeframe={timeframe!r}): no OHLCV data found, so the "
                    f"context stays without a data source and reading it fails"
                )
                self._missing_sec_data[sec_id] = (symbol, timeframe)
                result[sec_id] = None
                continue

            raise SecurityDataMissingError(symbol=symbol, timeframe=timeframe)
        return result

    def _prefetch_sec_syminfos(
            self,
            sec_data: 'dict[str, str | PluginSymbol | None]',
            sec_contexts: dict | None = None,
    ) -> 'dict[str, str | PluginSymbol | None]':
        """Pre-fetch :class:`SymInfo` for every live-mode security context.

        Builds a temporary :class:`LiveProviderPlugin` instance for each
        :class:`PluginSymbol` entry and calls ``update_symbol_info()`` once
        from the chart process. The result is cached on ``self._sec_syminfos``
        (used by the currency-rate plumbing) and folded back into the
        returned :class:`PluginSymbol` so the subprocess does not have to
        repeat the REST round-trip on startup.

        File-mode entries (backtest) are returned unchanged.

        :param sec_data: Per-sec_id resolved data sources (mutated to None
            for sec_ids whose REST lookup fails and whose context opted in
            via ``ignore_invalid_symbol=True``).
        :param sec_contexts: ``__security_contexts__`` dict — consulted to
            honor ``ignore_invalid_symbol`` when a symbol fails to resolve.
            When ``None``, every failure propagates as an exception.
        """
        from dataclasses import replace as dc_replace
        from pynecore.core.plugin.live_provider import LiveProviderPlugin
        from pynecore.core.plugin import load_plugin

        out: dict[str, str | PluginSymbol | None] = {}
        for sec_id, entry in sec_data.items():
            if not isinstance(entry, PluginSymbol):
                # File-mode (backtest) source: cache the security's OWN syminfo
                # from the sibling ``.toml`` so the session-anchor decision in
                # ``setup_security_states`` aligns the HTF grid to the security
                # symbol's exchange session rather than falling back to the
                # chart's session.
                if isinstance(entry, (str, Path)) and sec_id not in self._sec_syminfos:
                    # ``entry`` is a stem or an ``.ohlcv`` path.
                    sec_toml = with_data_extension(entry, '.toml')
                    if sec_toml.exists():
                        self._sec_syminfos[sec_id] = SymInfo.load_toml(sec_toml)
                out[sec_id] = entry
                continue
            if entry.syminfo is not None:
                self._sec_syminfos[sec_id] = entry.syminfo
                out[sec_id] = entry
                continue
            provider_cls = load_plugin(entry.provider_name)
            if not issubclass(provider_cls, LiveProviderPlugin):
                raise ProviderUnavailableError(
                    provider=entry.provider_name,
                    why="it is not a live provider, so it cannot serve a live "
                        "`request.security`")
            ignore_invalid = bool(
                sec_contexts and sec_contexts.get(sec_id, {}).get('ignore_invalid_symbol')
            )
            # Constructor and ``update_symbol_info`` both share the
            # ``ignore_invalid_symbol`` downgrade: some live providers (e.g.
            # CCXT) validate the exchange prefix in ``__init__`` and raise
            # before the symbol-info call ever runs.
            try:
                provider = provider_cls(
                    symbol=entry.symbol,
                    timeframe=entry.timeframe,
                    ohlcv_dir=entry.ohlcv_dir,
                    config=entry.config,
                )
                syminfo = provider.update_symbol_info()
            except Exception as exc:  # noqa: BLE001
                if not ignore_invalid:
                    if isinstance(exc, PyneError):
                        raise
                    pine_symbol = (sec_contexts or {}).get(sec_id, {}).get('symbol') \
                        or entry.symbol
                    raise LiveSecuritySymbolError(
                        symbol=pine_symbol, provider=entry.provider_name, native=entry.symbol,
                        why=(str(exc) or type(exc).__name__).rstrip('.')) from exc
                # ``ignore_invalid_symbol=True``: downgrade to the
                # backtest-mode "no data" sentinel so the rest of the
                # pipeline treats this context as ignored.
                out[sec_id] = None
                continue
            self._sec_syminfos[sec_id] = syminfo
            out[sec_id] = dc_replace(entry, syminfo=syminfo)
        return out

    def _autospawn_rate_sources(
            self,
            sec_contexts: dict,
            static_contexts: dict,
            sec_ohlcv_paths: 'dict[str, str | PluginSymbol | None]',
            chart_tf: str,
    ) -> None:
        """Discover and spawn rate-source contexts for unresolved ``currency=X`` pairs.

        For every security context whose ``currency`` parameter would
        require a ``(basecurrency, target_currency)`` exchange-rate lookup
        not already covered by the chart pair or by an existing security
        context, builds a hidden rate-source :class:`PluginSymbol` (with
        ``is_rate_source=True``) and adds it to ``sec_contexts`` /
        ``static_contexts`` / ``sec_ohlcv_paths``. The chart's own provider
        instance is used to validate the constructed pair symbol via
        ``update_symbol_info()`` — invalid symbols are skipped silently
        (the rate downstream simply remains ``NaN``).

        Backtest runs (no chart-side live provider) leave everything
        untouched; the legacy ``.toml`` lookup keeps working.
        """
        if self._chart_provider_instance is None or not self._chart_provider_name:
            return

        chart_pair: tuple[str, str] | None = None
        if self.syminfo.basecurrency:
            chart_pair = (self.syminfo.basecurrency, self.syminfo.currency)

        # Only the chart pair (whose ``lib.close`` is the live rate) and
        # other explicit rate sources count as "already covered". User
        # security contexts are *not* assumed to expose close — their
        # ResultBlock carries the user's ``request.security()`` expression
        # result, which can be anything (e.g. ``ta.sma(close, 20)``, ``high``,
        # a tuple). Treating those as FX rates would silently misuse
        # indicator values as exchange rates.
        existing_pairs: set[tuple[str, str]] = set()
        if chart_pair is not None:
            existing_pairs.add(chart_pair)
            existing_pairs.add((chart_pair[1], chart_pair[0]))
        for _sid, ps in sec_ohlcv_paths.items():
            if (isinstance(ps, PluginSymbol) and ps.is_rate_source
                    and ps.syminfo and ps.syminfo.basecurrency):
                existing_pairs.add((ps.syminfo.basecurrency, ps.syminfo.currency))
                existing_pairs.add((ps.syminfo.currency, ps.syminfo.basecurrency))

        # Collect pairs that need an auto-rate-source.
        needed_pairs: set[tuple[str, str]] = set()
        for sid, ctx in sec_contexts.items():
            target_cur = ctx.get('currency')
            if target_cur is None:
                continue
            target_str = str(target_cur)
            if not target_str or target_str.lower() in ('na', 'nan', ''):
                continue
            si = self._sec_syminfos.get(sid)
            if si is None or not si.currency:
                continue
            from_cur, to_cur = si.currency, target_str
            if from_cur == to_cur:
                continue
            if (from_cur, to_cur) in existing_pairs:
                continue
            needed_pairs.add((from_cur, to_cur))

        if not needed_pairs:
            return

        from pynecore.core.plugin import load_plugin
        from pynecore.core.plugin.live_provider import LiveProviderPlugin

        provider_cls = load_plugin(self._chart_provider_name)
        if not issubclass(provider_cls, LiveProviderPlugin):
            return
        config = getattr(self._chart_provider_instance, 'config', None)

        symbol_map = getattr(config, 'symbol_map', None) or {}

        def _try_pair(a: str, b: str) -> 'tuple[str, SymInfo] | None':
            """Try to resolve ``construct_pair_symbol(a, b)``; return the
            ``(native_symbol, syminfo)`` tuple if the provider exposes the
            currency pair (in either direction), else ``None``.
            """
            pk = cast('type[LiveProviderPlugin]', provider_cls).construct_pair_symbol(a, b)
            ns = self._chart_provider_instance.resolve_symbol(pk)
            # noinspection PyBroadException
            try:
                tp = provider_cls(
                    symbol=ns,
                    timeframe=chart_tf,
                    ohlcv_dir=self._chart_ohlcv_dir(),
                    config=config,
                )
                pair_si = tp.update_symbol_info()
            except Exception:  # noqa: BLE001
                return None
            act = (pair_si.basecurrency, pair_si.currency)
            if act != (a, b) and act != (b, a):
                return None
            return ns, pair_si

        for from_cur, to_cur in sorted(needed_pairs):
            # A prior iteration may have already spawned a rate source for
            # the inverse direction of this pair; ``CurrencyRateProvider``
            # inverts rates transparently, so a second feed for the same
            # underlying pair would just duplicate WS subscriptions.
            if (from_cur, to_cur) in existing_pairs:
                continue
            # Try the direct ``from_cur + to_cur`` construction first. If the
            # provider exposes only the inverse pair (e.g. ``EURUSD`` is live
            # but the script requested USD→EUR), fall back to the inverse
            # construction — ``CurrencyRateProvider`` already inverts rates
            # from a reverse-direction source. The fallback is skipped when a
            # ``symbol_map`` already maps the direct Pine key, so user-provided
            # explicit mappings are trusted as-is.
            direct_pinekey = provider_cls.construct_pair_symbol(from_cur, to_cur)
            resolved = _try_pair(from_cur, to_cur)
            if resolved is None and direct_pinekey not in symbol_map:
                resolved = _try_pair(to_cur, from_cur)
            if resolved is None:
                continue
            native_symbol, syminfo = resolved
            auto_sec_id = f"__auto_rate_{from_cur}_{to_cur}__"
            if auto_sec_id in sec_contexts:
                continue
            ps = PluginSymbol(
                provider_name=self._chart_provider_name,
                symbol=native_symbol,
                timeframe=chart_tf,
                config=config,
                time_from=self._time_from,
                syminfo=syminfo,
                is_rate_source=True,
                ohlcv_dir=self._chart_ohlcv_dir(),
            )
            sec_contexts[auto_sec_id] = {
                'symbol': native_symbol,
                'timeframe': chart_tf,
            }
            static_contexts[auto_sec_id] = sec_contexts[auto_sec_id]
            sec_ohlcv_paths[auto_sec_id] = ps
            self._sec_syminfos[auto_sec_id] = syminfo
            existing_pairs.add((from_cur, to_cur))
            existing_pairs.add((to_cur, from_cur))

    def _chart_ohlcv_dir(self) -> 'Path | None':
        """Return the OHLCV data directory of the chart provider, if any.

        Cross-symbol live :class:`PluginSymbol` entries forward this to the
        subprocess so the child provider can locate workdir-side resources
        that live next to the data dir — most notably per-exchange config
        overrides in ``<workdir>/config/plugins/<provider>.toml`` (e.g. the
        ``[binance]`` section of ``ccxt.toml``). Without it, the subprocess
        provider runs with default exchange config while the chart side
        runs with the override, breaking auth and market-type selection
        for the cross-symbol feeds.
        """
        if self._chart_provider_instance is None:
            return None
        ohlcv_path = getattr(self._chart_provider_instance, 'ohlcv_path', None)
        if ohlcv_path is None:
            return None
        return Path(ohlcv_path).parent

    @staticmethod
    def _ensure_ohlcv_ext(path: str | Path) -> str:
        """Add the ``.ohlcv`` extension if not already present."""
        p = Path(path)
        if p.name.endswith('.ohlcv'):
            return str(path)
        ohlcv_path = with_data_extension(p, '.ohlcv')
        if ohlcv_path.exists():
            return str(ohlcv_path)
        return str(path)

    @critical_section
    def _write_live_strategy_stats(self, position):
        """Rewrite strategy stats file with current state (live mode, after each bar).

        A stop signal waits for the end of the write: the end of the run writes the
        file once more, and a writer interrupted halfway would refuse it.
        """
        if self.strat_writer is None:
            return
        from .strategy_stats import calculate_strategy_statistics, write_strategy_statistics_csv
        # noinspection PyBroadException
        try:
            self.strat_writer.open()
            stats = calculate_strategy_statistics(
                position, self.script.initial_capital,
                self.first_price, self.last_price,
                risk_free_rate=self.script.risk_free_rate,
            )
            write_strategy_statistics_csv(stats, self.strat_writer)
            self.strat_writer.close()
        except Exception:
            # noinspection PyBroadException
            try:
                self.strat_writer.close()
            except Exception:
                pass

    def run(self, on_progress: Callable[[datetime], None] | None = None,
            on_tick: Callable[[OHLCV], None] | None = None):
        """
        Run the script on the data

        :param on_progress: Callback to call on every iteration
        :param on_tick: Optional callback invoked on every live OHLCV update
                        (intra-bar tick + closed bar). Receives the OHLCV
                        candle. Only fires in live mode, after the historical
                        phase has transitioned. Used by the CLI to render
                        bid/ask in the progress spinner.
        :raises AssertionError: If the 'main' function does not return a dictionary
        """
        results = self._results(on_progress, on_tick)
        try:
            for _ in results:
                pass
        except KeyboardInterrupt as stop:
            # A stop that lands here, between two bars, must still reach the
            # runner's own stop handling before its teardown
            results.throw(stop)
            raise

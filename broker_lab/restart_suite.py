"""Opt-in restart scenarios: real ``pyne run`` processes over a venue that outlives them.

Each scenario opens a position with one bot process, ends that process in one of
several ways, lets the venue act while no bot runs, and starts the bot again.
Whatever happened, the trades the bot stored must say what the venue executed.

Run them with ``--jobs``: a scenario takes about ten seconds, most of them spent
waiting for one-second bars.
"""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pynecore.testing.broker_lab import (
    FileVenue,
    ReferenceVenueProfile,
    Scenario,
    Step,
    pairwise_cases,
    temporary_entry_point,
)

_FIXTURES = Path(__file__).with_name("fixtures")
#: Seconds one bot process may take before the scenario gives up on it.
_PROCESS_TIMEOUT = 40.0
#: Bars the restarted bot runs on after it settled, for anything it does late.
_QUIET_BARS = 3
#: Bars a process may take to settle.
_PATIENCE_BARS = 12
_EPS = 1e-9

_HEADER = '''"""
@pyne
"""
from pynecore.lib import barstate, close, log, script, strategy

STOP = {stop}
NEAR = {near}
FAR = {far}


@script.strategy("Restart lab {name}", pyramiding=2)
def main():
    if not (barstate.isrealtime and barstate.isconfirmed):
        return
    log.info(f"LAB size={{strategy.position_size}}")
'''

#: Bot type -> the size it holds when it is complete, and its trading rules. Every
#: rule reads only the position, so a restarted bot goes on where the last stopped.
#: ``once`` places its exit together with the entry and never again, as a script does
#: that calls ``strategy.exit`` on its signal bar. ``carried`` is the same script on a
#: venue whose market entries carry the stop.
_BOTS: dict[str, tuple[float, str]] = {
    "bracket": (2.0, '''
    if strategy.position_size == 0.0:
        strategy.entry("L", strategy.{side}, qty=2.0)
    else:
        price = strategy.position_avg_price
        strategy.exit("X", from_entry="L", stop=price + STOP, limit=price + FAR)
'''),
    "once": (2.0, '''
    if strategy.position_size == 0.0:
        strategy.entry("L", strategy.{side}, qty=2.0)
        strategy.exit("X", from_entry="L", stop=close + STOP, limit=close + FAR)
'''),
    "carried": (2.0, '''
    if strategy.position_size == 0.0:
        strategy.entry("L", strategy.{side}, qty=2.0)
        strategy.exit("X", from_entry="L", stop=close + STOP, limit=close + FAR)
'''),
    "partial": (3.0, '''
    if strategy.position_size == 0.0:
        strategy.entry("L", strategy.{side}, qty=3.0)
    else:
        price = strategy.position_avg_price
        strategy.exit("X1", from_entry="L", qty=1.0, stop=price + STOP, limit=price + NEAR)
        strategy.exit("X2", from_entry="L", stop=price + STOP, limit=price + FAR)
'''),
    "pyramid": (3.0, '''
    first = False
    second = False
    for i in range(strategy.opentrades):
        price = strategy.opentrades.entry_price(i)
        if strategy.opentrades.entry_id(i) == "L1":
            first = True
            strategy.exit("X1", from_entry="L1", stop=price + STOP, limit=price + NEAR)
        else:
            second = True
            strategy.exit("X2", from_entry="L2", stop=price + STOP, limit=price + FAR)
    if not first:
        strategy.entry("L1", strategy.{side}, qty=1.0)
    elif not second:
        strategy.entry("L2", strategy.{side}, qty=2.0)
'''),
}

#: How the first process ends. A name the plugin knows is the point at which it
#: kills itself; ``startup_reconcile`` is an ordinary stop, and then a start that
#: fails before the one that must succeed.
_SELF_KILLS = ("entry_sent", "fill_journaled", "take_profit_sent", "exit_sent")
_ENDS = ("sigterm", "sigkill", *_SELF_KILLS, "startup_reconcile")
#: When the restarted bot hears of the downtime: while its startup reconcile runs,
#: or in the live stream.
_DELIVERIES = ("startup", "stream")
#: Whether the venue takes both legs of an exit in one write, or each in its own.
_LEGS = ("together", "apart")
#: What the venue does while no bot runs.
_VENUE_ACTS: dict[str, Callable[[FileVenue], object]] = {
    "nothing": lambda venue: True,
    "stops": lambda venue: venue.trigger("stop"),
    "first_stop": lambda venue: venue.trigger("stop", first=True),
    "half_stop": lambda venue: venue.trigger("stop", first=True, share=0.5),
    "first_target": lambda venue: venue.trigger("limit", first=True),
    "foreign_close": lambda venue: _trade_foreign(venue, 1.0),
    "foreign_reduce": lambda venue: _trade_foreign(venue, 0.5),
}


def _trade_foreign(venue: FileVenue, share: float) -> object:
    position = venue.position
    return venue.trade_foreign("sell" if position > 0.0 else "buy", abs(position) * share, 77.0)


def _possible(case: dict[str, Any]) -> bool:
    """Whether the case can happen, and the bot can answer it.

    A bot killed before it sent its exits leaves nothing for the market to trigger,
    and one killed before it sent the stop leaves only the target. The exit of
    ``once`` is known only to the process that placed it until the first leg is sent.
    The entry of ``carried`` brought its stop, so the market can always reach that.
    """
    if case["bot"] == "carried":
        return ((case["end"] != "take_profit_sent" or case["legs"] == "apart")
                and (case["act"] != "first_target"
                     or case["end"] not in ("entry_sent", "fill_journaled")))
    if case["end"] in ("entry_sent", "fill_journaled"):
        return (case["act"] in ("nothing", "foreign_close", "foreign_reduce")
                and case["bot"] != "once")
    if case["end"] == "take_profit_sent":
        return (case["act"] in ("nothing", "first_target", "foreign_close", "foreign_reduce")
                and case["legs"] == "apart")
    return True


class _Bot:
    """One ``pyne run`` process, read line by line."""

    def __init__(self, root: Path, metadata: Path, venue: FileVenue, delivery: str,
                 legs: str, attach: bool, die_at: str = "") -> None:
        self.output: list[str] = []
        inherited = os.environ.get("PYTHONPATH", "")
        self._process = subprocess.Popen(
            [str(Path(sys.executable).with_name("pyne")), "run", str(root / "bot.py"),
             "restart-lab:LABUSD@1S", "--from", "-1", "--broker", "--shutdown-timeout", "0.1",
             "--no-log-ohlcv"],
            cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=os.environ | {
                "PYTHONPATH": os.pathsep.join(
                    part for part in (str(metadata), str(_FIXTURES), inherited) if part),
                "PYNE_LAB_VENUE": str(venue.path), "PYNE_LAB_DIE_AT": die_at,
                "PYNE_LAB_DELIVERY": delivery, "PYNE_LAB_LEGS": legs,
                "PYNE_LAB_ATTACH": str(int(attach)),
                "PYNE_NO_COLOR_LOG": "1", "PYTHONFAULTHANDLER": "1", "PYTHONUNBUFFERED": "1"})
        self._timer = threading.Timer(_PROCESS_TIMEOUT, self._process.kill)
        self._timer.daemon = True
        self._timer.start()

    def run_until(self, settled: Callable[[float], bool], *, bars: int = 1) -> bool:
        """Read on until ``settled`` said yes to the book's size on ``bars`` bars in a row.

        :return: ``False`` when the process ended first, or never settled.
        """
        assert self._process.stdout is not None
        seen = run = 0
        for line in self._process.stdout:
            self.output.append(line)
            _before, marker, size = line.partition("LAB size=")
            if marker:
                run += 1
                seen = seen + 1 if settled(float(size)) else 0
                if seen >= bars:
                    return True
                if run >= _PATIENCE_BARS:
                    return False
        return False

    def end(self, signum: signal.Signals | None = None) -> int:
        """Stop the process, or wait for its own end, and return its exit status."""
        if signum is not None:
            self._process.send_signal(signum)
        rest, _ = self._process.communicate()
        self._timer.cancel()
        self.output += rest.splitlines(keepends=True)
        return self._process.returncode

    @property
    def text(self) -> str:
        """Everything the process printed so far."""
        return "".join(self.output)


def _booked(store: Path) -> tuple[list[dict], float]:
    """The run's stored trades and the size of the open ones."""
    connection = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    try:
        state = json.loads(connection.execute("SELECT payload FROM strategy_state").fetchone()[0])
        closed = [json.loads(row[0]) for row in
                  connection.execute("SELECT payload FROM strategy_closed_trades")]
    finally:
        connection.close()
    held = [*state.get("open_trades", []), *state.get("held_trades", [])]
    return closed + held, sum(float(trade["size"]) for trade in held)


def _differences(venue: FileVenue, store: Path) -> list[str]:
    """Where the stored trades do not say what the venue executed."""
    trades, size = _booked(store)
    amounts: dict[tuple[str, float], list[float]] = defaultdict(lambda: [0.0, 0.0])
    fees = 0.0
    for execution in venue.executions():
        amounts[execution.side, round(execution.price, 6)][0] += execution.qty
        fees += execution.fee
    booked_fees = 0.0
    for trade in trades:
        long = float(trade["size"]) > 0.0
        booked_fees += float(trade["commission"])
        for at, buys in (("entry", long), ("exit", not long)):
            if at == "entry" or int(trade.get("exit_time") or -1) > 0:
                key = "buy" if buys else "sell", round(float(trade[f"{at}_price"]), 6)
                amounts[key][1] += abs(float(trade["size"]))
    found = [f"{side} at {price:g}: the venue executed {executed:g}, the trades hold {held:g}"
             for (side, price), (executed, held) in sorted(amounts.items())
             if abs(executed - held) > _EPS]
    if abs(size - venue.position) > _EPS:
        found.append(f"the venue holds {venue.position:g}, the open trades {size:g}")
    if abs(fees - booked_fees) > 1e-6:
        found.append(f"the venue charged {fees:g}, the trades hold {booked_fees:g} in fees")
    return found


class RestartProfile(ReferenceVenueProfile):
    """Run one restart case over real processes."""

    def handle_step(self, runner: Any, step: Step) -> bool:
        if step.kind != "pyne_run_restart":
            return super().handle_step(runner, step)
        with (
            temporary_entry_point(group="pyne.plugin", name="restart-lab",
                                  target="restart_plugin:RestartLabPlugin") as metadata,
            TemporaryDirectory(prefix="pyne-broker-lab-restart-") as temp,
        ):
            _restart(Path(temp), metadata, **step.values)
        return True


def _write_bot(root: Path, bot: str, side: str) -> float:
    """Write the script and its working directory; return the size it builds up."""
    size, rules = _BOTS[bot]
    sign = 1.0 if side == "long" else -1.0
    (root / "workdir").mkdir()
    (root / "bot.py").write_text(
        _HEADER.format(name=bot, stop=-10.0 * sign, near=5.0 * sign, far=10.0 * sign)
        + rules.format(side=side), encoding="utf-8")
    return size * sign


def _restart(root: Path, metadata: Path, *, bot: str, side: str, end: str, act: str,
             delivery: str, legs: str) -> None:
    size = _write_bot(root, bot, side)
    venue = FileVenue(root / "venue.json")
    venue.fee_per_unit = 0.25
    start = partial(_Bot, root, metadata, venue, delivery, legs, bot == "carried")
    bots: list[_Bot] = []

    def fail(problem: str) -> None:
        log = "\n".join(f"--- process {n}\n{each.text}" for n, each in enumerate(bots, 1))
        raise AssertionError(f"{problem}\nvenue: {venue.path.read_text()}\n{log}")

    def protected(book: float) -> bool:
        return book == venue.position != 0.0 and venue.unprotected() == 0.0

    first = start(end if end in _SELF_KILLS else "")
    bots.append(first)
    if end in _SELF_KILLS:
        first.run_until(lambda _book: False)
        status, expected = first.end(), -signal.SIGKILL
    else:
        if not first.run_until(lambda book: book == size and protected(book)):
            first.end(signal.SIGTERM)
            fail("the first process never held its protected position")
        stop = signal.SIGKILL if end == "sigkill" else signal.SIGTERM
        status, expected = first.end(stop), -signal.SIGKILL if end == "sigkill" else 0
    if status != expected:
        fail(f"the first process ended with {status}, not {expected}")

    if not _VENUE_ACTS[act](venue):
        fail(f"the venue had nothing to do for {act!r}")
    if end == "startup_reconcile":
        failing = start(end)
        bots.append(failing)
        failing.run_until(lambda _book: False)
        status = failing.end()
        if status != 1 or "the startup reconcile fails" not in failing.text:
            fail(f"the failing start ended with {status}")

    after_act = len(venue.orders())
    foreign = act.startswith("foreign")
    last = start()
    bots.append(last)
    settled = last.run_until((lambda book: book == venue.position) if foreign else protected,
                             bars=1 + _QUIET_BARS)
    status = last.end(signal.SIGTERM)
    if not settled:
        fail("the restarted bot never settled")
    if status != 0:
        fail(f"the restarted bot ended with {status}")
    if "Traceback" in last.text or "Fatal Python error" in last.text:
        fail("the restarted bot logged a crash")
    if foreign and len(venue.orders()) != after_act:
        fail("the bot sent orders after somebody else traded its position")
    if foreign and "QUARANTINE" not in last.text.upper():
        fail("the bot did not report the foreign trade")
    if differences := _differences(venue, root / "workdir" / "output" / "logs" / "broker.sqlite"):
        fail("; ".join(differences))


def build_suite(*, mode: str, seed: int) -> tuple[Scenario, ...]:
    """Every pair of the axes in ``smoke`` mode, every combination in ``extended``."""
    axes = {"end": _ENDS, "act": tuple(_VENUE_ACTS), "bot": tuple(_BOTS),
            "side": ("long", "short"), "delivery": _DELIVERIES, "legs": _LEGS}
    cases = pairwise_cases(axes, seed=seed, possible=_possible, exhaustive=mode == "extended")
    return tuple(
        Scenario(name="restart-" + "-".join(case[axis] for axis in axes),
                 profile_factory=RestartProfile, seed=seed,
                 steps=(Step("pyne_run_restart", values=case),))
        for case in cases)

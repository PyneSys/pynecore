"""Tests for cross-broker runtime defaults loaded from ``brokers.toml``."""

from pathlib import Path

import pytest

from pynecore.core.broker.defaults import (
    VALID_INVENTORY_CONFLICT_POLICIES,
    VALID_UNEXPECTED_CANCEL_POLICIES,
    load_broker_defaults,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.config import _ensured


@pytest.fixture(autouse=True)
def _clear_ensured_cache():
    """Drop the cached config instances between tests so each call hits disk."""
    yield
    _ensured.clear()


def __test_missing_file_returns_safe_defaults__(tmp_path: Path) -> None:
    """Missing ``brokers.toml`` auto-creates the file and returns safe defaults.

    First-run smoke: no ``brokers.toml`` exists → file auto-created,
    safe defaults returned (graceful stop). This is the most common
    production path — users get a working broker without writing any
    TOML by hand."""
    defaults = load_broker_defaults(tmp_path)
    assert defaults.on_unexpected_cancel == 'stop'
    assert defaults.on_inventory_conflict == 'quarantine'
    assert (tmp_path / 'brokers.toml').exists()


def __test_user_override_is_loaded__(tmp_path: Path) -> None:
    """A user-edited ``on_unexpected_cancel = "ignore"`` line is loaded unchanged.

    A user-edited ``on_unexpected_cancel = "ignore"`` line must round-
    trip through the self-healing TOML loader unchanged."""
    (tmp_path / 'brokers.toml').write_text(
        'on_unexpected_cancel = "ignore"\n',
        encoding='utf-8',
    )
    defaults = load_broker_defaults(tmp_path)
    assert defaults.on_unexpected_cancel == 'ignore'


def __test_invalid_policy_raises_value_error__(tmp_path: Path) -> None:
    """An invalid policy value fails closed at load time with a ``ValueError``.

    Typos in the policy value must fail closed at startup rather than
    surface at the first reconcile cycle — the misconfiguration would
    otherwise silently fall through to the ``stop`` branch via the
    ``policy not in {…}`` checks in :mod:`reconcile`, which is harder
    to diagnose than an explicit load-time error."""
    (tmp_path / 'brokers.toml').write_text(
        'on_unexpected_cancel = "abort"\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError) as excinfo:
        load_broker_defaults(tmp_path)
    msg = str(excinfo.value)
    assert 'on_unexpected_cancel' in msg
    assert "'abort'" in msg


def __test_valid_policy_set_contents__() -> None:
    """``VALID_UNEXPECTED_CANCEL_POLICIES`` holds exactly the three expected policies.

    Guard against accidental drift between the validator's allow-set
    and the policy branches implemented in
    :meth:`DisappearanceTracker._apply_policy`."""
    assert VALID_UNEXPECTED_CANCEL_POLICIES == frozenset({
        'stop', 're_place', 'ignore',
    })


def __test_inventory_conflict_policy_loaded_and_validated__(tmp_path: Path) -> None:
    """``on_inventory_conflict`` round-trips and fails closed on typos.

    The set is deliberately narrower than ``on_unexpected_cancel`` —
    an attribution conflict has no safe ``re_place``/``ignore`` analogue,
    so those values must be rejected here even though the other knob
    accepts similar spellings. No policy ends the process, so ``halt`` is
    rejected too."""
    assert VALID_INVENTORY_CONFLICT_POLICIES == frozenset({
        'quarantine',
    })
    (tmp_path / 'brokers.toml').write_text(
        'on_inventory_conflict = "quarantine"\n',
        encoding='utf-8',
    )
    defaults = load_broker_defaults(tmp_path)
    assert defaults.on_inventory_conflict == 'quarantine'

    _ensured.clear()
    (tmp_path / 'brokers.toml').write_text(
        'on_inventory_conflict = "halt"\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError):
        load_broker_defaults(tmp_path)

    _ensured.clear()
    (tmp_path / 'brokers.toml').write_text(
        'on_inventory_conflict = "ignore"\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError) as excinfo:
        load_broker_defaults(tmp_path)
    msg = str(excinfo.value)
    assert 'on_inventory_conflict' in msg
    assert "'ignore'" in msg


def __test_retention_days_is_read_from_brokers_toml_and_validated__(tmp_path: Path) -> None:
    """``retention_days`` defaults to 180, is read from ``brokers.toml`` and must be positive."""
    config = tmp_path / "config"
    config.mkdir()
    assert load_broker_defaults(config).retention_days == 180
    other = tmp_path / "config2"
    other.mkdir()
    (other / "brokers.toml").write_text("retention_days = 30\n")
    assert load_broker_defaults(other).retention_days == 30
    bad = tmp_path / "config3"
    bad.mkdir()
    (bad / "brokers.toml").write_text("retention_days = 0\n")
    with pytest.raises(ValueError, match="retention_days"):
        load_broker_defaults(bad)
    with pytest.raises(ValueError, match="retention_days"):
        BrokerStore(tmp_path / "x.sqlite", plugin_name="testbroker", retention_days=0)

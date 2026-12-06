"""
Tests for LiveProviderPlugin and OHLCV is_closed field.
"""
import pytest

from pynecore.core.plugin import Plugin, ProviderPlugin, LiveProviderPlugin
from pynecore.types.ohlcv import OHLCV


def __test_live_provider_inherits_from_provider__():
    """LiveProviderPlugin is a subclass of ProviderPlugin"""
    assert issubclass(LiveProviderPlugin, ProviderPlugin)
    assert issubclass(LiveProviderPlugin, Plugin)


def __test_live_provider_cannot_be_instantiated__():
    """LiveProviderPlugin cannot be instantiated directly"""
    with pytest.raises(TypeError, match="abstract"):
        # noinspection PyAbstractClass
        LiveProviderPlugin()


def __test_ohlcv_is_closed_field__():
    """OHLCV has is_closed field with default True"""
    fields = dict(timestamp=1000, open=100.0, high=105.0, low=95.0, close=102.0, volume=1000.0)
    assert OHLCV(**fields).is_closed is True
    assert OHLCV(**fields, is_closed=False).is_closed is False

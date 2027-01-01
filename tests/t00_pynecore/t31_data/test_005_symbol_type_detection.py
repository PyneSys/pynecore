"""
@pyne

Symbol type detection of the data converter
"""
import pytest

from pynecore.core.data_converter import DataConverter


def main():
    """
    Dummy main function to be a valid Pyne script
    """
    pass


def __test_detect_symbol_type_forex__():
    """Test forex pair detection"""
    dc = DataConverter()
    
    # Standard forex pairs
    symbol_type, currency, base = dc.guess_symbol_type("EURUSD")
    assert symbol_type == "forex"
    assert currency == "USD"
    assert base == "EUR"
    
    symbol_type, currency, base = dc.guess_symbol_type("EUR/USD")
    assert symbol_type == "forex"
    assert currency == "USD"
    assert base == "EUR"
    
    symbol_type, currency, base = dc.guess_symbol_type("GBPUSD")
    assert symbol_type == "forex"
    assert currency == "USD"
    assert base == "GBP"
    
    symbol_type, currency, base = dc.guess_symbol_type("USDJPY")
    assert symbol_type == "forex"
    assert currency == "JPY"
    assert base == "USD"
    
    # Less common forex pairs
    symbol_type, currency, base = dc.guess_symbol_type("NZDJPY")
    assert symbol_type == "forex"
    assert currency == "JPY"
    assert base == "NZD"
    
    symbol_type, currency, base = dc.guess_symbol_type("EURCHF")
    assert symbol_type == "forex"
    assert currency == "CHF"
    assert base == "EUR"


def __test_detect_symbol_type_crypto__():
    """Test crypto pair detection"""
    dc = DataConverter()
    
    # Common crypto pairs
    symbol_type, currency, base = dc.guess_symbol_type("BTC/USDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"
    
    symbol_type, currency, base = dc.guess_symbol_type("BTCUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"
    
    symbol_type, currency, base = dc.guess_symbol_type("ETH/USD")
    assert symbol_type == "crypto"
    assert currency == "USD"
    assert base == "ETH"
    
    symbol_type, currency, base = dc.guess_symbol_type("ETHUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "ETH"
    
    # Other crypto coins
    symbol_type, currency, base = dc.guess_symbol_type("ADAUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "ADA"
    
    symbol_type, currency, base = dc.guess_symbol_type("DOGEUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "DOGE"
    
    symbol_type, currency, base = dc.guess_symbol_type("SOL/USDC")
    assert symbol_type == "crypto"
    assert currency == "USDC"
    assert base == "SOL"


@pytest.mark.parametrize("symbol, base, currency", [
    # A stablecoin quote marks any base as crypto, a fiat one included
    ("XRPUSDT", "XRP", "USDT"),
    ("ZZZZUSDT", "ZZZZ", "USDT"),
    ("1000PEPEUSDC", "1000PEPE", "USDC"),
    ("EURUSDT", "EUR", "USDT"),
    ("USDCUSDT", "USDC", "USDT"),
    # The quote is at the end, whether or not the base is a known coin
    ("ETHBTC", "ETH", "BTC"),
    ("SOLETH", "SOL", "ETH"),
    ("XNOBTC", "XNO", "BTC"),
    ("ZZZZBTC", "ZZZZ", "BTC"),
    ("CAKEBNB", "CAKE", "BNB"),
    # The known coin decides between USD and the stablecoins that end in USD
    ("BNBUSD", "BNB", "USD"),
    ("DOTUSD", "DOT", "USD"),
    ("BNBBUSD", "BNB", "BUSD"),
    ("BTCFDUSD", "BTC", "FDUSD"),
    ("XRPUSD", "XRP", "USD"),
    ("XRPEUR", "XRP", "EUR"),
    # A crypto exchange in front makes an unknown base a coin
    ("KRAKEN:ZZZZUSD", "ZZZZ", "USD"),
    ("ZZZ/USD", "ZZZ", "USD"),
    ("EUR/BTC", "EUR", "BTC"),
    # A contract suffix is not part of the base
    ("BTCUSDTPERP", "BTC", "USDT"),
    ("BTCUSDT240628", "BTC", "USDT"),
])
def __test_detect_symbol_type_crypto_pair_split__(symbol, base, currency):
    """A crypto pair is split into base and quote by its ending."""
    assert DataConverter.guess_symbol_type(symbol) == ("crypto", currency, base)


@pytest.mark.parametrize("symbol", [
    "GBTC", "IBTC", "METH", "ETHE", "BTCS", "UNIT", "SUI", "COMP", "ZZZZUSD",
])
def __test_detect_symbol_type_ticker_resembling_crypto__(symbol):
    """A ticker that only contains or shares a coin's name is not a crypto pair."""
    assert DataConverter.guess_symbol_type(symbol) == ("other", "USD", None)


@pytest.mark.parametrize("symbol, base, currency", [
    ("KRAKEN:EURUSD", "EUR", "USD"),
    ("USD/HUF", "USD", "HUF"),
    ("XAU/USD", "XAU", "USD"),
])
def __test_detect_symbol_type_forex_next_to_crypto_rules__(symbol, base, currency):
    """Currencies and metals stay forex on a crypto exchange and in slash notation."""
    assert DataConverter.guess_symbol_type(symbol) == ("forex", currency, base)


def __test_detect_symbol_type_other__():
    """Test that unknown symbols default to 'other' type"""
    dc = DataConverter()
    
    # Stock-like symbols should be 'other' now
    symbol_type, currency, base = dc.guess_symbol_type("AAPL")
    assert symbol_type == "other"
    assert currency == "USD"
    assert base is None
    
    symbol_type, currency, base = dc.guess_symbol_type("MSFT")
    assert symbol_type == "other"
    assert currency == "USD"
    assert base is None
    
    # Unknown patterns
    symbol_type, currency, base = dc.guess_symbol_type("UNKNOWN")
    assert symbol_type == "other"
    assert currency == "USD"
    assert base is None
    
    symbol_type, currency, base = dc.guess_symbol_type("ABC123")
    assert symbol_type == "other"
    assert currency == "USD"
    assert base is None
    
    # Too short
    symbol_type, currency, base = dc.guess_symbol_type("XY")
    assert symbol_type == "other"
    assert currency == "USD"
    assert base is None


def __test_detect_symbol_type_edge_cases__():
    """Test edge cases"""
    dc = DataConverter()
    
    # Ambiguous 6-letter that could be forex or other
    symbol_type, currency, base = dc.guess_symbol_type("ABCDEF")
    assert symbol_type == "other"  # Not recognized forex pair
    assert currency == "USD"
    assert base is None
    
    # Crypto with USD (not USDT)
    symbol_type, currency, base = dc.guess_symbol_type("BTCUSD")
    assert symbol_type == "crypto"
    assert currency == "USD"
    assert base == "BTC"
    
    # Test with uppercase (method expects uppercase input)
    symbol_type, currency, base = dc.guess_symbol_type("BTCUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"
    
    # With underscores (cleaned internally)
    symbol_type, currency, base = dc.guess_symbol_type("EUR_USD")
    assert symbol_type == "forex"
    assert currency == "USD"
    assert base == "EUR"


def __test_detect_symbol_type_forex_with_slash__():
    """Test forex pairs with explicit slash notation"""
    dc = DataConverter()
    
    # These should be detected as forex because both parts are 3-letter currency codes
    symbol_type, currency, base = dc.guess_symbol_type("EUR/USD")
    assert symbol_type == "forex"
    assert currency == "USD"
    assert base == "EUR"
    
    symbol_type, currency, base = dc.guess_symbol_type("GBP/JPY")
    assert symbol_type == "forex"
    assert currency == "JPY"
    assert base == "GBP"
    
    symbol_type, currency, base = dc.guess_symbol_type("AUD/CAD")
    assert symbol_type == "forex"
    assert currency == "CAD"
    assert base == "AUD"


def __test_detect_symbol_type_provider_prefix_and_suffix__():
    """Provider prefixes and TV ticker suffixes must not leak into base_currency.

    PyneCore downstream code (e.g. `_size_round_factor` selection in
    `core/script_runner.py`) expects an exact-match basecurrency like "BTC".
    A leaked prefix ("BINANCEBTC") or suffix ("BTC.P") silently degrades the
    qty rounding precision and shows up as cumulative `percent_of_equity`
    sizing drift versus TradingView.
    """
    dc = DataConverter()

    # Perpetual suffix on a crypto pair
    symbol_type, currency, base = dc.guess_symbol_type("BTCUSDT.P")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"

    # Continuous-futures suffix
    symbol_type, currency, base = dc.guess_symbol_type("ETHUSDT.F")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "ETH"

    # Provider prefix only
    symbol_type, currency, base = dc.guess_symbol_type("BINANCE:BTCUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"

    # Provider prefix + perpetual suffix (full TV-style ticker string)
    symbol_type, currency, base = dc.guess_symbol_type("BINANCE:BTCUSDT.P")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"

    # Forex with provider prefix
    symbol_type, currency, base = dc.guess_symbol_type("CAPITALCOM:EURUSD")
    assert symbol_type == "forex"
    assert currency == "USD"
    assert base == "EUR"


def __test_detect_symbol_type_special_cases__():
    """Test special handling cases"""
    dc = DataConverter()
    
    # BTCUSD vs BTCUSDT - both should be crypto
    symbol_type, currency, base = dc.guess_symbol_type("BTCUSD")
    assert symbol_type == "crypto"
    assert currency == "USD"
    assert base == "BTC"
    
    symbol_type, currency, base = dc.guess_symbol_type("BTCUSDT")
    assert symbol_type == "crypto"
    assert currency == "USDT"
    assert base == "BTC"
    
    # 6-letter code that happens to have a crypto symbol in it
    # but isn't a standard pair
    symbol_type, currency, base = dc.guess_symbol_type("BTCXYZ")
    assert symbol_type == "crypto"  # BTC is detected
    # Currency extraction might vary
    
    # Forex currencies in non-standard order (still detected as forex)
    symbol_type, currency, base = dc.guess_symbol_type("JPYEUR")
    assert symbol_type == "forex"  # Both JPY and EUR are forex currencies
    assert currency == "EUR"
    assert base == "JPY"

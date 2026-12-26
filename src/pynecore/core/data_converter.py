"""
Automatic data file to OHLCV conversion functionality.

This module provides automatic detection and conversion of CSV, TXT, and JSON files
to OHLCV format when needed, eliminating the manual step of running pyne data convert.
"""
import csv
import json
from datetime import time
from enum import Enum
from pathlib import Path
from typing import Literal

from pynecore.errorcodes import MissingFileError
from pynecore.core._file_io import replace_file
from pynecore.core.errors import PyneError
from pynecore.core.data_path import with_data_extension
from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter
from pynecore.lib.timeframe import _in_seconds
from pynecore.core.ohlcv_importers import (
    infer_csv_period,
    infer_json_period,
    infer_txt_period,
    load_from_csv,
    load_from_json,
    load_from_txt,
)
from pynecore.utils.file_utils import copy_mtime, is_updated

from .syminfo import SymInfo, SymInfoInterval, SymInfoSession, default_mincontract


class DataFormatError(Exception):
    """Raised when file format cannot be detected or is unsupported."""
    pass


class ConversionError(Exception):
    """Raised when conversion fails."""
    pass


def _same_period(left: str, right: str) -> bool:
    """
    Compare two TradingView timeframes by meaning rather than by spelling.

    ``D`` and ``1D`` (or ``60`` written either way) denote the same timeframe, so a
    hand-written TOML must not be reported as conflicting with the inferred period.

    :param left: First timeframe string.
    :param right: Second timeframe string.
    :return: True if both denote the same timeframe.
    """
    if left == right:
        return True
    try:
        return _in_seconds(left) == _in_seconds(right)
    except (AssertionError, ValueError):
        return False


def _publish_conversion(
        temp_ohlcv_path: Path,
        temp_extra_path: Path,
        ohlcv_path: Path,
        extra_csv_path: Path,
) -> None:
    """
    Move a finished conversion over the previous one, restoring it if a move fails.

    The binary and its extra-field sidecar must be published together: the reader
    demands exactly one sidecar row per record, so a fresh binary left next to the
    previous sidecar (or the other way round) makes the whole dataset unreadable.
    Both destinations are vacated before anything is published, and every move —
    the vacating renames included — is covered by the same rollback. Renaming an
    existing file aside is exactly what fails when it is still held open by another
    process, so the second one can fail after the first has already been moved; that
    failure must put the first one back rather than leave the previous dataset
    reachable only under its internal ``.replaced`` name.

    :param temp_ohlcv_path: Freshly converted binary file.
    :param temp_extra_path: Freshly converted sidecar, which need not exist.
    :param ohlcv_path: Destination of the binary file.
    :param extra_csv_path: Destination of the sidecar.
    """
    saved: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for destination in (ohlcv_path, extra_csv_path):
            if destination.exists():
                saved_path = destination.with_name(destination.name + ".replaced")
                replace_file(destination, saved_path)
                saved.append((saved_path, destination))
        replace_file(temp_ohlcv_path, ohlcv_path)
        published.append(ohlcv_path)
        if temp_extra_path.exists():
            replace_file(temp_extra_path, extra_csv_path)
            published.append(extra_csv_path)
    except OSError:
        # Only what this call actually published is removed. Blindly clearing both
        # destinations would delete an original that the backup loop never got to
        # move aside.
        for destination in published:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
        for saved_path, destination in saved:
            try:
                replace_file(saved_path, destination)
            except OSError:
                pass
        raise
    for saved_path, _ in saved:
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            pass


class SupportedFormats(Enum):
    """Supported data file formats."""
    CSV = 'csv'
    TXT = 'txt'
    JSON = 'json'


class DataConverter:
    """
    Main class for automatic data file conversion.

    Provides both CLI and programmatic interfaces for converting
    CSV, TXT, and JSON files to OHLCV format automatically.
    """

    @staticmethod
    def is_conversion_required(source_path: Path, ohlcv_path: Path | None = None) -> bool:
        """
        Check if conversion is required based on file freshness.

        :param source_path: Path to the source file
        :param ohlcv_path: Path to the OHLCV file (auto-generated if None)
        :return: True if conversion is needed
        """
        path = ohlcv_path if ohlcv_path is not None else with_data_extension(source_path, '.ohlcv')

        # If OHLCV file doesn't exist, conversion is needed
        if not path.exists():
            return True

        # Use existing file utility to check if source is newer
        return is_updated(source_path, path)

    def convert_to_ohlcv(
            self,
            file_path: Path,
            *,
            force: bool = False,
            provider: str | None = None,
            symbol: str | None = None,
            timezone: str = "UTC"
    ) -> None:
        """
        Convert multiple file formats to OHLCV format.

        :param file_path: Path to the data file
        :param force: Force conversion even if OHLCV file is up-to-date
        :param provider: Data provider name for OHLCV file naming
        :param symbol: Symbol for OHLCV file naming
        :param timezone: Timezone for timestamp conversion
        :raises MissingFileError: If source file doesn't exist
        :raises DataFormatError: If file format is unsupported
        :raises ConversionError: If conversion fails
        :raises PyneError: If the source data is invalid (its coded error)
        """
        if not file_path.exists():
            raise MissingFileError(path=str(file_path))

        # Detect file format
        detected_format = self.detect_format(file_path)

        # If it's already OHLCV, no conversion needed
        if detected_format == 'ohlcv':
            raise ConversionError(f"Source file is already in OHLCV format: {file_path}")

        # Check if format is supported
        if detected_format not in {f.value for f in SupportedFormats}:
            raise DataFormatError(f"Unsupported file format '{detected_format}' for file: {file_path}")

        # Determine OHLCV output path
        ohlcv_path = with_data_extension(file_path, '.ohlcv')

        # Check if conversion is needed
        if not force and not self.is_conversion_required(file_path, ohlcv_path):
            return

        # Auto-detect symbol and provider from filename if not provided
        if symbol is None or provider is None:
            detected_symbol, detected_provider = self.guess_symbol_from_filename(file_path)
            if symbol is None:
                symbol = detected_symbol
            if provider is None and detected_provider is not None:
                provider = detected_provider

        # Fallback: peek inside CSV content (Databento puts the symbol in a column)
        if (symbol is None or provider is None) and detected_format == 'csv':
            content_symbol, content_provider = self.guess_symbol_from_csv_content(file_path)
            if symbol is None and content_symbol:
                symbol = content_symbol
            if provider is None and content_provider:
                provider = content_provider

        # Use default provider if not specified
        if provider is None:
            provider = "CUSTOM"

        analyzed_tick_size = None
        analyzed_price_scale = None
        analyzed_min_move = None
        detected_timeframe: str

        # Existing TOML values remain user-owned except for period, which must match
        # the period declared by the newly generated binary file.
        toml_path = with_data_extension(file_path, '.toml')
        extra_csv_path = with_data_extension(file_path, '.extra.csv')
        # The conversion is built next to the destination and moved into place only
        # once it is complete. Writing straight to the destination would empty the
        # previously converted file the moment the writer opens it, so a malformed
        # source row or an I/O error halfway through would destroy the last usable
        # output. The temporary names share the destination's stem so the writer
        # derives its own sidecar next to them, not over the real one.
        temp_ohlcv_path = ohlcv_path.with_name(f"{ohlcv_path.stem}.converting{ohlcv_path.suffix}")
        temp_extra_path = temp_ohlcv_path.with_suffix('.extra.csv')
        skip_toml_generation = False
        existing_period: str | None = None
        writer_minmove: int | None = None
        writer_pricescale: int | None = None

        if toml_path.exists():
            # An unreadable TOML stops the conversion: converting without it would read
            # the data in the wrong timezone and tick grid, and would overwrite the
            # user's symbol metadata with inferred defaults.
            try:
                existing_syminfo = SymInfo.load_toml(toml_path)
            except (ValueError, KeyError, TypeError, OSError) as e:
                raise ConversionError(
                    f"Cannot load symbol info {toml_path}: {e}. Fix or delete the file, "
                    f"then convert again."
                ) from e
            timezone = existing_syminfo.timezone
            existing_period = existing_syminfo.period
            writer_minmove = existing_syminfo.minmove
            writer_pricescale = existing_syminfo.pricescale
            skip_toml_generation = True
        elif timezone == "UTC" and detected_format == 'csv':
            detected_tz = self._detect_timezone_from_csv(file_path)
            if detected_tz:
                timezone = detected_tz

        try:
            if detected_format == 'csv':
                detected_timeframe = infer_csv_period(file_path, tz=timezone)
            elif detected_format == 'json':
                detected_timeframe = infer_json_period(file_path, tz=timezone)
            elif detected_format == 'txt':
                detected_timeframe = infer_txt_period(file_path, tz=timezone)
            else:
                raise ConversionError(f"Unsupported format for conversion: {detected_format}")

            if existing_period is not None:
                toml_period: str = existing_period
                if not _same_period(toml_period, detected_timeframe):
                    raise ConversionError(
                        f"TOML period '{toml_period}' does not match source period "
                        f"'{detected_timeframe}'"
                    )

            with OHLCVWriter(
                temp_ohlcv_path,
                detected_timeframe,
                minmove=writer_minmove,
                pricescale=writer_pricescale,
                truncate=True,
                timezone=timezone,
            ) as ohlcv_writer, ohlcv_writer.batched():
                if detected_format == 'csv':
                    load_from_csv(
                        ohlcv_writer,
                        file_path,
                        tz=timezone,
                        extra_csv_path=temp_extra_path,
                    )
                elif detected_format == 'json':
                    load_from_json(ohlcv_writer, file_path, tz=timezone)
                else:
                    load_from_txt(
                        ohlcv_writer,
                        file_path,
                        tz=timezone,
                        extra_csv_path=temp_extra_path,
                    )

                analyzed_tick_size = ohlcv_writer.analyzed_tick_size
                analyzed_price_scale = ohlcv_writer.analyzed_price_scale
                analyzed_min_move = ohlcv_writer.analyzed_min_move

                # Without a syminfo TOML the converted file would carry no tick
                # grid at all; the analyzed grid still enables read-time
                # snapping, whose tolerance guard makes a misdetected grid
                # harmless.
                if writer_pricescale is None and analyzed_tick_size:
                    detected_scale = analyzed_price_scale or int(round(1.0 / analyzed_tick_size))
                    if detected_scale > 0:
                        ohlcv_writer.set_tick_info(analyzed_min_move or 1, detected_scale)

            # The conversion is complete: publish it over the previous one.
            _publish_conversion(temp_ohlcv_path, temp_extra_path, ohlcv_path, extra_csv_path)

            copy_mtime(file_path, ohlcv_path)
            if extra_csv_path.exists():
                copy_mtime(file_path, extra_csv_path)

            # Generate TOML symbol info file if needed and not already loaded
            # skip_toml_generation is set earlier if TOML already exists (line 129-134)
            if symbol and not skip_toml_generation and (force or not toml_path.exists()):
                # Use analyzed values from OHLCVWriter
                if analyzed_tick_size:
                    mintick = analyzed_tick_size
                    pricescale = analyzed_price_scale or int(round(1.0 / analyzed_tick_size))
                    minmove = analyzed_min_move or 1
                else:
                    # Fallback to safe defaults if analysis failed
                    mintick = 0.01
                    pricescale = 100
                    minmove = 1

                # Determine symbol type based on symbol name patterns
                symbol_upper = symbol.upper()
                symbol_type, currency, base_currency = self.guess_symbol_type(symbol_upper)

                # Point value cannot be detected from data, always use 1.0
                # Users can manually adjust in the generated TOML file if needed
                pointvalue = 1.0

                # Quantity step: volume-data analysis, then the heuristic
                # (no provider here that could supply an exchange value)
                mincontract = (ohlcv_writer.analyzed_qty_step
                               or default_mincontract(symbol_type, base_currency))

                # Get opening hours from OHLCVWriter
                analyzed_opening_hours = ohlcv_writer.analyzed_opening_hours

                if analyzed_opening_hours:
                    # Use automatically detected opening hours
                    opening_hours = analyzed_opening_hours
                else:
                    # Fallback to default based on symbol type (insufficient data or analysis failed)
                    opening_hours = self.get_default_opening_hours(symbol_type)

                # Every opening-hours interval is one session
                session_starts = [SymInfoSession(day=oh.day, time=oh.start)
                                  for oh in opening_hours]
                session_ends = [SymInfoSession(day=oh.day, time=oh.end)
                                for oh in opening_hours]

                # Create SymInfo instance
                # Use provider as prefix (uppercase), default to "CUSTOM" if not provided
                prefix = provider.upper() if provider else "CUSTOM"
                syminfo = SymInfo(
                    prefix=prefix,
                    description=f"{symbol}",
                    ticker=symbol_upper,
                    currency=currency,
                    basecurrency=base_currency or "USD",
                    period=detected_timeframe,
                    type=symbol_type,
                    mintick=mintick,
                    pricescale=int(pricescale),
                    minmove=int(minmove),
                    pointvalue=pointvalue,
                    mincontract=mincontract,
                    opening_hours=opening_hours,
                    session_starts=session_starts,
                    session_ends=session_ends,
                    timezone=timezone,
                )

                # Save using SymInfo's built-in method
                try:
                    syminfo.save_toml(toml_path)
                    # Copy modification time from source to maintain consistency
                    copy_mtime(file_path, toml_path)
                except (OSError, IOError):
                    # Don't fail the entire conversion if TOML creation fails
                    pass

        except Exception as e:
            # Only this attempt's half-written temporaries are removed; the
            # previously converted files were never touched and stay usable.
            for cleanup_path in (temp_ohlcv_path, temp_extra_path):
                try:
                    cleanup_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if isinstance(e, PyneError):
                raise
            raise ConversionError(f"Failed to convert {file_path}: {e}") from e

    @staticmethod
    def detect_format(file_path: Path) -> Literal['csv', 'txt', 'json', 'ohlcv', 'unknown']:
        """
        Detect file format by content inspection.

        :param file_path: Path to the file to analyze
        :return: Detected format
        :raises MissingFileError: If file doesn't exist
        :raises DataFormatError: If file cannot be read
        """
        if not file_path.exists():
            raise MissingFileError(path=str(file_path))

        if file_path.suffix.lower() == '.ohlcv':
            try:
                with OHLCVReader(file_path):
                    return 'ohlcv'
            except (ValueError, OSError, IOError):
                return 'unknown'

        # Detect text-based formats by content
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # Read first line for initial analysis
                first_line = f.readline().strip()

                # Quick JSON check - look for JSON indicators
                if first_line and (first_line.startswith('{') or first_line.startswith('[')):
                    # Verify it's valid JSON by reading the whole file
                    f.seek(0)
                    try:
                        json.load(f)
                        return 'json'
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass
                    # Reset for further analysis if not JSON
                    f.seek(0)
                    first_line = f.readline().strip()

                # Check for CSV patterns
                if first_line and ',' in first_line:
                    # Count commas to see if it looks like structured data
                    comma_count = first_line.count(',')
                    if comma_count >= 4:  # At least OHLC columns
                        return 'csv'

                # Check for other delimiters (TXT)
                if first_line and any(delim in first_line for delim in ['\t', ';', '|']):
                    return 'txt'

                # Default to CSV if it has any commas
                if first_line and ',' in first_line:
                    return 'csv'

                return 'unknown'

        except (OSError, IOError, UnicodeDecodeError):
            return 'unknown'

    @staticmethod
    def get_default_opening_hours(symbol_type: str) -> list[SymInfoInterval]:
        """
        Get default opening hours based on symbol type.

        :param symbol_type: Type of symbol ('crypto', 'forex', 'stock', or 'other')
        :return: List of SymInfoInterval objects representing default trading hours
        """
        opening_hours = []

        if symbol_type == 'crypto':
            # 24/7 trading for crypto
            for day in range(7):
                opening_hours.append(SymInfoInterval(
                    day=day,
                    start=time(0, 0, 0),
                    end=time(23, 59, 59)
                ))
        elif symbol_type == 'forex':
            # Forex markets: Sunday 5 PM ET to Friday 5 PM ET (roughly)
            # Using Monday-Friday 00:00-23:59 as approximation
            for day in range(5):
                opening_hours.append(SymInfoInterval(
                    day=day,
                    start=time(0, 0, 0),
                    end=time(23, 59, 59)
                ))
        else:
            # Stock markets and others: typical business hours (Mon-Fri 9:30 AM - 4:00 PM)
            for day in range(5):
                opening_hours.append(SymInfoInterval(
                    day=day,
                    start=time(9, 30, 0),
                    end=time(16, 0, 0)
                ))

        return opening_hours

    @staticmethod
    def guess_symbol_from_filename(file_path: Path) -> tuple[str | None, str | None]:
        """
        Guess symbol and provider from filename based on common patterns.

        :param file_path: Path to the data file
        :return: Tuple of (symbol, provider) or (None, None) if not detected
        """
        filename = with_data_extension(file_path, '').name  # Filename without extension
        filename_upper = filename.upper()

        # Known provider patterns - these will be detected first
        provider_patterns = {
            'capitalcom': ['CAPITALCOM'],
            'capital.com': ['CAPITAL.COM', 'CAPITAL_COM'],
            'ccxt': ['CCXT'],
            'tradingview': ['TRADINGVIEW', 'TV'],
            'mt4': ['MT4', 'METATRADER4'],
            'mt5': ['MT5', 'METATRADER5'],
            'binance': ['BINANCE'],
            'bybit': ['BYBIT'],
            'coinbase': ['COINBASE'],
            'kraken': ['KRAKEN'],
            'oanda': ['OANDA'],
            'ib': ['IB', 'INTERACTIVE_BROKERS'],
        }

        # Exchange names for crypto detection
        exchange_names = ['BINANCE', 'BYBIT', 'COINBASE', 'KRAKEN', 'BITFINEX', 'HUOBI', 'OKEX', 'FTX']

        # Crypto bases and quotes for pair detection
        crypto_bases = ['BTC', 'ETH', 'XRP', 'ADA', 'DOT', 'LINK', 'LTC', 'BCH', 'UNI', 'MATIC',
                        'SOL', 'AVAX', 'LUNA', 'ATOM', 'FTM', 'NEAR', 'ALGO', 'VET', 'FIL', 'ICP',
                        'XNO', 'NANO']
        # Order matters! Longer suffixes first to avoid false matches (USDT before USD)
        crypto_quotes = ['USDT', 'USDC', 'BUSD', 'TUSD', 'DAI', 'USD', 'EUR', 'GBP', 'JPY', 'BTC', 'ETH']

        detected_provider = None
        detected_symbol = None

        # Step 1: Try exchange-based detection first (handles BINANCE_BTC_USDT, BYBIT:BTC:USDT, etc.)
        # Clean separators and split
        cleaned = filename.replace(':', '_').replace('/', '_').replace(',', '_')
        parts = [p.strip() for p in cleaned.split('_') if p.strip()]

        if len(parts) >= 2 and parts[0].upper() in exchange_names:
            # Exchange detected at the beginning
            detected_provider = parts[0].lower()

            if len(parts) >= 3:
                # Could be EXCHANGE_BASE_QUOTE format
                if parts[1].upper() in crypto_bases and parts[2].upper() in crypto_quotes:
                    # Format: BINANCE_BTC_USDT
                    detected_symbol = f"{parts[1].upper()}/{parts[2].upper()}"
                elif parts[1].upper() in crypto_bases:
                    # Maybe compact format in later parts: CCXT_BYBIT_BTC_USDT_USDT_1
                    # Look for quote in remaining parts
                    for i in range(2, len(parts)):
                        if parts[i].upper() in crypto_quotes:
                            detected_symbol = f"{parts[1].upper()}/{parts[i].upper()}"
                            break
                    if not detected_symbol:
                        # No quote found, use the second part as-is
                        detected_symbol = parts[1].upper()
                else:
                    # Check if second part is a compact pair (BTCUSDT)
                    potential = parts[1].upper()
                    for quote in crypto_quotes:
                        if potential.endswith(quote):
                            base = potential[:-len(quote)]
                            if base in crypto_bases:
                                detected_symbol = f"{base}/{quote}"
                                break
                    if not detected_symbol:
                        # Use second part as-is
                        detected_symbol = parts[1].upper()
            elif len(parts) == 2:
                # EXCHANGE_SYMBOL format
                potential = parts[1].upper()
                # Try to detect compact crypto pair
                for quote in crypto_quotes:
                    if potential.endswith(quote):
                        base = potential[:-len(quote)]
                        if base in crypto_bases:
                            detected_symbol = f"{base}/{quote}"
                            break
                if not detected_symbol:
                    detected_symbol = potential

            if detected_symbol:
                return detected_symbol, detected_provider

        # Step 2: Check for explicit provider patterns (handles CAPITALCOM_EURUSD, TV_BTCUSD, etc.)
        # Special case for ccxt_EXCHANGE pattern
        if filename_upper.startswith('CCXT_'):
            # Remove CCXT_ prefix and try to detect exchange and symbol
            temp = filename[5:]  # Remove "CCXT_"
            temp_parts = temp.replace(':', '_').replace('/', '_').split('_')
            if len(temp_parts) >= 2 and temp_parts[0].upper() in exchange_names:
                # Format: CCXT_EXCHANGE_... - provider is the exchange name, not 'ccxt'
                detected_provider = temp_parts[0].lower()  # Use exchange name as provider
                # Try to extract symbol from remaining parts
                if len(temp_parts) >= 3:
                    # Try BASE/QUOTE detection
                    for i in range(1, len(temp_parts) - 1):
                        if temp_parts[i].upper() in crypto_bases:
                            for j in range(i + 1, len(temp_parts)):
                                if temp_parts[j].upper() in crypto_quotes:
                                    detected_symbol = f"{temp_parts[i].upper()}/{temp_parts[j].upper()}"
                                    return detected_symbol, detected_provider
                # Fallback to simple extraction
                detected_symbol = '_'.join(temp_parts[1:]) if len(temp_parts) > 1 else None
                if detected_symbol:
                    return detected_symbol.upper(), detected_provider
            else:
                # No recognized exchange after ccxt_, just use ccxt as provider
                detected_provider = 'ccxt'
                detected_symbol = '_'.join(temp_parts) if temp_parts else None
                if detected_symbol:
                    return detected_symbol.upper(), detected_provider

        for provider, patterns in provider_patterns.items():
            for pattern in patterns:
                if pattern in filename_upper:
                    detected_provider = provider
                    # Remove provider pattern from filename for symbol detection
                    temp_filename = filename
                    for p in patterns:
                        temp_filename = temp_filename.replace(p, '').replace(p.lower(), '').replace(p.capitalize(), '')
                    temp_filename = temp_filename.strip('_').strip('-').strip(',').strip().strip()

                    # TradingView format might have extra parts like ", 30_cbf9d"
                    # First remove everything after comma if present
                    if ',' in temp_filename:
                        temp_filename = temp_filename.split(',')[0].strip()

                    if '_' in temp_filename:
                        temp_parts = temp_filename.split('_')
                        # Filter out hash-like strings and pure numbers
                        symbol_parts = []
                        for part in temp_parts:
                            part = part.strip()
                            if not part:
                                continue
                            # Skip if looks like a hash or timeframe
                            if len(part) <= 6 and any(c.isdigit() for c in part) and any(c.isalpha() for c in part):
                                continue
                            if part.isdigit():
                                continue
                            if part.upper() in ['1M', '5M', '15M', '30M', '60M', '1H', '4H', '1D', '1W', 'DAILY',
                                                'HOURLY', 'WEEKLY']:
                                continue
                            symbol_parts.append(part)
                        if symbol_parts:
                            temp_filename = '_'.join(symbol_parts)

                    if temp_filename:
                        # Try to parse the symbol
                        temp_upper = temp_filename.upper()

                        # Check for forex pair (6 chars, all letters)
                        if len(temp_upper) == 6 and temp_upper.isalpha():
                            detected_symbol = temp_upper
                        # Check for crypto pair
                        elif any(base in temp_upper for base in crypto_bases):
                            for quote in crypto_quotes:
                                if temp_upper.endswith(quote):
                                    base = temp_upper[:-len(quote)]
                                    if base in crypto_bases:
                                        detected_symbol = f"{base}/{quote}"
                                        break
                            if not detected_symbol:
                                detected_symbol = temp_upper
                        else:
                            detected_symbol = temp_upper
                    break
            if detected_provider:
                break

        # Step 3: If no provider detected, try to infer from symbol pattern
        if not detected_provider and not detected_symbol:
            # Remove common suffixes and prefixes
            clean_name = filename
            for suffix in ['_1M', '_5M', '_15M', '_30M', '_60M', '_1H', '_4H', '_1D', '_1W', '_DAILY', '_HOURLY',
                           '_WEEKLY']:
                if clean_name.upper().endswith(suffix):
                    clean_name = clean_name[:len(clean_name) - len(suffix)]
                    break

            clean_upper = clean_name.upper()

            # First check for crypto patterns (more specific)
            for quote in crypto_quotes:
                if clean_upper.endswith(quote):
                    base = clean_upper[:-len(quote)]
                    if base in crypto_bases:
                        detected_symbol = f"{base}/{quote}"
                        detected_provider = 'ccxt'
                        break

            # If not crypto, check for 6-letter forex pair
            if not detected_symbol and len(clean_upper) == 6 and clean_upper.isalpha():
                detected_symbol = clean_upper
                detected_provider = 'forex'

            # If still no match, check for separator-based pairs
            if not detected_symbol:
                # Try underscore or dash separator
                if '_' in clean_name:
                    parts = clean_name.split('_')
                elif '-' in clean_name:
                    parts = clean_name.split('-')
                else:
                    parts = []

                if len(parts) == 2:
                    if len(parts[0]) == 3 and len(parts[1]) == 3 and parts[0].isalpha() and parts[1].isalpha():
                        # Likely forex: EUR_USD or EUR-USD
                        detected_symbol = parts[0].upper() + parts[1].upper()
                        detected_provider = 'forex'
                    elif parts[0].upper() in crypto_bases and parts[1].upper() in crypto_quotes:
                        # Crypto: BTC_USDT or BTC-USDT
                        detected_symbol = f"{parts[0].upper()}/{parts[1].upper()}"
                        detected_provider = 'ccxt'

            # Last resort - if it's a known ticker (must have at least one letter)
            if not detected_symbol and len(clean_upper) >= 3 and clean_upper.isalnum() and any(
                    c.isalpha() for c in clean_upper):
                detected_symbol = clean_upper

        return detected_symbol, detected_provider

    @staticmethod
    def guess_symbol_from_csv_content(file_path: Path) -> tuple[str | None, str | None]:
        """
        Inspect the first row of a CSV file for symbol/provider hints that
        cannot be derived from the filename.

        Recognises Databento OHLCV exports (``ts_event`` / ``ts_recv`` timestamp
        column tags the provider as ``databento``), and reads the ``symbol`` or
        ``ticker`` column from the first data row when present.

        :param file_path: Path to the CSV file
        :return: Tuple of (symbol, provider). Either may be ``None``.
        """
        try:
            with open(file_path, 'r', newline='') as f:
                reader = csv.reader(f)
                headers = next(reader, None)
                if not headers:
                    return None, None

                headers_lower = [h.lower().strip() for h in headers]

                # Provider hint: Databento ships ts_event / ts_recv columns
                provider: str | None = None
                if 'ts_event' in headers_lower or 'ts_recv' in headers_lower:
                    provider = 'databento'

                # Symbol hint: first matching column from the first data row
                symbol: str | None = None
                for col in ('symbol', 'ticker'):
                    if col in headers_lower:
                        idx = headers_lower.index(col)
                        first_row = next(reader, None)
                        if first_row and idx < len(first_row):
                            value = first_row[idx].strip()
                            if value:
                                symbol = value
                        break

                return symbol, provider
        except (OSError, IOError, UnicodeDecodeError, csv.Error):
            return None, None

    @staticmethod
    def guess_symbol_type(symbol_upper: str) -> tuple[Literal["forex", "crypto", "other"], str, str | None]:
        """
        Guess symbol type and extract currency information based on common patterns.

        :param symbol_upper: Uppercase symbol string
        :return: Tuple of (symbol_type, currency, base_currency)
        """
        # Common forex pairs - check these first for accurate detection
        forex_pairs = {
            'EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD',
            'EURGBP', 'EURJPY', 'GBPJPY', 'EURCHF', 'EURAUD', 'EURCAD', 'EURNZD',
            'GBPCHF', 'GBPAUD', 'GBPCAD', 'GBPNZD', 'AUDJPY', 'AUDCHF', 'AUDCAD',
            'AUDNZD', 'CADJPY', 'CADCHF', 'NZDJPY', 'NZDCHF', 'NZDCAD', 'CHFJPY',
            'EUR/USD', 'GBP/USD', 'USD/JPY', 'USD/CHF', 'AUD/USD', 'USD/CAD', 'NZD/USD'
        }

        # Common crypto symbols
        crypto_symbols = {
            'BTC', 'ETH', 'BNB', 'ADA', 'SOL', 'DOT', 'DOGE', 'AVAX', 'LUNA', 'SHIB',
            'MATIC', 'UNI', 'LINK', 'LTC', 'ALGO', 'BCH', 'XLM', 'VET', 'ATOM', 'FIL',
            'TRX', 'ETC', 'XMR', 'MANA', 'SAND', 'HBAR', 'EGLD', 'THETA', 'FTM', 'XTZ',
            'AAVE', 'AXS', 'CAKE', 'CRO', 'NEAR', 'KSM', 'ENJ', 'CHZ', 'SUSHI', 'SNX',
            'XNO'
        }

        # Initialize default values
        symbol_type: Literal["forex", "crypto", "other"] = 'other'
        currency = 'USD'
        base_currency: str | None = None

        # Strip provider prefix ("BINANCE:BTCUSDT" -> "BTCUSDT") and TV ticker
        # suffixes (".P" perpetual, ".F" continuous future, etc.) so the base
        # asset extraction below sees only the actual pair. Without this,
        # "BTCUSDT.P" -> base_currency "BTC.P", which trips downstream code
        # that expects an exact-match basecurrency like "BTC".
        core_symbol = symbol_upper.rsplit(':', 1)[-1].split('.', 1)[0]
        clean_symbol = core_symbol.replace('_', '').replace('-', '').strip()

        # Check if it's a direct forex pair match (check both with and without slash)
        if clean_symbol in forex_pairs or symbol_upper in forex_pairs or \
                any(pair.replace('/', '') in clean_symbol for pair in forex_pairs):
            symbol_type = 'forex'
            # Extract currencies from forex pair - more robust extraction
            matched = False
            for pair in forex_pairs:
                clean_pair = pair.replace('/', '')
                # Check both versions
                if clean_pair in clean_symbol or pair == symbol_upper:
                    # Found exact match
                    if '/' in pair:
                        parts = pair.split('/')
                        base_currency = parts[0]
                        currency = parts[1]
                    else:
                        base_currency = pair[:3]
                        currency = pair[3:6]
                    matched = True
                    break

            if not matched:
                # Fallback extraction for forex
                if 'EUR' in clean_symbol:
                    base_currency = 'EUR'
                    remaining = clean_symbol.replace('EUR', '')
                    currency = remaining[:3] if len(remaining) >= 3 else 'USD'
                elif 'GBP' in clean_symbol:
                    base_currency = 'GBP'
                    remaining = clean_symbol.replace('GBP', '')
                    currency = remaining[:3] if len(remaining) >= 3 else 'USD'
                elif clean_symbol.startswith('USD'):
                    base_currency = 'USD'
                    currency = clean_symbol[3:6] if len(clean_symbol) >= 6 else 'EUR'
                else:
                    # Try to extract 3-letter codes
                    base_currency = clean_symbol[:3] if len(clean_symbol) >= 3 else 'EUR'
                    currency = clean_symbol[3:6] if len(clean_symbol) >= 6 else 'USD'

        # Check if symbol contains '/' separator (explicit format)
        elif '/' in symbol_upper:
            parts = symbol_upper.split('/')
            if len(parts) == 2:
                left_part = parts[0].strip()
                right_part = parts[1].strip()

                # Check if it's crypto (contains crypto symbols or stable coins)
                if any(crypto in left_part for crypto in crypto_symbols) or \
                        right_part in ['USDT', 'USDC', 'BUSD', 'DAI', 'UST', 'TUSD']:
                    symbol_type = 'crypto'
                    currency = right_part
                    base_currency = left_part
                # Check if it's forex (both parts are 3-letter currency codes)
                elif len(left_part) == 3 and len(right_part) == 3 and \
                        left_part.isalpha() and right_part.isalpha():
                    symbol_type = 'forex'
                    base_currency = left_part
                    currency = right_part
                else:
                    # Default to crypto for slash notation
                    symbol_type = 'crypto'
                    currency = right_part
                    base_currency = left_part

        # Check if it's crypto by matching known crypto symbols
        elif any(crypto in clean_symbol for crypto in crypto_symbols):
            symbol_type = 'crypto'
            # Try to extract the quote currency
            if 'USDT' in clean_symbol:
                currency = 'USDT'
                base_currency = clean_symbol.replace('USDT', '')
            elif 'USDC' in clean_symbol:
                currency = 'USDC'
                base_currency = clean_symbol.replace('USDC', '')
            elif 'BUSD' in clean_symbol:
                currency = 'BUSD'
                base_currency = clean_symbol.replace('BUSD', '')
            elif 'USD' in clean_symbol:
                currency = 'USD'
                base_currency = clean_symbol.replace('USD', '')
            else:
                # Try to find the crypto part. Prefer the coin the symbol starts
                # with, so a cross pair such as XNOBTC or ETHBTC gets the same
                # base on every run (set iteration order follows PYTHONHASHSEED).
                for crypto in sorted(crypto_symbols,
                                     key=lambda c: (not clean_symbol.startswith(c), -len(c), c)):
                    if crypto in clean_symbol:
                        base_currency = crypto
                        currency = clean_symbol.replace(crypto, '') or 'USDT'
                        break
                else:
                    currency = 'USDT'
                    base_currency = clean_symbol

            if not base_currency or base_currency == currency:
                base_currency = clean_symbol[:3] if len(clean_symbol) >= 3 else 'BTC'

        # Check if it looks like a forex pair (6 letters, no special chars)
        elif len(clean_symbol) == 6 and clean_symbol.isalpha():
            # Could be forex like EURUSD or crypto like BTCUSD
            potential_base = clean_symbol[:3]
            potential_quote = clean_symbol[3:6]

            # Common forex currencies
            forex_currencies = {'EUR', 'USD', 'GBP', 'JPY', 'CHF', 'CAD', 'AUD', 'NZD'}

            if potential_base in forex_currencies and potential_quote in forex_currencies:
                symbol_type = 'forex'
                base_currency = potential_base
                currency = potential_quote
            else:
                # Default to other for unknown 6-letter symbols
                symbol_type = 'other'
                currency = 'USD'
                base_currency = None

        else:
            # Default to other for everything else
            symbol_type = 'other'
            currency = 'USD'
            base_currency = None

        return symbol_type, currency, base_currency

    @staticmethod
    def _detect_timezone_from_csv(file_path: Path) -> str | None:
        """
        Detect timezone from CSV timestamps by analyzing all timezone offsets.

        Examines ALL timestamps in the CSV to find timezone patterns.
        If timestamps contain timezone info (e.g., +0000, -0500), attempts to map
        to a canonical timezone name based on offset patterns.

        :param file_path: Path to CSV file
        :return: Detected timezone string or None if cannot detect
        """
        import csv
        import re

        # Mapping of DST patterns to timezone names
        # Format: (offset1, offset2) -> timezone (alphabetically sorted as strings)
        # Note: String sort differs from numeric! '-0400' < '-0500' (string sort)
        dst_patterns = {
            ('-0400', '-0500'): 'US/Eastern',  # EDT/EST (string sorted)
            ('-0500', '-0600'): 'US/Central',  # CDT/CST (string sorted)
            ('-0600', '-0700'): 'US/Mountain',  # MDT/MST (string sorted)
            ('-0700', '-0800'): 'US/Pacific',  # PDT/PST (string sorted)
            ('+0000', '+0100'): 'Europe/London',  # GMT/BST
            ('+0100', '+0200'): 'Europe/Paris',  # CET/CEST (also Berlin, Rome, etc.)
        }

        # noinspection PyBroadException
        try:
            with open(file_path, 'r') as f:
                reader = csv.reader(f)
                headers = [h.lower() for h in next(reader)]

                # Find timestamp column
                timestamp_idx = None
                for idx, header in enumerate(headers):
                    if header in ['time', 'timestamp', 'date', 'datetime']:
                        timestamp_idx = idx
                        break

                if timestamp_idx is None:
                    return None

                # Collect ALL unique offsets
                unique_offsets = set()
                offset_pattern = re.compile(r'([+-]\d{2}):?(\d{2})$')

                for row in reader:
                    if timestamp_idx >= len(row):
                        continue

                    timestamp_str = row[timestamp_idx]
                    match = offset_pattern.search(timestamp_str)
                    if match:
                        # Normalize offset format to +0000 or -0500
                        offset = f"{match.group(1)}{match.group(2)}"
                        unique_offsets.add(offset)

                if not unique_offsets:
                    # No timezone info found in timestamps
                    return None

                # Convert to sorted list for deterministic behavior
                unique_offsets_list = sorted(unique_offsets)

                if len(unique_offsets_list) == 1:
                    # Single offset throughout - either fixed timezone or data from one season
                    offset = unique_offsets_list[0]

                    # Map to common fixed or single-season timezones
                    # Note: For single offset, we return the timezone that uses this offset
                    # (could be winter-only or summer-only data)
                    if offset == '+0000':
                        return 'UTC'
                    elif offset == '-0500':
                        return 'US/Eastern'  # EST (winter) - could also be year-round EST
                    elif offset == '-0400':
                        return 'US/Eastern'  # EDT (summer) - could also be year-round Atlantic
                    elif offset == '-0600':
                        return 'US/Central'
                    elif offset == '-0700':
                        return 'US/Mountain'
                    elif offset == '-0800':
                        return 'US/Pacific'
                    elif offset == '+0100':
                        return 'Europe/Paris'  # CET (winter)
                    elif offset == '+0200':
                        return 'Europe/Paris'  # CEST (summer)
                    else:
                        # Unknown offset - return as-is (e.g., "+0530" for IST)
                        return offset

                elif len(unique_offsets_list) == 2:
                    # Two offsets - DST transition detected
                    sorted_offsets: tuple[str, str] = (unique_offsets_list[0], unique_offsets_list[1])

                    # Try to match known DST pattern
                    if sorted_offsets in dst_patterns:
                        return dst_patterns[sorted_offsets]

                    # Unknown DST pattern - return the first (smaller) offset
                    # This gives consistent behavior: winter offset for northern hemisphere
                    return sorted_offsets[0]

                else:
                    # More than 2 offsets - unusual (corrupted data or multi-timezone data)
                    # Return the most negative offset (likely to be standard time)
                    return unique_offsets_list[0]

        except Exception:
            # If detection fails, return None (will use default UTC)
            return None

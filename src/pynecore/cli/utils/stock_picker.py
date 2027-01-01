"""
Interactive picker of the stock whose corporate events are downloaded.

It lists every stock the plugin can name, the ones already in the workdir first, and searches
them by symbol and by company as the user types.
"""
import time
from collections.abc import Callable, Sequence

from ...core.plugin.symbols import NamedSymbol
from .broker_picker import BrokerPicker
from .keyreader import Key, KeyOrChar
from .symbol_search import SymbolSearch, ranked

#: Shown beside the typed text, the last row, which is taken as a symbol when chosen.
TYPED_NAME = "(use it as typed)"


class StockPicker(BrokerPicker):
    """
    A list of stocks with an always active search field.

    Every typed character narrows the list, and what the plugin's own search finds is added to
    it. The last row is the typed text itself, for a symbol neither of them knows. ENTER takes
    the highlighted row, ESC clears the text and leaves the picker when there is none.
    """

    empty_text = "Type the symbol of a stock"
    help_text = ("Type to search by symbol or company  -  Up Down PgUp PgDn: navigate  -  "
                 "Enter: download  -  Esc: back")
    opens_empty = True
    min_id_width = 12

    def __init__(self, stocks: Sequence[NamedSymbol], *, plugin_name: str,
                 search: Callable[[str], list[NamedSymbol]] | None = None):
        """
        :param stocks: The stocks to list, in the order to show them
        :param plugin_name: The plugin's name, for the title
        :param search: The plugin's search, called on a worker thread
        """
        super().__init__(stocks, provider_name=plugin_name, item_name="stocks")
        self.stocks = list(stocks)
        self.filter_active = True
        self._listed = {stock.id: stock for stock in stocks}
        self._search = SymbolSearch(search) if search is not None else None

    def _apply_filter(self) -> None:
        typed = self.filter_text.strip()
        rows = ranked(self.stocks, typed)
        if typed:
            found = self._search.found(typed) if self._search is not None else []
            rows = ranked([*rows, *(stock for stock in found if stock.id not in self._listed)], typed)
            # The plugin's search may match by something the row does not show
            shown = {row.id for row in rows}
            rows += [self._listed.get(stock.id, stock) for stock in found if stock.id not in shown]
            if ' ' not in typed and not any(row.id.lower() == typed.lower() for row in rows):
                rows.append(NamedSymbol(typed, TYPED_NAME))
        self.filtered = [*rows]
        self.cursor = 0
        self.scroll_offset = 0

    def _tick(self) -> None:
        if self._search is None or not self._search.update(self.filter_text, time.monotonic()):
            return
        chosen = self.filtered[self.cursor] if self.filtered else None
        self._apply_filter()
        # The highlight stays on its stock, but leaves the typed text for a real one
        if chosen in self.filtered and chosen != NamedSymbol(self.filter_text.strip(), TYPED_NAME):
            self.cursor = self.filtered.index(chosen)

    def _status(self) -> str:
        return self._search.state if self._search is not None else ""

    def _handle_filter_key(self, key: KeyOrChar) -> bool:
        if key is Key.ESC and not self.filter_text:
            return False
        if key is Key.ENTER and not self.filtered:
            return True
        if key is Key.HOME:
            self.cursor = 0
        elif key is Key.END:
            self.cursor = max(0, len(self.filtered) - 1)
        keep_open = super()._handle_filter_key(key)
        # There is no list mode to return to: letters always belong to the search
        self.filter_active = True
        return keep_open

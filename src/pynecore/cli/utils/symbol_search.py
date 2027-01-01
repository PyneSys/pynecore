"""
Searching for a symbol while the user types.

Two halves, shared by the terminal screens that choose a symbol: :func:`ranked` filters a loaded
list at once, :class:`SymbolSearch` asks the plugin in the background for what is not in it.
"""
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor

from ...core.plugin.symbols import NamedSymbol

#: The typed text must stay the same this long before the plugin is asked.
SEARCH_DEBOUNCE_S = 0.25

#: Shorter texts are looked up in the loaded list only.
MIN_SEARCH_LENGTH = 2


def ranked(symbols: Iterable[NamedSymbol], text: str) -> list[NamedSymbol]:
    """
    The symbols that match a text, the likeliest first.

    The order is: the symbol itself, symbols that start with the text, names that start with it,
    names with a word that does, then those that have each typed word anywhere. Within one of
    these the symbols keep their order.

    :param symbols: The symbols to choose from
    :param text: What the user typed
    :return: The matching symbols, all of them for an empty text
    """
    needle = text.strip().lower()
    if not needle:
        return list(symbols)
    words = needle.split()
    groups: tuple[list[NamedSymbol], ...] = ([], [], [], [], [])
    for symbol in symbols:
        key, name = symbol.id.lower(), symbol.name.lower()
        if key == needle:
            groups[0].append(symbol)
        elif key.startswith(needle):
            groups[1].append(symbol)
        elif name.startswith(needle):
            groups[2].append(symbol)
        elif f' {needle}' in name:
            groups[3].append(symbol)
        elif all(word in key or word in name for word in words):
            groups[4].append(symbol)
    return [symbol for group in groups for symbol in group]


class SymbolSearch:
    """
    Asks a plugin for the typed text on a worker thread, one request at a time.

    The screen calls :meth:`update` in every turn of its loop. Answers are kept, so a text typed
    again is answered at once.
    """

    def __init__(self, search: Callable[[str], list[NamedSymbol]]):
        """
        :param search: Called with the typed text on the worker thread
        """
        self._search = search
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future[list[NamedSymbol]] | None = None
        self._asked = ''
        self._text = ''
        self._since = 0.0
        self._answers: dict[str, list[NamedSymbol]] = {}
        self._error: str | None = None

    @property
    def state(self) -> str:
        """What to tell the user of the search for the current text, empty when it is done."""
        if self._error is not None:
            return f"search failed: {self._error}"
        if len(self._text) >= MIN_SEARCH_LENGTH and self._text not in self._answers:
            return "searching..."
        return ""

    def found(self, text: str) -> list[NamedSymbol]:
        """
        :param text: What the user typed
        :return: The plugin's answer, empty while there is none
        """
        return self._answers.get(text.strip().lower(), [])

    def update(self, text: str, now: float) -> bool:
        """
        Collect a finished request, and start the next one when the text has settled.

        :param text: What the user typed so far
        :param now: Monotonic time in seconds
        :return: Whether :meth:`found` has just got an answer for the text
        """
        text = text.strip().lower()
        if text != self._text:
            self._text, self._since, self._error = text, now, None
        arrived = False
        if self._future is not None and self._future.done():
            try:
                self._answers[self._asked] = self._future.result()
                arrived = self._asked == text
            except Exception as e:
                # Plugin code can raise anything, and the loaded list still works without it.
                # The text is asked again when it is typed again.
                if self._asked == text:
                    self._error = str(e) or type(e).__name__
            self._future = None
        if (self._future is None and self._error is None and len(text) >= MIN_SEARCH_LENGTH
                and text not in self._answers and now - self._since >= SEARCH_DEBOUNCE_S):
            self._asked = text
            self._future = self._executor.submit(self._search, text)
        return arrived

    def close(self) -> None:
        """Drop what is still waiting; a running request ends on its own."""
        self._executor.shutdown(wait=False, cancel_futures=True)

"""
Serialization of merged table cells in the visualization stream.
"""
import json

from pynecore.core.viz import _table_dict
from pynecore.lib import position
from pynecore.types.table import Table


def __test_table_merge_serialization__():
    """Merged table cells carry their merge range in the serialized cell dict."""
    tbl = Table(position=position.top_right, columns=2, rows=2)
    tbl.get_cell(0, 0).text = "A"
    tbl.get_cell(1, 1).text = "B"
    tbl.merge_cells(0, 0, 1, 0)
    tbl.vid = 1

    d = _table_dict(tbl)
    by_pos = {(c["col"], c["row"]): c for c in d["cells"]}
    assert by_pos[(0, 0)]["merge"] == [0, 0, 1, 0]
    assert by_pos[(1, 0)]["merge"] == [0, 0, 1, 0]
    assert "merge" not in by_pos[(1, 1)]
    json.dumps(d)  # remains JSON-serializable

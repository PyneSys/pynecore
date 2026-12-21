"""
Reads of an na footprint and an na volume row
"""
import pytest

from pynecore.lib import footprint, request, volume_row
from pynecore.types.footprint import Footprint
from pynecore.types.na import NA
from pynecore.types.volume_row import VolumeRow

FOOTPRINT_READS = ('buy_volume', 'sell_volume', 'delta', 'total_volume', 'poc', 'vah', 'val', 'rows')
ROW_READS = ('up_price', 'down_price', 'buy_volume', 'sell_volume', 'delta', 'total_volume')


@pytest.mark.parametrize('name', FOOTPRINT_READS)
def __test_na_footprint_read_is_na__(name):
    """ Every read of the na footprint ``request.footprint()`` answers is na """
    assert isinstance(getattr(footprint, name)(request.footprint(100)), NA)


def __test_na_footprint_row_by_price_is_na__():
    """ The row of a price in an na footprint is na, and so is what is read from it """
    row = footprint.get_row_by_price(request.footprint(100), 1.5)
    assert isinstance(row, NA)
    assert isinstance(volume_row.up_price(row), NA)


@pytest.mark.parametrize('name', ROW_READS)
def __test_na_volume_row_read_is_na__(name):
    """ Every value read from an na volume row is na """
    assert isinstance(getattr(volume_row, name)(NA(VolumeRow)), NA)


@pytest.mark.parametrize('name', ('has_buy_imbalance', 'has_sell_imbalance'))
def __test_na_volume_row_has_no_imbalance__(name):
    """ An na volume row has no imbalance in a condition """
    assert not getattr(volume_row, name)(NA(VolumeRow))


def __test_footprint_objects_hold_no_data__():
    """ Reading the rows or an imbalance of an actual object raises, as no data stands behind it """
    with pytest.raises(NotImplementedError):
        footprint.rows(Footprint())
    with pytest.raises(NotImplementedError):
        footprint.get_row_by_price(Footprint(), 1.5)
    with pytest.raises(NotImplementedError):
        volume_row.has_buy_imbalance(VolumeRow())
    with pytest.raises(NotImplementedError):
        volume_row.has_sell_imbalance(VolumeRow())

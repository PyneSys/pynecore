from ..types.volume_row import VolumeRow


# noinspection PyShadowingBuiltins
def up_price(id: VolumeRow) -> float:
    """
    Upper price boundary of the row.

    :param id: VolumeRow object
    :return: Upper price
    """
    return id.up_price()


# noinspection PyShadowingBuiltins
def down_price(id: VolumeRow) -> float:
    """
    Lower price boundary of the row.

    :param id: VolumeRow object
    :return: Lower price
    """
    return id.down_price()


# noinspection PyShadowingBuiltins
def buy_volume(id: VolumeRow) -> float:
    """
    Buy volume for this row.

    :param id: VolumeRow object
    :return: Buy volume
    """
    return id.buy_volume()


# noinspection PyShadowingBuiltins
def sell_volume(id: VolumeRow) -> float:
    """
    Sell volume for this row.

    :param id: VolumeRow object
    :return: Sell volume
    """
    return id.sell_volume()


# noinspection PyShadowingBuiltins
def delta(id: VolumeRow) -> float:
    """
    Volume delta (buy - sell) for this row.

    :param id: VolumeRow object
    :return: Volume delta
    """
    return id.delta()


# noinspection PyShadowingBuiltins
def total_volume(id: VolumeRow) -> float:
    """
    Total volume for this row.

    :param id: VolumeRow object
    :return: Total volume
    """
    return id.total_volume()


# noinspection PyShadowingBuiltins
def has_buy_imbalance(id: VolumeRow) -> bool:
    """
    Whether the row has a buy imbalance: its buy volume exceeds the sell volume
    of the row below by the imbalance percentage of ``request.footprint()``.

    :param id: VolumeRow object
    :return: True if the row has a buy imbalance
    """
    return id.has_buy_imbalance()


# noinspection PyShadowingBuiltins
def has_sell_imbalance(id: VolumeRow) -> bool:
    """
    Whether the row has a sell imbalance: its sell volume exceeds the buy volume
    of the row above by the imbalance percentage of ``request.footprint()``.

    :param id: VolumeRow object
    :return: True if the row has a sell imbalance
    """
    return id.has_sell_imbalance()

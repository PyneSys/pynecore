"""
@pyne

Simple Persistent
"""
__pyne_slot_layout__ = {'main': {'init': (1.0,), 'series': (), 'varip': (), 'children': (), 'names': ('p',)}}

def main(__state__):
    __state__[0] += 1
main.__pyne_layout__ = __pyne_slot_layout__['main']

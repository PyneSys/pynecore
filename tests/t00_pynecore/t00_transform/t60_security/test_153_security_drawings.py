"""Validate handwritten Pyne before security lowering in both language profiles."""
import pytest

from pynecore.errorcodes import DrawingInSecurityError
from pynecore.core.import_hook import PyneLoader


HEAD = '''
from pynecore.lib import script, request, label, close, bar_index, syminfo, na
from pynecore.core.pine_udt import udt
from pynecore.types import Label
'''


def _load(tmp_path, source, mode=''):
    path = tmp_path / 'security_drawing_probe.py'
    path.write_text(f'"""@pyne{mode}"""\n' + HEAD + source)
    return PyneLoader('security_drawing_probe', str(path)).get_code('security_drawing_probe')


@pytest.mark.parametrize('mode', [pytest.param('', id='hand_written'), pytest.param(' edge', id='edge')])
@pytest.mark.parametrize('expression,setup', [
    pytest.param('label.new(bar_index, close)', '', id='direct_constructor'),
    pytest.param('helper()', '    def helper():\n        return label.new(bar_index, close)\n',
                 id='through_a_helper'),
    pytest.param('outer()', '    def helper():\n        return label.new(bar_index, close)\n'
                 '    def outer():\n        return helper()\n', id='through_nested_helpers'),
    pytest.param('obj', '    obj = label.new(bar_index, close)\n', id='through_a_local'),
    pytest.param('obj', '    obj = na(Label)\n    obj = label.new(bar_index, close)\n',
                 id='through_a_reassigned_local'),
    pytest.param('make(bar_index, close)', '    make = label.new\n',
                 id='through_a_constructor_alias'),
])
@pytest.mark.parametrize('request_name', ['security', 'security_lower_tf'])
def __test_reject_drawing_dependencies__(tmp_path, expression, setup, mode, request_name):
    """A security expression that depends on a drawing is rejected in both profiles.

    The ``label.new()`` reaches it directly, through helpers, through a local (also a
    reassigned one) or through an alias of the constructor, in ``security`` and
    ``security_lower_tf``.
    """
    with pytest.raises(DrawingInSecurityError, match=r'`label.new\(\)`'):
        _load(tmp_path, '@script.indicator("Probe")\ndef main():\n' + setup
              + f'    x = request.{request_name}(syminfo.tickerid, "D", {expression})\n', mode)


@pytest.mark.parametrize('mode', [pytest.param('', id='hand_written'), pytest.param(' edge', id='edge')])
def __test_empty_drawing_fields_and_chart_creation__(tmp_path, mode):
    """A record with an empty drawing field and a chart-side drawing passes both profiles.

    The ``Label`` field holds ``na`` inside the request; the label is created on the chart
    side from the result.
    """
    _load(tmp_path, '''
@udt
class Data:
    value: float = na(float)
    tag: Label = na(Label)

@script.indicator("Probe")
def main():
    def get():
        return Data(close)
    x = request.security(expression=get(), timeframe="D", symbol=syminfo.tickerid)
    x.tag = label.new(bar_index, x.value)
''', mode)


def __test_unused_helper_and_shadowed_parameter__(tmp_path):
    """An unused drawing helper and a parameter shadowing a drawing local are accepted."""
    _load(tmp_path, '''
@script.indicator("Probe")
def main():
    obj = label.new(bar_index, close)
    def unused():
        return label.new(bar_index, close)
    def helper(obj):
        return obj + 1
    x = request.security(syminfo.tickerid, "D", helper(close))
''')


@pytest.mark.parametrize('expression', [
    'label.new(0, 1)', 'line.new(0, 1, 1, 2)', 'box.new(0, 2, 1, 1)',
    'table.new(position.top_right, 1, 1)', 'polyline.new([])',
    'linefill.new(na(Line), na(Line), color.red)',
    'label.copy(na(Label))', 'line.copy(na(Line))', 'box.copy(na(Box))',
])
def __test_all_drawing_constructors_and_copies__(tmp_path, expression):
    """Every drawing constructor and ``copy`` inside a security expression is rejected."""
    with pytest.raises(DrawingInSecurityError):
        _load(tmp_path, '''
from pynecore.lib import line, box, table, position, polyline, linefill, color
from pynecore.types import Line, Box
@script.indicator("Probe")
def main():
    x = request.security(syminfo.tickerid, "D", ''' + expression + ')\n')


@pytest.mark.parametrize('body', [
    pytest.param('''    a: Label = na(Label)
    x = request.security(syminfo.tickerid, "D", method_call('copy', a))
''', id='method_call_copy'),
    pytest.param('''    def get(value):
        return request.security(syminfo.tickerid, "D", value)
    x = get(label.get_y(label.new(0, 1)))
''', id='request_wrapper_argument'),
])
def __test_methods_and_request_parameters__(tmp_path, body):
    """A drawing reached through a method call or a request wrapper's argument is rejected.

    ``method_call('copy', a)`` copies a label inside the expression, and a helper passes a
    value read from a new label to its own ``request.security``.
    """
    with pytest.raises(DrawingInSecurityError):
        _load(tmp_path, 'from pynecore.core.pine_method import method_call\n'
              '@script.indicator("Probe")\ndef main():\n' + body)

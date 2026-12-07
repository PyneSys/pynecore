"""Tests for the general-purpose dataclass config system."""

import stat
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pynecore.core import config as config_module
from pynecore.core.config import (
    _ensured,
    ensure_config,
    extract_field_docs,
    format_value,
    generate_toml,
    mlstr,
    parse_toml_with_comments,
)


@pytest.fixture(autouse=True)
def _clear_ensured_cache():
    """Clear cached config instances between tests."""
    yield
    _ensured.clear()


@dataclass
class SampleConfig:
    """Sample configuration"""

    api_key: str = ""
    """API key for the service"""

    timeout: int = 30
    """Request timeout in seconds"""

    rate: float = 1.5
    """Rate multiplier"""

    enabled: bool = False
    """Enable the feature"""


@dataclass
class MinimalConfig:
    """Minimal"""

    name: str = "default"


def __test_format_value_str__():
    """``format_value`` quotes strings and escapes embedded quotes and backslashes."""
    assert format_value("hello") == '"hello"'
    assert format_value("") == '""'
    assert format_value('has "quotes"') == '"has \\"quotes\\""'
    assert format_value("back\\slash") == '"back\\\\slash"'


def __test_format_value_multiline_str__():
    """Multi-line strings render as TOML literal triple-quoted blocks."""
    assert format_value("line\nbreak") == "'''\nline\nbreak'''"

    pem = (
        "-----BEGIN EC PRIVATE KEY-----\n"
        "MHcCAQEE...\n"
        "-----END EC PRIVATE KEY-----\n"
    )
    rendered = format_value(pem)
    assert rendered.startswith("'''\n")
    assert rendered.endswith("'''")
    assert "-----BEGIN EC PRIVATE KEY-----" in rendered

    parsed = tomllib.loads(f"key = {rendered}\n")
    assert parsed["key"] == pem


def __test_format_value_multiline_with_triple_quote_fallback__():
    """Strings containing ``'''`` fall back to escaped single-line form."""
    value = "first\n'''marker'''\nlast"
    rendered = format_value(value)
    assert rendered.startswith('"') and rendered.endswith('"')
    assert "\\n" in rendered


def __test_format_value_mlstr_empty__():
    """Empty ``mlstr`` still renders as a triple-quoted block."""
    assert format_value(mlstr("")) == "'''\n'''"


def __test_format_value_mlstr_single_line__():
    """Single-line ``mlstr`` value still renders multi-line."""
    assert format_value(mlstr("hello")) == "'''\nhello'''"


def __test_mlstr_field_renders_multiline_default__(tmp_path: Path):
    """An empty ``mlstr`` default renders as a commented-out, empty triple-quoted block."""

    @dataclass
    class WithMlstr:
        """ML config"""

        api_key: str = ""
        """API key"""

        secret: mlstr = mlstr("")
        """Secret PEM block"""

    cfg_path = tmp_path / "config.toml"
    ensure_config(WithMlstr, cfg_path)

    content = cfg_path.read_text()
    assert "#secret = '''" in content
    assert "#'''" in content
    assert '#api_key = ""' in content


def __test_mlstr_field_round_trip__(tmp_path: Path):
    """Pasting a PEM into a ``mlstr`` field round-trips to triple-quoted form."""

    @dataclass
    class WithMlstr:
        """ML config"""

        secret: mlstr = mlstr("")
        """Secret PEM block"""

    cfg_path = tmp_path / "config.toml"
    pem = "-----BEGIN KEY-----\nABC\n-----END KEY-----\n"

    cfg_path.write_text(f'secret = "{pem.replace(chr(10), chr(92) + "n")}"\n')
    _ensured.clear()

    inst = ensure_config(WithMlstr, cfg_path)

    assert inst.secret == pem
    assert isinstance(inst.secret, mlstr)

    content = cfg_path.read_text()
    assert "secret = '''" in content
    assert "-----BEGIN KEY-----" in content
    assert "-----END KEY-----" in content


def __test_format_value_int__():
    """``format_value`` renders integers, including zero and negatives, as bare numbers."""
    assert format_value(0) == "0"
    assert format_value(42) == "42"
    assert format_value(-7) == "-7"


def __test_format_value_float__():
    """``format_value`` renders floats while keeping ``0.0`` from collapsing to ``0``."""
    assert format_value(3.14) == "3.14"
    assert format_value(0.0) == "0.0"


def __test_format_value_bool__():
    """``format_value`` renders booleans as lowercase TOML ``true``/``false``."""
    assert format_value(True) == "true"
    assert format_value(False) == "false"


def __test_extract_field_docs__():
    """``extract_field_docs`` maps each field name to its trailing docstring."""
    docs = extract_field_docs(SampleConfig)
    assert docs["api_key"] == "API key for the service"
    assert docs["timeout"] == "Request timeout in seconds"
    assert docs["rate"] == "Rate multiplier"
    assert docs["enabled"] == "Enable the feature"


def __test_extract_field_docs_missing__():
    """``extract_field_docs`` returns an empty dict when no fields have docstrings."""
    @dataclass
    class NoDocs:
        x: int = 0
        y: str = ""

    docs = extract_field_docs(NoDocs)
    assert docs == {}


def __test_first_run_all_defaults__(tmp_path: Path):
    """First run: generates TOML with all values commented out."""
    cfg_path = tmp_path / "config.toml"
    result = ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    assert "# Sample configuration" in content
    assert '#api_key = ""' in content
    assert "#timeout = 30" in content
    assert "#rate = 1.5" in content
    assert "#enabled = false" in content

    for line in content.splitlines():
        stripped = line.strip()
        if "=" in stripped and not stripped.startswith("#"):
            pytest.fail(f"Unexpected uncommented line: {stripped}")

    assert result.api_key == ""
    assert result.timeout == 30
    assert result.rate == 1.5
    assert result.enabled is False


def __test_user_values_preserved__(tmp_path: Path):
    """User-modified values survive regeneration."""
    cfg_path = tmp_path / "config.toml"

    ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    content = content.replace('#api_key = ""', 'api_key = "my_key"')
    content = content.replace("#enabled = false", "enabled = true")
    cfg_path.write_text(content)
    _ensured.clear()

    result = ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    assert 'api_key = "my_key"' in content
    assert "enabled = true" in content
    assert "#timeout = 30" in content
    assert "#rate = 1.5" in content

    assert result.api_key == "my_key"
    assert result.enabled is True
    assert result.timeout == 30
    assert result.rate == 1.5


def __test_new_field_appears__(tmp_path: Path):
    """A new field in the dataclass appears commented in existing TOML."""
    cfg_path = tmp_path / "config.toml"

    ensure_config(MinimalConfig, cfg_path)

    content = cfg_path.read_text()
    assert '#name = "default"' in content

    cfg_path.write_text('name = "custom"\n')
    _ensured.clear()

    result = ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    assert "#timeout = 30" in content
    assert "#rate = 1.5" in content
    assert "#enabled = false" in content


def __test_removed_field_disappears__(tmp_path: Path):
    """A field removed from the dataclass disappears from TOML."""
    cfg_path = tmp_path / "config.toml"

    ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    content = content.replace("#timeout = 30", "timeout = 60")
    cfg_path.write_text(content)
    _ensured.clear()

    result = ensure_config(MinimalConfig, cfg_path)

    content = cfg_path.read_text()
    assert "timeout" not in content
    assert "api_key" not in content
    assert "rate" not in content
    assert "enabled" not in content
    assert '#name = "default"' in content


def __test_user_resets_to_default__(tmp_path: Path):
    """When user comments a field back, it stays commented."""
    cfg_path = tmp_path / "config.toml"

    ensure_config(SampleConfig, cfg_path)

    result = ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    assert "#timeout = 30" in content
    assert result.timeout == 30


def __test_type_validation__(tmp_path: Path):
    """All four types are correctly formatted and parsed."""
    cfg_path = tmp_path / "config.toml"

    cfg_path.write_text(
        'api_key = "test"\n'
        'timeout = 99\n'
        'rate = 2.718\n'
        'enabled = true\n'
    )

    result = ensure_config(SampleConfig, cfg_path)

    assert result.api_key == "test"
    assert result.timeout == 99
    assert result.rate == 2.718
    assert result.enabled is True

    content = cfg_path.read_text()
    assert 'api_key = "test"' in content
    assert "timeout = 99" in content
    assert "rate = 2.718" in content
    assert "enabled = true" in content


def __test_class_docstring_as_header__(tmp_path: Path):
    """Class docstring becomes the header comment in TOML."""
    cfg_path = tmp_path / "config.toml"
    ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    lines = content.splitlines()
    assert lines[0] == "# Sample configuration"


def __test_extra_sections_preserved__(tmp_path: Path):
    """TOML table sections not in the dataclass are preserved."""
    cfg_path = tmp_path / "config.toml"

    ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    content += '\n[binance]\napiKey = "binance_key"\nsecret = "binance_secret"\n'
    cfg_path.write_text(content)
    _ensured.clear()

    result = ensure_config(SampleConfig, cfg_path)

    content = cfg_path.read_text()
    assert "[binance]" in content
    assert 'apiKey = "binance_key"' in content
    assert 'secret = "binance_secret"' in content


@dataclass
class MapConfig:
    """Configuration with a table field"""

    api_key: str = ""
    """API key for the service"""

    symbol_map: dict = field(default_factory=dict)
    """Symbol aliases"""


@pytest.mark.parametrize("header", [
    "[symbol_map] # provider aliases",
    '["symbol_map"]',
    "[ symbol_map ]",
])
def __test_field_table_header_forms_are_not_duplicated__(tmp_path: Path, header: str):
    """A field's table section is regenerated once, whatever form its header takes."""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'{header}\nEURUSD = "EUR/USD"\n\n["binance"] # venue\nx = 1\n')

    result = ensure_config(MapConfig, cfg_path)

    parsed = tomllib.loads(cfg_path.read_text())
    assert parsed["symbol_map"] == {"EURUSD": "EUR/USD"}
    assert parsed["binance"] == {"x": 1}
    assert isinstance(result, MapConfig)
    assert result.symbol_map == {"EURUSD": "EUR/USD"}


def __test_header_like_lines_inside_values_are_not_headers__(tmp_path: Path):
    """Lines of multi-line strings and arrays that look like headers stay in their value."""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[binance]\n'
        'note = """\n[symbol_map]\ntext\n"""\n'
        'pairs = [\n[1, 2],\n]\n'
        '\n[symbol_map]\nEURUSD = "EUR/USD"\n'
    )

    ensure_config(MapConfig, cfg_path)

    parsed = tomllib.loads(cfg_path.read_text())
    assert parsed["binance"] == {"note": "[symbol_map]\ntext\n", "pairs": [[1, 2]]}
    assert parsed["symbol_map"] == {"EURUSD": "EUR/USD"}


def __test_invalid_regenerated_content_is_not_written__(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch):
    """A regenerated file that would not parse leaves the file on disk unchanged."""
    cfg_path = tmp_path / "config.toml"
    original = 'api_key = "secret"\n'
    cfg_path.write_text(original)
    monkeypatch.setattr(config_module, "generate_toml", lambda *_args: "a = 1\na = 2\n")

    result = ensure_config(SampleConfig, cfg_path)

    assert cfg_path.read_text() == original
    assert isinstance(result, SampleConfig)
    assert result.api_key == "secret"


def __test_ensure_config_returns_correct_instance__(tmp_path: Path):
    """ensure_config returns a properly typed dataclass instance."""
    cfg_path = tmp_path / "config.toml"

    cfg_path.write_text('api_key = "real_key"\ntimeout = 60\n')

    result = ensure_config(SampleConfig, cfg_path)

    assert isinstance(result, SampleConfig)
    assert result.api_key == "real_key"
    assert result.timeout == 60
    assert result.rate == 1.5
    assert result.enabled is False


def __test_generate_toml_standalone__():
    """generate_toml produces correct output without file I/O."""
    toml = generate_toml(SampleConfig)
    assert "# Sample configuration" in toml
    assert '#api_key = ""' in toml
    assert "#timeout = 30" in toml

    toml_with_user = generate_toml(SampleConfig, {"api_key": "key1", "timeout": 99})
    assert 'api_key = "key1"' in toml_with_user
    assert "timeout = 99" in toml_with_user
    assert "#rate = 1.5" in toml_with_user


def __test_parse_toml_with_comments__():
    """parse_toml_with_comments returns only uncommented values."""
    content = '# header\n#commented = 1\nactive = 2\n'
    result = parse_toml_with_comments(content)
    assert result == {"active": 2}
    assert "commented" not in result


def __test_int_to_float_coercion__(tmp_path: Path):
    """Integer TOML values are coerced to float when the field default is float."""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("rate = 3\n")

    result = ensure_config(SampleConfig, cfg_path)
    assert result.rate == 3.0
    assert isinstance(result.rate, float)


def __test_creates_parent_directories__(tmp_path: Path):
    """ensure_config creates parent directories if they don't exist."""
    cfg_path = tmp_path / "sub" / "dir" / "config.toml"
    result = ensure_config(SampleConfig, cfg_path)
    assert cfg_path.exists()
    assert isinstance(result, SampleConfig)


def __test_none_default_field__(tmp_path: Path):
    """Fields with None default are written as #key =."""

    @dataclass
    class WithNone:
        """Config with optional field"""

        name: str = "test"
        """The name"""

        tag: str | None = None
        """Optional tag"""

    cfg_path = tmp_path / "config.toml"
    ensure_config(WithNone, cfg_path)

    content = cfg_path.read_text()
    assert '#name = "test"' in content
    assert "#tag =" in content
    assert "#tag = None" not in content


def __test_idempotent_regeneration__(tmp_path: Path):
    """Running ensure_config twice with no changes produces identical files."""
    cfg_path = tmp_path / "config.toml"

    ensure_config(SampleConfig, cfg_path)
    content1 = cfg_path.read_text()

    ensure_config(SampleConfig, cfg_path)
    content2 = cfg_path.read_text()

    assert content1 == content2


def __test_unchanged_file_is_not_rewritten__(tmp_path: Path):
    """A file regeneration would leave unchanged is not written again."""
    cfg_path = tmp_path / "config.toml"
    ensure_config(SampleConfig, cfg_path)
    content = cfg_path.read_text().replace('#api_key = ""', 'api_key = "secret"')
    cfg_path.write_text(content)
    before = cfg_path.stat()
    _ensured.clear()

    ensure_config(SampleConfig, cfg_path)

    after = cfg_path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert cfg_path.read_text() == content


@pytest.mark.skipif(sys.platform == "win32", reason="creating a symlink needs privileges on Windows")
def __test_changed_file_is_replaced_through_its_symlink__(tmp_path: Path):
    """A regenerated file replaces the symlink's target: the link and the file mode stay."""
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_path = real_dir / "config.toml"
    real_path.write_text('api_key = "secret"\n')
    # Not the 0o600 a fresh temporary file is created with
    real_path.chmod(0o640)
    link_path = tmp_path / "config.toml"
    link_path.symlink_to(real_path)

    result = ensure_config(SampleConfig, link_path)

    assert link_path.is_symlink()
    content = real_path.read_text()
    assert 'api_key = "secret"' in content
    assert "#timeout = 30" in content
    assert stat.S_IMODE(real_path.stat().st_mode) == 0o640
    assert [p.name for p in real_dir.iterdir()] == ["config.toml"]
    assert isinstance(result, SampleConfig)
    assert result.api_key == "secret"


def __test_hard_linked_file_is_written_in_place__(tmp_path: Path):
    """A file with another hard link is rewritten in place, so both links see the change."""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('api_key = "secret"\n')
    other_path = tmp_path / "other.toml"
    other_path.hardlink_to(cfg_path)
    inode = cfg_path.stat().st_ino

    ensure_config(SampleConfig, cfg_path)

    assert cfg_path.stat().st_ino == inode
    content = other_path.read_text()
    assert 'api_key = "secret"' in content
    assert "#timeout = 30" in content


@dataclass
class ChildSampleConfig(SampleConfig):
    """Subclass of the sample configuration"""

    account: str = ""
    """Account name"""


def __test_subclass_does_not_reuse_parent_instance__(tmp_path: Path):
    """A subclass reads and creates its own file after its parent was loaded."""
    ensure_config(SampleConfig, tmp_path / "base.toml")
    (tmp_path / "child.toml").write_text('api_key = "child-key"\naccount = "child-account"\n')

    child = ensure_config(ChildSampleConfig, tmp_path / "child.toml")
    assert isinstance(child, ChildSampleConfig)
    assert child.api_key == "child-key"
    assert child.account == "child-account"

    created = ensure_config(ChildSampleConfig, tmp_path / "child2.toml")
    assert isinstance(created, ChildSampleConfig)
    assert created is not child
    assert (tmp_path / "child2.toml").exists()


def __test_second_file_gets_its_own_instance__(tmp_path: Path):
    """The same class loaded from two files returns one instance per file."""
    (tmp_path / "a.toml").write_text('api_key = "from-a"\n')
    (tmp_path / "b.toml").write_text('api_key = "from-b"\n')

    a = ensure_config(SampleConfig, tmp_path / "a.toml")
    b = ensure_config(SampleConfig, tmp_path / "b.toml")
    assert isinstance(a, SampleConfig) and isinstance(b, SampleConfig)
    assert a.api_key == "from-a"
    assert b.api_key == "from-b"
    assert ensure_config(SampleConfig, tmp_path / "a.toml") is a
    assert ensure_config(SampleConfig, tmp_path / "sub" / ".." / "a.toml") is a

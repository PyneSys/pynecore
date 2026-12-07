<!--
---
weight: 1104
title: "Testing System"
description: "Understand PyneCore's testing system, where test scripts run as Pyne code. Review the test structure and how the framework checks behavior in its own runtime."
icon: "science"
date: "2025-03-31"
lastmod: "2026-12-07"
draft: false
toc: true
categories: ["Development"]
tags: ["testing", "pytest", "infrastructure", "quality-assurance", "ast", "reference-data"]
---
-->

# Testing System Overview

## Introduction

The PyneCore testing system is a comprehensive framework that ensures the proper functioning of the TradingView Pine Script compatible Python implementation. The unique aspect of the testing system is that **the tests themselves are Pyne code**, which the PyneCore system runs, thus ensuring testing in a real usage environment. This "dogfooding" approach allows the tests to use exactly the same environment that end users will use.

## Testing System Architecture

The testing system is built around the following main components:

1. **Directory Structure**: Tests are organized in a hierarchical directory structure that reflects the system components
2. **Pytest Extensions**: Custom pytest fixtures, hooks, and extensions
3. **Test Cases**: Individual test files that also function as real Pyne code
4. **Reference Data**: Expected outputs and transformed code examples for verification
5. **Fixtures and Utilities**: Helper functions and test data sources

### Directory Structure

```
pynecore/tests/
├── conftest.py                     # Pytest configuration, fixtures and the tree reporter
├── t00_pynecore/                   # PyneCore System Tests
│   ├── data/                       # Data shared by several categories below
│   ├── t00_transform/              # AST Transformation
│   │   ├── t00_golden_output/      # Golden transform output (with data/ snapshots)
│   │   ├── t10_slot_state/ t11_call_sites/
│   │   ├── ...
│   │   └── t80_native_parity/      # Native transform parity
│   ├── t10_runtime_state/ t11_na_semantics/ t12_dispatch/ t13_modules/
│   ├── t20_script_runner/ t21_calendar/
│   ├── t30_providers/ t31_data/
│   ├── t40_live/
│   ├── t50_broker/                 # Broker, in ten sub-categories
│   └── t60_analysis/ t61_cli/ t62_codes/
├── t01_lib/                        # Library Tests
│   ├── t00_base/ t01_timeframe/ t02_session/ t03_time/ ... t09_color/
│   ├── t10_drawing/ t11_viz/
│   ├── t20_ta/
│   ├── t30_strategy/               # Strategy, in ten sub-categories
│   └── t40_security/               # Security, in thirteen sub-categories
└── t99_harness/                    # Test Harness Self-Tests
```

Every directory is a category. Its `__init__.py` docstring is the category heading the test runner prints, so a new directory needs one.

Directories and files are numbered like the lines of an old BASIC program: the tens digit of a directory groups related categories (`t10_runtime_state` and `t11_na_semantics` belong together, `t20_script_runner` starts the next group), and the gaps leave room to insert a new category next to its relatives without renumbering the others. A test file is `test_NNN_<topic>.py`; its number is unique within its directory, and a new file takes a free number next to the files it relates to.

Data files live in a `data/` directory next to the tests that read them. A file shared by sibling categories lives once in the `data/` directory of their common parent: `csv_reader` and `file_reader` (with `subdir="data"`) search from the script's directory upwards to the tests root.

The structure uses a prefix naming convention (`t00_`, `t01_`) to control the test execution order, ensuring that dependencies are tested before dependent features.

## Tests as Pyne Code

In the PyneCore testing system, every test file is also valid Pyne code that the system can run. This is implemented as follows:

1. Each test file starts with the `"""@pyne"""` annotation, indicating it is Pyne code.
2. The test files contain a `main()` function that runs as real Pyne code.
3. They also contain one or more `__test_*__` functions that are the test functions run by pytest.

This unique approach allows:
- The test code to behave as real Pyne code
- The PyneCore system to use its own functionality for its own tests
- Tests to run in exactly the same environment as real user code

## Test Docstring Convention

Every `__test_*__` function is documented by its docstring, and the test runner (the tree reporter in `conftest.py`) prints that documentation next to the test result. To keep the output readable, the docstring follows a strict layout:

1. **First line — a concise one-line summary.** This is the *only* line shown in the test runner output. Keep it short and self-contained: it must read as a complete description of what the test guards, not as the opening fragment of a longer sentence.
2. **One blank line.**
3. **Optional detailed description.** Any number of paragraphs explaining the rationale, the invariant under test, the phases of the scenario, etc. This is documentation for whoever reads or maintains the test; it never appears in the runner output.

```python
def __test_modify_rejected_restores_pre_modify_active_intent__(tmp_path):
    """Rejected modify restores the pre-modify active intent so the next diff re-emits modify_entry.

    Preserving the slot would leave it pointing at the NEW intent, so the
    next sync would see Pine == active, the diff would stay silent, and the
    exchange order would be stranded on the OLD parameters. The rejected
    branch restores the snapshot stashed by ``_park_pending(..., old_intent=old)``.
    """
    ...
```

The runner renders only the summary: the first paragraph of the docstring, joined into one line with its reStructuredText markup stripped. Write it to fit on one line anyway, because a wrapped summary prints as one overlong line.

A default run prints the suite as a tree. Each directory's `__init__.py` docstring names its category (the `tNN_` prefix of the directory only orders the categories), the first line of a test module's docstring (after `@pyne`) is the title of the file, and every test prints one line with its result and summary. A parametrized test prints its summary once, with one line per case below it, named by the case's [parameter id](writing-tests.md#parameter-ids). A file with a single test prints no title of its own, and a test that runs for a second or more shows its duration. `-v`, `-q` and an xdist run (`-n`) keep pytest's own output.

## Test Categories and Types

Tests are organized into several main categories, each with its own verification methodology:

### 1. AST Transformation Tests

These tests verify that Python code with Pyne annotations is correctly transformed into Python code that mimics Pine Script behavior. The process involves:

1. The original code is transformed through the AST transformation pipeline
2. The transformed code is compared against reference examples
3. The test fails if the transformation doesn't match the expected output

Example test:
```python
def __test_simple_persistent__(ast_transformed_code, file_reader, log):
    """ Simple Persistent """
    try:
        assert ast_transformed_code == file_reader(subdir="data", suffix="_ast_modified.py")
    except AssertionError:
        log.error("AST transformed code:\n%s\n", ast_transformed_code)
        log.warning("Expected code:\n%s\n", file_reader(subdir="data", suffix="_ast_modified.py"))
        raise
```

This type of test ensures that:
- Persistent variables are correctly converted to state-vector slots
- Series objects are properly managed
- Function isolation is applied correctly
- Import statements are normalized
- Library calls are properly transformed

### 2. CSV and Data-Based Tests

These tests check the execution of Pyne code on real data and compare their output with expected values. The test outputs are compared with pre-calculated reference values stored in a CSV file:

```python
def __test_sma__(csv_reader, runner, dict_comparator, log):
    """ SMA """
    with csv_reader('ma.csv', subdir="data") as cr:
        for i, (candle, plot) in enumerate(runner(cr).run_iter()):
            dict_comparator(plot, candle.extra_fields)
            if i > 100:
                break
```

In the CSV files, the columns of expected results match the names of the values calculated by the Pyne code (e.g., "ta.sma(close, 10)"), making comparison automated. These columns often contain actual values exported from TradingView that serve as references.

### 3. Log Output Tests

Some functionality is tested by checking the logged output. These tests compare the log outputs generated by the Pyne code with an expected log output:

```python
def __test_with_log_comparison__(log_comparator, runner, csv_reader):
    """ Log comparison """
    expected_log = """
    [2023-01-01 00:00:00 DEBUG] Function called with value: 42
    [2023-01-01 00:00:01 INFO] Calculation result: 84
    """
    with log_comparator(expected_log) as _:
        with csv_reader('example.csv', subdir="data") as cr:
            for _ in runner(cr).run_iter():
                pass
```

These tests are particularly useful for functionality that primarily generates log outputs or where the content of logged values is important.

### 4. Strategy Tests

Strategy tests verify the PyneCore strategy handling capabilities, which involve executing trading strategies and collecting trading results:

```python
def __test_strat_barupdown__(csv_reader, runner, strat_equity_comparator, log):
    """ BarUpDn """
    with csv_reader('strat_ohlcv.csv', subdir="data") as cr, \
            csv_reader('barupdown.csv', subdir="data") as cr_equity:
        r = runner(cr, syminfo_override=dict(timezone="US/Eastern"))
        equity_iter = iter(cr_equity)
        for i, (candle, plot, new_closed_trades) in enumerate(r.run_iter()):
            for trade in new_closed_trades:
                good_entry = next(equity_iter)
                good_exit = next(equity_iter)
                strat_equity_comparator(trade, good_entry.extra_fields, good_exit.extra_fields)
```

These tests often use CSV reference data that contains expected trading signals, entry/exit points, and strategy performance metrics.

## Default and Exhaustive Runs

`pytest.ini` deselects two markers from every run unless the command line asks for them:

| Marker       | What it marks                                                         | Run it with      |
|--------------|-----------------------------------------------------------------------|------------------|
| `live`       | Tests that connect to live exchange websockets                        | `-m live`        |
| `exhaustive` | The full product of a generated test matrix, beyond its default slice | `-m exhaustive`  |

A `-m` on the command line replaces the default `-m "not live and not exhaustive"`, so `-m exhaustive` runs only the exhaustive cases and `-m ""` runs everything in the selected files.

### Generated matrices: a pairwise slice by default, the full product on demand

A test that crosses several independent dimensions (state, event order, crash point, ...) generates its cases with `itertools.product`. The full product can be tens of thousands of cases, and most of them walk the same code paths. Such a matrix keeps a **pairwise slice** in the default run: a deterministic greedy subset in which every value pair of any two dimensions occurs at least once. Every other case carries the `exhaustive` marker. The slice keeps the harness and the common interactions covered on every run. The full product proves that no combination of three or more dimensions breaks an invariant.

When you add a matrix that grows beyond a few hundred cases, build it the same way: generate the combinations, take the pairwise slice for the default run, and mark the rest `exhaustive`.

### Other exhaustive sweeps: a derived subset by default

The same split applies to tests that walk a whole input space rather than a product of dimensions:

- **Numeric sweeps.** The `math.log` and `math.log10` ulp tests (`t01_lib/t04_math/test_009`, `test_017`) check every argument of a dense grid over the price range in their `exhaustive` form. The default run checks a sample: every binade's edges and evenly spaced mantissas, the dense near-1 window, the clusters below the points where the result's ulp halves, and the arguments the sweep found closest to the tolerance. Fault injection into the kernel showed that the sample catches every fault the sweep catches.
- **Crash-at-every-write scenarios.** The broker storage crash tests (`t50_broker/t30_sync_engine/test_042_engine_storage_crash_matrix.py`) record which Core code issued each store write. The default run crashes at the first write of each distinct site, and every other write is marked `exhaustive`. The subset is derived from the run, not hand-picked, so it follows code changes.

Whatever the shape, the default subset must be derived (never a list of hand-picked indices that silently rots), must cover every distinct path the full sweep reaches, and the full sweep must stay runnable with `-m exhaustive`.

### The fill-evidence hold matrix

`__test_the_fill_evidence_hold_matrix__` in `tests/t00_pynecore/t50_broker/t30_sync_engine/test_063_fill_evidence_hold_matrix.py` crosses every state of the broker engine's fill-evidence hold (`_FillEvidenceHold` in `core/broker/sync_engine.py`) with the next arrival, the strategy's next action (a market reversal under another id and a `strategy.close_all` included, which act on a simulated venue), the partial-bracket mode, the timing, a crash and the venue's truth; a hold that ends in its expiry quarantine is then recovered by the bot itself from the venue's order record (the execution booked exactly once, the hold's quarantine cause ended exactly when the venue holds what the book holds). The harness's reconcile runs the engine's own recovery steps (`_expire_fill_evidence_holds`, `_recover_held_executions`, `_resolve_entry_block_causes`), and its resume only stamps the request: no operator statement settles a hold. The default run takes 181 cases out of 42108. The full product takes a few minutes with `-n 8` (about three and a half on an 8-core machine).

Run the full matrix when a change touches any of these:

- the hold, its settlement, its expiry quarantine or the execution awaiting booking (`_defer_entry_terminal_without_fill_evidence`, `_settle_fill_evidence`, `_await_reported_execution`, `_expire_fill_evidence_holds`, `_hold_entry_awaiting_fill_evidence` and the helpers they call in `sync_engine.py`);
- the stored hold and arrival rows (`ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND`, `ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND` in `core/broker/storage.py`) or their restore on restart (`_restore_fill_evidence_holds`);
- how the engine routes an order event that reports an execution without its fill (terminal events, cumulative quantities, cancel-tentative entries);
- the software partial-bracket engine's handling of a held entry's pending legs;
- the dispatches that wait for a held entry's evidence or close the venue position over an expired hold (`_wait_for_unresolved_execution`, `_close_of_expired_hold`, `_close_held_exposure_from_venue`, `_split_held_execution_close_fill`), and the stored close (`HELD_EXECUTION_CLOSE_EVENT_KIND`);
- the bot's own recovery of an expired hold and the end of its quarantine cause (`_recover_held_executions`, `_fetch_order_execution` and its contract check `_order_execution_violation`, `_apply_recovered_execution`, `_absorb_repeated_venue_total`, `_resolve_entry_block_causes`, `end_quarantine_cause`), and the resize of a held-back dispatch (`_resize_waited_dispatch`).

Also run it before a PyneCore release that changes `core/broker/`, and when a default-slice case of the matrix fails: the failing pair usually has neighbours in the full product that show the shape of the bug.

```bash
cd pynecore && source ../venv/bin/activate && \
  pytest -n 8 -m exhaustive tests/t00_pynecore/t50_broker/t30_sync_engine/test_063_fill_evidence_hold_matrix.py
```

## Key Testing Components

### Fixtures and Utilities

The testing system provides powerful fixtures that simplify test creation:

#### 1. `ast_transformed_code`

This fixture captures the transformed AST code for verification against reference examples. It applies all transformations that would occur during normal execution.

#### 2. `runner`

Creates a `ScriptRunner` instance that executes Pyne code on a given data series, enabling bar-by-bar execution testing.

#### 3. `dict_comparator`

Compares dictionaries of values with special handling for numerical values (using `math.isclose()`) and NA values.

The interesting aspect of `dict_comparator` is that it takes into account floating-point imprecision and compares numbers with appropriate tolerance, which is essential for proper testing of numerical library functions.

#### 4. `log_comparator`

Compares log outputs against reference logs, with special handling for date/time and floating-point precision.

#### 5. `file_reader` and `csv_reader`

Utilities for reading reference files and CSV data for tests.

## Integration of Tests and PyneCore System

The testing system tightly integrates with the PyneCore runtime system. This is implemented as follows:

```python
@pytest.fixture(scope="function")
def runner(script_path, module_key, syminfo):
    # ... setup code ...
    def _runner(ohlcv_iter, syminfo_override=None, *, syminfo_path=None):
        # ... Create script runner ...
        r = ScriptRunner(script_path, ohlcv_iter, syminfo)
        # ... Clean up and reload modules ...
        return r
    return _runner
```

This allows tests to execute scripts bar-by-bar, just as they would run in a real trading environment.

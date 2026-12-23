<!--
---
weight: 1107
title: "Writing Tests"
description: "Rules for adding, changing and removing PyneCore tests: where a test goes, what makes it able to fail, data files, speed, isolation and the checks that keep the suite tidy."
icon: "rule"
date: "2026-12-06"
lastmod: "2026-12-07"
draft: false
toc: true
categories: ["Development"]
tags: ["testing", "pytest", "guidelines", "best-practices", "contributing"]
---
-->

# Writing Tests

These rules apply to everyone who adds or changes a test in `pynecore/tests/`, people and coding agents alike. They come from a review of the whole suite (December 2026) that kept finding the same problems:

- tests that could not fail;
- the same fact tested several times;
- files that grew past 20 000 lines;
- a flat directory nobody could navigate.

The [Testing System](testing-system.md) page explains how the suite works. This page says how to add to it.

## Before you write a test

1. **Find the existing tests of the behavior.** Search the tree for the function, the builtin or the error you are about to test (`grep -rn "<name>" tests/`). If a test already pins the same fact, extend it with a new parameter case or one more assert instead of adding a sibling.
2. **Decide what the test proves.** Write the one-line docstring first, for example: "A partial close removes only its entry-fee share from the remaining trade." If you cannot say it in one line, it is two tests.
3. **Pick the category by the subject, not by the bug.** A regression test for a broker bug goes next to the other tests of that broker component, not into a new "regressions" file.

## Where a test goes

- **Categories.** The tree is organised by subject (see the [directory structure](testing-system.md#directory-structure)). Every directory is a category, and its `__init__.py` docstring is the heading the test runner prints. Put a test into an existing file of the matching category when one covers the same topic; create a new file when the topic is new.
- **New directories.** A new directory needs an `__init__.py` with a docstring heading (`""" Trailing Stops """`). Name it `tNN_<topic>`.
- **Numbering, like the lines of an old BASIC program.** The tens digit of a directory number groups related categories (`t10_runtime_state`, `t11_na_semantics`), and the gaps between the groups leave room to insert a category next to its relatives. Never renumber the existing ones to make room.
- **File names.** A test file is `test_NNN_<topic>.py`; builtins tested together are joined with `+` (`test_131_falling+rising.py`). The number is unique within its directory. A new file takes a free number next to the files it relates to, not the next number at the end. A file split in two keeps its number, and the new part takes a free number right after it.
- **File titles.** The first line of the module docstring is the file's title, and the runner prints it above the file's tests. In a `@pyne` file the title goes on the line after `@pyne`.
- **Size limit.** Split a file by sub-topic before it passes about 1500 lines or 60 test functions.
- **Shared helpers.** Helpers used by several files of one directory go into a private module of that directory (`_harness.py`) or into its `conftest.py`. Never copy them between files, and do not import another category's private module when a shared parent module would do.

## Every test must be able to fail

A test that passes whatever the code does is worse than no test: it reports coverage that does not exist. The review found each of the following in the suite.

- **Assert the exact outcome.** Not `assert a == 0 or a == 1`, not just "no exception was raised" when there is a result to check, and not `x == x`.
- **Test behavior, not structure.** No `hasattr` checks and no tests that grep a docstring. For an abstract class, instantiate it and expect a `TypeError` instead of asserting that it is abstract.
- **Use an input that would show the property missing.** A same-context security test must prove that no child process was spawned, not count a cleanup call that runs either way. A slippage test must compare fill prices, because profit percentages alone pass with zero slippage.
- **Make reference comparisons count.** When a loop skips `na` rows or stops at the shorter of two sequences, assert the number of rows compared (`compared > 0`, or the exact count).
- **Match the reference data to the script.** A TradingView export made with `initial_capital=1000000` only pins a script that runs with that capital.
- **Prove the guard.** When a test exists to catch a specific regression, break the code or the input once and watch the test fail before you commit it.
- **Pin formats that other systems depend on** (client order ids, hashes, file layouts) with golden values. "The same input gives the same output in one process" pins nothing.

## Docstrings

- Every `__test_*__` function has a docstring. Its first line is a self-contained sentence stating the fact the test guards, at most about 90 characters. The test runner prints only the first paragraph, so it must be a single line.
- Details (the scenario, the incident behind the test, measured values) go into further paragraphs after a blank line.
- Refer to other tests by file and function name, never by line number.

## Parameter ids

A parametrized test prints its summary once and each case on its own line, by its parameter id. The id is also what `-v`, a failure header and `-k` show, so it names the case: a short `snake_case` label (`helper_fed_bool`, `cancel_without_pine_id`), or the value itself when that is short and says it all (`nan`, `1D`, `close > open`).

Without an explicit id, pytest builds one from the values: a source snippet goes in whole with its newlines escaped, an empty string leaves an empty label, and any other object is numbered (`args0`). So when a value is code, an empty string, a long number or an object, give the case an id with `pytest.param(..., id='...')` or `ids=[...]`.

A test parametrized over test files names each case by its path below `tests/`, not by the bare file name: the file numbers restart in every directory, so a list of bare names reads out of order and hides the category (`t01_lib/t40_security/t00_basics/001_advance_decline_ratio`, not `test_001_advance_decline_ratio`).

## Data files

- **Location.** Data lives in a `data/` directory next to the tests that read it. A file shared by sibling categories lives once in the `data/` directory of their common parent. `csv_reader` and `file_reader` with `subdir="data"` search upwards from the script's directory. A direct `Path(__file__).parent / 'data'` read does not, so read data through the fixtures.
- **Naming.** A data file that belongs to one script carries the script's name (`data/test_NNN_name.csv`) and is renamed with it.
- **No dead files.** Do not commit files no test reads: sidecar `.toml` files nothing loads, snapshots of deleted tests, generated probes.
- **Finding other files.** When a test must find another test module or the repository root, look it up by name or walk up to a known marker. A `parents[N]` index or a hard-coded sibling path breaks silently when the file moves.

## Speed

- **Default run.** `pytest tests -n 8` must stay fast. A single test should take well under a second, and the tree reporter prints the duration of every test that takes 1 s or more.
- **Exhaustive cases.** A generated matrix, an every-write crash sweep or a dense numeric sweep runs a derived subset by default and the full set under the `exhaustive` marker. See [Default and Exhaustive Runs](testing-system.md).
  - The subset is derived (a pairwise slice, the first write of each write site, a per-binade sample), never a list of hand-picked indices.
  - The subset must reach every distinct path the full set reaches.
- **Network.** Tests that reach the network carry the `live` marker; the default run is offline.
- **Time.** Never wait for real time. Patch the time constant or the clock with `monkeypatch`. If production code hard-codes a timer, turn it into a module-level constant read at use time; the production value stays.
- **Many small modules.** A test that has to process many modules, such as the whole `@pyne` corpus, is parametrized over them so that `pytest -n` spreads the work. One module-scoped fixture does it all on one worker.

## Isolation and determinism

- **Global state.** A test must not leave global state behind for later tests: module-level settings, registries, environment variables. Use `monkeypatch` or a fixture that restores the state. Two script-wide states are reset automatically around every test, because a real process never runs a second script: the `syminfo` module, which a script run loads, and the script timeframe, which importing a script publishes.
- **Temporary files.** They go to `tmp_path`, never into the tree.
- **Event order.** A test checks the order or the content of events, not on which side of an asynchronous boundary they happen to arrive. For example, a live bar can arrive before or after the `LIVE_TRANSITION` sentinel depending on load.
- **Flakiness.** A timing-sensitive test is run many times in parallel (`seq 1 200 | xargs -P 8 ...`) before it is trusted.

## `@pyne` test scripts

Test files whose module docstring starts with `@pyne` are Pyne code, and an external compiler compiles their `main()`. Keep `main()` and everything it calls plain Pyne code, and name module-level helpers used only by the tests `__test_helper_<name>` (see the [Testing System](testing-system.md) page). Every transform test module is also an input of the native parity corpus. Deleting one removes compiler coverage, so when its tests go, keep its source cases.

## Changing, moving and removing tests

- **Never weaken a test to make it pass.** A failing test is either right, and then the code needs fixing, or wrong about the intended behavior, and then the test changes and the change says why.
- **Remove a test only when another test covers every assert of it.** Read both. When the kept test misses one assert, move that assert first.
- **Merge tests that differ only in input** into one parametrized test.
- **Moving or splitting files must not change the test set.** Collect before and after (`pytest --collect-only -q`) and compare the function names and parameters. Update every reference to the old path: the native parity corpus, `pyproject.toml`, the release workflow and the docs name test paths.

## Checks

`tests/t99_harness/test_002_suite_conventions.py` fails in any of these cases:

- a category directory is misnamed or has no heading;
- a test file is not `test_NNN_<topic>.py` or reuses a number of its directory;
- a test file has no title or a wrapped one;
- a test has no docstring or a wrapped summary;
- a broker test file that constructs a `ScriptRunner` binds a stand-in as `lib._script`: the runner binds the script itself, and a stand-in hides a start that needs it too early.

`tests/conftest.py` fails a parametrized case at setup when its id is escaped text (a newline or a non-ASCII character in a string value), is longer than 90 characters, numbers a value (`args0`), takes a blank string value as its label, or is a bare test file name (`test_001_name`).

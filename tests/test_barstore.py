"""Closed count bars survive a restart.

Chris: "everytime i reset or restart the page all the ticks charts
candles disappear and i have to start over from scratch".

THE CLAIM UNDER TEST IS THE WHOLE POINT: feed a tape, throw the
process away, start again, and the chart still has its history.
Everything else here exists to stop that passing for the wrong
reason.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

SRC = pathlib.Path(__file__).resolve().parent.parent / "liqmap"
sys.path.insert(0, str(SRC.parent))

from liqmap.barstore import BarStore  # noqa: E402
from liqmap.fusedbar import FusedBars  # noqa: E402
from liqmap.tickbar import TickBars  # noqa: E402


def feed_ticks(b, n, px=6800.0, step=0.25, t0=0.0):
    t = t0
    for i in range(n):
        t += 0.05
        b.on_trade(t, px + (i % 40) * step, 2.0, "B" if i % 2 else "A")
    return b


def feed_fused(b, n, px=6800.0, t0=0.0):
    tick = 250_000_000
    t, p = t0, px
    for i in range(n):
        t += 0.05
        p += 0.25 if i % 3 else -0.25
        b.on_book(t, int(p * 1e9), 100, int(p * 1e9) + tick, 100)
        b.on_trade(t, p, 2.0, "B" if i % 2 else "A")
    return b


@pytest.fixture()
def store(tmp_path):
    s = BarStore(tmp_path / "bars.db")
    yield s
    s.stop()


class TestItSuggestsAndDoesNotExecute:
    """The standing rule for every module in this package."""

    def test_there_is_no_order_path_in_it(self):
        tree = ast.parse((SRC / "barstore.py").read_text())
        names = {n.name for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for bad in ("submit", "execute", "place", "order"):
            assert bad not in names, bad


class TestOnlyFinishedBarsAreKept:
    """THE ORIGINAL OBJECTION WAS RIGHT ABOUT THE FORMING BAR.

    A count bar is defined by the prints that built it, so a
    half-built one cannot be resumed from a row. That argument is
    about the bar in progress; a closed bar is final and has
    nothing left to resume.
    """

    def test_the_forming_bar_is_never_written(self, store):
        b = TickBars(per_bar=100)
        b.on_close = lambda row: store.save("ES", "tick", 100, 0, row)
        feed_ticks(b, 250)          # two closes, fifty prints live
        store.flush()
        got = store.load("ES", "tick", 100, 0)
        assert len(got) == 2, got
        for r in got:
            assert r["closed"] is True, r
            assert r.get("live") is False, r

    def test_what_comes_back_says_it_was_restored(self, store):
        b = TickBars(per_bar=100)
        b.on_close = lambda row: store.save("ES", "tick", 100, 0, row)
        feed_ticks(b, 200)
        store.flush()
        assert all(r["restored"] for r in store.load("ES", "tick", 100, 0))

    def test_a_restored_bar_is_not_drawn_as_the_live_one(self, store):
        """A restored row that looked live would be read as the
        candle in progress, which is the one thing it is not."""
        b = TickBars(per_bar=100)
        b.on_close = lambda row: store.save("ES", "tick", 100, 0, row)
        feed_ticks(b, 200)
        store.flush()

        fresh = TickBars(per_bar=100)
        fresh.restored = store.load("ES", "tick", 100, 0)
        rows = fresh.rows(limit=50, include_live=True)
        assert rows, rows
        assert all(r.get("closed") for r in rows), rows


class TestTheChartComesBack:
    """THE CLAIM. Feed, discard, restart, and the history is there."""

    def test_tick_bars_survive_a_restart(self, tmp_path):
        st = BarStore(tmp_path / "b.db")
        a = TickBars(per_bar=100)
        a.on_close = lambda row: st.save("ES", "tick", 100, 0, row)
        feed_ticks(a, 520)
        st.flush()
        before = a.rows(limit=200, include_live=False)
        assert len(before) == 5, len(before)
        st.stop()

        # THE PROCESS IS GONE. New store, new builder, nothing in
        # memory carried across.
        st2 = BarStore(tmp_path / "b.db")
        b = TickBars(per_bar=100)
        b.restored = st2.load("ES", "tick", 100, 0)
        after = b.rows(limit=200, include_live=False)
        st2.stop()

        assert len(after) == len(before), (len(after), len(before))
        for x, y in zip(before, after):
            for k in ("ts", "o", "h", "l", "c", "v"):
                assert x[k] == y[k], (k, x, y)

    def test_fused_bars_survive_a_restart(self, tmp_path):
        st = BarStore(tmp_path / "b.db")
        a = FusedBars(tick_target=120, ofi_target=1)
        a.on_close = lambda row: st.save("ES", "fused", 5000, 2000, row)
        feed_fused(a, 700)
        st.flush()
        before = a.rows(limit=200, include_live=False)
        assert len(before) >= 4, len(before)
        st.stop()

        st2 = BarStore(tmp_path / "b.db")
        b = FusedBars(tick_target=120, ofi_target=1)
        b.restored = st2.load("ES", "fused", 5000, 2000)
        after = b.rows(limit=200, include_live=False)
        st2.stop()
        assert [r["ts"] for r in after] == [r["ts"] for r in before]

    def test_the_new_session_keeps_building_on_top(self, tmp_path):
        """History THEN the live tape, in one series. A restart
        that appended its new bars underneath the old ones would
        draw a chart that runs backwards in the middle."""
        st = BarStore(tmp_path / "b.db")
        a = TickBars(per_bar=100)
        a.on_close = lambda row: st.save("ES", "tick", 100, 0, row)
        feed_ticks(a, 300, t0=0.0)
        st.flush()
        st.stop()

        st2 = BarStore(tmp_path / "b.db")
        b = TickBars(per_bar=100)
        b.restored = st2.load("ES", "tick", 100, 0)
        b.on_close = lambda row: st2.save("ES", "tick", 100, 0, row)
        feed_ticks(b, 300, t0=10_000.0)
        rows = b.rows(limit=200, include_live=False)
        st2.stop()

        ts = [r["ts"] for r in rows]
        assert ts == sorted(ts), ts
        assert len(rows) == 6, len(rows)


class TestSeriesDoNotMix:
    """A 5,000-print bar and a 5,000x2,000 fused bar are different
    series. One restoring into the other would put another
    instrument's candles on the chart."""

    def test_sizes_are_kept_apart(self, store):
        store.save("ES", "tick", 100, 0, {"ts": 1.0, "o": 1, "c": 2})
        store.save("ES", "tick", 500, 0, {"ts": 1.0, "o": 9, "c": 9})
        store.flush()
        assert len(store.load("ES", "tick", 100, 0)) == 1
        assert store.load("ES", "tick", 100, 0)[0]["o"] == 1
        assert store.load("ES", "tick", 500, 0)[0]["o"] == 9

    def test_kinds_are_kept_apart(self, store):
        store.save("ES", "tick", 5000, 0, {"ts": 1.0, "o": 1})
        store.save("ES", "fused", 5000, 2000, {"ts": 1.0, "o": 2})
        store.flush()
        assert store.load("ES", "tick", 5000, 0)[0]["o"] == 1
        assert store.load("ES", "fused", 5000, 2000)[0]["o"] == 2

    def test_the_clock_cut_series_is_its_own(self, store):
        """The same tick size cut at 5 and 15 minutes are two
        different series and must not share rows."""
        store.save("ES", "tick_timed", 1000, 300, {"ts": 1.0, "o": 1})
        store.save("ES", "tick_timed", 1000, 900, {"ts": 1.0, "o": 2})
        store.flush()
        assert store.load("ES", "tick_timed", 1000, 300)[0]["o"] == 1
        assert store.load("ES", "tick_timed", 1000, 900)[0]["o"] == 2

    def test_symbols_are_kept_apart(self, store):
        store.save("ES", "tick", 100, 0, {"ts": 1.0, "o": 1})
        store.save("NQ", "tick", 100, 0, {"ts": 1.0, "o": 2})
        store.flush()
        assert store.load("ES", "tick", 100, 0)[0]["o"] == 1
        assert store.load("NQ", "tick", 100, 0)[0]["o"] == 2


class TestItIsOrderedAndBounded:

    def test_it_comes_back_oldest_first(self, store):
        for n in range(5):
            store.save("ES", "tick", 100, 0, {"ts": float(n), "o": n})
        store.flush()
        got = store.load("ES", "tick", 100, 0)
        assert [r["ts"] for r in got] == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_the_newest_are_the_ones_kept(self, tmp_path):
        st = BarStore(tmp_path / "b.db", keep=5)
        for n in range(20):
            st.save("ES", "tick", 100, 0, {"ts": float(n), "o": n})
        st.flush()
        got = st.load("ES", "tick", 100, 0)
        st.stop()
        assert [r["ts"] for r in got] == [15.0, 16.0, 17.0, 18.0, 19.0]

    def test_the_file_does_not_grow_without_bound(self, tmp_path):
        st = BarStore(tmp_path / "b.db", keep=10)
        for n in range(400):
            st.save("ES", "tick", 100, 0, {"ts": float(n), "o": n})
        st.flush()
        total = sum(st.counts().values())
        st.stop()
        assert total <= 10, total

    def test_the_same_bar_twice_is_one_row(self, store):
        store.save("ES", "tick", 100, 0, {"ts": 5.0, "o": 1})
        store.save("ES", "tick", 100, 0, {"ts": 5.0, "o": 2})
        store.flush()
        got = store.load("ES", "tick", 100, 0)
        assert len(got) == 1, got
        assert got[0]["o"] == 2


class TestTheFeedIsNeverTheOneThatWaits:
    """Writing happens on a background thread. A store that is
    full, slow or broken must cost history and nothing else."""

    def test_saving_does_not_block_on_a_full_queue(self, store):
        import queue as _q

        store._q = _q.Queue(maxsize=1)
        for n in range(50):
            store.save("ES", "tick", 100, 0, {"ts": float(n)})
        assert store.dropped > 0

    def test_a_raising_hook_does_not_reach_the_tape(self):
        """The builder calls this from the ingest thread."""
        b = TickBars(per_bar=50)

        def boom(_row):
            raise RuntimeError("the disk is gone")

        b.on_close = boom
        feed_ticks(b, 200)          # must not raise
        assert len(b.rows(limit=20, include_live=False)) >= 3

    def test_no_hook_at_all_is_fine(self):
        b = TickBars(per_bar=50)
        feed_ticks(b, 200)
        assert b.on_close is None
        assert b.rows(limit=20, include_live=False)

    def test_a_broken_payload_is_skipped_not_fatal(self, store):
        store.save("ES", "tick", 100, 0, {"ts": 1.0, "o": 1})
        store.flush()
        with store._lock:
            c = store._conn()
            with c:
                c.execute("INSERT OR REPLACE INTO count_bars"
                          " (symbol, kind, a, b, start_ts, payload,"
                          "  written_at) VALUES (?,?,?,?,?,?,?)",
                          ("ES", "tick", 100, 0, 2.0, "{not json", 0.0))
        got = store.load("ES", "tick", 100, 0)
        assert len(got) == 1 and got[0]["o"] == 1


class TestTheWiringRunsOnce:
    """Loading twice would draw every restored bar twice."""

    def test_a_second_attach_does_not_double_the_history(self, tmp_path,
                                                         monkeypatch):
        from liqmap import web

        st = BarStore(tmp_path / "b.db")
        monkeypatch.setattr(web, "_BARSTORE", st, raising=False)
        for n in range(4):
            st.save("ES", "tick", 100, 0, {"ts": float(n), "o": n})
        st.flush()

        class _Tape:
            symbol = "ES"
            tickbars_timed = None
            fusedbars = None

            def __init__(self):
                self.tickbars = {100: TickBars(per_bar=100)}

        tape = _Tape()
        web._attach_barstore(tape)
        first = len(tape.tickbars[100].restored)
        web._attach_barstore(tape)
        assert len(tape.tickbars[100].restored) == first == 4
        st.stop()


class TestSilentFailuresAreNotSilent:
    """THE BUG THIS CLASS EXISTS FOR.

    The prune unpacked the wrong tuple and raised AFTER the insert
    had committed. Every bar was stored correctly, the file grew
    forever, and the only trace was a counter reading `written: 0`
    that nothing looked at. Writes that do not happen, and writes
    that half happen, have to be visible.
    """

    def test_a_clean_run_counts_its_writes_and_reports_no_errors(
            self, tmp_path):
        st = BarStore(tmp_path / "b.db", keep=50)
        for n in range(12):
            st.save("ES", "tick", 100, 0, {"ts": float(n), "o": n})
        st.flush()
        written, errors, last = st.written, st.errors, st.last_error
        st.stop()
        assert errors == 0, last
        assert written == 12, written

    def test_the_count_on_disk_matches_what_was_written(self, tmp_path):
        st = BarStore(tmp_path / "b.db", keep=50)
        for n in range(12):
            st.save("ES", "tick", 100, 0, {"ts": float(n), "o": n})
        st.flush()
        on_disk = sum(st.counts().values())
        written = st.written
        st.stop()
        assert on_disk == written == 12, (on_disk, written)


class TestTheLimitIsTakenAcrossTheJoin:
    """`rows(limit)` counts restored and live bars together. Slicing
    each side separately would hand back the oldest restored bars
    and the newest live ones with a hole between them -- a chart
    that jumps in the middle and looks like missing data."""

    def test_the_newest_survive_the_limit(self):
        b = TickBars(per_bar=100)
        b.restored = [{"ts": float(n), "o": n, "h": n, "l": n, "c": n,
                       "closed": True} for n in range(10)]
        feed_ticks(b, 500, t0=1_000.0)
        rows = b.rows(limit=6, include_live=False)
        assert len(rows) == 6, len(rows)
        ts = [r["ts"] for r in rows]
        assert ts == sorted(ts), ts
        # The newest end is this session's, not the restored run's.
        assert rows[-1]["ts"] > 1_000.0, rows[-1]

    def test_a_short_session_still_shows_restored_history(self):
        b = TickBars(per_bar=100)
        b.restored = [{"ts": float(n), "o": n, "h": n, "l": n, "c": n,
                       "closed": True} for n in range(10)]
        feed_ticks(b, 150, t0=1_000.0)
        rows = b.rows(limit=50, include_live=False)
        assert len(rows) == 11, len(rows)

    def test_no_history_behaves_exactly_as_before(self):
        b = TickBars(per_bar=100)
        feed_ticks(b, 500)
        assert b.restored == []
        assert len(b.rows(limit=3, include_live=False)) == 3


class TestNothingComesBackLookingLive:
    """Whatever is in the file, what `load` hands back is history.

    Only closed bars are ever written, so for every bar this
    actually stores the flags are already right. The stamp is
    there for the row that is wrong anyway -- an older file, a
    hand-edited one, a caller that saves the forming bar by
    mistake -- because a restored row drawn as the live candle is
    read as the market right now, which is the worst thing this
    could get wrong.
    """

    def test_a_row_that_claims_to_be_live_comes_back_closed(self, store):
        store.save("ES", "tick", 100, 0,
                   {"ts": 1.0, "o": 1, "c": 2, "closed": False,
                    "live": True})
        store.flush()
        got = store.load("ES", "tick", 100, 0)
        assert len(got) == 1, got
        assert got[0]["closed"] is True, got
        assert got[0]["live"] is False, got
        assert got[0]["restored"] is True, got

    def test_the_builder_never_draws_it_as_the_forming_bar(self, store):
        store.save("ES", "tick", 100, 0,
                   {"ts": 1.0, "o": 1, "h": 2, "l": 1, "c": 2,
                    "closed": False, "live": True})
        store.flush()
        b = TickBars(per_bar=100)
        b.restored = store.load("ES", "tick", 100, 0)
        rows = b.rows(limit=10, include_live=True)
        # No live bar has printed in this session, so every row
        # drawn must be history.
        assert all(r.get("closed") for r in rows), rows
        assert not any(r.get("live") for r in rows), rows

"""The time candle laid over the count chart.

Chris: "lets say a new 15 minute or whatever timeframe i choose
closes and opens a new time frame candle it will automatically
line up with the tick candle ... then the reader can read them
together whats happening when they are not the same itll say not
the same but when they are itll say both up or both down thats
all ... it can be a feature i turn on and off".
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

SRC = pathlib.Path(__file__).resolve().parent.parent / "liqmap"
sys.path.insert(0, str(SRC.parent))

from liqmap import tfoverlay as tf  # noqa: E402
from tests.test_cme_panels import client  # noqa: E402,F401
from tests.test_stack_strip import page_js  # noqa: E402,F401


def bar(ts, o, c, h=None, lo=None, closed=True, **kw):
    return {"ts": float(ts), "o": float(o), "c": float(c),
            "h": float(h if h is not None else max(o, c)),
            "l": float(lo if lo is not None else min(o, c)),
            "close_reason": "ticks" if closed else "", **kw}


class TestItSuggestsAndDoesNotExecute:
    """THE STANDING RULE. Every module added to this package is
    checked for it, because the one that is not checked is the one
    that gets an order router bolted to it."""

    def test_there_is_no_order_path_in_it(self):
        tree = ast.parse((SRC / "tfoverlay.py").read_text())
        names = {n.name for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for bad in ("submit", "execute", "place", "order"):
            assert bad not in names, bad

    def test_it_imports_nothing_that_can_trade(self):
        src = (SRC / "tfoverlay.py").read_text()
        for bad in ("ironbeam", "requests", "httpx", "socket"):
            assert bad not in src.lower(), bad


class TestTheBucketsLineUpByConstruction:
    """"it will automatically line up with the tick candle" -- and
    the way that is guaranteed is that the time candle is built
    OUT OF the bars on the chart, so it cannot start or end
    anywhere except on one of their edges."""

    def test_a_bucket_spans_exactly_the_bars_inside_it(self):
        rows = [bar(0, 10, 11), bar(300, 11, 12), bar(600, 12, 13),
                bar(900, 13, 14), bar(1200, 14, 15)]
        bks = tf.buckets(rows, 900)
        assert [b["i0"] for b in bks] == [0, 3]
        assert [b["i1"] for b in bks] == [2, 4]
        assert [b["bars"] for b in bks] == [3, 2]

    def test_its_edges_are_the_bars_own_edges(self):
        rows = [bar(0, 10, 11, h=11.5, lo=9.5),
                bar(300, 11, 12, h=12.5, lo=10.5),
                bar(600, 12, 13, h=13.5, lo=11.5)]
        b = tf.buckets(rows, 900)[0]
        assert b["o"] == 10 and b["c"] == 13
        assert b["h"] == 13.5 and b["l"] == 9.5

    def test_a_bar_belongs_to_the_period_it_opened_in(self):
        """A bar spanning a boundary moved into the period it
        CLOSED in would open the time candle at a price that
        printed before it."""
        rows = [bar(880, 10, 20), bar(905, 20, 21)]
        bks = tf.buckets(rows, 900)
        assert len(bks) == 2
        assert bks[0]["o"] == 10 and bks[0]["c"] == 20
        assert bks[1]["o"] == 20

    def test_every_bar_lands_in_exactly_one_bucket(self):
        rows = [bar(i * 137, 10 + i, 11 + i) for i in range(40)]
        bks = tf.buckets(rows, 900)
        seen = []
        for b in bks:
            seen.extend(range(b["i0"], b["i1"] + 1))
        assert seen == list(range(40)), seen

    def test_the_oldest_bucket_is_marked_partial(self):
        """The chart holds a few hundred bars, so most of whatever
        period the first falls in happened before the window."""
        rows = [bar(500, 10, 11), bar(905, 11, 12)]
        bks = tf.buckets(rows, 900)
        assert bks[0]["partial"] is True
        assert bks[1]["partial"] is False

    def test_a_chart_starting_on_a_boundary_is_not_partial(self):
        rows = [bar(900, 10, 11), bar(1000, 11, 12)]
        assert tf.buckets(rows, 900)[0]["partial"] is False

    def test_the_period_is_what_cuts_it(self):
        rows = [bar(i * 60, 10, 11) for i in range(30)]
        assert len(tf.buckets(rows, 60)) == 30
        assert len(tf.buckets(rows, 300)) == 6
        assert len(tf.buckets(rows, 900)) == 2

    def test_no_period_means_no_buckets(self):
        rows = [bar(0, 10, 11)]
        assert tf.buckets(rows, 0) == []

    def test_it_survives_junk_rows(self):
        assert tf.buckets(None, 900) == []
        assert tf.buckets([None, "x", 3], 900) == []
        assert tf.buckets([{"ts": 0}], 900) == []


class TestTheTimeCandleIsAPriceCandle:
    """A fused bar is coloured by its OFI accumulator. A
    15-minute candle is a price candle everywhere it has ever been
    drawn, and one coloured by anything else would be read wrong
    by everyone who has ever looked at one."""

    def test_close_above_open_is_up(self):
        assert tf.buckets([bar(0, 10, 12)], 900)[0]["dir"] == "up"

    def test_close_below_open_is_down(self):
        assert tf.buckets([bar(0, 12, 10)], 900)[0]["dir"] == "down"

    def test_close_on_open_is_neither(self):
        assert tf.buckets([bar(0, 10, 10)], 900)[0]["dir"] == ""

    def test_the_books_direction_does_not_colour_it(self):
        """The bar says the book went UP and price went DOWN.
        The time candle follows price."""
        rows = [bar(0, 12, 10, dir="up")]
        assert tf.buckets(rows, 900)[0]["dir"] == "down"


class TestTheThreeWords:
    """"whats happening when they are not the same itll say not
    the same but when they are itll say both up or both down thats
    all"."""

    @staticmethod
    def _rows(tf_up: bool, bar_up: bool):
        # One closed bar sets the period's open, one live bar
        # carries the chart candle's own direction.
        start, end = (10.0, 12.0) if tf_up else (12.0, 10.0)
        mid = 11.0
        return [bar(0, start, mid),
                bar(300, mid, end, closed=False,
                    dir="up" if bar_up else "down")]

    def test_both_up(self):
        r = tf.read(self._rows(True, True), 900)
        assert r["state"] == tf.BOTH_UP
        assert r["word"] == "BOTH UP"

    def test_both_down(self):
        r = tf.read(self._rows(False, False), 900)
        assert r["state"] == tf.BOTH_DOWN
        assert r["word"] == "BOTH DOWN"

    def test_time_up_bar_down_is_not_the_same(self):
        r = tf.read(self._rows(True, False), 900)
        assert r["state"] == tf.APART
        assert r["word"] == "NOT THE SAME"

    def test_time_down_bar_up_is_not_the_same(self):
        r = tf.read(self._rows(False, True), 900)
        assert r["state"] == tf.APART

    def test_there_is_no_fourth_word(self):
        """"thats all". Every reading this panel has grown a fourth
        state on has been cut back down within a day."""
        assert set(tf.WORDS) == {tf.BOTH_UP, tf.BOTH_DOWN, tf.APART}

    def test_the_word_matches_the_two_directions(self):
        for tf_up in (True, False):
            for bar_up in (True, False):
                r = tf.read(self._rows(tf_up, bar_up), 900)
                assert r["tf_dir"] == ("up" if tf_up else "down")
                assert r["bar_dir"] == ("up" if bar_up else "down")
                same = tf_up == bar_up
                assert (r["state"] == tf.APART) is not same


class TestAnAbsenceIsNotADisagreement:
    """A bucket one print old has its close ON its open. Calling
    that NOT THE SAME would print a disagreement at the top of
    every single period, which is the noise this reading exists to
    cut through."""

    def test_a_flat_time_candle_says_nothing(self):
        rows = [bar(0, 10, 10, closed=False, dir="up")]
        r = tf.read(rows, 900)
        assert r["state"] == ""
        assert r["word"] == ""
        assert r["tf_dir"] == ""

    def test_a_flat_bar_says_nothing(self):
        rows = [bar(0, 10, 11), bar(300, 11, 12, closed=False, dir="")]
        r = tf.read(rows, 900)
        # The bar has no painted direction and its own close is
        # above its open, so this one DOES read -- the fallback is
        # close against open.
        assert r["bar_dir"] == "up"

    def test_a_bar_flat_on_both_says_nothing(self):
        rows = [bar(0, 10, 11), bar(300, 11, 11, closed=False, dir="")]
        r = tf.read(rows, 900)
        assert r["bar_dir"] == ""
        assert r["state"] == ""

    def test_between_bars_says_so(self):
        rows = [bar(0, 10, 12)]
        r = tf.read(rows, 900)
        assert r["state"] == ""
        assert "between" in r["say"]

    def test_an_empty_chart_says_so(self):
        r = tf.read([], 900)
        assert r["on"] is True
        assert r["state"] == ""
        assert r["say"]


class TestTheSwitch:
    """"it can be a feature i turn on and off"."""

    def test_off_returns_nothing_and_costs_nothing(self):
        rows = [bar(0, 10, 11), bar(300, 11, 12, closed=False, dir="up")]
        r = tf.read(rows, 900, on=False)
        assert r["on"] is False
        assert r["word"] == ""
        assert r["buckets"] == []

    def test_a_period_of_zero_is_off(self):
        rows = [bar(0, 10, 11), bar(300, 11, 12, closed=False, dir="up")]
        assert tf.read(rows, 0)["on"] is False

    def test_on_carries_the_period_and_its_name(self):
        rows = [bar(0, 10, 11), bar(300, 11, 12, closed=False, dir="up")]
        r = tf.read(rows, 900)
        assert r["on"] is True
        assert r["period_s"] == 900
        assert r["label"] == "15m"

    def test_the_periods_offered_are_the_engines_own(self):
        from liqmap.journal import TF_SECONDS

        assert set(tf.PERIODS) == set(int(s) for s in TF_SECONDS)

    @pytest.mark.parametrize("p,want", [(60, "1m"), (300, "5m"),
                                        (900, "15m"), (3600, "1h"),
                                        (0, "")])
    def test_the_labels(self, p, want):
        assert tf.label(p) == want


class TestItDecidesNothing:
    """Asked whether this should gate, Chris said watch only."""

    def test_nothing_in_the_engine_reads_it(self):
        """A reading wired into the rule by accident is a change
        to what his auto trader takes, which is not what was
        asked for."""
        import re

        for name in ("fusedread.py", "fusion.py", "journal.py"):
            src = (SRC / name).read_text()
            assert "tfoverlay" not in src, name
            assert not re.search(r"\btf_overlay\b", src), name

    def test_it_returns_no_side(self):
        rows = [bar(0, 10, 11), bar(300, 11, 12, closed=False, dir="up")]
        r = tf.read(rows, 900)
        for k in ("side", "entry", "signal", "trade"):
            assert k not in r, k


class TestItReachesTheChart:
    """The buckets ride on the chart payload, beside the bars they
    were built from."""

    @staticmethod
    def _seeded(monkeypatch, period=900):
        from tests.test_cme_panels import _cme
        from tests.test_fusedsay import (
            TestTheRouteRunsWithFusedBarsPresent as T)

        rt, tape = _cme(monkeypatch)
        T._with_bars(rt, tape)
        s = rt.journal.settings("ES")
        s.tf_overlay_s = int(period)
        rt.journal.save_settings(s)
        return rt, tape

    def test_the_chart_carries_the_overlay_when_it_is_on(self, client,
                                                         monkeypatch):
        self._seeded(monkeypatch)
        d = client.get("/api/chart",
                       params={"coin": "ES", "interval": "5000x2000",
                               "bars": 200},
                       headers={"Authorization": "Bearer t0ken"}).json()
        ov = d.get("tf_overlay")
        assert ov, d.get("error")
        assert ov["period_s"] == 900 and ov["label"] == "15m"
        assert ov["buckets"]

    def test_off_means_nothing_is_sent(self, client, monkeypatch):
        self._seeded(monkeypatch, period=0)
        d = client.get("/api/chart",
                       params={"coin": "ES", "interval": "5000x2000",
                               "bars": 200},
                       headers={"Authorization": "Bearer t0ken"}).json()
        assert d.get("tf_overlay") is None

    def test_the_indices_point_at_the_bars_that_were_sent(self, client,
                                                          monkeypatch):
        """THE WHOLE ALIGNMENT IS THESE TWO NUMBERS. An index that
        does not land on the bar it was computed from puts the
        time candle under the wrong candles, which is the one way
        this feature can be silently wrong."""
        self._seeded(monkeypatch)
        d = client.get("/api/chart",
                       params={"coin": "ES", "interval": "5000x2000",
                               "bars": 200},
                       headers={"Authorization": "Bearer t0ken"}).json()
        bars, ov = d["bars"], d["tf_overlay"]
        seen = []
        for k in ov["buckets"]:
            assert 0 <= k["i0"] <= k["i1"] < len(bars), (k, len(bars))
            # ITS EDGES ARE THOSE BARS' EDGES.
            assert k["o"] == bars[k["i0"]]["o"], k
            assert k["c"] == bars[k["i1"]]["c"], k
            seen.extend(range(k["i0"], k["i1"] + 1))
        assert seen == list(range(len(bars)))

    def test_the_reading_rides_with_the_candle_sentence(self, client,
                                                        monkeypatch):
        self._seeded(monkeypatch)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        pr = ((d.get("journal") or {}).get("chartsay") or {}).get("pair")
        assert pr, d.get("journal")
        assert pr["on"] is True and pr["label"] == "15m"
        assert pr["state"] in ("", tf.BOTH_UP, tf.BOTH_DOWN, tf.APART)
        # THE BUCKETS DO NOT RIDE ON THIS ONE. They are for the
        # chart; shipping a few hundred of them down the socket on
        # every print is the kind of thing that makes a panel slow
        # for a reason nobody can find later.
        assert "buckets" not in pr

    def test_a_broken_overlay_cannot_take_the_reading_down(self, client,
                                                           monkeypatch):
        from liqmap import tfoverlay as _t

        self._seeded(monkeypatch)

        def boom(*a, **k):
            raise RuntimeError("no")

        monkeypatch.setattr(_t, "read", boom)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        assert (cs.get("pair") or {}).get("why"), cs
        assert not cs.get("why"), cs
        assert cs.get("say"), cs

    def test_a_broken_overlay_cannot_take_the_chart_down(self, client,
                                                         monkeypatch):
        from liqmap import tfoverlay as _t

        self._seeded(monkeypatch)

        def boom(*a, **k):
            raise RuntimeError("no")

        monkeypatch.setattr(_t, "buckets", boom)
        d = client.get("/api/chart",
                       params={"coin": "ES", "interval": "5000x2000",
                               "bars": 200},
                       headers={"Authorization": "Bearer t0ken"}).json()
        assert d.get("bars"), d.get("error")
        assert d.get("tf_overlay") is None


class TestTheControl:
    """"it can be a feature i turn on and off"."""

    def test_the_route_saves_it_and_zero_turns_it_off(self, client,
                                                      monkeypatch):
        from tests.test_cme_panels import _cme

        rt, _ = _cme(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        assert int(rt.journal.settings("ES").tf_overlay_s) == 900
        # ZERO IS A SETTING, not a missing one. An `or` anywhere on
        # that path makes the switch impossible to turn off.
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=0",
                    headers=H)
        assert int(rt.journal.settings("ES").tf_overlay_s) == 0

    def test_a_period_the_engine_has_no_name_for_is_refused(self, client,
                                                            monkeypatch):
        from tests.test_cme_panels import _cme

        rt, _ = _cme(monkeypatch)
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=137",
                    headers={"Authorization": "Bearer t0ken"})
        assert int(rt.journal.settings("ES").tf_overlay_s) == 0

    def test_another_save_leaves_it_alone(self, client, monkeypatch):
        from tests.test_cme_panels import _cme

        rt, _ = _cme(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=300",
                    headers=H)
        client.post("/api/journal/settings?coin=ES&tp_ticks=8", headers=H)
        assert int(rt.journal.settings("ES").tf_overlay_s) == 300

    def test_the_saved_period_reaches_the_page(self, client, monkeypatch):
        """OR THE CONTROL READS `off` AFTER EVERY RELOAD while the
        chart behind it is still drawing 15-minute candles."""
        from tests.test_cme_panels import _cme

        rt, _ = _cme(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=300",
                    headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        st = ((d.get("journal") or {}).get("settings")) or {}
        assert "tf_overlay_s" in st, sorted(st)
        assert int(st["tf_overlay_s"]) == 300

    def test_the_select_is_on_the_page(self, client):
        import re

        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        i = page.find('<select id="jnlTfOver"')
        assert i > 0, "the overlay control is not on the page"
        seg = page[i:page.index("</select>", i)]
        assert 'onchange="jnlSet()"' in seg
        offered = {int(v) for v in re.findall(r'value="(\d+)"', seg)}
        assert 0 in offered, "there is no off position"
        assert offered - {0} == set(tf.PERIODS), offered

    def test_it_saves_and_comes_back_including_off(self, page_js):
        from tests.test_stack_strip import run_js

        q = run_js(page_js, "jnlQuery", "jnlTfOver", 900)
        assert "tf_overlay_s=900" in q, q
        q0 = run_js(page_js, "jnlQuery", "jnlTfOver", 0)
        assert "tf_overlay_s=0" in q0, q0
        assert run_js(page_js, "jnlBack",
                      {"tf_overlay_s": 300}, "jnlTfOver") == "300"
        # OFF HAS TO PAINT BACK TOO. `if (S.tf_overlay_s)` leaves
        # the control reading whatever it last showed whenever the
        # overlay is off.
        assert run_js(page_js, "jnlBack",
                      {"tf_overlay_s": 0}, "jnlTfOver") == "0"


class TestTheDrawnWindow:
    """The buckets carry indices into the FULL bar list and the
    chart draws a window into it. Without the shift the overlay
    slides sideways the moment you scroll back."""

    def test_the_slice_reports_where_it_starts(self, page_js):
        from tests.test_stack_strip import run_js

        at_right = run_js(page_js, "sliceStart", 100, 40, 0)
        assert at_right["start"] == 60 and at_right["drawn"] == 40
        back = run_js(page_js, "sliceStart", 100, 40, 25)
        assert back["start"] == 35 and back["drawn"] == 40
        # Scrolled all the way back, the window starts at zero.
        far = run_js(page_js, "sliceStart", 100, 40, 60)
        assert far["start"] == 0

    def test_the_overlay_subtracts_it(self):
        """A behavioural test for this needs a canvas; what it
        would catch is an index drawn without the shift, so the
        shift is pinned where it is written."""
        src = (SRC / "web.py").read_text()
        i = src.index("the time candle, UNDER")
        seg = src[i:src.index("/* ---- candles ---", i)]
        assert "Number(k.i0) - s.start" in seg, seg[-600:]
        assert "Number(k.i1) - s.start" in seg

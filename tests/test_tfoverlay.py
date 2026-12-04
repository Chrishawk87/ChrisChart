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
from liqmap.web import runtime as web_rt  # noqa: E402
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


class TestTheTableHeGave:
    """"lets say the 5000x2000 says sell pulling back and the
    actual timeframe is green and going up thats a true pullback
    if the 5000x2000 or whichever i select says going down or up
    and the 15 minute candle is doing the same thats a real down"
    -- plus the fourth case, which he chose: the bar and the
    timeframe agree on the move and the bar is against it this
    second."""

    @staticmethod
    def _rows(tf_up: bool):
        """One closed bar sets the period's open, one live bar
        carries the state the reader is handed separately."""
        start, end = (10.0, 12.0) if tf_up else (12.0, 10.0)
        return [bar(0, start, 11.0), bar(300, 11.0, end, closed=False)]

    # (state, timeframe up?) -> the word on screen
    CASES = [
        ("down", False, "REAL DOWN"),
        ("up", True, "REAL UP"),
        ("down_pullback", True, "TRUE PULLBACK"),
        ("up_pullback", False, "TRUE PULLBACK"),
        ("down_pullback", False, "PULLING BACK IN TREND"),
        ("up_pullback", True, "PULLING BACK IN TREND"),
        ("down", True, "NOT THE SAME"),
        ("up", False, "NOT THE SAME"),
    ]

    @pytest.mark.parametrize("state,tf_up,word", CASES)
    def test_every_combination(self, state, tf_up, word):
        r = tf.read(self._rows(tf_up), 900, state=state)
        assert r["word"] == word, r

    def test_his_pullback_example_in_his_words(self):
        """"the 5000x2000 says sell pulling back and the actual
        timeframe is green and going up thats a true pullback"."""
        r = tf.read(self._rows(True), 900, state="down_pullback")
        assert r["word"] == "TRUE PULLBACK"
        assert r["tf_dir"] == "up"
        assert r["bar_state"] == "down_pullback"

    def test_his_real_down_example_in_his_words(self):
        """"if the 5000x2000 ... says going down or up and the 15
        minute candle is doing the same thats a real down"."""
        assert tf.read(self._rows(False), 900,
                       state="down")["word"] == "REAL DOWN"
        assert tf.read(self._rows(True), 900,
                       state="up")["word"] == "REAL UP"

    def test_the_table_covers_every_state_the_reader_can_produce(self):
        """A state the reader can emit that the table has no row
        for is a blank cell nobody can explain.

        THE STATES ARE TAKEN FROM THE READER, not from its source.
        They are built with an f-string, so scanning for the
        literal `up_pullback` finds nothing while the reader emits
        it on every pullback.
        """
        from liqmap import fusedsay

        shapes = [
            # o, h, l, c -- an up bar at its high, one off it, and
            # the mirror of each.
            (100.0, 101.0, 100.0, 101.0),
            (100.0, 101.5, 100.0, 100.75),
            (101.0, 101.0, 100.0, 100.0),
            (101.0, 101.0, 99.5, 100.25),
        ]
        got = set()
        for o, h, lo, c in shapes:
            r = fusedsay.read([{"ts": 0.0, "o": o, "h": h, "l": lo,
                                "c": c, "close_reason": ""}])
            got.add(r["state"])
        assert got == {"up", "up_pullback", "down", "down_pullback"}, got
        for st in got:
            for d in ("up", "down"):
                assert (st, d) in tf.VERDICTS, (st, d)

    def test_going_nowhere_is_not_given_a_verdict(self):
        """THE READER HAS READ THE BAR and the answer was that it
        is doing nothing. Falling back to close-against-open there
        manufactures a REAL UP out of a bar the sentence beside it
        calls GOING NOWHERE."""
        r = tf.read(self._rows(True), 900, state="nowhere")
        assert r["word"] == ""
        assert r["bar_state"] == ""

    def test_there_are_five_words_and_no_more(self):
        """"thats all" has had to be enforced on every reading
        this panel has grown."""
        assert set(tf.WORDS) == {tf.REAL_UP, tf.REAL_DOWN,
                                 tf.TRUE_PULLBACK, tf.IN_TREND,
                                 tf.APART}
        assert set(tf.VERDICTS.values()) <= set(tf.WORDS)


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
        assert pr["state"] in ("",) or pr["state"] in tf.WORDS
        # IT NAMES THE PAIR IT READ, so two different selections
        # cannot produce identical-looking cells.
        assert tuple(pr["pair"]) == (5_000, 2_000), pr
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


class TestItIsActuallyOnTheScreen:
    """THE BUG THIS CLASS EXISTS FOR.

    The verdict was computed on the server, shipped on every
    payload, covered by tests -- and never rendered. From the
    outside that is "a 15 minute overlay button on the side that
    does nothing", and not one test noticed, because every one of
    them stopped at the payload.
    """

    @staticmethod
    def _say(pair):
        return {"journal": {"chartsay": {
            "word": "DOWN, PULLING BACK", "way": "down",
            "state": "down_pullback", "off": 3.0, "building": True,
            "say": "down but pulling back", "bar_ts": 5.0,
            "lower": {"per_bar": 1000, "dir": "up"},
            "lower2": {"per_bar": 2000, "dir": "down"},
            "pair": pair}}}

    @staticmethod
    def _pair(state, pair=(5_000, 2_000), tf_dir="up"):
        return {"on": True, "period_s": 900, "label": "15m",
                "tf_dir": tf_dir, "pair": list(pair),
                "state": state, "word": tf.WORDS.get(state, "")}

    def test_the_verdict_reaches_the_element(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay",
                     self._say(self._pair("true_pullback")))
        assert "TRUE PULLBACK" in out, out
        assert "15m" in out
        # AND THE SENTENCE AND THE OTHER READERS SURVIVE IT.
        assert "DOWN, PULLING BACK" in out
        assert "1,000T" in out and "2,000T" in out

    def test_every_word_reaches_the_element(self, page_js):
        from tests.test_stack_strip import run_js

        for st, word in tf.WORDS.items():
            out = run_js(page_js, "chartSay", self._say(self._pair(st)))
            assert word in out, (st, out)

    def test_it_names_the_pair_it_read(self, page_js):
        """"if i select the 10,000x4000 thats will be the pair if
        i select the 5000x 2000 that will be the pair" -- so the
        cell has to say which one it is looking at, or two
        different readings look identical."""
        from tests.test_stack_strip import run_js

        for p_ in ((10_000, 4_000), (5_000, 2_000),
                   (2_500, 1_000), (1_000, 500)):
            out = run_js(page_js, "chartSay",
                         self._say(self._pair("real_up", pair=p_)))
            assert f"{p_[0]:,}" in out, (p_, out)
            assert f"{p_[1]:,}" in out, (p_, out)

    def test_off_draws_no_cell(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say({"on": False}))
        assert "15m" not in out, out
        assert "DOWN, PULLING BACK" in out

    def test_on_with_nothing_to_say_draws_a_dash_not_a_verdict(self,
                                                               page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay",
                     self._say({**self._pair(""), "tf_dir": ""}))
        assert "15m" in out
        for word in tf.WORDS.values():
            assert word not in out, word

    def test_the_two_agreeing_words_carry_the_direction_colour(self,
                                                               page_js):
        """REAL UP and REAL DOWN are a direction and are coloured
        like one. A pullback is not a direction and is not."""
        from tests.test_stack_strip import run_js

        up = run_js(page_js, "chartSay", self._say(self._pair("real_up")))
        assert 'class="long">REAL UP' in up, up
        dn = run_js(page_js, "chartSay",
                    self._say(self._pair("real_down")))
        assert 'class="short">REAL DOWN' in dn, dn


class TestTheVerdictAndTheSentenceReadOneBar:
    """THE STATE IS THE READER'S OWN, passed in.

    Working it out again from close-against-open can only ever
    produce `up` or `down` -- so the two words he asked for most,
    TRUE PULLBACK and PULLING BACK IN TREND, would never appear on
    the live page while every unit test of the table kept passing.
    """

    @staticmethod
    def _pullback_bar(rt, tape):
        """A live fused bar that went UP and has come off its high.

        The targets are set high enough that nothing closes the
        bar, so the state is whatever these prints make it.
        """
        from liqmap.fusedbar import FusedBars

        # TWO BARS INSIDE ONE PERIOD, which is what a time candle
        # needs to be a time candle: one closed bar to open it and
        # the live bar to carry the state. The targets are set so
        # the first closes early and the second never does.
        b = FusedBars(tick_target=150, ofi_target=1)
        t, px = 0.0, 6800.0
        # Up twenty points, closing one bar on the way...
        for _ in range(250):
            t += 0.1
            px += 0.1
            b.on_book(t, int(px * 1e9), 100, int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B")
        # ...then give some back, without undoing the move.
        for _ in range(30):
            t += 0.1
            px -= 0.1
            b.on_book(t, int(px * 1e9), 100, int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "A")
        tape.fusedbars = {(5_000, 2_000): b}
        assert len(b.rows(limit=9, include_live=True)) >= 2, \
            "the fixture made one bar -- it proves nothing"
        return b

    def test_the_route_reports_a_pullback_on_both(self, client,
                                                  monkeypatch):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        self._pullback_bar(rt, tape)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        pr = cs.get("pair") or {}
        # THE FIXTURE REALLY IS IN A PULLBACK, or this proves
        # nothing about the two agreeing.
        assert cs.get("state") == "up_pullback", cs
        assert pr.get("bar_state") == "up_pullback", pr
        assert pr.get("word") in ("TRUE PULLBACK",
                                  "PULLING BACK IN TREND"), pr

    def test_the_two_never_describe_different_candles(self, client,
                                                      monkeypatch):
        from tests.test_cme_panels import _cme
        from tests.test_fusedsay import (
            TestTheRouteRunsWithFusedBarsPresent as T)

        for seed in (None, "pullback"):
            rt, tape = _cme(monkeypatch)
            if seed:
                self._pullback_bar(rt, tape)
            else:
                T._with_bars(rt, tape)
            H = {"Authorization": "Bearer t0ken"}
            client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                        headers=H)
            d = client.get("/api/read",
                           params={"coin": "ES", "interval": "15m",
                                   "timeframes": "15m,5m,1m"},
                           headers=H).json()
            cs = (d.get("journal") or {}).get("chartsay") or {}
            pr = cs.get("pair") or {}
            st = str(cs.get("state") or "")
            # ONLY WHERE THERE IS A TIME CANDLE TO COMPARE WITH.
            # A period holding just the live bar is guarded off,
            # and the verdict is blank by design there.
            if pr.get("tf_dir") and st in ("up", "down", "up_pullback",
                                           "down_pullback"):
                assert pr.get("bar_state") == st, (seed, cs, pr)


class TestItWorksOnWhicheverPairHeSelects:
    """Chris: "this should be across all of them 10,000x 4000,
    5,000x2000, 2,500x1,000, and the 1000x500 ... this will be
    individual based not the at the same time if i select the
    10,000x4000 thats will be the pair if i select the 5000x 2000
    that will be the pair".

    ONE PAIR AT A TIME, AND ANY OF THE FOUR. The pair comes from
    what the chart recorded drawing, so these drive it the way the
    page does: by asking for that chart.
    """

    PAIRS = [(10_000, 4_000), (5_000, 2_000),
             (2_500, 1_000), (1_000, 500)]

    @staticmethod
    def _builder(pair, closes=3):
        """A series with several bars inside one period, so the
        period has something to be read from."""
        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=120, ofi_target=1)
        t, px = 0.0, 6800.0
        for i in range(120 * closes + 60):
            t += 0.05
            px += 0.05 if i % 7 != 0 else -0.05
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B")
        return b

    def _ask(self, client, rt, tape, pair):
        H = {"Authorization": "Bearer t0ken"}
        tape.fusedbars = {p: self._builder(p) for p in self.PAIRS}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        # THE CHART IS DRAWN ON THAT PAIR -- the same request the
        # browser makes, which is what records the selection.
        r = client.get("/api/chart",
                       params={"coin": "ES",
                               "interval": f"{pair[0]}x{pair[1]}",
                               "bars": 300}, headers=H)
        assert r.status_code == 200, r.text
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        return r.json(), (d.get("journal") or {}).get("chartsay") or {}

    @pytest.mark.parametrize("pair", PAIRS)
    def test_the_verdict_follows_the_pair_he_selected(self, client,
                                                      monkeypatch, pair):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        _chart, cs = self._ask(client, rt, tape, pair)
        pr = cs.get("pair") or {}
        assert pr.get("on") is True, pr
        assert tuple(pr.get("pair") or ()) == pair, pr
        assert not pr.get("why"), pr
        # IT ACTUALLY REACHES A VERDICT on every one of them --
        # a cell that is permanently blank is a feature that does
        # nothing, which is how this one was reported the first
        # time.
        assert pr.get("tf_dir") in ("up", "down"), pr
        assert pr.get("word"), pr
        assert pr["word"] in tf.WORDS.values(), pr

    @pytest.mark.parametrize("pair", PAIRS)
    def test_the_chart_overlay_follows_it_too(self, client,
                                              monkeypatch, pair):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        chart, _cs = self._ask(client, rt, tape, pair)
        ov = chart.get("tf_overlay")
        assert ov and ov["buckets"], chart.get("error")
        bars = chart["bars"]
        for k in ov["buckets"]:
            assert 0 <= k["i0"] <= k["i1"] < len(bars)

    def test_selecting_another_pair_moves_it(self, client, monkeypatch):
        """THE SELECTION IS WHAT DRIVES IT, not a default. Two
        pairs in one session have to give two readings of two
        different series."""
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        seen = []
        for pair in ((10_000, 4_000), (1_000, 500)):
            _chart, cs = self._ask(client, rt, tape, pair)
            seen.append(tuple((cs.get("pair") or {}).get("pair") or ()))
        assert seen == [(10_000, 4_000), (1_000, 500)], seen


class TestTheTimeCandleIsTheWholePeriod:
    """THE BUG THIS CLASS EXISTS FOR.

    The sentence above the verdict only needs the bar in progress,
    so the reading was handed TWO rows -- and built its "15-minute
    candle" out of them. That is the last two bars wearing a
    clock's name. It only shows up when the period's earlier bars
    went the other way, which is exactly when the verdict matters.
    """

    @staticmethod
    def _up_then_down(tape):
        """One period: a long climb, then two bars back down.

        Read across the whole period the time candle is UP. Read
        across the last two bars it is DOWN. The two answers are
        opposite on purpose.
        """
        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=120, ofi_target=1)
        t, px = 0.0, 6800.0
        for _ in range(600):                 # five bars up
            t += 0.05
            px += 0.05
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B")
        for _ in range(180):                 # a bar and a half down
            t += 0.05
            px -= 0.05
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "A")
        tape.fusedbars = {(5_000, 2_000): b}
        return b

    def test_the_two_readings_really_do_differ(self, monkeypatch):
        """Or the test below passes whatever the window is."""
        from tests.test_cme_panels import _cme

        _rt, tape = _cme(monkeypatch)
        b = self._up_then_down(tape)
        whole = tf.live_dir(b.rows(limit=240, include_live=True), 900)
        just_two = tf.live_dir(b.rows(limit=2, include_live=True), 900)
        assert whole == "up", whole
        assert just_two == "down", just_two

    def test_the_route_reads_the_whole_period(self, client, monkeypatch):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        self._up_then_down(tape)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "5000x2000",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        pr = ((d.get("journal") or {}).get("chartsay") or {}).get("pair")
        assert pr and pr["tf_dir"] == "up", pr


class TestABarThatIsTheWholePeriodSaysNothing:
    """A bucket holding only the live bar has that bar's open and
    that bar's close, so its direction IS the bar's direction. The
    verdict would be the bar compared with itself -- REAL UP or
    REAL DOWN every time, never a pullback. It happens on the
    coarse pairs and on the one-minute period."""

    @staticmethod
    def _one_bar(tape):
        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=10_000_000, ofi_target=10_000_000)
        t, px = 0.0, 6800.0
        for _ in range(300):
            t += 0.05
            px += 0.05
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B")
        tape.fusedbars = {(5_000, 2_000): b}
        rows = b.rows(limit=240, include_live=True)
        assert len(rows) == 1, f"the fixture made {len(rows)} bars"
        return b

    def test_the_reading_declines_rather_than_agreeing_with_itself(
            self, client, monkeypatch):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        self._one_bar(tape)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "5000x2000",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        pr = cs.get("pair") or {}
        # THE BAR ITSELF IS PLAINLY UP, so a verdict here would be
        # REAL UP -- which is the bar agreeing with itself.
        assert cs.get("state") in ("up", "up_pullback"), cs
        assert pr.get("tf_dir") == "", pr
        assert pr.get("word") == "", pr
        assert "nothing to compare" in str(pr.get("say") or ""), pr


class TestItReadsTheRealTimeframe:
    """Chris: "its not looking at the real time 15 minute
    timeframe and the realtime 10,000 by 4000 this is suppose to
    be synergistic reading in tune with each other".

    THE BUG THIS CLASS EXISTS FOR. The 15-minute candle was
    RECONSTRUCTED out of the count bars on the chart. On the
    coarse pairs one bar can be most of a period, so there was
    nothing to reconstruct from, and the cell showed its label and
    a dash -- "15m x 10,000x4000 - thats it". The engine keeps the
    real window, built off the tape event by event; that is the
    timeframe now.
    """

    @staticmethod
    def _fed(monkeypatch, up=True, minutes=40):
        """A tape with its clock windows running, fed a trend.

        THE WINDOWS MUST EXIST BEFORE THE TAPE IS FED -- the tape
        only updates the ones it has, so building them afterwards
        leaves them empty and the test would pass on the fallback
        it is meant to be testing.
        """
        import time as _t

        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]

        tick = 250_000_000
        px = 6800 * 4 * tick // 4
        now = _t.time()
        t = now - minutes * 60.0
        step = 0.5
        while t < now:
            px += tick if up else -tick
            tape.offer(_Rec(int(t * 1e9), int(px), 2.0, "B",
                            int(px), int(px + tick), 100, 100))
            t += step
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    @staticmethod
    def _one_huge_bar(tape, pair=(10_000, 4_000)):
        """A single fused bar covering the whole window -- which
        is the normal shape of the coarsest pair on a quiet tape,
        and the shape that used to read blank."""
        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=10_000_000, ofi_target=10_000_000)
        t, px = 0.0, 6800.0
        for _ in range(400):
            t += 0.05
            px += 0.05
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B")
        tape.fusedbars = {pair: b}
        assert len(b.rows(limit=99, include_live=True)) == 1
        return b

    def _read(self, client, pair=(10_000, 4_000)):
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        client.get("/api/chart",
                   params={"coin": "ES",
                           "interval": f"{pair[0]}x{pair[1]}",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        return cs, (cs.get("pair") or {})

    def test_the_window_really_has_a_direction(self, monkeypatch):
        """Or everything below passes on an empty window."""
        _rt, tape = self._fed(monkeypatch, up=True)
        cur = tape.clockwins[900.0].current
        assert cur is not None and cur.last_dir == "up", cur

    def test_a_single_bar_on_the_coarse_pair_still_reads(
            self, client, monkeypatch):
        """HIS EXACT COMPLAINT. One 10,000x4,000 bar spanning the
        period used to leave the cell at `15m x 10000x4000 -`."""
        _rt, tape = self._fed(monkeypatch, up=True)
        self._one_huge_bar(tape)
        cs, pr = self._read(client)
        assert pr.get("on") is True, pr
        assert pr.get("tf_dir") == "up", pr
        assert pr.get("word"), pr
        assert pr["word"] in tf.WORDS.values(), pr

    def test_the_timeframe_follows_the_tape_not_the_bars(
            self, client, monkeypatch):
        """THE TWO MUST BE ABLE TO DISAGREE. The bar is climbing;
        the tape, and so the real 15-minute candle, is falling. A
        reading taken off the bars could never say that."""
        _rt, tape = self._fed(monkeypatch, up=False)
        self._one_huge_bar(tape)         # the fused bar goes UP
        cs, pr = self._read(client)
        assert cs.get("state") in ("up", "up_pullback"), cs
        assert pr.get("tf_dir") == "down", pr
        assert pr["word"] in ("NOT THE SAME", "TRUE PULLBACK"), pr

    def test_it_reports_the_real_candle_beside_the_verdict(
            self, client, monkeypatch):
        """So a wrong-looking verdict can be checked against the
        candle it was taken from rather than argued about."""
        _rt, tape = self._fed(monkeypatch, up=True)
        self._one_huge_bar(tape)
        _cs, pr = self._read(client)
        bar = pr.get("tf_bar") or {}
        assert bar.get("c"), pr
        assert bar.get("o"), pr
        assert bar["c"] > bar["o"], bar

    def test_the_drawn_candle_is_the_one_the_verdict_read(
            self, client, monkeypatch):
        """A cell saying DOWN over a rectangle painted green is
        worse than either alone."""
        _rt, tape = self._fed(monkeypatch, up=False)
        self._one_huge_bar(tape)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        ch = client.get("/api/chart",
                        params={"coin": "ES", "interval": "10000x4000",
                                "bars": 300}, headers=H).json()
        live = (ch.get("tf_overlay") or {}).get("buckets", [])[-1]
        assert live.get("real") is True, live
        assert live.get("dir") == "down", live


class TestTheWindowItReadsIsTheOneHePicked:
    """The period on the dropdown has to be the period read. A
    5-minute selection served by the 15-minute window is a cell
    that looks right and is answering a different question."""

    BASE = 900_000.0          # a 15-minute boundary, exactly

    @classmethod
    def _split_tape(cls, monkeypatch):
        """One 15-minute window that is UP, whose last 5-minute
        window is DOWN. The two answers are opposite on purpose --
        with one tape there is no arrangement where reading the
        wrong window passes.
        """
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]

        tick = 250_000_000

        def feed(t0, t1, px0, px1):
            n = max(2, int((t1 - t0) / 0.5))
            for i in range(n):
                t = t0 + (t1 - t0) * i / n
                px = px0 + (px1 - px0) * i / n
                raw = int(round(px * 4)) * (tick // 1) * 1 // 1
                raw = int(px * 1e9)
                tape.offer(_Rec(int(t * 1e9), raw, 2.0, "B",
                                raw, raw + tick, 100, 100))

        b = cls.BASE
        feed(b + 1.0, b + 600.0, 6800.0, 6830.0)   # up, first ten minutes
        feed(b + 600.0, b + 890.0, 6830.0, 6810.0)  # down, last five
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def test_the_two_windows_really_disagree(self, monkeypatch):
        """Or the test below passes whichever one is read."""
        _rt, tape = self._split_tape(monkeypatch)
        assert tape.clockwins[900.0].current.last_dir == "up"
        assert tape.clockwins[300.0].current.last_dir == "down"

    @pytest.mark.parametrize("period,want", [(900, "up"), (300, "down")])
    def test_the_selected_period_is_the_one_read(self, client,
                                                 monkeypatch, period,
                                                 want):
        from liqmap.fusedbar import FusedBars

        _rt, tape = self._split_tape(monkeypatch)
        b = FusedBars(tick_target=10_000_000, ofi_target=10_000_000)
        t, px = 0.0, 6800.0
        for _ in range(300):
            t += 0.05
            px += 0.05
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B")
        tape.fusedbars = {(10_000, 4_000): b}

        H = {"Authorization": "Bearer t0ken"}
        client.post(f"/api/journal/settings?coin=ES&tf_overlay_s={period}",
                    headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "10000x4000",
                           "bars": 200}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        pr = ((d.get("journal") or {}).get("chartsay") or {}).get("pair")
        assert pr["period_s"] == period, pr
        assert pr["tf_dir"] == want, pr


class TestTheWindowsAreMadeIfNothingElseMadeThem:
    """`ClockWindows` are built lazily by the footprint panel. On a
    box where nothing has opened it, there is no window at all --
    and this cell would fall back to the reconstruction it was
    just taken off, silently."""

    def test_a_tape_with_no_windows_gets_them_and_then_reads(
            self, client, monkeypatch):
        from liqmap.clockwin import ClockWindows  # noqa: F401
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = None                 # NOTHING HAS BUILT THEM
        tape.clockwin = None
        b = FusedBars(tick_target=10_000_000, ofi_target=10_000_000)
        for i in range(200):
            px = 6800.0 + i * 0.05
            b.on_book(i * 0.05, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(i * 0.05, px, 2.0, "B")
        tape.fusedbars = {(10_000, 4_000): b}
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)

        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        # THE FIRST READ MAKES THEM. It has nothing to report yet,
        # and that is honest -- the window starts here.
        client.get("/api/read",
                   params={"coin": "ES", "interval": "15m",
                           "timeframes": "15m,5m,1m"}, headers=H)
        assert sorted((tape.clockwins or {}).keys()) == [60.0, 300.0,
                                                         900.0]

        # NOW THE TAPE RUNS, and the window it just made fills.
        base = 1_800_000.0
        tick = 250_000_000
        for i in range(400):
            px = 6800.0 + i * 0.05
            raw = int(px * 1e9)
            tape.offer(_Rec(int((base + i * 0.5) * 1e9), raw, 2.0, "B",
                            raw, raw + tick, 100, 100))
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        pr = ((d.get("journal") or {}).get("chartsay") or {}).get("pair")
        assert pr["tf_dir"] == "up", pr
        assert pr["word"], pr


class TestTheOpeningPriceLine:
    """Chris: "i want you to mark with a line white line that shows
    the 15 minute time frames open what this is going to do is
    give you a reference to the opening price of the 15m and what
    the 5000x2000 or whatever we choose is doing in conjunction to
    that area moving to or away from that ... nothing changes but
    that 15 minute opening price line"."""

    BARS = [{"ts": i * 60.0, "o": 100.0 + i, "h": 101.0 + i,
             "l": 99.0 + i, "c": 100.5 + i, "v": 10} for i in range(6)]

    @classmethod
    def _data(cls, open_px=97.25, real=True, on=True):
        d = {"bars": list(cls.BARS), "source": "fused",
             "interval": "5000x2000"}
        if on:
            d["tf_overlay"] = {
                "period_s": 900, "label": "15m",
                "buckets": [{"bucket": 0, "i0": 0, "i1": 5,
                             "o": open_px, "h": 110.0, "l": 96.0,
                             "c": 105.5, "ts": 0.0, "bars": 6,
                             "live": True, "dir": "up",
                             "partial": False, "real": real}]}
        return d

    @staticmethod
    def _texts(out):
        assert not out.get("error"), out.get("error")
        return [str(o[1]) for o in out["ops"] if o[0] == "fillText"]

    def test_the_line_is_drawn_and_labelled(self, page_js):
        from tests.test_stack_strip import run_js

        t = self._texts(run_js(page_js, "drawOps", self._data(), None))
        assert "15m open" in t, t
        # THE PRICE ON THE AXIS, like every other level here.
        assert any("97.25" in x for x in t), t

    def test_the_label_follows_the_period(self, page_js):
        from tests.test_stack_strip import run_js

        d = self._data()
        d["tf_overlay"]["label"] = "5m"
        t = self._texts(run_js(page_js, "drawOps", d, None))
        assert "5m open" in t, t

    def test_no_line_when_the_overlay_is_off(self, page_js):
        """"nothing changes but that 15 minute opening price line"
        -- so with the overlay off, nothing changes at all."""
        from tests.test_stack_strip import run_js

        t = self._texts(run_js(page_js, "drawOps",
                               self._data(on=False), None))
        assert not any("open" in x for x in t), t

    def test_no_line_without_the_real_window(self, page_js):
        """A LEVEL THAT IS NOT THE OPEN IS WORSE THAN NO LEVEL.

        The bucket's own open is the first charted bar's open, and
        on a coarse pair that bar can have started well before the
        period did. The distance to this line is the whole point
        of it, so it is drawn only from the real window.
        """
        from tests.test_stack_strip import run_js

        t = self._texts(run_js(page_js, "drawOps",
                               self._data(real=False), None))
        assert not any("open" in x for x in t), t

    def test_it_is_drawn_at_the_opening_price(self, page_js):
        """NOT MERELY DRAWN -- drawn in the right place. Two
        different opens must put the rule at two different heights,
        and the lower price lower on the chart."""
        from tests.test_stack_strip import run_js

        def rule_y(px):
            out = run_js(page_js, "drawOps", self._data(open_px=px), None)
            assert not out.get("error"), out.get("error")
            ops = out["ops"]
            # The chip names the price; the rule is the horizontal
            # pair of moveTo/lineTo immediately before it.
            at = [n for n, o in enumerate(ops)
                  if o[0] == "fillText" and f"{px:.2f}" in str(o[1])]
            assert at, [o for o in ops if o[0] == "fillText"]
            ys = [o[2] for n, o in enumerate(ops)
                  if o[0] == "lineTo" and n < at[0]]
            return ys[-1]

        hi, lo = rule_y(104.0), rule_y(97.25)
        assert hi != lo
        # Lower price, further DOWN the canvas: y grows downward.
        assert lo > hi, (lo, hi)


class TestTheWindowAndTheBarsSharePriceScale:
    """THE BUG THIS CLASS EXISTS FOR, and it was found by looking
    at the chart rather than by any test.

    The clock window carries TWO sets of prices: `open/high/low/
    close` from the book and `last_open/last_high/last_low/
    last_close` from the traded tape. They are not on the same
    scale. The open and close were taken from one set and the high
    and low from the other, which put a high of 1.8e12 on a chart
    priced in thousands -- a reference level somewhere off the
    screen, when the distance to it is the entire point of it.
    """

    @staticmethod
    def _one_tape(monkeypatch):
        """ONE TAPE FEEDING BOTH, which is how production runs:
        the clock window and the fused bars are handed the same
        decoded price by `Tape.offer`. Building the bars
        separately is what hid the mismatch.
        """
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]
        tape.fusedbars = {(5_000, 2_000): FusedBars(tick_target=400,
                                                    ofi_target=1)}
        tick = 250_000_000
        base = 2_700_000.0
        for i in range(2400):
            px = 6800.0 + (i % 200) * 0.25
            raw = int(px * 1e9)
            tape.offer(_Rec(int((base + i * 0.2) * 1e9), raw, 2.0, "B",
                            raw, raw + tick, 100, 100))
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def test_the_fixture_fed_both(self, monkeypatch):
        _rt, tape = self._one_tape(monkeypatch)
        assert tape.clockwins[900.0].current is not None
        assert tape.fusedbars[(5_000, 2_000)].rows(
            limit=9, include_live=True)

    def test_the_open_line_lands_among_the_bars(self, client,
                                                monkeypatch):
        """The level has to sit in the same numbers the candles
        are drawn from, or it is not on the chart at all."""
        _rt, _tape = self._one_tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        ch = client.get("/api/chart",
                        params={"coin": "ES", "interval": "5000x2000",
                                "bars": 300}, headers=H).json()
        bars = ch["bars"]
        live = (ch.get("tf_overlay") or {}).get("buckets", [])[-1]
        assert live.get("real") is True, live
        lo = min(b["l"] for b in bars)
        hi = max(b["h"] for b in bars)
        span = (hi - lo) or 1.0
        # EVERY ONE OF THE FOUR, not just the open -- the high was
        # the one that was wrong, and it sets the wash's extent.
        for k in ("o", "h", "l", "c"):
            v = float(live[k])
            assert lo - span <= v <= hi + span, (k, v, lo, hi)

    def test_all_four_come_from_the_traded_price(self, client,
                                                 monkeypatch):
        """The two sets differ by a factor of a billion here, so
        one field taken from the wrong one is unmissable."""
        _rt, tape = self._one_tape(monkeypatch)
        cur = tape.clockwins[900.0].current.to_dict()
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "5000x2000",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        bar = (((d.get("journal") or {}).get("chartsay") or {})
               .get("pair") or {}).get("tf_bar") or {}
        assert bar, d.get("journal")
        for ours, theirs in (("o", "last_open"), ("h", "last_high"),
                             ("l", "last_low"), ("c", "last_close")):
            assert float(bar[ours]) == float(cur[theirs]), (ours, bar, cur)


class TestTheBlockIsReadFromItsOwnOpen:
    """Chris: "anchor it to the exact opening price of every new
    15-minute candle (at :00, :15, :30, and :45), you turn each
    15-minute block into a self-contained trading window ...
    something i can turn on and off", and, asked what makes a
    setup: "just show me the distance -- I'll call the setup"."""

    def test_the_distance_is_from_the_open_in_ticks(self):
        a = tf.anchored({"o": 6800.0, "h": 6805.0, "l": 6799.0,
                         "c": 6803.0})
        assert a["from_open"] == 12.0          # three points up
        assert a["up"] == 20.0                 # five points up
        assert a["down"] == 4.0                # one point down

    def test_below_the_open_reads_negative(self):
        a = tf.anchored({"o": 6800.0, "h": 6800.0, "l": 6795.0,
                         "c": 6796.0})
        assert a["from_open"] == -16.0
        assert a["up"] == 0.0
        assert a["down"] == 20.0

    def test_the_extremes_never_go_negative(self):
        """A block that has only gone up reports nothing below the
        open, not a depth made of the open against itself."""
        a = tf.anchored({"o": 6800.0, "h": 6810.0, "l": 6800.0,
                         "c": 6808.0})
        assert a["down"] == 0.0
        assert a["up"] == 40.0

    def test_an_inverted_window_reports_no_excursion(self):
        """`anchored` IS TOTAL. A high under the open cannot come
        out of a clock window, but this is a public function and
        the one thing it must never do is report a distance that
        is negative -- "been -4t above the open" is unreadable,
        and the clamp is one `max` against it.
        """
        a = tf.anchored({"o": 6800.0, "h": 6795.0, "l": 6805.0,
                         "c": 6800.0})
        assert a["up"] == 0.0, a
        assert a["down"] == 0.0, a

    def test_holding_is_the_share_of_the_move_still_held(self):
        """"moving to or away from" the open, as the two numbers
        he is already shown, divided."""
        a = tf.anchored({"o": 6800.0, "h": 6810.0, "l": 6800.0,
                         "c": 6805.0})
        assert a["held"] == 0.5                # half of the push back
        b = tf.anchored({"o": 6800.0, "h": 6810.0, "l": 6800.0,
                         "c": 6810.0})
        assert b["held"] == 1.0                # at the high

    def test_it_never_exceeds_one(self):
        a = tf.anchored({"o": 6800.0, "h": 6802.0, "l": 6800.0,
                         "c": 6806.0})
        assert a["held"] == 1.0

    def test_sitting_on_the_open_holds_nothing(self):
        a = tf.anchored({"o": 6800.0, "h": 6805.0, "l": 6795.0,
                         "c": 6800.0})
        assert a["from_open"] == 0.0
        assert a["held"] is None

    def test_an_empty_window_is_off(self):
        assert tf.anchored({})["on"] is False
        assert tf.anchored(None)["on"] is False

    def test_it_calls_no_setup(self):
        """"just show me the distance -- I'll call the setup". A
        key here that says take it is the thing he asked for the
        opposite of."""
        a = tf.anchored({"o": 6800.0, "h": 6805.0, "l": 6799.0,
                         "c": 6803.0})
        for k in ("side", "signal", "setup", "entry", "take",
                  "trade", "state", "word"):
            assert k not in a, k


class TestTheAnchorSwitch:
    """"something i can turn on and off"."""

    @staticmethod
    def _tape(monkeypatch):
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]
        tape.fusedbars = {(5_000, 2_000): FusedBars(tick_target=400,
                                                    ofi_target=1)}
        tick = 250_000_000
        base = 3_600_000.0
        # NOT A WHOLE NUMBER OF BARS. Landing exactly on a close
        # leaves the live bar empty and the reader with nothing to
        # say, which is a fixture artefact and not a behaviour.
        for i in range(2130):
            px = 6800.0 + i * 0.05
            raw = int(px * 1e9)
            tape.offer(_Rec(int((base + i * 0.2) * 1e9), raw, 2.0, "B",
                            raw, raw + tick, 100, 100))
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def _read(self, client, on):
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900"
                    f"&tf_anchor={'true' if on else 'false'}", headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "5000x2000",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        return (d.get("journal") or {}).get("chartsay") or {}

    def test_on_it_reports_the_distance(self, client, monkeypatch):
        self._tape(monkeypatch)
        cs = self._read(client, True)
        a = cs.get("anchor") or {}
        assert a.get("on") is True, cs
        assert a.get("open"), a
        assert a.get("from_open") is not None, a

    def test_off_it_reports_nothing(self, client, monkeypatch):
        self._tape(monkeypatch)
        cs = self._read(client, False)
        assert not (cs.get("anchor") or {}).get("on"), cs
        # AND THE REST OF THE LINE IS UNTOUCHED.
        assert cs.get("word"), cs
        assert (cs.get("pair") or {}).get("on") is True, cs

    def test_the_open_it_measures_from_is_the_windows(self, client,
                                                      monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        cs = self._read(client, True)
        a = cs["anchor"]
        assert a["open"] == tape.clockwins[900.0].current.last_open

    def test_it_survives_a_save_of_something_else(self, client,
                                                  monkeypatch):
        rt, _tape = self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_anchor=true",
                    headers=H)
        client.post("/api/journal/settings?coin=ES&tp_ticks=8", headers=H)
        assert rt.journal.settings("ES").tf_anchor is True

    def test_the_switch_is_on_the_page_and_saves(self, client, page_js):
        from tests.test_stack_strip import run_js

        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        assert 'id="jnlTfAnchor"' in page
        q = run_js(page_js, "jnlCheck", "jnlTfAnchor", True)
        assert "tf_anchor=true" in q, q
        q0 = run_js(page_js, "jnlCheck", "jnlTfAnchor", False)
        assert "tf_anchor=false" in q0, q0

    def test_it_comes_back_checked_on_a_reload(self, page_js):
        from tests.test_stack_strip import run_js

        assert run_js(page_js, "jnlBox", {"tf_anchor": True},
                      "jnlTfAnchor") is True
        assert run_js(page_js, "jnlBox", {"tf_anchor": False},
                      "jnlTfAnchor") is False


class TestTheBlockLineIsDrawn:
    """The last reading that was computed and never drawn looked
    exactly like a feature that does nothing."""

    @staticmethod
    def _say(anchor):
        return {"journal": {"chartsay": {
            "word": "GOING UP", "way": "up", "state": "up",
            "off": 0.0, "building": True, "say": "going up",
            "bar_ts": 5.0,
            "lower": {"per_bar": 1000, "dir": "up"},
            "lower2": {"per_bar": 2000, "dir": "up"},
            "pair": {"on": True, "label": "15m", "pair": [5000, 2000],
                     "tf_dir": "up", "state": "real_up",
                     "word": "REAL UP"},
            "anchor": anchor}}}

    def test_the_three_numbers_reach_the_element(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {"on": True, "open": 6800.0, "px": 6803.0,
             "from_open": 12.0, "up": 20.0, "down": 4.0, "held": 0.6}))
        assert "+12t" in out, out
        assert "+20t" in out, out
        assert "4t" in out, out
        assert "6800.00" in out, out
        assert "60%" in out, out
        # THE HEADLINE SURVIVES IT.
        assert "GOING UP" in out and "REAL UP" in out

    def test_a_negative_distance_reads_negative(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {"on": True, "open": 6800.0, "px": 6796.0,
             "from_open": -16.0, "up": 0.0, "down": 20.0,
             "held": 0.8}))
        assert "-16t" in out or "−16t" in out, out

    def test_off_draws_nothing(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say({"on": False}))
        assert "from the" not in out, out
        assert "GOING UP" in out

    def test_no_holding_figure_when_there_is_none(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {"on": True, "open": 6800.0, "px": 6800.0,
             "from_open": 0.0, "up": 20.0, "down": 20.0,
             "held": None}))
        assert "holding" not in out, out


class TestHowFarThroughTheBlock:
    """Nothing on the page said where in the fifteen minutes he
    was. He takes one trade per block, so the time left is part of
    the decision and it was not there."""

    W = {"o": 6800.0, "h": 6805.0, "l": 6799.0, "c": 6803.0,
         "start_ts": 900_000.0, "period_s": 900.0}

    def test_it_counts_down_from_the_boundary(self):
        a = tf.anchored(self.W, now=900_000.0 + 612.0)
        assert a["elapsed"] == 612.0
        assert a["left"] == 288.0
        assert a["pct"] == 0.68

    def test_at_the_open_the_whole_block_is_left(self):
        a = tf.anchored(self.W, now=900_000.0)
        assert a["left"] == 900.0 and a["elapsed"] == 0.0

    def test_it_never_runs_past_the_end(self):
        """A window that has not rolled yet must not report
        negative time, which would render as a countdown going
        backwards."""
        a = tf.anchored(self.W, now=900_000.0 + 1_500.0)
        assert a["left"] == 0.0
        assert a["elapsed"] == 900.0
        assert a["pct"] == 1.0

    def test_a_clock_behind_the_window_does_not_go_negative(self):
        a = tf.anchored(self.W, now=899_000.0)
        assert a["elapsed"] == 0.0 and a["left"] == 900.0

    def test_the_period_decides_the_countdown(self):
        a = tf.anchored({**self.W, "period_s": 300.0},
                        now=900_000.0 + 60.0)
        assert a["left"] == 240.0

    def test_no_period_reports_no_countdown(self):
        a = tf.anchored({k: v for k, v in self.W.items()
                         if k != "period_s"}, now=900_000.0)
        assert a["left"] is None and a["pct"] is None

    def test_the_wall_clock_drives_it_not_the_last_print(self):
        """A countdown driven off the tape would stop counting
        down whenever the tape went quiet -- which is exactly when
        someone would be staring at it."""
        quiet = {**self.W, "c": 6803.0, "trades": 1}
        early = tf.anchored(quiet, now=900_000.0 + 100.0)["left"]
        later = tf.anchored(quiet, now=900_000.0 + 500.0)["left"]
        assert later < early, (early, later)


class TestWhoPaidForTheMove:
    """Twelve ticks off the open on positive delta is being
    bought. The same twelve on negative delta is sellers hitting
    into it. Both read identically without this."""

    W = {"o": 6800.0, "h": 6805.0, "l": 6799.0, "c": 6803.0,
         "start_ts": 900_000.0, "period_s": 900.0,
         "buy": 5000.0, "sell": 3160.0, "unknown": 0.0}

    def test_up_on_buying_is_paid_for(self):
        a = tf.anchored({**self.W, "delta": 1840.0}, now=900_000.0)
        assert a["paid"] == "with"
        assert a["delta"] == 1840.0

    def test_up_on_selling_is_absorbed(self):
        a = tf.anchored({**self.W, "delta": -1200.0}, now=900_000.0)
        assert a["paid"] == "against"

    def test_down_on_selling_is_paid_for(self):
        a = tf.anchored({**self.W, "c": 6796.0, "delta": -1200.0},
                        now=900_000.0)
        assert a["from_open"] < 0
        assert a["paid"] == "with"

    def test_down_on_buying_is_absorbed(self):
        a = tf.anchored({**self.W, "c": 6796.0, "delta": 900.0},
                        now=900_000.0)
        assert a["paid"] == "against"

    def test_sitting_on_the_open_says_nothing(self):
        """"against" on a bar sitting on its open is a warning
        about nothing."""
        a = tf.anchored({**self.W, "c": 6800.0, "delta": -900.0},
                        now=900_000.0)
        assert a["paid"] == ""

    def test_no_delta_says_nothing(self):
        a = tf.anchored({**self.W, "delta": 0.0}, now=900_000.0)
        assert a["paid"] == ""

    def test_a_sideless_tape_is_reported_not_hidden(self):
        """A tape that cannot attribute its prints must not read
        as a balanced one."""
        a = tf.anchored({**self.W, "delta": 100.0, "buy": 100.0,
                         "sell": 0.0, "unknown": 900.0},
                        now=900_000.0)
        assert a["unknown"] == 0.9, a

    def test_a_clean_tape_reports_none(self):
        a = tf.anchored({**self.W, "delta": 1840.0}, now=900_000.0)
        assert a["unknown"] == 0.0


class TestBothReachTheScreen:
    """The last two readings that were computed and never drawn
    each looked exactly like a feature that does nothing."""

    @staticmethod
    def _say(anchor):
        return {"journal": {"chartsay": {
            "word": "GOING UP", "way": "up", "state": "up",
            "off": 0.0, "building": True, "say": "going up",
            "bar_ts": 5.0, "lower": {}, "lower2": {},
            "pair": {"on": True, "label": "15m", "pair": [5000, 2000],
                     "tf_dir": "up", "state": "real_up",
                     "word": "REAL UP"},
            "anchor": anchor}}}

    BASE = {"on": True, "open": 6800.0, "px": 6803.0,
            "from_open": 12.0, "up": 20.0, "down": 4.0, "held": 0.6,
            "unknown": 0.0}

    def test_the_countdown_is_drawn_as_minutes_and_seconds(self,
                                                           page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": 288.0, "elapsed": 612.0,
             "delta": 1840.0, "paid": "with"}))
        assert "4:48" in out, out
        assert "left" in out

    def test_the_last_minute_is_marked(self, page_js):
        """One trade per block, so the final minute is a different
        proposition and reads as one."""
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": 45.0, "delta": 100.0,
             "paid": "with"}))
        assert "0:45" in out, out
        assert 'class="short">0:45' in out, out

    def test_absorbed_says_so(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": 300.0, "delta": -1200.0,
             "paid": "against"}))
        assert "absorbed" in out, out
        assert "-1200" in out, out
        assert "paid for" not in out

    def test_paid_for_says_so(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": 300.0, "delta": 1840.0,
             "paid": "with"}))
        assert "paid for" in out, out
        assert "+1840" in out, out

    def test_a_sideless_tape_is_called_out(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": 300.0, "delta": 100.0,
             "paid": "with", "unknown": 0.9}))
        assert "90% no side" in out, out

    def test_a_clean_tape_is_not_nagged_about(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": 300.0, "delta": 100.0,
             "paid": "with", "unknown": 0.02}))
        assert "no side" not in out, out

    def test_no_countdown_draws_no_countdown(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", self._say(
            {**self.BASE, "left": None, "delta": 0.0, "paid": ""}))
        # NOT a bare "left" -- margin-left, padding-left and
        # border-left all contain it, and the test passed for the
        # wrong reason until it was pinned to the countdown's own
        # markup.
        assert " left</span>" not in out, out
        assert "+12t" in out


class TestTheDeltaIsTheTapeNotTheBook:
    """`net_cvd` is what the aggressors did; `net_ofi` is what the
    book did. They are different measurements that both sit on the
    same window, and the one labelled "paid for" has to be the
    trades -- a book number wearing that word would say someone
    bought when nobody did."""

    @staticmethod
    def _tape(monkeypatch):
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]
        tape.fusedbars = {(5_000, 2_000): FusedBars(tick_target=400,
                                                    ofi_target=1)}
        tick = 250_000_000
        base = 4_500_000.0
        # SELLERS AGGRESSING INTO A RISING BOOK. The traded delta
        # goes one way and the book goes the other, so a reading
        # taken off the wrong one is unmissable.
        for i in range(2130):
            px = 6800.0 + i * 0.02
            raw = int(px * 1e9)
            tape.offer(_Rec(int((base + i * 0.2) * 1e9), raw, 2.0, "A",
                            raw, raw + tick, 400, 40))
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def test_the_fixture_makes_them_disagree(self, monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        cur = tape.clockwins[900.0].current
        assert cur.net_cvd < 0, cur.net_cvd
        assert cur.net_cvd != cur.net_ofi, (cur.net_cvd, cur.net_ofi)

    def test_the_route_reports_the_traded_delta(self, client,
                                                monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900"
                    "&tf_anchor=true", headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "5000x2000",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        a = ((d.get("journal") or {}).get("chartsay") or {}).get("anchor")
        cur = tape.clockwins[900.0].current
        assert a and a.get("on") is True, d.get("journal")
        assert a["delta"] == round(float(cur.net_cvd), 1), (a, cur.net_cvd)
        assert a["delta"] != round(float(cur.net_ofi), 1), a

    def test_price_up_on_selling_reads_absorbed(self, client,
                                                monkeypatch):
        """The shape this number exists to catch."""
        _rt, _tape = self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900"
                    "&tf_anchor=true", headers=H)
        client.get("/api/chart",
                   params={"coin": "ES", "interval": "5000x2000",
                           "bars": 300}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        a = ((d.get("journal") or {}).get("chartsay") or {}).get("anchor")
        assert a["from_open"] > 0, a
        assert a["paid"] == "against", a


class TestTheStripFollowsTheChart:
    """Chris: "the reader that sits under the stack under your
    timeframe ... i would like it to read whatever i select on the
    chart including the timeframe if i select that as well".

    It read the OFI panel's own contract size -- a different
    control in a different panel -- so the line under the stack
    could describe a series he was not looking at.
    """

    @staticmethod
    def _tape(monkeypatch):
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from liqmap.tickbar import PER_BAR_CHOICES, TickBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]
        tape.tickbars = {int(n): TickBars(per_bar=int(n))
                         for n in PER_BAR_CHOICES}
        tape.fusedbars = {(a, b): FusedBars(tick_target=400, ofi_target=1)
                          for a, b in ((5_000, 2_000), (10_000, 4_000))}
        tick = 250_000_000
        base = 5_400_000.0
        for i in range(2130):
            px = 6800.0 + i * 0.03
            raw = int(px * 1e9)
            tape.offer(_Rec(int((base + i * 0.2) * 1e9), raw, 2.0, "B",
                            raw, raw + tick, 100, 100))
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def _strip(self, client, interval):
        H = {"Authorization": "Bearer t0ken"}
        r = client.get("/api/chart",
                       params={"coin": "ES", "interval": interval,
                               "bars": 200}, headers=H)
        assert r.status_code == 200, r.text
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        return ((d.get("journal") or {}).get("chartsay") or {}).get("strip")

    def test_a_fused_selection_is_read_as_that_pair(self, client,
                                                    monkeypatch):
        self._tape(monkeypatch)
        s = self._strip(client, "5000x2000")
        assert s["on"] is True, s
        assert s["kind"] == "fused" and s["label"] == "5000x2000", s
        assert s["dir"] in ("up", "down"), s

    def test_selecting_the_other_pair_moves_it(self, client, monkeypatch):
        self._tape(monkeypatch)
        assert self._strip(client, "5000x2000")["label"] == "5000x2000"
        assert self._strip(client, "10000x4000")["label"] == "10000x4000"

    def test_a_tick_selection_is_read_as_that_tick_series(self, client,
                                                          monkeypatch):
        self._tape(monkeypatch)
        s = self._strip(client, "1000t")
        assert s["on"] is True, s
        assert s["kind"] == "tick", s
        assert "1000" in s["label"] or "1,000" in s["label"], s

    def test_a_timeframe_is_read_as_the_clock_window(self, client,
                                                     monkeypatch):
        """"including the timeframe if i select that as well" --
        there is no OFI accumulator behind a 15-minute candle, but
        the window has the period's own net OFI and net delta."""
        _rt, tape = self._tape(monkeypatch)
        s = self._strip(client, "15m")
        assert s["on"] is True, s
        assert s["kind"] == "time" and s["label"] == "15m", s
        cur = tape.clockwins[900.0].current
        assert s["delta"] == float(cur.net_cvd), (s, cur.net_cvd)
        assert s["ofi"] == float(cur.net_ofi), (s, cur.net_ofi)

    def test_the_five_minute_window_is_its_own(self, client, monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        s = self._strip(client, "5m")
        assert s["label"] == "5m", s
        assert s["delta"] == float(tape.clockwins[300.0].current.net_cvd)

    def test_the_book_and_the_tape_are_kept_apart(self, client,
                                                  monkeypatch):
        """Two different measurements. A single blended number
        would hide the case where they disagree, which is the one
        worth seeing."""
        _rt, tape = self._tape(monkeypatch)
        s = self._strip(client, "15m")
        cur = tape.clockwins[900.0].current
        assert float(cur.net_ofi) != float(cur.net_cvd), cur
        assert s["ofi"] != s["delta"], s


class TestTheStripDecidesNothing:
    """Asked directly whether the rule should follow the chart,
    Chris said display only."""

    def test_the_rule_does_not_read_the_selection(self):
        for name in ("fusedread.py", "fusion.py", "journal.py"):
            src = (SRC / name).read_text()
            assert "_chart_sel" not in src, name
            assert "_strip_read" not in src, name

    def test_the_gate_still_reads_its_own_settings(self):
        """The gate's pair comes from `fused_ticks`/`fused_ofi`.
        If the chart could move it, selecting a chart would change
        what the auto trader trades."""
        src = (SRC / "web.py").read_text()
        i = src.index("            _fpair = (int(getattr(s, \"fused_ticks\"")
        seg = src[i:i + 400]
        assert "_chart_sel" not in seg, seg[:200]
        assert "fused_ticks" in seg


class TestTheStripReachesTheScreen:

    @staticmethod
    def _say(strip):
        return {"journal": {"chartsay": {
            "word": "GOING UP", "way": "up", "state": "up",
            "off": 0.0, "building": True, "say": "going up",
            "bar_ts": 5.0, "lower": {}, "lower2": {},
            "pair": {}, "anchor": {"on": False}, "strip": strip}}}

    def test_a_fused_reading_is_drawn(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSayStrip", self._say(
            {"on": True, "kind": "fused", "label": "5000x2000",
             "dir": "up", "ofi": 640.0, "delta": -120.0, "px": 6803.25}))
        assert "5000x2000" in out, out
        assert "UP" in out and "6803.25" in out, out
        assert "+640" in out and "-120" in out, out

    def test_a_timeframe_reading_is_drawn(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSayStrip", self._say(
            {"on": True, "kind": "time", "label": "15m", "dir": "down",
             "ofi": -2400.0, "delta": -900.0, "px": 6791.0}))
        assert "15m" in out and "DOWN" in out, out
        assert "-2,400" in out or "-2400" in out, out

    def test_a_selection_with_nothing_behind_it_says_so(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSayStrip", self._say(
            {"on": False, "kind": "time", "label": "1h",
             "why": "no window is kept for that interval"}))
        assert "no window is kept" in out, out


class TestTheChartCanBeATimeCandle:
    """THE BUG THIS CLASS EXISTS FOR.

    Chris: "the reader is still just reading the pairs and not
    just the 15 minute candle from the chart itself".

    The chart's candle selector offered tick sizes and fused pairs
    and NOTHING ELSE -- he could not put the chart on a timeframe
    at all. Every reader that follows the chart was following
    faithfully; there was never anything but a pair to follow. The
    route had served time bars the whole time and nothing could
    ask it for one.
    """

    TIMES = ["1m", "5m", "15m"]

    def test_the_selector_offers_them(self, client):
        import re

        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        i = page.index('id="sInt"')
        seg = page[i:page.index("</select>", i)]
        vals = [m.group(1) for m in
                re.finditer(r'<option value="([^"]+)"', seg)]
        for t in self.TIMES:
            assert t in vals, (t, vals)
        # AND THE COUNT SERIES ARE STILL THERE.
        assert "5000x2000" in vals and "1000t" in vals, vals

    @staticmethod
    def _tape(monkeypatch):
        from tests.test_tfoverlay import TestTheStripFollowsTheChart as S
        return S._tape(monkeypatch)

    def _read(self, client, interval):
        H = {"Authorization": "Bearer t0ken"}
        r = client.get("/api/chart",
                       params={"coin": "ES", "interval": interval,
                               "bars": 200}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        return r.json(), (d.get("journal") or {}).get("chartsay") or {}

    def test_the_reader_reads_the_time_candle(self, client, monkeypatch):
        """THE SAME WORDS. `fusedsay` wants an open, a high, a low
        and a close -- it does not care what closed the bar -- so
        GOING UP means the same thing on a 15-minute candle as on
        a fused one."""
        _rt, tape = self._tape(monkeypatch)
        _ch, cs = self._read(client, "15m")
        cur = tape.clockwins[900.0].current
        assert cs.get("state") in ("up", "down", "up_pullback",
                                   "down_pullback", "nowhere"), cs
        assert cs.get("word"), cs
        # IT IS THAT CANDLE, not a pair that happens to agree.
        assert cs.get("bar_ts") == float(cur.start_ts), (cs, cur.start_ts)

    def test_it_follows_the_period_selected(self, client, monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        for iv, per in (("5m", 300.0), ("15m", 900.0)):
            _ch, cs = self._read(client, iv)
            cur = tape.clockwins[per].current
            assert cs["bar_ts"] == float(cur.start_ts), (iv, cs)

    def test_a_pair_still_reads_the_pair(self, client, monkeypatch):
        """The time path must not capture the count charts."""
        _rt, tape = self._tape(monkeypatch)
        _ch, cs = self._read(client, "5000x2000")
        win = tape.clockwins[900.0].current
        assert cs.get("word"), cs
        assert cs["bar_ts"] != float(win.start_ts), cs

    def test_no_verdict_against_itself_on_a_time_chart(self, client,
                                                       monkeypatch):
        """The pair cell compares the charted bar with the time
        candle. On a time chart they are one object, and the
        answer would be REAL UP every time it was not flat."""
        self._tape(monkeypatch)
        _ch, cs = self._read(client, "15m")
        assert (cs.get("pair") or {}).get("on") is False, cs
        assert "timeframe" in str((cs.get("pair") or {}).get("why")), cs

    def test_no_overlay_drawn_on_a_time_chart(self, client, monkeypatch):
        """Nothing to lay a time candle over when the chart IS
        time candles.

        It falls out of the route rather than being guarded for:
        the overlay is built in the count branches and the time
        branch never reaches them. The claim is worth keeping --
        it is what stops a box being drawn round every candle --
        but there is no `if` to point at, so this pins the
        behaviour instead.
        """
        self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900",
                    headers=H)
        ch, _cs = self._read(client, "15m")
        assert ch.get("tf_overlay") is None, ch.get("tf_overlay")
        # AND IT IS STILL DRAWN ON A COUNT CHART.
        ch2, _ = self._read(client, "5000x2000")
        assert (ch2.get("tf_overlay") or {}).get("buckets"), ch2

    def test_the_strip_follows_it_too(self, client, monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        _ch, cs = self._read(client, "15m")
        s = cs.get("strip") or {}
        assert s.get("kind") == "time" and s.get("label") == "15m", s
        assert s["delta"] == float(tape.clockwins[900.0].current.net_cvd)

    def test_the_block_reading_still_works_on_a_time_chart(self, client,
                                                           monkeypatch):
        """The anchor is about the block, not about which chart is
        up, so selecting the timeframe must not switch it off."""
        self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&tf_overlay_s=900"
                    "&tf_anchor=true", headers=H)
        _ch, cs = self._read(client, "15m")
        a = cs.get("anchor") or {}
        assert a.get("on") is True, cs
        assert a.get("left") is not None, a


class TestAReaderCanBeATimeframe:
    """Chris, pointing at the `500T UP` / `1,000T UP` cells: "what
    im asking for is for the reader to read the 15 minute like it
    reads a tick chart" -- and, before that, "if you load
    everything into a drop down i can select itll know which one i
    want it to read".

    Same cell, same two words, same place on the line. The only
    difference is which candle is asked.
    """

    @staticmethod
    def _tape(monkeypatch):
        from tests.test_tfoverlay import TestTheStripFollowsTheChart as S
        return S._tape(monkeypatch)

    def _cells(self, client, a, b=2000):
        H = {"Authorization": "Bearer t0ken"}
        client.post(f"/api/journal/settings?coin=ES&say_tick_bar={a}"
                    f"&say_tick_bar_2={b}", headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        return cs.get("lower") or {}, cs.get("lower2") or {}

    def test_a_tick_size_still_reads_a_tick_chart(self, client,
                                                  monkeypatch):
        self._tape(monkeypatch)
        low, _ = self._cells(client, 1000)
        assert low["per_bar"] == 1000 and low["tf"] is False, low
        assert low["label"] == "1,000T", low

    def test_a_timeframe_reads_the_time_candle(self, client,
                                               monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        low, _ = self._cells(client, -900)
        assert low["tf"] is True, low
        assert low["label"] == "15m", low
        assert low["dir"] == tape.clockwins[900.0].current.last_dir, low

    def test_each_period_is_its_own(self, client, monkeypatch):
        self._tape(monkeypatch)
        for secs, want in ((-60, "1m"), (-300, "5m"), (-900, "15m")):
            low, _ = self._cells(client, secs)
            assert low["label"] == want, (secs, low)

    def test_the_two_readers_are_independent(self, client, monkeypatch):
        """One on a tick chart and one on a timeframe, side by
        side -- which is the pairing he asked for."""
        self._tape(monkeypatch)
        low, low2 = self._cells(client, 1000, -900)
        assert low["label"] == "1,000T" and low["tf"] is False, low
        assert low2["label"] == "15m" and low2["tf"] is True, low2

    def test_the_setting_survives_the_round_trip(self, client,
                                                 monkeypatch):
        rt, _tape = self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&say_tick_bar=-900",
                    headers=H)
        assert int(rt.journal.settings("ES").say_tick_bar) == -900

    def test_a_period_with_no_window_falls_back(self, client,
                                                monkeypatch):
        """A selection the engine keeps no window for must not be
        stored -- it would read the nearest and say nothing about
        having done so."""
        rt, _tape = self._tape(monkeypatch)
        client.post("/api/journal/settings?coin=ES&say_tick_bar=-7",
                    headers={"Authorization": "Bearer t0ken"})
        assert int(rt.journal.settings("ES").say_tick_bar) == 1000

    def test_both_dropdowns_offer_the_timeframes(self, client):
        import re

        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        for sel in ('jnlSayTick"', 'jnlSayTick2"'):
            i = page.index(f'<select id="{sel}')
            seg = page[i:page.index("</select>", i)]
            vals = {m.group(1) for m in
                    re.finditer(r'<option value="(-?\d+)"', seg)}
            for t in ("-60", "-300", "-900"):
                assert t in vals, (sel, t, sorted(vals))
            # AND THE TICK SIZES ARE STILL THERE.
            assert "1000" in vals and "5000" in vals, sorted(vals)

    def test_the_cell_is_drawn_with_the_period_name(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", {"journal": {"chartsay": {
            "word": "GOING UP", "way": "up", "state": "up", "off": 0.0,
            "building": True, "say": "x", "bar_ts": 5.0,
            "lower": {"per_bar": 1000, "label": "1,000T", "tf": False,
                      "dir": "up"},
            "lower2": {"per_bar": -900, "label": "15m", "tf": True,
                       "dir": "down"},
            "pair": {}, "anchor": {"on": False}, "strip": {}}}})
        assert "1,000T" in out, out
        assert "15m" in out, out
        assert 'class="short">DOWN' in out, out
        # NOT "-900T" -- the label is what names it.
        assert "-900" not in out, out


def _m(ts, o, h, l, c):
    return {"ts": float(ts), "o": o, "h": h, "l": l, "c": c}


class TestTheStatesTheBlockMovedThrough:
    """Chris, asked what "step by step" meant: the sequence of
    states within the candle -- "GOING UP, UP PULLING BACK, GOING
    UP" -- so the swings it has already made are visible rather
    than only where it ended up."""

    UP_BACK_UP = [_m(0, 6800, 6803, 6800, 6803),
                  _m(60, 6803, 6806, 6802, 6806),
                  _m(120, 6806, 6807, 6801, 6802),
                  _m(180, 6802, 6803, 6800, 6801),
                  _m(240, 6801, 6809, 6801, 6809)]

    @staticmethod
    def _read():
        from liqmap import fusedsay

        return fusedsay.read

    def test_it_reports_the_turns(self):
        out = tf.steps(self.UP_BACK_UP, 900, read=self._read())
        assert [p["word"] for p in out] == [
            "GOING UP", "UP, PULLING BACK", "GOING UP"], out

    def test_consecutive_repeats_collapse(self):
        """A candle reading GOING UP for eleven minutes is one
        step, not eleven -- the trail is the turns, and leaving
        the repeats in buries them."""
        out = tf.steps(self.UP_BACK_UP, 900, read=self._read())
        assert [p["bars"] for p in out] == [2, 2, 1], out
        assert len(out) == 3

    def test_the_open_never_moves(self):
        """Every step is the same question asked earlier: what is
        THIS candle doing. Reading each minute standalone would
        answer a different question at every step."""
        out = tf.steps([_m(0, 6800, 6805, 6800, 6805),
                        _m(60, 6805, 6810, 6805, 6810),
                        # This minute FALLS, and the block is
                        # still well above its own open -- so the
                        # candle is pulling back, not going down.
                        _m(120, 6810, 6810, 6803, 6804)],
                       900, read=self._read())
        assert out[0]["word"] == "GOING UP"
        assert out[-1]["word"] == "UP, PULLING BACK", out
        assert out[-1]["way"] == "up", out

    def test_a_steady_candle_is_one_step(self):
        out = tf.steps([_m(i * 60, 6800 + i, 6801 + i, 6800 + i,
                           6801 + i) for i in range(8)],
                       900, read=self._read())
        assert len(out) == 1, out
        assert out[0]["bars"] == 8

    def test_each_step_carries_when_it_began(self):
        out = tf.steps(self.UP_BACK_UP, 900, read=self._read())
        assert [p["ts"] for p in out] == [0.0, 120.0, 240.0], out
        assert out[0]["until"] == 60.0, out

    def test_junk_minutes_are_skipped(self):
        out = tf.steps([{"ts": 0}, None, "x",
                        _m(60, 6800, 6803, 6800, 6803)],
                       900, read=self._read())
        assert len(out) == 1 and out[0]["word"] == "GOING UP"

    def test_nothing_in_means_nothing_out(self):
        assert tf.steps([], 900, read=self._read()) == []
        assert tf.steps(None, 900, read=self._read()) == []
        assert tf.steps(self.UP_BACK_UP, 900, read=None) == []


class TestTheTrailReachesTheRouteAndTheScreen:

    @staticmethod
    def _tape(monkeypatch):
        from tests.test_tfoverlay import TestTheStripFollowsTheChart as S
        return S._tape(monkeypatch)

    def test_a_timeframe_reader_brings_the_trail(self, client,
                                                 monkeypatch):
        self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&say_tick_bar=-900",
                    headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        st = cs.get("steps")
        assert isinstance(st, list), cs
        assert st, "the trail is empty with a block of minutes behind it"
        for p in st:
            assert p["word"], p
            assert p["state"] in ("up", "down", "up_pullback",
                                  "down_pullback", "nowhere"), p

    def test_a_tick_reader_brings_no_trail(self, client, monkeypatch):
        """The trail is about a timeframe. Nothing is set to one,
        so there is nothing to walk."""
        self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&say_tick_bar=1000"
                    "&say_tick_bar_2=2000", headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        assert cs.get("steps") == [], cs.get("steps")

    def test_a_one_minute_block_has_no_steps(self, client, monkeypatch):
        """There is nothing inside a minute to walk."""
        self._tape(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&say_tick_bar=-60",
                    headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        assert cs.get("steps") == [], cs.get("steps")

    def test_the_trail_is_drawn(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", {"journal": {"chartsay": {
            "word": "GOING UP", "way": "up", "state": "up", "off": 0.0,
            "building": True, "say": "x", "bar_ts": 5.0,
            "lower": {}, "lower2": {}, "pair": {},
            "anchor": {"on": False}, "strip": {},
            "steps": [
                {"state": "up", "word": "GOING UP", "way": "up",
                 "ts": 0.0, "until": 60.0, "bars": 2},
                {"state": "up_pullback", "word": "UP, PULLING BACK",
                 "way": "up", "ts": 120.0, "until": 180.0, "bars": 2},
                {"state": "up", "word": "GOING UP", "way": "up",
                 "ts": 240.0, "until": 240.0, "bars": 1}]}}})
        assert out.count("GOING UP") >= 3, out
        assert "UP, PULLING BACK" in out, out
        assert "&rarr;" in out, out
        assert "2m" in out, out

    def test_no_trail_draws_nothing(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", {"journal": {"chartsay": {
            "word": "GOING UP", "way": "up", "state": "up", "off": 0.0,
            "building": True, "say": "x", "bar_ts": 5.0,
            "lower": {}, "lower2": {}, "pair": {},
            "anchor": {"on": False}, "strip": {}, "steps": []}}})
        assert "&rarr;" not in out, out
        assert "GOING UP" in out


class TestTheRunningCandleIsReallyRunning:
    """Every step asks what THIS candle is doing, so the high and
    the low have to carry forward. A step that re-reads only the
    latest minute's own extremes answers a different question and
    the trail stops joining up."""

    def test_the_high_carries_forward(self):
        """Minute two's own high IS its close, so read alone it
        would say GOING UP -- at the top of its range. Against the
        candle's real high it is a pullback, which is what the
        block is actually doing."""
        from liqmap import fusedsay

        out = tf.steps([_m(0, 6800, 6810, 6800, 6810),
                        _m(60, 6810, 6806, 6803, 6806)],
                       900, read=fusedsay.read)
        assert [p["word"] for p in out] == [
            "GOING UP", "UP, PULLING BACK"], out

    def test_the_low_carries_forward(self):
        from liqmap import fusedsay

        out = tf.steps([_m(0, 6810, 6810, 6800, 6800),
                        _m(60, 6800, 6806, 6804, 6804)],
                       900, read=fusedsay.read)
        assert [p["word"] for p in out] == [
            "GOING DOWN", "DOWN, PULLING BACK"], out


class TestTheTrailIsThisBlockOnly:
    """The trail is about the candle in progress. Minutes from the
    block before it belong to a candle that has already closed,
    and walking them in would describe a bar nobody is looking
    at."""

    @staticmethod
    def _two_blocks(monkeypatch):
        """A tape running well over one fifteen-minute boundary."""
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        tape.clockwins = {p: ClockWindows(period_s=p)
                          for p in (60.0, 300.0, 900.0)}
        tape.clockwin = tape.clockwins[900.0]
        tape.fusedbars = {(5_000, 2_000): FusedBars(tick_target=400,
                                                    ofi_target=1)}
        tick = 250_000_000
        base = 5_400_000.0          # a 15-minute boundary exactly
        # Thirty-five minutes: two whole blocks and part of a third.
        for i in range(2100):
            t = base + i          # one print a second
            px = 6800.0 + (i % 120) * 0.25
            raw = int(px * 1e9)
            tape.offer(_Rec(int(t * 1e9), raw, 2.0,
                            "B" if i % 2 else "A",
                            raw, raw + tick, 100, 100))
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def test_the_fixture_really_crossed_a_boundary(self, monkeypatch):
        _rt, tape = self._two_blocks(monkeypatch)
        assert len(tape.clockwins[900.0].done) >= 2, "only one block"
        assert len(tape.clockwins[60.0].done) >= 20

    def test_no_minute_from_an_earlier_block_is_walked(self, client,
                                                       monkeypatch):
        _rt, tape = self._two_blocks(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&say_tick_bar=-900",
                    headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        st = cs.get("steps") or []
        assert st, cs
        start = float(tape.clockwins[900.0].current.start_ts)
        for p in st:
            assert p["ts"] >= start, (p, start)
            assert p["ts"] < start + 900.0, (p, start)
        # AND IT CANNOT BE MORE MINUTES THAN A BLOCK HOLDS.
        assert sum(p["bars"] for p in st) <= 15, st


class TestATimeChartNeverReadsAPair:
    """THE BUG THIS CLASS EXISTS FOR.

    When the clock window was not available, the time branch fell
    out of its `if` and carried straight on into the fused branch.
    So a 15-minute chart quietly read the 5,000x2,000 bar instead:
    it reset when THAT bar reset, and said GOING NOWHERE because a
    fresh count bar has no range yet.

    Chris found it by watching the real candle on Ironbeam beside
    it -- nothing on the screen could have told him, which is the
    part that matters. A reading that silently describes a
    different series is worse than no reading.
    """

    @staticmethod
    def _tape(monkeypatch, windows=True):
        from liqmap.clockwin import ClockWindows
        from liqmap.cme_tape import Tape
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _Rec

        rt = web_rt()
        monkeypatch.setattr(rt, "is_cme",
                            lambda c: str(c).upper().startswith("ES"))
        monkeypatch.setattr(rt, "feed", None, raising=False)
        tape = Tape(symbol="ES")
        if windows:
            tape.clockwins = {p: ClockWindows(period_s=p)
                              for p in (60.0, 300.0, 900.0)}
            tape.clockwin = tape.clockwins[900.0]
        # A FUSED SERIES THAT IS PLAINLY DOING SOMETHING, so a
        # reading of it could not be mistaken for silence.
        b = FusedBars(tick_target=400, ofi_target=1)
        tape.fusedbars = {(5_000, 2_000): b}
        tick = 250_000_000
        base = 6_300_000.0
        for i in range(2130):
            px = 6800.0 + i * 0.03
            raw = int(px * 1e9)
            tape.offer(_Rec(int((base + i * 0.2) * 1e9), raw, 2.0, "B",
                            raw, raw + tick, 100, 100))
        monkeypatch.setattr(rt.ofi, "tape", tape, raising=False)
        return rt, tape

    def _read(self, client, interval="15m"):
        H = {"Authorization": "Bearer t0ken"}
        client.get("/api/chart",
                   params={"coin": "ES", "interval": interval,
                           "bars": 200}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        return (d.get("journal") or {}).get("chartsay") or {}

    def test_with_a_window_it_reads_the_time_candle(self, client,
                                                    monkeypatch):
        _rt, tape = self._tape(monkeypatch)
        cs = self._read(client)
        cur = tape.clockwins[900.0].current
        assert cs["bar_ts"] == float(cur.start_ts), cs
        bar = cs.get("tf_bar") or {}
        assert bar.get("period_s") == 900 and bar.get("label") == "15m"
        assert bar.get("o") == float(cur.last_open), bar

    def test_without_a_window_it_refuses_rather_than_reading_a_pair(
            self, client, monkeypatch):
        """THE EXACT FAILURE. No clock windows at all, a fused
        series busily printing beside it -- and the reading must
        NOT become that series."""
        _rt, tape = self._tape(monkeypatch, windows=False)
        tape.clockwins = None
        tape.clockwin = None
        cs = self._read(client)
        assert cs.get("word") == "", cs
        assert "waiting on the 15m candle" in str(cs.get("say")), cs
        # AND IT IS NOT THE FUSED BAR'S READING.
        live = [r for r in tape.fusedbars[(5_000, 2_000)].rows(
            limit=2, include_live=True)
            if not str(r.get("close_reason") or "")]
        if live:
            assert cs.get("bar_ts") != live[-1].get("ts"), cs

    def test_the_reading_never_carries_a_fused_bars_timestamp(
            self, client, monkeypatch):
        """`bar_ts` drives the chirp. On a time chart it has to be
        the window's start -- a fused bar's timestamp there is
        what made it 'reset at the same exact time'."""
        _rt, tape = self._tape(monkeypatch)
        cs = self._read(client)
        # THE LIVE FUSED BAR is the one a fall-through would have
        # read. The fixture's tape begins exactly on a 15-minute
        # boundary, so the FIRST fused bar legitimately shares the
        # window's start -- comparing against all of them failed
        # on that coincidence rather than on the behaviour.
        live = [r["ts"] for r in tape.fusedbars[(5_000, 2_000)].rows(
            limit=2, include_live=True)
            if not str(r.get("close_reason") or "")]
        assert live, "the fixture has no live fused bar"
        assert cs["bar_ts"] != live[-1], (cs["bar_ts"], live)
        assert cs["bar_ts"] == float(
            tape.clockwins[900.0].current.start_ts)

    def test_a_pair_chart_still_reads_the_pair(self, client,
                                               monkeypatch):
        """The guard must not capture the count charts."""
        _rt, tape = self._tape(monkeypatch)
        cs = self._read(client, "5000x2000")
        assert cs.get("word"), cs
        assert cs.get("tf_bar") is None, cs
        assert cs["bar_ts"] != float(
            tape.clockwins[900.0].current.start_ts)


class TestAnEmptyWindowSaysWhy:
    """An empty dict is indistinguishable from "the candle is
    flat". Telling those apart is the difference between a
    reading and a guess, and it is what made the fall-through
    invisible for as long as it was."""

    def test_no_window_at_all_is_named(self, client, monkeypatch):
        from tests.test_tfoverlay import TestATimeChartNeverReadsAPair as T

        _rt, tape = T._tape(monkeypatch, windows=False)
        tape.clockwins = None
        tape.clockwin = None
        cs = T()._read(client)
        assert cs.get("why"), cs
        assert "window" in str(cs.get("say")), cs

    def test_a_usable_window_carries_no_why(self, client, monkeypatch):
        from tests.test_tfoverlay import TestATimeChartNeverReadsAPair as T

        T._tape(monkeypatch)
        cs = T()._read(client)
        assert not cs.get("why"), cs
        assert cs.get("word"), cs


class TestTheHeadlineIsThreeWords:
    """Chris, pointing at the corner that reads whatever pair is
    charted: "the only thing i want it to say is either up, down
    or nowhere based on the candle that is printing"."""

    @staticmethod
    def _tape(monkeypatch):
        from tests.test_tfoverlay import TestTheStripFollowsTheChart as S
        return S._tape(monkeypatch)

    def _word(self, client, interval="5000x2000"):
        H = {"Authorization": "Bearer t0ken"}
        client.get("/api/chart",
                   params={"coin": "ES", "interval": interval,
                           "bars": 200}, headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        return (d.get("journal") or {}).get("chartsay") or {}

    def test_on_a_pair_it_is_one_of_three(self, client, monkeypatch):
        self._tape(monkeypatch)
        cs = self._word(client)
        assert cs["word"] in ("UP", "DOWN", "NOWHERE", ""), cs

    def test_on_a_timeframe_it_is_one_of_three(self, client,
                                               monkeypatch):
        self._tape(monkeypatch)
        cs = self._word(client, "15m")
        assert cs["word"] in ("UP", "DOWN", "NOWHERE", ""), cs

    def test_a_pullback_still_says_its_direction(self, client,
                                                 monkeypatch):
        """THE STATE IS KEPT, IT IS JUST NOT SAID HERE. A pullback
        off a high is still an up candle and the headline says UP
        -- it does not go quiet and it does not say NOWHERE."""
        from liqmap.fusedbar import FusedBars
        from tests.test_cme_panels import _cme
        from tests.test_tfoverlay import TestTheVerdictAndTheSentenceReadOneBar as V

        rt, tape = _cme(monkeypatch)
        V._pullback_bar(rt, tape)
        H = {"Authorization": "Bearer t0ken"}
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = (d.get("journal") or {}).get("chartsay") or {}
        assert cs["state"] == "up_pullback", cs
        assert cs["word"] == "UP", cs
        assert FusedBars is not None

    def test_the_pullback_states_survive_for_everything_else(self):
        """Collapsing them in the reader would take the verdict's
        TRUE PULLBACK and the step trail with it. Only the
        headline word is cut."""
        from liqmap import fusedsay

        r = fusedsay.read([{"ts": 0.0, "o": 100.0, "h": 101.5,
                            "l": 100.0, "c": 100.75,
                            "close_reason": ""}])
        assert r["state"] == "up_pullback", r
        assert r["word"] == "UP, PULLING BACK", r
        assert ("up_pullback", "down") in tf.VERDICTS

    def test_the_trail_still_reads_them_in_full(self, page_js):
        """The headline is three words; the trail is not."""
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay", {"journal": {"chartsay": {
            "word": "UP", "way": "up", "state": "up_pullback",
            "off": 6.0, "building": True, "say": "x", "bar_ts": 5.0,
            "lower": {}, "lower2": {}, "pair": {},
            "anchor": {"on": False}, "strip": {},
            "steps": [{"state": "up", "word": "GOING UP", "way": "up",
                       "ts": 0.0, "until": 0.0, "bars": 1},
                      {"state": "up_pullback",
                       "word": "UP, PULLING BACK", "way": "up",
                       "ts": 60.0, "until": 60.0, "bars": 1}]}}})
        head = out.split("</b>")[0]
        assert ">UP" in head and "PULLING" not in head, head
        # ...and the trail below it keeps the full wording.
        assert "UP, PULLING BACK" in out, out


class TestTheHeadlineNamesTheRightDirection:
    """`word in ("UP", "DOWN", "NOWHERE")` passes just as happily
    when the two are swapped. The direction has to be pinned to a
    candle that is unmistakably going one way."""

    @staticmethod
    def _bar(tape, up: bool, pullback: bool):
        """A live fused bar going one way, optionally off its
        extreme.

        THE TICK TARGET IS WHAT KEEPS IT OPEN. A fused bar closes
        only when BOTH legs are met, so one unreachable target is
        enough -- and it has to be this one. With the OFI target
        set to ten million as well, the book's band was a million
        contracts and the accumulator could never clear it, so
        the bar was permanently uncommitted: not a quiet bar, an
        unreadable one.

        AND THE AGGRESSOR SIDE FOLLOWS THE PRICE. Every print
        here used to be a buy whichever way the candle went,
        which no tape has ever done. It did not matter while the
        headline was read off the close; it matters now that the
        headline is read off the flow, and a falling candle that
        was being bought all the way down is the one case the
        reader is RIGHT to refuse. The fixture was the thing
        that was wrong.
        """
        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=10_000_000, ofi_target=2_000)
        t, px = 0.0, 6800.0
        step = 0.1 if up else -0.1
        for _ in range(250):
            t += 0.1
            px += step
            b.on_book(t, int(px * 1e9), 100,
                      int(px * 1e9) + 250_000_000, 100)
            b.on_trade(t, px, 2.0, "B" if up else "A")
        if pullback:
            # DEEP ENOUGH TO LEAVE THE EDGE BAND. The reader calls
            # a close within a quarter of the range of the extreme
            # "at" it, so a shallow retrace is still GOING DOWN --
            # correctly. Thirty prints was inside that band and the
            # fixture proved nothing about pullbacks.
            for _ in range(90):
                t += 0.1
                px -= step
                b.on_book(t, int(px * 1e9), 100,
                          int(px * 1e9) + 250_000_000, 100)
                # The retrace is traded the other way too, which
                # is what a pullback is.
                b.on_trade(t, px, 2.0, "A" if up else "B")
        tape.fusedbars = {(5_000, 2_000): b}
        return b

    def _word(self, client, monkeypatch, up, pullback):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        self._bar(tape, up, pullback)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        return (d.get("journal") or {}).get("chartsay") or {}

    def test_a_rising_candle_says_up(self, client, monkeypatch):
        cs = self._word(client, monkeypatch, up=True, pullback=False)
        assert cs["state"] == "up", cs
        assert cs["word"] == "UP", cs
        assert cs["way"] == "up", cs

    def test_a_falling_candle_says_down(self, client, monkeypatch):
        cs = self._word(client, monkeypatch, up=False, pullback=False)
        assert cs["state"] == "down", cs
        assert cs["word"] == "DOWN", cs
        assert cs["way"] == "down", cs

    def test_a_falling_candle_off_its_low_still_says_down(
            self, client, monkeypatch):
        cs = self._word(client, monkeypatch, up=False, pullback=True)
        assert cs["state"] == "down_pullback", cs
        assert cs["word"] == "DOWN", cs

    def test_a_rising_candle_off_its_high_still_says_up(
            self, client, monkeypatch):
        cs = self._word(client, monkeypatch, up=True, pullback=True)
        assert cs["state"] == "up_pullback", cs
        assert cs["word"] == "UP", cs

"""The hybrid chart, read out loud, in plain words.

Chris: "i just want something that can physically read it like a
book and say exactly whats happening its going down its going up
its pulling back and so on", paired "with the stack under your
timeframe 1,5, and 15M", and reading "the chart itself".

THREE CONSTRAINTS, ALL PINNED BELOW.

    IT READS THE CHART'S OWN ROWS. `FusedBars.rows()` is the list
    `/api/chart` hands the renderer. Three readings on this panel
    were parallel computations of something the chart was already
    drawing -- the outer OFI row, the inner tick row, the bounce
    check -- and every one eventually said something the chart
    did not.

    IT CHANGES NOTHING. "we are not making any changes to the
    chart itself." It takes rows and returns sentences.

    IT DESCRIBES, IT DOES NOT ADVISE. The rule decides. A
    description that drifts into a recommendation gets trusted
    without ever being measured.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from liqmap import fusedsay as fs  # noqa: E402

SRC = ROOT / "liqmap"


def bar(o, h, lo, c, closed=True, secs=120.0, **kw):
    """One chart row, in the shape `FusedBar.to_dict` produces."""
    r = {"o": o, "h": h, "l": lo, "c": c, "seconds": secs,
         "dir": "up" if c > o else "down" if c < o else "flat",
         "prints": 5000, "net_ofi": 2000,
         "tick_target": 5000, "ofi_target": 2000}
    if closed:
        r["close_reason"] = "both"
    r.update(kw)
    return r


def run(n, start=7000.0, step=2.0, green=True):
    """A run of closed bars marching one way."""
    out = []
    for i in range(n):
        o = start + i * step
        out.append(bar(o, o + 4, o - 4, o + 2 if green else o - 2))
    return out


RUNGS = [{"timeframe": "1m", "qualified": "up"},
         {"timeframe": "5m", "qualified": "up"},
         {"timeframe": "15m", "qualified": "down"}]


class TestItSaysWhatIsHappening:
    """HIS FIVE WORDS: going up, going down, pulling back,
    turning, going nowhere."""

    def test_at_the_high_and_above_the_open_is_going_up(self):
        d = fs.doing(bar(7000, 7010, 6999, 7010, closed=False))
        assert d["state"] == "up"
        assert "going up" in d["say"]

    def test_at_the_low_and_below_the_open_is_going_down(self):
        d = fs.doing(bar(7010, 7011, 7000, 7000, closed=False))
        assert d["state"] == "down"
        assert "going down" in d["say"]

    def test_off_the_high_but_still_up_is_pulling_back(self):
        d = fs.doing(bar(7000, 7012, 6999, 7006, closed=False))
        assert d["state"] == "pullback"
        assert "pulling back" in d["say"]
        assert "off its high" in d["say"]

    def test_off_the_low_but_still_down_is_pulling_back(self):
        d = fs.doing(bar(7012, 7013, 7000, 7006, closed=False))
        assert d["state"] == "pullback"
        assert "off its low" in d["say"]

    def test_back_at_the_open_is_going_nowhere(self):
        d = fs.doing(bar(7000, 7006, 6994, 7000, closed=False))
        assert d["state"] == "nowhere"
        assert "going nowhere" in d["say"]

    def test_a_bar_with_no_range_is_going_nowhere(self):
        """"Off the high" on a four-tick bar is one print, and
        reading a pullback into it is reading noise."""
        d = fs.doing(bar(7000, 7000.25, 7000, 7000.25, closed=False))
        assert d["state"] == "nowhere"
        assert "barely moved" in d["say"]

    def test_it_says_when_it_is_sitting_on_the_extreme(self):
        d = fs.doing(bar(7000, 7010, 6999, 7010, closed=False))
        assert "sitting right on its high" in d["say"]

    def test_nothing_printed_yet_says_so(self):
        assert fs.doing({})["state"] == ""
        assert "nothing has printed" in fs.doing({})["say"]

    @pytest.mark.parametrize("junk", [None, {}, {"o": "x"},
                                      {"o": 1, "h": None}])
    def test_junk_never_raises(self, junk):
        assert fs.doing(junk)["state"] in ("", "up", "down",
                                           "pullback", "nowhere")


class TestItUsesTheEnginesOwnIdeaOfTheEdge:
    """"AT THE TOP OF THE BAR" HAS TO MEAN ONE THING. If this had
    its own threshold, the sentence and the rule's own rows would
    describe the same candle differently."""

    def test_it_imports_them_rather_than_restating_them(self):
        src = (SRC / "fusedsay.py").read_text()
        assert "from .fusedread import TICK, at_edge, position" in src
        tree = ast.parse(src)
        names = {n.name for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)}
        assert "at_edge" not in names, "a second copy of the edge test"
        assert "position" not in names

    def test_the_edge_agrees_with_fusedread(self):
        from liqmap import fusedread as fr
        row = bar(7000, 7010, 6999, 7010, closed=False)
        assert fs.doing(row)["at"] == fr.at_edge(
            fr.position(row["h"], row["l"], row["c"]))


class TestItReadsTheRunOfBars:
    """ONE BAR IS A SENTENCE; THE RUN OF THEM IS THE BOOK."""

    def test_a_run_of_greens_is_named_as_a_run(self):
        say = fs.behind(run(5, green=True))
        assert "the last 5 bars closed green" in say

    def test_a_mixed_set_is_counted_not_called_a_run(self):
        rows = run(3, green=True) + [bar(7100, 7104, 7096, 7098)]
        say = fs.behind(rows)
        assert "green and" in say and "red" in say
        assert "closed green" not in say

    def test_rising_highs_and_lows_are_named(self):
        assert "higher highs and higher lows" in fs.behind(run(8, step=3))

    def test_falling_highs_and_lows_are_named(self):
        assert "lower highs and lower lows" in fs.behind(run(8, step=-3))

    def test_identical_extremes_are_not_called_lower(self):
        """A BOOLEAN `>` MAKES FLAT EXTREMES READ AS LOWER, so a
        chart holding one range gets described as a downtrend --
        the opposite of what it is doing."""
        rows = []
        for i in range(8):
            o = 7000 + (6 if i % 2 else -6)
            rows.append(bar(o, 7020, 6980, o + 1))
        say = fs.behind(rows)
        assert "holding the same range" in say
        assert "lower highs" not in say

    def test_extremes_that_disagree_are_called_a_range(self):
        """HIGHER HIGHS WITH LOWER LOWS IS NOT A TREND -- it is
        the bar getting wider, and calling it either direction
        would be inventing one."""
        rows = []
        for i in range(8):
            wide = i >= 4
            o = 7000.0
            rows.append(bar(o, o + (20 if wide else 6),
                            o - (20 if wide else 6), o + 1))
        say = fs.behind(rows)
        assert "ranging" in say, say

    def test_one_bar_reads_in_the_singular(self):
        assert "the one bar behind it" in fs.behind(run(1))

    def test_an_empty_chart_says_so(self):
        assert "nothing has closed" in fs.behind([])

    def test_the_window_bounds_what_it_reads(self):
        """IT DESCRIBES NOW, not the session. Twelve hours of bars
        read as one sentence is a sentence about nothing."""
        rows = run(40)
        assert "the last 40" not in fs.behind(rows)
        assert fs.behind(rows, window=5).startswith("the last 5")


class TestTheTurn:
    def test_a_green_bar_after_a_red_one_has_turned(self):
        rows = run(4, green=False) + [bar(7000, 7006, 6999, 7005,
                                          closed=False)]
        out = fs.read(rows, RUNGS)
        assert out["turned"] is True
        assert "it has turned up" in out["say"]

    def test_the_same_colour_again_has_not(self):
        rows = run(4, green=True) + [bar(7000, 7006, 6999, 7005,
                                         closed=False)]
        assert fs.read(rows, RUNGS)["turned"] is False

    def test_the_turn_is_a_separate_clause_not_another_and(self):
        """Two clauses joined by "and ... and" read as a run-on
        and the turn gets lost in the middle of it."""
        rows = run(4, green=False) + [bar(7000, 7006, 6999, 7005,
                                          closed=False)]
        now = fs.read(rows, RUNGS)["now"]
        assert "; it has turned" in now

    def test_nothing_behind_it_cannot_have_turned(self):
        assert fs.turned(bar(7000, 7006, 6999, 7005, closed=False),
                         []) == ""


class TestTheStackIsPairedWithIt:
    """HIS PAIRING, ASKED FOR BY NAME."""

    def test_each_row_is_named_with_its_direction(self):
        say = fs.stack(RUNGS, "up")
        for tf in ("1m", "5m", "15m"):
            assert tf in say

    def test_all_agreeing_says_so(self):
        rows = [{"timeframe": t, "qualified": "up"}
                for t in ("1m", "5m", "15m")]
        assert "all with the bar" in fs.stack(rows, "up")

    def test_all_against_says_so(self):
        rows = [{"timeframe": t, "qualified": "down"}
                for t in ("1m", "5m", "15m")]
        assert "all against the bar" in fs.stack(rows, "up")

    def test_a_split_stack_says_it_is_arguing(self):
        assert "arguing with itself" in fs.stack(RUNGS, "up")

    def test_a_flat_row_is_named_flat_not_dropped(self):
        rows = [{"timeframe": "1m", "qualified": ""},
                {"timeframe": "5m", "qualified": "up"}]
        say = fs.stack(rows, "up")
        assert "the 1m is flat" in say

    def test_no_rows_says_so(self):
        assert "has not read yet" in fs.stack([], "up")

    def test_it_reaches_the_paragraph(self):
        rows = run(5) + [bar(7000, 7010, 6999, 7010, closed=False)]
        assert "Underneath it," in fs.read(rows, RUNGS)["say"]


class TestItReadsTheChartsOwnRows:
    def test_the_live_bar_is_the_one_without_a_close_reason(self):
        """NOT THE LAST ROW BY POSITION. A list that happens to
        end on a closed bar must not have it read as live."""
        closed, live = fs.split(run(3))
        assert live is None and len(closed) == 3
        closed, live = fs.split(run(3) + [bar(7000, 7004, 6996, 7002,
                                              closed=False)])
        assert live is not None and len(closed) == 3

    def test_no_rows_at_all_does_not_claim_a_print(self):
        """"the last print closed one" CLAIMS A PRINT HAPPENED.
        An empty chart has had none, and the two states looked
        identical to anyone reading it."""
        say = fs.read([])["say"]
        assert "no bars yet" in say
        assert "last print" not in say

    def test_between_bars_says_the_print_closed_one(self):
        say = fs.read(run(4))["say"]
        assert "the last print closed one" in say
        assert fs.read(run(4))["building"] is False

    def test_the_route_feeds_it_the_renderers_rows(self):
        """THE SAME CALL `/api/chart` MAKES. A different source
        is a different chart."""
        src = (SRC / "web.py").read_text()
        i = src.index("the chart, read out loud")
        seg = src[i:i + 2600]
        assert "_bb.rows(limit=60, include_live=True)" in seg
        assert "fusedbars" in seg

    def test_the_route_snaps_to_a_built_pair_like_the_chart_does(self):
        src = (SRC / "web.py").read_text()
        i = src.index("the chart, read out loud")
        seg = src[i:i + 2600]
        assert "DEFAULT_PAIR" in seg and "PAIRS" in seg

    def test_the_route_cannot_take_the_panel_down(self):
        """A READER THAT BREAKS THE PAGE is worse than no reader.
        The rule does not need this to run."""
        src = (SRC / "web.py").read_text()
        i = src.index("the chart, read out loud")
        seg = src[i:src.index("and how the read GOT here", i)]
        assert "except Exception as exc:" in seg
        assert seg.count('"chartsay"') >= 2, \
            "the failure path does not set the block"


class TestItChangesNothing:
    """"we are not making any changes to the chart itself"."""

    def test_it_takes_rows_and_returns_sentences(self):
        src = (SRC / "fusedsay.py").read_text()
        for bad in ("import requests", "urllib", "sqlite3", "open(",
                    "socket", "httpx"):
            assert bad not in src, bad

    def test_nothing_in_it_can_place_an_order(self):
        tree = ast.parse((SRC / "fusedsay.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in ("submit", "execute", "place",
                                         "order"), node.name

    def test_the_rows_handed_in_are_not_mutated(self):
        import copy
        rows = run(5) + [bar(7000, 7010, 6999, 7010, closed=False)]
        before = copy.deepcopy(rows)
        fs.read(rows, RUNGS)
        assert rows == before

    def test_it_describes_and_does_not_advise(self):
        """A DESCRIPTION THAT DRIFTS INTO A RECOMMENDATION gets
        trusted without ever being measured."""
        rows = run(6) + [bar(7000, 7010, 6999, 7010, closed=False)]
        say = fs.read(rows, RUNGS)["say"].lower()
        for word in ("buy", "sell", "long", "short", "entry",
                     "take profit", "stop", "should"):
            assert word not in say, word


class TestItReachesThePanel:
    def test_the_paragraph_has_a_slot_in_the_stack_panel(self):
        src = (SRC / "web.py").read_text()
        i = src.index('id="stackPanel"')
        j = src.index('id="cascRows"', i)
        assert 'id="chartSay"' in src[i:j], \
            "the reading is not inside the stack panel"

    def test_it_is_painted_with_the_cascade(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintCascade(d) {")
        assert "paintChartSay(d);" in src[i:i + 300]

    def test_the_browser_does_not_phrase_it_itself(self):
        """THE SENTENCES COME FROM THE SERVER, already written. A
        browser that phrased them would be a second opinion about
        the same rows."""
        src = (SRC / "web.py").read_text()
        i = src.index("function paintChartSay(d) {")
        fn = src[i:src.index("\nfunction paintCascade", i)]
        for bad in ("pulling back --", "going up and", "higher highs"):
            assert bad not in fn, bad
        assert "esc(c.say)" in fn

    def test_it_renders(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {
                         "say": "it is going up and sitting right on its "
                                "high. Behind it, the last 3 bars closed "
                                "green. Underneath it, the 1m is up.",
                         "state": "up", "building": True}})
        assert "GOING UP" in out
        assert "sitting right on its high" in out
        assert 'class="long"' in out

    def test_a_pullback_renders_in_its_own_word(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"say": "it is pulling back.",
                                   "state": "pullback",
                                   "building": True}})
        assert "PULLING BACK" in out

    def test_a_failed_reader_says_so_rather_than_going_blank(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"say": "", "why": "KeyError"}})
        assert "could not run" in out
        assert "KeyError" in out

    def test_a_missing_block_waits_rather_than_erroring(self, page_js):
        from tests.test_stack_strip import run_js
        assert "waiting for the chart" in run_js(page_js, "chartSay", {})


from tests.test_stack_strip import page_js  # noqa: E402,F401


class TestTheOnesTheFirstSweepMissed:
    """Each of these survived a mutation. The code was right; the
    tests were not looking."""

    def test_the_highs_are_compared_by_their_highest_not_lowest(self):
        """`max` AND `min` ANSWER DIFFERENT QUESTIONS. A second
        half whose highest high is higher but whose lowest high is
        lower is expanding upward, and reading the wrong end of it
        calls that a downtrend."""
        rows = [bar(7000, 7010, 6990, 7002) for _ in range(4)]
        rows += [bar(7000, 7020, 6995, 7002),
                 bar(7000, 7004, 6996, 7002),
                 bar(7000, 7022, 6996, 7002),
                 bar(7000, 7006, 6998, 7002)]
        say = fs.behind(rows)
        # THE POSITIVE, NOT THE ABSENCE. Asserting that one wrong
        # phrase is missing passes for every OTHER wrong phrase
        # too -- reading the lowest high here yields "ranging",
        # which this test used to accept.
        assert "making higher highs and higher lows" in say, say

    def test_the_run_is_counted_from_the_newest_bar(self):
        """THE RUN AT THE RIGHT-HAND EDGE is the one being
        continued. Counted from the oldest it describes a stretch
        that ended bars ago."""
        rows = run(3, green=False) + run(2, start=7100, green=True)
        say = fs.behind(rows)
        assert "closed green" in say, say
        assert "closed red" not in say

    def test_an_all_flat_stack_is_neither_agreeing_nor_arguing(self):
        """EVERY ROW FLAT IS A STACK WITH NOTHING TO SAY. Calling
        it agreement makes three blanks look like three votes."""
        rows = [{"timeframe": t, "qualified": ""}
                for t in ("1m", "5m", "15m")]
        say = fs.stack(rows, "up")
        assert "all with the bar" not in say
        assert "all against the bar" not in say
        assert "arguing" not in say

    def test_one_flat_row_does_not_make_it_unanimous(self):
        rows = [{"timeframe": "1m", "qualified": "up"},
                {"timeframe": "5m", "qualified": ""},
                {"timeframe": "15m", "qualified": "down"}]
        assert "arguing with itself" in fs.stack(rows, "up")

    def test_the_route_hands_it_the_stack_rows(self):
        """HIS PAIRING IS THE FEATURE. Passing an empty list
        leaves the paragraph correct about the chart and silent
        about the thing he asked it to be paired with."""
        src = (SRC / "web.py").read_text()
        i = src.index("the chart, read out loud")
        seg = src[i:src.index("and how the read GOT here", i)]
        assert '(out["cascade"] or {}).get("rungs")' in seg
        assert "_fsay.read(_rows, [])" not in seg

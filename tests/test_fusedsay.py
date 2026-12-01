"""What the candle is doing. Intrabar, and nothing else.

Chris, cutting two longer versions down: "all i care about is
what the candle is doing thats all is it going up down is it down
but pulling back or up and pulling back, this is a intrabar
reading just like it would read a normal candle".

FOUR WORDS, HIS: UP, UP PULLING BACK, DOWN, DOWN PULLING BACK --
plus GOING NOWHERE for a bar with nothing in it to read.

WHAT THIS SUITE IS GUARDING, beyond the four states:

    IT READS THE CHART'S OWN ROW. `FusedBars.rows()` is the list
    `/api/chart` hands the renderer. Three readings on this panel
    were parallel computations of something the chart was already
    drawing -- the outer OFI row, the inner tick row and the
    bounce check -- and every one eventually said something the
    chart did not.

    IT CHANGES NOTHING. "we are not making any changes to the
    chart itself." It takes rows and returns a word.

    IT STAYS SHORT. Two versions were cut for saying more than
    this; the tests below fail if the history, the stack or a
    print count come back into the line.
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


def bar(o, h, lo, c, closed=False, **kw):
    """One chart row, in the shape `FusedBar.to_dict` produces."""
    r = {"o": o, "h": h, "l": lo, "c": c, "seconds": 90.0,
         "dir": "up" if c > o else "down" if c < o else "flat",
         "prints": 5000, "net_ofi": 2000,
         "tick_target": 5000, "ofi_target": 2000}
    if closed:
        r["close_reason"] = "both"
    r.update(kw)
    return r


UP = bar(7000, 7010, 6999, 7010)
UP_BACK = bar(7000, 7012, 6999, 7006)
DOWN = bar(7010, 7011, 7000, 7000)
DOWN_BACK = bar(7012, 7013, 7000, 7006)


class TestTheFourStates:
    def test_at_the_high_and_above_the_open_is_going_up(self):
        r = fs.read([UP])
        assert r["state"] == "up"
        assert r["way"] == "up"
        assert r["word"] == "GOING UP"

    def test_at_the_low_and_below_the_open_is_going_down(self):
        r = fs.read([DOWN])
        assert r["state"] == "down"
        assert r["word"] == "GOING DOWN"

    def test_off_the_high_but_still_up_is_up_pulling_back(self):
        r = fs.read([UP_BACK])
        assert r["state"] == "up_pullback"
        assert r["word"] == "UP, PULLING BACK"
        assert r["say"] == "up but pulling back"

    def test_off_the_low_but_still_down_is_down_pulling_back(self):
        r = fs.read([DOWN_BACK])
        assert r["state"] == "down_pullback"
        assert r["word"] == "DOWN, PULLING BACK"
        assert r["say"] == "down but pulling back"

    def test_a_pullback_keeps_the_direction_it_came_from(self):
        """HIS DISTINCTION, SAID TWICE: "is it down but pulling
        back or up and pulling back". A pullback with no direction
        on it answers neither question."""
        assert fs.read([UP_BACK])["way"] == "up"
        assert fs.read([DOWN_BACK])["way"] == "down"

    def test_the_numbers_are_in_ticks_not_points(self):
        """FOUR TIMES WRONG AND STILL PLAUSIBLE. On ES a tick is
        0.25, so a reading in points is a quarter of the real
        distance and still looks like a number -- and the
        minimum-range guard is written in ticks, so getting this
        wrong silently changes which bars are readable."""
        r = fs.read([UP_BACK])
        assert r["ticks"] == 24.0          # 7006 - 7000
        assert r["range"] == 52.0          # 7012 - 6999
        assert r["off"] == 24.0            # 7012 - 7006

    def test_the_give_back_is_measured_off_the_right_extreme(self):
        """AN UP CANDLE RETRACES FROM ITS HIGH and a down one from
        its low. Measuring from the other end reports the size of
        the move instead of the size of the give-back, which is a
        plausible number for the wrong quantity."""
        assert fs.read([UP_BACK])["off"] == 24.0
        assert fs.read([DOWN_BACK])["off"] == 24.0
        # And at the extreme there is nothing given back at all.
        assert fs.read([UP])["off"] == 0.0
        assert fs.read([DOWN])["off"] == 0.0

    def test_back_at_the_open_is_going_nowhere(self):
        r = fs.read([bar(7000, 7006, 6994, 7000)])
        assert r["state"] == "nowhere"
        assert r["word"] == "GOING NOWHERE"

    def test_a_bar_with_no_range_is_going_nowhere(self):
        """"Off the high" on a four-tick bar is one print, and
        reading a pullback into that is reading noise."""
        r = fs.read([bar(7000, 7000.25, 7000, 7000.25)])
        assert r["state"] == "nowhere"

    def test_there_are_no_other_states(self):
        """FOUR WORDS PLUS NOWHERE. A fifth would be one he did
        not ask for and cannot act on."""
        import random
        rnd = random.Random(4)
        seen = set()
        for _ in range(4000):
            o = 7000.0
            c = o + rnd.randint(-80, 80) * 0.25
            h = max(o, c) + rnd.randint(0, 60) * 0.25
            lo = min(o, c) - rnd.randint(0, 60) * 0.25
            seen.add(fs.read([bar(o, h, lo, c)])["state"])
        assert seen <= {"up", "down", "up_pullback", "down_pullback",
                        "nowhere"}, seen

    @pytest.mark.parametrize("junk", [None, [], [{}], [{"o": "x"}],
                                      [{"o": 1, "h": None}], "x", 0])
    def test_junk_never_raises(self, junk):
        assert fs.read(junk)["state"] in (
            "", "up", "down", "up_pullback", "down_pullback", "nowhere")


class TestItIsIntrabar:
    """"this is a intrabar reading just like it would read a
    normal candle"."""

    def test_it_reads_the_bar_that_is_still_open(self):
        r = fs.read([bar(7000, 7004, 6996, 7002, closed=True), UP])
        assert r["building"] is True
        assert r["state"] == "up"

    def test_the_live_bar_is_the_one_without_a_close_reason(self):
        """NOT THE LAST ROW BY POSITION. A list that happens to
        end on a closed bar must not have it read as the candle
        in progress."""
        assert fs.live_row([bar(7000, 7004, 6996, 7002, closed=True)]) is None
        assert fs.live_row([UP]) is not None

    def test_between_bars_it_says_so_rather_than_holding(self):
        r = fs.read([bar(7000, 7004, 6996, 7002, closed=True)])
        assert r["state"] == ""
        assert r["say"] == "no candle open"
        assert r["building"] is False

    def test_it_moves_within_one_candle(self):
        """THE WHOLE POINT. Same bar, price walking off the high,
        and the reading changes with no bar closing."""
        seen = []
        for c in (7010, 7009, 7006, 7001, 6999.5):
            seen.append(fs.read([bar(7000, 7010, 6999, c)])["state"])
        assert seen[0] == "up"
        assert "up_pullback" in seen
        assert seen[-1] in ("down", "down_pullback", "nowhere")

    def test_nothing_printed_yet_says_so(self):
        r = fs.read([{"o": 0, "h": 0, "l": 0, "c": 0}])
        assert r["state"] == ""
        assert "nothing has printed" in r["say"]


class TestItUsesTheEnginesOwnIdeaOfTheEdge:
    """"AT THE TOP OF THE BAR" HAS TO MEAN ONE THING. With its own
    threshold, this line and the rows under it would describe the
    same candle differently."""

    def test_it_imports_them_rather_than_restating_them(self):
        src = (SRC / "fusedsay.py").read_text()
        assert "from .fusedread import TICK, at_edge, position" in src
        names = {n.name for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.FunctionDef)}
        assert "at_edge" not in names, "a second copy of the edge test"
        assert "position" not in names

    def test_the_edge_agrees_with_fusedread(self):
        from liqmap import fusedread as fr
        assert fs.read([UP])["at"] == fr.at_edge(
            fr.position(UP["h"], UP["l"], UP["c"]))


class TestItStaysShort:
    """TWO VERSIONS WERE CUT FOR SAYING MORE THAN THIS. These fail
    if any of it comes back."""

    def test_the_line_is_the_state_and_nothing_else(self):
        r = fs.read([UP_BACK])
        for word in ("bars", "stack", "1m", "5m", "15m", "prints",
                     "contracts", "%", "imbalance", "behind"):
            assert word not in r["say"], word

    def test_it_does_not_advise(self):
        """THE RULE DECIDES. A description that drifts into a
        recommendation gets trusted without ever being measured."""
        for row in (UP, DOWN, UP_BACK, DOWN_BACK):
            say = fs.read([row])["say"].lower()
            for word in ("buy", "sell", "long", "short", "entry",
                         "stop", "should", "take profit"):
                assert word not in say, word

    def test_the_module_has_nothing_left_to_say_it_with(self):
        """THE HISTORY AND STACK READERS ARE GONE, not merely
        unused. Dead code that still works is code that comes
        back."""
        names = {n.name for n in
                 ast.walk(ast.parse((SRC / "fusedsay.py").read_text()))
                 if isinstance(n, ast.FunctionDef)}
        for gone in ("behind", "stack", "turned", "history",
                     "budgets", "split"):
            assert gone not in names, f"{gone} is still here"


class TestItChangesNothing:
    """"we are not making any changes to the chart itself"."""

    def test_it_takes_rows_and_returns_a_word(self):
        src = (SRC / "fusedsay.py").read_text()
        for bad in ("import requests", "urllib", "sqlite3", "open(",
                    "socket", "httpx"):
            assert bad not in src, bad

    def test_nothing_in_it_can_place_an_order(self):
        for node in ast.walk(ast.parse((SRC / "fusedsay.py").read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in ("submit", "execute", "place",
                                         "order"), node.name

    def test_the_row_handed_in_is_not_mutated(self):
        import copy
        rows = [bar(7000, 7004, 6996, 7002, closed=True), UP_BACK]
        before = copy.deepcopy(rows)
        fs.read(rows)
        assert rows == before


class TestItReachesThePanel:
    def test_the_route_reads_the_renderers_rows(self):
        src = (SRC / "web.py").read_text()
        i = src.index("what the candle is doing")
        seg = src[i:src.index("and how the read GOT here", i)]
        assert "_bb.rows(" in seg and "include_live=True" in seg
        assert "fusedbars" in seg

    def test_the_route_only_fetches_what_it_reads(self):
        """ONLY THE LIVE BAR IS READ, so only the live bar is
        fetched. Sixty rows were being pulled every poll for a
        sentence about one."""
        src = (SRC / "web.py").read_text()
        i = src.index("what the candle is doing")
        seg = src[i:src.index("and how the read GOT here", i)]
        assert "rows(limit=2, include_live=True)" in seg

    def test_the_route_snaps_to_a_built_pair_like_the_chart_does(self):
        src = (SRC / "web.py").read_text()
        i = src.index("what the candle is doing")
        seg = src[i:src.index("and how the read GOT here", i)]
        assert "DEFAULT_PAIR" in seg and "PAIRS" in seg

    def test_the_route_cannot_take_the_panel_down(self):
        src = (SRC / "web.py").read_text()
        i = src.index("what the candle is doing")
        seg = src[i:src.index("and how the read GOT here", i)]
        assert "except Exception as exc:" in seg
        assert seg.count('"chartsay"') >= 2, \
            "the failure path does not set the block"

    def test_it_sits_above_the_stack_rows(self):
        """HIS PAIRING IS POSITIONAL. The 1m, 5m and 15m rows are
        drawn directly beneath this line, which is why the line
        does not restate them."""
        src = (SRC / "web.py").read_text()
        i = src.index('id="stackPanel"')
        j = src.index('id="cascRows"', i)
        assert 'id="chartSay"' in src[i:j]

    def test_it_is_painted_with_the_cascade(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintCascade(d) {")
        assert "paintChartSay(d);" in src[i:i + 300]

    def test_the_browser_does_not_decide_the_word(self):
        """A PAGE THAT WORKED IT OUT HERE would be a second
        opinion about the same row."""
        src = (SRC / "web.py").read_text()
        i = src.index("function paintChartSay(d) {")
        fn = src[i:src.index("\nfunction paintCascade", i)]
        for bad in ("PULLING BACK'", "GOING UP'", "GOING DOWN'",
                    ".at ===", "position(", "at_edge("):
            assert bad not in fn, bad
        assert "esc(c.word)" in fn

    def test_it_renders(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "GOING UP", "way": "up",
                                   "state": "up", "off": 0.0,
                                   "say": "going up", "building": True}})
        assert "GOING UP" in out
        assert 'class="long"' in out

    def test_a_pullback_keeps_its_direction_colour(self, page_js):
        """A PULLBACK OFF A HIGH IS STILL AN UP CANDLE. Painting
        it neutral loses the one thing the word is about."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "UP, PULLING BACK",
                                   "way": "up", "state": "up_pullback",
                                   "off": 6.0, "say": "up but pulling back",
                                   "building": True}})
        assert "UP, PULLING BACK" in out
        assert 'class="long"' in out
        assert "6 ticks off its high" in out

    def test_a_down_pullback_says_off_its_low(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "DOWN, PULLING BACK",
                                   "way": "down",
                                   "state": "down_pullback", "off": 9.0,
                                   "say": "down but pulling back",
                                   "building": True}})
        assert 'class="short"' in out
        assert "9 ticks off its low" in out

    def test_between_bars_says_so(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "", "say": "no candle open",
                                   "building": False}})
        assert "no candle open" in out

    def test_a_failed_reader_says_so_rather_than_going_blank(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "", "say": "", "why": "KeyError"}})
        assert "could not run" in out and "KeyError" in out

    def test_a_missing_block_waits_rather_than_erroring(self, page_js):
        from tests.test_stack_strip import run_js
        assert "waiting for the candle" in run_js(page_js, "chartSay", {})


from tests.test_stack_strip import page_js  # noqa: E402,F401

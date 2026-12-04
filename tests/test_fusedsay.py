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
        i = src.index("    def _chart_say(rt_, coin_: str) -> dict:")
        seg = src[i:src.index("\n    def ", i + 10)]
        assert "bld.rows(" in seg and "include_live=True" in seg
        assert "fusedbars" in seg

    def test_the_route_only_fetches_what_it_reads(self):
        """ONLY THE LIVE BAR IS READ, so only the live bar is
        fetched. Sixty rows were being pulled every poll for a
        sentence about one."""
        src = (SRC / "web.py").read_text()
        i = src.index("    def _chart_say(rt_, coin_: str) -> dict:")
        seg = src[i:src.index("\n    def ", i + 10)]
        assert "rows(limit=2, include_live=True)" in seg

    def test_the_route_snaps_to_a_built_pair_like_the_chart_does(self):
        src = (SRC / "web.py").read_text()
        i = src.index("    def _chart_say(rt_, coin_: str) -> dict:")
        seg = src[i:src.index("\n    def ", i + 10)]
        assert "DEFAULT_PAIR" in seg and "PAIRS" in seg

    def test_the_route_cannot_take_the_panel_down(self):
        src = (SRC / "web.py").read_text()
        i = src.index("    def _chart_say(rt_, coin_: str) -> dict:")
        seg = src[i:src.index("\n    def ", i + 10)]
        assert "except Exception as exc:" in seg
        # THE HELPER RETURNS THE BLOCK on both paths, so the
        # count is of returns rather than of the key name.
        assert seg.count("return {") >= 2, \
            "the failure path does not return a block"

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
        """A PULLBACK OFF A HIGH IS STILL AN UP CANDLE, and the
        headline now says plain UP -- so the colour is the only
        thing carrying the direction and it has to be right."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "UP",
                                   "way": "up", "state": "up_pullback",
                                   "off": 6.0, "say": "up but pulling back",
                                   "building": True}})
        assert ">UP<" in out, out
        assert 'class="long"' in out
        assert "PULLING BACK" not in out, out
        assert "opacity" not in out.split("</b>")[0], out

    def test_the_headline_says_the_word_and_nothing_else(self, page_js):
        """Chris: "the only thing i want it to say is either up,
        down or nowhere based on the candle that is printing".

        SO THE TICKS-OFF-THE-EXTREME GO. They were useful and he
        does not want them there; the step trail and the verdict
        still carry the detail for anyone who wants it.
        """
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"chartsay": {"word": "DOWN",
                                   "way": "down",
                                   "state": "down_pullback", "off": 9.0,
                                   "say": "down but pulling back",
                                   "building": True}})
        assert 'class="short"' in out
        assert "ticks off its" not in out, out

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


from tests.test_cme_panels import client  # noqa: E402,F401
from tests.test_stack_strip import page_js  # noqa: E402,F401


class TestTheRouteRunsWithFusedBarsPresent:
    """THE BUG THIS CLASS EXISTS FOR.

    The route read `j.settings(coin)`. `j` is a local of two OTHER
    routes in this file and has never existed in `api_read` -- but
    the only line that read it sits behind `if _bk:`, and the test
    fixture builds NO fused bars. So the branch never ran, every
    test passed, twenty-one mutations were caught, and the live
    page said `the reader could not run (NameError)`.

    THE FIXTURE'S SILENCE WAS THE WHOLE PROBLEM, so these tests
    put a real builder on the tape before calling the route. A
    guard that is never executed is not a guard.

    This is the FIFTH free-variable NameError this file has
    shipped, and the fourth to be swallowed into a payload where
    nothing was looking.
    """

    @staticmethod
    def _with_bars(rt, tape, pair=(5_000, 2_000)):
        """A real `FusedBars`, fed real touches and prints."""
        import random as _r
        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=pair[0], ofi_target=pair[1])
        rnd = _r.Random(7)
        tick = 250_000_000
        px = 6800 * tick * 4
        t = 0.0
        for _ in range(3000):
            t += 0.25
            if rnd.random() < 0.45:
                px += tick if rnd.random() < 0.5 else -tick
            b.on_book(t, int(px), rnd.randint(40, 400),
                      int(px + tick), rnd.randint(40, 400))
            b.on_trade(t, px / 1e9, float(rnd.randint(1, 9)),
                       "B" if rnd.random() < 0.5 else "A")
        tape.fusedbars = {pair: b}
        return b

    def test_the_reader_runs_when_a_fused_bar_exists(self, client,
                                                     monkeypatch):
        from tests.test_cme_panels import _cme
        rt, tape = _cme(monkeypatch)
        b = self._with_bars(rt, tape)
        assert b.rows(limit=3, include_live=True), \
            "the builder made no rows -- this test would prove nothing"
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        assert not cs.get("why"), cs.get("why")
        assert cs.get("state") in ("up", "down", "up_pullback",
                                   "down_pullback", "nowhere", "")

    def test_it_reads_the_candle_rather_than_going_quiet(self, client,
                                                         monkeypatch):
        """A branch that runs and says nothing is the same bug
        wearing a different face."""
        from tests.test_cme_panels import _cme
        rt, tape = _cme(monkeypatch)
        self._with_bars(rt, tape)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        assert cs.get("say")
        if cs.get("building"):
            assert cs.get("word"), cs

    def test_it_works_on_a_pair_with_no_builder(self, client,
                                                monkeypatch):
        """THE SNAP PATH. A pair the settings name but nothing
        built must fall to the nearest built one, exactly as the
        chart route does -- not raise."""
        from tests.test_cme_panels import _cme
        rt, tape = _cme(monkeypatch)
        self._with_bars(rt, tape, pair=(1_000, 500))
        s = rt.journal.settings("ES")
        s.fused_ticks, s.fused_ofi = 10_000, 4_000
        rt.journal.save_settings(s)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        assert not (((d.get("journal") or {})
                     .get("chartsay")) or {}).get("why")

    def test_the_failure_path_carries_the_message_not_just_the_type(self):
        """"NameError" NAMES THE SHAPE OF THE BUG AND NOT THE BUG.
        `NameError: name 'j' is not defined` is the whole
        diagnosis, and it was one word away."""
        src = (SRC / "web.py").read_text()
        i = src.index("    def _chart_say(rt_, coin_: str) -> dict:")
        seg = src[i:src.index("\n    def ", i + 10)]
        assert '"why": f"{type(exc).__name__}: {exc}"' in seg

    def test_the_route_does_not_borrow_a_name_it_does_not_own(self):
        """THE FIFTH TIME THIS SHAPE HAS SHIPPED HERE. `rt` is the
        closure's; `j` is not."""
        src = (SRC / "web.py").read_text()
        i = src.index("    def _chart_say(rt_, coin_: str) -> dict:")
        seg = src[i:src.index("\n    def ", i + 10)]
        # The helper takes the coin as a parameter, so the
        # journal is reached through `rt_` -- the closure's own
        # handle. `j` is a local of two other routes and has
        # never existed on this path.
        assert "rt_.journal.settings(coin_)" in seg
        assert "\nj.settings(" not in seg
        assert " j.settings(" not in seg


class TestItChirpsOnANewCandle:
    """Chris: "it doesnt chirp or alert when a new candle is
    formed at all".

    KEYED ON THE CANDLE'S OWN OPEN TIME, not on a poll. Two polls
    inside one candle must not sound twice, and a poll missed
    across a boundary must not swallow one -- a counter would get
    both wrong.
    """

    @staticmethod
    def frame(ts, word="GOING UP", way="up"):
        return {"word": word, "way": way, "state": way, "off": 0.0,
                "say": "going up", "building": True, "bar_ts": ts}

    def test_the_bar_identity_rides_on_the_payload(self):
        r = fs.read([bar(7000, 7010, 6999, 7010, ts=1700000000.5)])
        assert r["bar_ts"] == 1700000000.5

    def test_every_shape_carries_it(self):
        """ONE SHAPE EITHER WAY. A missing key and a real zero
        look the same to the page's guard, and the chirp would
        simply never fire."""
        for rows in ([], [bar(7000, 7004, 6996, 7002, closed=True)],
                     [bar(0, 0, 0, 0, ts=12.0)],
                     [bar(7000, 7010, 6999, 7010, ts=9.0)]):
            assert "bar_ts" in fs.read(rows)

    def test_a_new_candle_chirps_once(self, page_js):
        from tests.test_stack_strip import run_js
        n = run_js(page_js, "chirps",
                   [self.frame(100.0), self.frame(200.0)], True)
        assert n == 1

    def test_the_first_paint_does_not_chirp(self, page_js):
        """OPENING THE PAGE IS NOT A NEW CANDLE, and a chirp on
        every reload teaches you to ignore it."""
        from tests.test_stack_strip import run_js
        assert run_js(page_js, "chirps", [self.frame(100.0)], True) == 0

    def test_polls_inside_one_candle_do_not_chirp(self, page_js):
        """THE BUG A POLL COUNTER WOULD HAVE. The reading is
        repainted several times a second."""
        from tests.test_stack_strip import run_js
        frames = [self.frame(100.0) for _ in range(12)]
        assert run_js(page_js, "chirps", frames, True) == 0

    def test_each_new_candle_chirps_exactly_once(self, page_js):
        from tests.test_stack_strip import run_js
        frames = []
        for ts in (100.0, 200.0, 300.0, 400.0):
            frames += [self.frame(ts)] * 5
        assert run_js(page_js, "chirps", frames, True) == 3

    def test_switching_it_off_silences_it(self, page_js):
        from tests.test_stack_strip import run_js
        n = run_js(page_js, "chirps",
                   [self.frame(100.0), self.frame(200.0),
                    self.frame(300.0)], False)
        assert n == 0

    def test_a_gap_with_no_bar_does_not_chirp(self, page_js):
        """BETWEEN BARS THERE IS NO CANDLE, and a zero must not
        read as a new one -- nor must the next real bar be
        swallowed by it."""
        from tests.test_stack_strip import run_js
        frames = [self.frame(100.0),
                  {"word": "", "say": "no candle open",
                   "building": False, "bar_ts": 0.0},
                  self.frame(200.0)]
        assert run_js(page_js, "chirps", frames, True) == 1

    def test_it_is_on_by_default(self):
        """HE ASKED FOR IT, so it does not need switching on --
        but it has a switch, because an alert nobody can silence
        gets the whole tab muted and then nothing works."""
        src = (SRC / "web.py").read_text()
        i = src.index('id="barChirp"')
        tag = src[i:src.index(">", src.index("onchange", i))]
        # `this.checked` IS THE HANDLER'S ARGUMENT, not the
        # attribute. The attribute is what starts it on, and an
        # unscoped substring test passes on the handler alone --
        # the same trap the other switch on this page had.
        assert " checked" in tag.replace("this.checked", ""), tag
        j = src.index("function chirpOn()")
        assert "!== '0'" in src[j:j + 200], \
            "off is the default rather than on"

    def test_it_reuses_the_page_s_own_chirp(self):
        """A SECOND TONE GENERATOR is a second thing to keep in
        step with the first."""
        src = (SRC / "web.py").read_text()
        i = src.index("function chirpFor(c)")
        seg = src[i:i + 400]
        assert "ping()" in seg
        assert "createOscillator" not in seg

    def test_a_blocked_audio_context_says_so(self):
        """BROWSERS BLOCK SOUND UNTIL YOU CLICK. That is not an
        error and there is nothing to fix -- but a chirp that is
        silently dead is worse than none."""
        src = (SRC / "web.py").read_text()
        i = src.index("function chirpNote()")
        seg = src[i:i + 500]
        assert "suspended" in seg
        assert "click anywhere" in seg

    def test_turning_it_on_takes_the_gesture_to_start_audio(self):
        """A CLICK IS THE ONE MOMENT the browser will let the
        context start. Taking it there means the first real
        candle is audible rather than the second."""
        src = (SRC / "web.py").read_text()
        i = src.index("function setChirp(on)")
        seg = src[i:src.index("function chirpFor", i)]
        assert "resume()" in seg


class TestItIsOnTheFastPath:
    """Chris: "the reading is super slow in fast markets".

    IT WAS. The block sat at the top level of `/api/read`, which
    the page polls once a SECOND and skips entirely while a
    previous call is still in flight -- so in a fast market the
    sentence described a candle seconds old.

    The journal block is already pushed down /ws/live by the
    stepper on every print. Moving the reading inside it makes it
    arrive at the speed of the tape. Nothing new is polled and
    nothing new is computed; only the carrier changed.
    """

    def test_the_reading_rides_in_the_journal_block(self):
        src = (SRC / "web.py").read_text()
        i = src.index('"chartsay": _chart_say(rt_, coin_)')
        # Inside the journal block's own dict, not the route's.
        head = src.rindex("def _journal_step_un", 0, i)
        assert head > 0

    def test_the_stepper_pushes_that_block_on_every_print(self):
        """THE CHANNEL THAT ALREADY MOVES AT TAPE SPEED. If this
        stops being true the reading is back on a timer and the
        complaint comes back."""
        src = (SRC / "web.py").read_text()
        i = src.index("def _push(self, coin: str, out) -> None:")
        seg = src[i:i + 900]
        assert '"kind": "journal"' in seg and '"journal": out' in seg

    def test_the_socket_frame_repaints_it(self):
        """THE BLOCK WAS ALREADY ARRIVING ON EVERY PRINT AND
        NOTHING WAS DRAWING IT. `paintCascade` runs only on the
        one-second poll; `paintJournal` is what the socket
        calls."""
        src = (SRC / "web.py").read_text()
        i = src.index("function paintJournal(d) {")
        assert "paintChartSay(d);" in src[i:i + 900]

    def test_the_painter_reads_either_carrier(self, page_js):
        """ONE PAINTER, TWO CARRIERS, NEVER TWO PAINTERS. A frame
        from the socket and one from the poll must land in the
        same place."""
        from tests.test_stack_strip import run_js
        block = {"word": "GOING DOWN", "way": "down", "state": "down",
                 "off": 0.0, "say": "going down", "building": True,
                 "bar_ts": 5.0}
        assert "GOING DOWN" in run_js(page_js, "chartSay",
                                      {"chartsay": block})
        assert "GOING DOWN" in run_js(page_js, "chartSay",
                                      {"journal": {"chartsay": block}})

    def test_it_is_not_computed_twice(self, client, monkeypatch):
        """ONE READING PER POLL, ON BOTH CARRIERS.

        The key rides at the top level AND inside the journal
        block. Computing it once per carrier would double the
        work and -- far worse -- let the two disagree about one
        candle, which is the exact failure this panel has already
        shipped three times.

        THIS USED TO COUNT THE SOURCE for `_chart_say(rt_`. A
        second call site spelled `_chart_say(rt, coin)` did not
        match it, so the scan passed while the reading ran twice.
        It now counts the calls.
        """
        from tests.test_cme_panels import _cme
        from liqmap import fusedsay as _fs

        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        TestTheLowerTimeframeCell._tick_bars(tape)

        calls = []
        real = _fs.read

        def counted(rows=None):
            calls.append(1)
            return real(rows)

        monkeypatch.setattr(_fs, "read", counted)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        assert d.get("chartsay"), "the top-level carrier is gone"
        assert len(calls) == 1, f"the reading ran {len(calls)} times"


class TestTheLowerTimeframeCell:
    """Chris: "right on side of where it says going down or pull
    back or whatever we are going to add a section like we have on
    the fused bar where it shows like the 1000T candle then it
    says up or down using that like a lower timeframe reading"."""

    @staticmethod
    def _tick_bars(tape, sizes=(233, 250, 500, 512, 1000, 1500, 2000,
                                2500, 3000, 3500, 4000, 5000, 6000,
                                7000, 8000, 9000, 10000)):
        """Real `TickBars`, every size, fed one drive upward.

        A FIXTURE THAT BUILDS NOTHING PROVES NOTHING. Four free
        -variable bugs in this file reached the live page because
        the branch that would have raised was never executed -- so
        these tests put real builders on the tape and read what
        comes back out of the route.
        """
        from liqmap.tickbar import TickBars

        fam = {}
        for n in sizes:
            b = TickBars(per_bar=int(n))
            px = 6800.0
            for i in range(max(12, int(n) // 2)):
                px += 0.25
                b.on_trade(float(i), px, 2.0, "B")
            fam[int(n)] = b
        tape.tickbars = fam
        return fam

    def _lower(self, client, monkeypatch, say=None, fused=None):
        from tests.test_cme_panels import _cme
        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        fam = self._tick_bars(tape)
        s = rt.journal.settings("ES")
        if say is not None:
            s.say_tick_bar = int(say)
        if fused is not None:
            s.fused_tick_bar = int(fused)
        rt.journal.save_settings(s)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        return (cs.get("lower") or {}), fam

    def test_the_reading_follows_the_chart_not_the_strategy(
            self, client, monkeypatch):
        """THE BUG HE WATCHED HAPPEN.

        The chart picks its pair from its own selector; the
        reading picked one out of `fused_ticks`/`fused_ofi`, which
        defaults to 10,000x4,000. On a 5,000x2,000 chart the
        sentence described a builder he was not looking at -- and
        the chirp never fired, because it was timing a bar that
        closes on another series' counts.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        # TWO BUILDERS, MOVING OPPOSITE WAYS, so "it read the
        # chart" and "it read the settings" cannot look alike.
        import random as _r

        from liqmap.fusedbar import FusedBars

        _T = TestTheRouteRunsWithFusedBarsPresent
        up = _T._with_bars(rt, tape, pair=(5_000, 2_000))
        # THE SETTINGS' PAIR, ON ITS OWN CLOCK. Fed from a
        # different start time so its live bar cannot share a
        # timestamp with the chart's -- otherwise "it read the
        # chart" and "it read the settings" are the same answer.
        other = FusedBars(tick_target=10_000, ofi_target=4_000)
        rnd, tk = _r.Random(11), 250_000_000
        px, t = 6900 * tk * 4, 500.0
        for _ in range(3000):
            t += 0.25
            if rnd.random() < 0.45:
                px += tk if rnd.random() < 0.5 else -tk
            other.on_book(t, int(px), rnd.randint(40, 400),
                          int(px + tk), rnd.randint(40, 400))
            other.on_trade(t, px / 1e9, float(rnd.randint(1, 9)),
                           "B" if rnd.random() < 0.5 else "A")
        tape.fusedbars = {(5_000, 2_000): up, (10_000, 4_000): other}
        self._tick_bars(tape)
        s = rt.journal.settings("ES")
        s.fused_ticks, s.fused_ofi = 10_000, 4_000
        rt.journal.save_settings(s)
        H = {"Authorization": "Bearer t0ken"}

        # THE CHART IS DRAWN ON 5,000x2,000 -- the same request
        # the browser makes, which is what records the pair.
        r = client.get("/api/chart",
                       params={"coin": "ES", "interval": "5000x2000",
                               "bars": 60}, headers=H)
        assert r.status_code == 200, r.text
        assert rt._chart_pair.get("ES"), "the chart recorded no pair"
        assert rt._chart_pair["ES"][0] == (5_000, 2_000), rt._chart_pair

        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        assert not cs.get("why"), cs
        # THE READING IS OF THE BAR THE CHART DREW. Its own live
        # row is the only thing it can have come from.
        live = [x for x in up.rows(limit=2, include_live=True)
                if not str(x.get("close_reason") or "")]
        assert live, "the 5,000x2,000 builder has no live bar"
        other_live = [x for x in other.rows(limit=2, include_live=True)
                      if not str(x.get("close_reason") or "")]
        assert other_live, "the 10,000x4,000 builder has no live bar"
        # THE TWO MUST BE TELLABLE APART, or this test passes
        # whichever one the reading used.
        assert live[-1].get("ts") != other_live[-1].get("ts"), \
            "both builders show the same bar -- this proves nothing"
        assert cs.get("bar_ts") == live[-1].get("ts"), (cs, live[-1])

    def test_the_route_reads_the_tick_bars_own_colour(self, client,
                                                      monkeypatch):
        """`paint` IS WHAT THE CHART DRAWS -- the same number the
        inner fused row mirrors, so the two cannot disagree.

        THIS USED TO BE A SOURCE SCAN for the string
        `_tick_now(rt_, per_bar=tb)`. It passed while the cell was
        reading the wrong setting, and it failed when the call was
        moved into a helper without the reading changing at all.
        It now runs the route and compares the cell against the
        builder's own `paint`.
        """
        low, fam = self._lower(client, monkeypatch, say=1000)
        assert low.get("dir") == fam[1000].paint, (low, fam[1000].paint)
        assert low["dir"] in ("up", "down"), low

    def test_it_follows_the_size_he_has_set(self, client, monkeypatch):
        """HIS DROPDOWN PICKS THE BAR. Every size is checked
        rather than one, because "it follows the setting" and "it
        happens to agree at the default" look identical at 1,000."""
        for n in (250, 1000, 5000, 10000):
            low, _ = self._lower(client, monkeypatch, say=n)
            assert low.get("per_bar") == n, (n, low)

    def test_the_rules_tick_bar_does_not_move_the_reading(self, client,
                                                          monkeypatch):
        """A DISPLAY CONTROL MUST NOT RETUNE THE STRATEGY.

        The cell read `fused_tick_bar`, which is the rule's. Its
        selector is inside one of the seven panels Chris hid, so
        the number beside the reading could not be changed from
        the page -- and had the dropdown been wired to it, every
        size he looked at would have moved the bar the rule
        trades.
        """
        low, _ = self._lower(client, monkeypatch, say=2000, fused=9000)
        assert low.get("per_bar") == 2000, low

    def test_a_broken_lower_cell_cannot_take_the_reading_down(
            self, client, monkeypatch):
        """THE BUG THIS TEST EXISTS FOR.

        The lower lookup sat inside `_chart_say`'s single
        try/except, so one failure on the right-hand cell returned
        a block with no `word` and killed a candle reading that
        had been working. The decoration must not be able to
        silence the sentence.
        """
        from tests.test_cme_panels import _cme
        from liqmap import web as _web

        from liqmap.tickbar import TickBars

        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        fam = self._tick_bars(tape)

        # ONE SIZE, AND IT IS THE ONE THE CELL READS.
        #
        # Breaking `paint` on the class took the RULE down too --
        # it reads the same builders -- and a tape that is broken
        # for everything proves nothing about this guard. So the
        # 250 bar, which only the cell looks at, is the one that
        # fails; the rule stays on 5,000 and must come through
        # untouched.
        class _NoPaint(TickBars):
            @property
            def paint(self):
                raise RuntimeError("the tick bar cannot say its colour")

        bad = _NoPaint(per_bar=250)
        for i in range(140):
            bad.on_trade(float(i), 6800.0 + i * 0.25, 2.0, "B")
        fam[250] = bad
        s = rt.journal.settings("ES")
        s.say_tick_bar, s.fused_tick_bar = 250, 5000
        rt.journal.save_settings(s)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        # THE FAILURE ACTUALLY HAPPENED. Without this the test
        # passes just as well when nothing broke at all, which is
        # the shape of half the tests this panel has shipped.
        assert (cs.get("lower") or {}).get("why"), cs
        # AND THE READING CAME THROUGH ANYWAY.
        assert not cs.get("why"), cs
        assert cs.get("say"), cs
        if cs.get("building"):
            assert cs.get("word"), cs
        assert _web is not None

    def test_the_reading_is_on_both_carriers(self, client, monkeypatch):
        """THE BUG THAT STOPPED IT READING.

        The key moved into the journal block and out of the only
        place the page had ever looked. A browser still holding
        the previous page found nothing and sat on "waiting for
        the candle" while the reading went past underneath it.

        SAME OBJECT, not a second computation -- two readings of
        one candle is how this panel has disagreed with itself
        three times already.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        self._tick_bars(tape)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        top = d.get("chartsay")
        inner = (d.get("journal") or {}).get("chartsay")
        assert top, "the top-level carrier is gone again"
        assert inner, "the journal carrier is gone"
        assert top == inner, (top, inner)

    def test_the_select_is_on_the_served_page_and_saves(self, client):
        """THE MARKUP IS THE DELIVERABLE HERE.

        The JS harness answers for every id it is asked for, so a
        renamed element or a dropped onchange passes every probe
        and ships a control that cannot be clicked. This reads the
        page the browser is actually sent.
        """
        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        i = page.find('<select id="jnlSayTick"')
        assert i > 0, "the dropdown is not on the page"
        seg = page[i:page.index("</select>", i)]
        assert 'onchange="jnlSet()"' in seg, seg[:200]
        # EVERY SIZE OFFERED HAS A BUILDER. `_tick_now` falls back
        # to the nearest size it has and says nothing about having
        # done so, so an option with none reads as a different bar
        # wearing the right label.
        import re

        from liqmap.tickbar import PER_BAR_CHOICES

        offered = {int(v) for v in re.findall(r'value="(\d+)"', seg)}
        assert offered, seg[:200]
        assert offered <= set(PER_BAR_CHOICES), offered - set(PER_BAR_CHOICES)

    def test_the_route_saves_the_size_he_picked(self, client, monkeypatch):
        """THROUGH THE ROUTE, not straight into the store. Every
        other test here sets the field directly, which passes
        just as well when the query parameter is ignored."""
        from tests.test_cme_panels import _cme

        rt, _tape = _cme(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        before = int(rt.journal.settings("ES").fused_tick_bar)
        r = client.post("/api/journal/settings?coin=ES&say_tick_bar=5000",
                        headers=H)
        assert r.status_code == 200, r.text
        got = rt.journal.settings("ES")
        assert int(got.say_tick_bar) == 5000
        # AND THE RULE'S BAR DID NOT MOVE WITH IT.
        assert int(got.fused_tick_bar) == before

    def test_another_setting_being_saved_leaves_his_size_alone(
            self, client, monkeypatch):
        """THE PAGE SAVES EVERY FIELD ON EVERY CHANGE.

        So the fallback for "this parameter was not sent" has to
        be the CURRENT value of this setting. Falling back to
        `fused_tick_bar` instead means the first time he touches
        any other control, the size beside his reading quietly
        becomes the rule's -- and the dropdown he just set moves
        on its own.
        """
        from tests.test_cme_panels import _cme

        rt, _tape = _cme(monkeypatch)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES"
                    "&say_tick_bar=2500&fused_tick_bar=5000", headers=H)
        assert int(rt.journal.settings("ES").say_tick_bar) == 2500
        # ANYTHING ELSE, WITH NO MENTION OF THE READING'S SIZE.
        r = client.post("/api/journal/settings?coin=ES&tp_ticks=8",
                        headers=H)
        assert r.status_code == 200, r.text
        assert int(rt.journal.settings("ES").say_tick_bar) == 2500

    def test_an_unbuilt_size_snaps_before_it_is_stored(self, client,
                                                       monkeypatch):
        """A SIZE WITH NO BUILDER IS NOT A SLOWER READING, IT IS
        A DIFFERENT BAR WEARING THE RIGHT LABEL. `_tick_now` falls
        back to the nearest silently, so 7,777 would read the
        8,000 bar and the cell would say 7,777T."""
        from tests.test_cme_panels import _cme
        from liqmap.tickbar import PER_BAR_CHOICES

        rt, _tape = _cme(monkeypatch)
        client.post("/api/journal/settings?coin=ES&say_tick_bar=7777",
                    headers={"Authorization": "Bearer t0ken"})
        got = int(rt.journal.settings("ES").say_tick_bar)
        assert got in PER_BAR_CHOICES, got

    def test_the_saved_size_reaches_the_page(self, client, monkeypatch):
        """OR THE DROPDOWN READS 1,000T AFTER EVERY RELOAD while
        the line beside it reads what was actually saved, which
        is a selector that looks broken rather than one that is."""
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        self._tick_bars(tape)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES&say_tick_bar=2500",
                    headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"}, headers=H).json()
        st = ((d.get("journal") or {}).get("settings")) or {}
        assert int(st.get("say_tick_bar") or 0) == 2500, st

    def test_the_dropdown_comes_back_on_a_reload(self, page_js):
        """SAVED AND NEVER PAINTED BACK is a control that resets
        itself every refresh while the reading beside it keeps
        the real size -- the two disagree on screen and the
        dropdown is the one that looks wrong."""
        from tests.test_stack_strip import run_js

        assert run_js(page_js, "jnlBack",
                      {"say_tick_bar": 2500}, "jnlSayTick") == "2500"

    def test_the_dropdown_is_sent_when_he_changes_it(self, page_js):
        """A CONTROL THE SAVE DOES NOT CARRY IS A DEAD CONTROL.

        It is on the page, it has an onchange, and it looks like
        it works -- and the size beside the reading never moves.
        That is indistinguishable from the reading being broken,
        which is what it was reported as.
        """
        from tests.test_stack_strip import run_js

        q = run_js(page_js, "jnlQuery", "jnlSayTick", 5000)
        assert "say_tick_bar=5000" in q, q
        # AND IT DOES NOT TOUCH THE RULE'S BAR on the way past.
        assert "fused_tick_bar=5000" not in q, q

    def test_the_second_reader_has_its_own_size(self, client,
                                                monkeypatch):
        """TWO READERS, NOT ONE DRAWN TWICE. Chris: "lets add
        another tick dropdown on side of the one thats there"."""
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        self._tick_bars(tape)
        H = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings?coin=ES"
                    "&say_tick_bar=1000&say_tick_bar_2=5000", headers=H)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers=H).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        assert (cs.get("lower") or {}).get("per_bar") == 1000, cs
        assert (cs.get("lower2") or {}).get("per_bar") == 5000, cs

    def test_the_second_dropdown_saves_and_comes_back(self, page_js):
        """ON THE PAGE, IN THE SAVE, AND BACK ON A RELOAD. A
        control missing from any one of the three looks broken in
        a different way each time."""
        from tests.test_stack_strip import run_js

        q = run_js(page_js, "jnlQuery", "jnlSayTick2", 5000)
        assert "say_tick_bar_2=5000" in q, q
        assert "say_tick_bar=5000" not in q.replace("say_tick_bar_2=5000",
                                                    ""), q
        assert run_js(page_js, "jnlBack",
                      {"say_tick_bar_2": 3000}, "jnlSayTick2") == "3000"

    def test_both_cells_render_side_by_side(self, page_js):
        from tests.test_stack_strip import run_js

        out = run_js(page_js, "chartSay",
                     {"journal": {"chartsay": {
                         "word": "GOING DOWN", "way": "down",
                         "state": "down", "off": 0.0,
                         "say": "going down", "building": True,
                         "bar_ts": 5.0,
                         "lower": {"per_bar": 1000, "dir": "up"},
                         "lower2": {"per_bar": 5000, "dir": "down"}}}})
        assert "1,000T" in out and "5,000T" in out, out
        assert out.index("1,000T") < out.index("5,000T"), out
        assert "GOING DOWN" in out

    def test_the_second_select_is_on_the_page(self, client):
        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        i = page.find('<select id="jnlSayTick2"')
        assert i > 0, "the second dropdown is not on the page"
        seg = page[i:page.index("</select>", i)]
        assert 'onchange="jnlSet()"' in seg, seg[:200]
        import re

        from liqmap.tickbar import PER_BAR_CHOICES

        offered = {int(v) for v in re.findall(r'value="(\d+)"', seg)}
        assert offered <= set(PER_BAR_CHOICES), offered

    def test_the_cell_renders_beside_the_word(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"journal": {"chartsay": {
                         "word": "GOING DOWN", "way": "down",
                         "state": "down", "off": 0.0,
                         "say": "going down", "building": True,
                         "bar_ts": 5.0,
                         "lower": {"per_bar": 1000, "dir": "up",
                                   "prints": 420}}}})
        assert "GOING DOWN" in out
        assert "1,000T" in out
        assert "UP" in out

    def test_the_two_readings_keep_their_own_colours(self, page_js):
        """THEY DISAGREE OFTEN AND LEGITIMATELY -- that is the
        point of a lower timeframe. One colour for both would
        hide exactly the case worth seeing."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"journal": {"chartsay": {
                         "word": "GOING DOWN", "way": "down",
                         "state": "down", "off": 0.0, "say": "x",
                         "building": True, "bar_ts": 5.0,
                         "lower": {"per_bar": 1000, "dir": "up"}}}})
        assert 'class="short">GOING DOWN' in out
        assert 'class="long">UP' in out

    def test_the_cell_shows_the_size_it_actually_read(self, page_js):
        """A CONSTANT HERE draws "1,000T" over whatever size you
        set, and the label would be describing a different bar
        from the direction beside it. The render test used 1,000,
        so faking 1,000 was invisible."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"journal": {"chartsay": {
                         "word": "GOING UP", "way": "up", "state": "up",
                         "off": 0.0, "say": "x", "building": True,
                         "bar_ts": 5.0,
                         "lower": {"per_bar": 2500, "dir": "down"}}}})
        assert "2,500T" in out
        assert "1,000T" not in out

    def test_a_blank_lower_reading_is_a_dash_not_a_direction(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"journal": {"chartsay": {
                         "word": "GOING UP", "way": "up", "state": "up",
                         "off": 0.0, "say": "x", "building": True,
                         "bar_ts": 5.0,
                         "lower": {"per_bar": 1000, "dir": ""}}}})
        assert "1,000T" in out
        assert "&mdash;" in out

    def test_no_lower_block_draws_no_cell(self, page_js):
        """AN OLDER SERVER must not leave an empty box on the
        line."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSay",
                     {"journal": {"chartsay": {
                         "word": "GOING UP", "way": "up", "state": "up",
                         "off": 0.0, "say": "x", "building": True,
                         "bar_ts": 5.0}}})
        assert "GOING UP" in out
        assert "T</span>" not in out

    def test_it_reaches_the_payload_live(self, client, monkeypatch):
        from tests.test_cme_panels import _cme
        rt, tape = _cme(monkeypatch)
        TestTheRouteRunsWithFusedBarsPresent._with_bars(rt, tape)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        assert not cs.get("why"), cs.get("why")
        assert "lower" in cs


class TestAMissingBlockIsNoNews:
    """Chris: "its saying waiting on candle and the candle is
    already printing".

    TWO PAINTERS CALL THE SAME FUNCTION -- `paintJournal` on every
    print and `paintCascade` on the one-second poll -- and either
    can be handed a payload with no block in it. The journal's own
    error path returned `{error}` and nothing else; an older
    server put the key somewhere this does not look. Whichever
    arrived second wiped a perfectly good reading and replaced it
    with "waiting".

    An absent block now leaves the line exactly as it is. Only a
    block that is actually present may change what it says.
    """

    GOOD = {"word": "GOING UP", "way": "up", "state": "up",
            "off": 0.0, "say": "going up", "building": True,
            "bar_ts": 5.0}

    def test_an_empty_frame_does_not_wipe_a_good_reading(self, page_js):
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSaySeq",
                     [{"journal": {"chartsay": self.GOOD}}, {}])
        assert "GOING UP" in out
        assert "waiting" not in out

    def test_a_journal_error_frame_does_not_wipe_it(self, page_js):
        """THE ONE CARRIER THAT ALWAYS RUNS. A step that raised
        used to arrive as a journal with no reading in it."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSaySeq",
                     [{"journal": {"chartsay": self.GOOD}},
                      {"journal": {"error": "KeyError: x"}}])
        assert "GOING UP" in out

    def test_the_poll_does_not_wipe_what_the_socket_painted(self, page_js):
        """THE RACE AS IT ACTUALLY HAPPENS: socket frame, then a
        poll whose payload carries no reading."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSaySeq",
                     [{"journal": {"chartsay": self.GOOD}},
                      {"cascade": {"state": "aligned"}, "journal": {}}])
        assert "GOING UP" in out

    def test_before_anything_has_painted_it_still_says_waiting(self, page_js):
        """UNTIL A REAL BLOCK HAS ARRIVED, "waiting" IS THE
        TRUTH. The guard must not turn an empty page into a
        blank one."""
        from tests.test_stack_strip import run_js
        assert "waiting for the candle" in run_js(page_js,
                                                  "chartSaySeq", [{}])

    def test_a_present_block_still_replaces_the_line(self, page_js):
        """THE GUARD IS ABOUT ABSENCE, not about holding the last
        good reading forever. A block that arrives wins."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSaySeq",
                     [{"journal": {"chartsay": self.GOOD}},
                      {"journal": {"chartsay": {
                          "word": "GOING DOWN", "way": "down",
                          "state": "down", "off": 0.0,
                          "say": "going down", "building": True,
                          "bar_ts": 6.0}}}])
        assert "GOING DOWN" in out
        assert "GOING UP" not in out

    def test_a_present_but_empty_block_says_so_rather_than_waiting(
            self, page_js):
        """"WAITING" MEANT TWO DIFFERENT THINGS -- no block, and a
        block with no candle in it. They have different causes and
        now they have different words."""
        from tests.test_stack_strip import run_js
        out = run_js(page_js, "chartSaySeq",
                     [{"journal": {"chartsay": {
                         "word": "", "say": "", "building": True}}}])
        assert "has not printed yet" in out
        assert "waiting for the candle" not in out

    def test_the_journal_error_path_still_carries_the_key(self):
        """BELT AND BRACES. The guard handles a missing block, and
        the route stops producing one."""
        src = (SRC / "web.py").read_text()
        i = src.index('out["journal"] = {"error": f"{type(exc).__name__}')
        assert '"chartsay"' in src[i:i + 700]


class TestTheRulePanelIsTrimmed:
    """Chris: "lets hide the large paragraph under trades on this
    rule ... lets also collapse the portion of the reading that
    sits under OFI,TICK, TURNING portion that will immediately
    bring the auto trader up to sit right under the OFI , tick and
    turning portion"."""

    def test_the_long_paragraph_is_off_the_page(self, client):
        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        i = page.index('id="jnlBox"')
        blk = page[i:page.index('id="jnlOpen"', i)]
        # THE EXPLANATION IS GONE -- three sentences that only
        # appeared in it.
        flat = " ".join(blk.split())
        for phrase in ("The OFI candle decides",
                       "they only <b>veto</b>",
                       "A tick is 0.25",
                       "One trade per direction per window"):
            assert phrase not in flat, phrase

    def test_the_safety_line_is_not_hidden_with_it(self, client):
        """THE ONE LINE THAT IS NOT AN EXPLANATION.

        This column LOGS trades; it does not place them. A panel
        with an AUTO button on it must not be ambiguous about
        which it is, so that sentence is not something to fold
        away for space.
        """
        page = client.get("/", headers={"Authorization": "Bearer t0ken"}).text
        i = page.index('id="jnlBox"')
        blk = page[i:page.index('id="jnlOpen"', i)]
        flat = " ".join(blk.split())
        assert "<b>nothing here reaches Ironbeam</b>" in flat
        # AND IT IS NOT BEHIND THE FOLD -- that is drawn by the
        # painter, into a different element entirely.
        assert 'id="fgWhy"' not in blk

    def test_the_gate_reading_folds_and_the_legs_stay(self, page_js):
        """THE ROW IS THE READING; the prose under it is the why.
        Folding the row would be hiding the answer."""
        from tests.test_stack_strip import run_js
        from tests.test_bounce_check import TestItRenders as B
        from tests.test_fused_gate import TestThePanelActuallyRenders as P

        fg = {**P.BAR, **B.BASE, "htf": dict(B.HTF)}
        shut, open_ = run_js(page_js, "fgFold", fg, 1)

        # CLOSED BY DEFAULT, and the legs are still drawn.
        assert shut["open"] is False
        assert '>why</a>' in shut["html"], shut["html"][:400]
        assert 'display:none' in shut["html"]
        for leg in ("outer (OFI)", "inner (tick)", "turning"):
            assert leg in shut["html"], leg

        # ONE CLICK OPENS IT, and the prose is what appears.
        assert open_["open"] is True
        assert '>hide why</a>' in open_["html"]
        assert 'id="fgWhy" style="display:block"' in open_["html"]
        for leg in ("outer (OFI)", "inner (tick)", "turning"):
            assert leg in open_["html"], leg

    def test_the_prose_is_inside_the_fold_not_outside_it(self, page_js):
        """OR NOTHING MOVES. A fold that closes over an empty div
        leaves the auto trader exactly where it was, and the test
        above passes either way."""
        from tests.test_stack_strip import run_js
        from tests.test_bounce_check import TestItRenders as B
        from tests.test_fused_gate import TestThePanelActuallyRenders as P

        fg = {**P.BAR, **B.BASE, "htf": dict(B.HTF)}
        shut = run_js(page_js, "fgFold", fg, 0)[0]
        html = shut["html"]
        fold = html[html.index('id="fgWhy"'):]
        head = html[:html.index('id="fgWhy"')]
        # THE BOUNCE PROSE IS UNDER THE FOLD, the legs are above it.
        assert "would have stopped" in fold, fold[:300]
        assert "would have stopped" not in head
        assert "turning" in head
        # AND THE LEGS ROW IS CLOSED BEFORE THE TOGGLE.
        #
        # Dropping that one closing tag leaves the fold nested
        # INSIDE the flex row, so it folds as a flex child and the
        # row's layout goes with it. Every other assertion here
        # passes either way -- the legs are still above the fold
        # and the prose still inside it.
        flat = " ".join(head.split())
        assert '</div> <div style="margin:2px 0 0">' in flat \
            or '</div><div style="margin:2px 0 0">' in flat, flat[-300:]

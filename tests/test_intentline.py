"""The CORE intent line, against a transcription of his Pine.

THE REFERENCE IN THIS FILE IS THE PINE, WRITTEN OUT.

`_pine_ema` and `_pine_line` below are the indicator's own lines
in Python, one statement at a time, with no attempt to be
efficient or clever -- including Pine's `na` bookkeeping. The
module under test is written the other way round, from the
series end, so the two agree only if the math does. A test that
called the module and compared it to itself would pass on any
version of this and catch nothing.

WHY THE SEED IS THE WHOLE TEST. Pine's `ta.ema` starts from the
SIMPLE average of the first `length` values:

    sum := na(sum[1]) ? ta.sma(source, length)
                      : alpha * source + (1 - alpha) * sum[1]

Nearly every other implementation -- pandas' `ewm(adjust=False)`
included -- starts from the first value instead. That produces a
line close enough to look right, different for dozens of bars,
and with a DIFFERENT SIGN on its bar-to-bar change for a good
many of them. The sign is the entire output here, so a wrong
seed is a wrong indicator wearing the right name.

Chris: "this is one of the most accurate indicators that i have
ever created" -- so the bar is that it is his, exactly, not
something that behaves similarly.
"""

from __future__ import annotations

import ast
import pathlib
import random

import pytest

from liqmap import intentline as il

SRC = pathlib.Path(__file__).resolve().parents[1] / "liqmap"

NA = None


def _pine_sma(src: list, i: int, length: int):
    """`ta.sma(src, length)` at bar `i`: na if the window is short
    or holds an na."""
    if i + 1 < length:
        return NA
    win = src[i + 1 - length:i + 1]
    if any(v is NA for v in win):
        return NA
    return sum(win) / float(length)


def _pine_ema(src: list, length: int) -> list:
    """`ta.ema(src, length)`, bar by bar, as the docs define it."""
    alpha = 2.0 / (length + 1.0)
    out: list = []
    for i in range(len(src)):
        prev = out[i - 1] if i > 0 else NA
        if prev is NA:
            out.append(_pine_sma(src, i, length))
        else:
            v = src[i]
            out.append(NA if v is NA else alpha * v + (1.0 - alpha) * prev)
    return out


def _pine_line(closes: list, length: int = 8, mult: float = 2.0):
    """The three lines of his indicator, in order.

        core_mom  = ta.ema(close - close[1], core_len)
        core_line = close + core_mom * 2.0
        core_up   = core_line > core_line[1]
        core_down = core_line < core_line[1]
    """
    # `close - close[1]` is na on bar 0.
    delta = [NA] + [closes[i] - closes[i - 1]
                    for i in range(1, len(closes))]
    mom = _pine_ema(delta, length)
    line = [NA if m is NA else closes[i] + m * mult
            for i, m in enumerate(mom)]
    up, down = [], []
    for i, v in enumerate(line):
        prev = line[i - 1] if i > 0 else NA
        up.append(False if (v is NA or prev is NA) else v > prev)
        down.append(False if (v is NA or prev is NA) else v < prev)
    return line, up, down


def walk(n: int, seed: int = 0, start: float = 7000.0) -> list[float]:
    r = random.Random(seed)
    px, out = start, []
    for _ in range(n):
        px += r.choice((-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75))
        out.append(round(px, 2))
    return out


class TestItIsHisIndicator:
    @pytest.mark.parametrize("seed", range(12))
    def test_every_line_value_matches_the_pine(self, seed):
        px = walk(140, seed)
        want, _, _ = _pine_line(px)
        got = il.line(px)
        assert len(got) == len(want)
        for i, (g, w) in enumerate(zip(got, want)):
            if w is NA:
                assert g is None, f"bar {i}: line exists before Pine's"
            else:
                assert g == pytest.approx(w, abs=1e-9), f"bar {i}"

    @pytest.mark.parametrize("seed", range(12))
    def test_the_word_matches_the_colour_pine_would_draw(self, seed):
        """GREEN IS UP, RED IS DOWN, GRAY IS NEITHER -- on every
        bar of the series, not just the last."""
        px = walk(140, seed)
        _, up, down = _pine_line(px)
        for i in range(len(px)):
            got = il.read(px[:i + 1])["dir"]
            if up[i]:
                assert got == "up", f"bar {i}"
            elif down[i]:
                assert got == "down", f"bar {i}"
            else:
                assert got == "", f"bar {i}"

    @pytest.mark.parametrize("length", [1, 2, 3, 5, 8, 13, 21, 50])
    def test_it_matches_at_every_length_he_might_set(self, length):
        px = walk(160, 7)
        want, _, _ = _pine_line(px, length=length)
        got = il.line(px, length=length)
        for g, w in zip(got, want):
            if w is NA:
                assert g is None
            else:
                assert g == pytest.approx(w, abs=1e-9)

    def test_his_defaults_are_the_ones_in_the_pine(self):
        assert il.LENGTH == 8
        assert il.MULT == 2.0


class TestTheSeedIsPinesNotTheUsualOne:
    """THE ONE MISTAKE THIS MODULE EXISTS TO AVOID."""

    @staticmethod
    def _common_ema(values, length):
        """The implementation almost everyone writes: seed on the
        first value. `pandas.ewm(adjust=False)` does this."""
        alpha = 2.0 / (length + 1.0)
        run = None
        out = []
        for v in values:
            run = v if run is None else alpha * v + (1.0 - alpha) * run
            out.append(run)
        return out

    def test_the_seed_is_the_average_of_the_first_window(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        got = il.ema(vals, 8)
        assert got[:7] == [None] * 7
        assert got[7] == pytest.approx(sum(vals) / 8.0)

    def test_nothing_before_the_window_fills(self):
        assert il.ema([1.0, 2.0, 3.0], 8) == [None, None, None]

    def test_a_junk_value_is_skipped_not_counted_as_zero(self):
        """ZERO IS A REAL DELTA -- an unchanged close -- so
        substituting it for a value that could not be read would
        quietly pull the average toward nothing, and the series
        would go on looking plausible."""
        got = il.ema([10.0, 10.0, "x", 10.0], 2)
        assert got == [None, 10.0, 10.0, 10.0]
        # What treating it as zero would have done, stated so the
        # test cannot pass by the two agreeing.
        assert got[2] != pytest.approx((2 / 3) * 0.0 + (1 / 3) * 10.0)

    def test_the_usual_seed_would_give_a_different_answer(self):
        """IF THIS EVER PASSES BY AGREEING, the test is dead --
        so it asserts the two DISAGREE, which is the fact that
        makes the seed worth a module."""
        vals = [float(v) for v in walk(60, 3)]
        ours = il.ema(vals, 8)
        theirs = self._common_ema(vals, 8)
        pairs = [(a, b) for a, b in zip(ours, theirs) if a is not None]
        assert pairs
        assert any(abs(a - b) > 1e-6 for a, b in pairs), \
            "the two seeds agree -- this test no longer tests that"

    def test_and_a_different_direction_on_some_bar(self):
        """NOT JUST A DIFFERENT NUMBER. The output is a sign, so
        the seed only matters if the sign can differ -- and it
        does, which is why this is pinned rather than argued."""
        flips = 0
        for seed in range(40):
            px = walk(40, seed)
            ours = il.line(px)
            deltas = [NA] + [px[i] - px[i - 1] for i in range(1, len(px))]
            theirs_mom = self._common_ema(
                [0.0 if d is NA else d for d in deltas], 8)
            theirs = [px[i] + m * 2.0 for i, m in enumerate(theirs_mom)]
            for i in range(1, len(px)):
                if ours[i] is None or ours[i - 1] is None:
                    continue
                a = ours[i] - ours[i - 1]
                b = theirs[i] - theirs[i - 1]
                if (a > 0) != (b > 0):
                    flips += 1
        assert flips > 0, \
            "the wrong seed never changes the word -- then it would " \
            "not matter, and this module would not need to exist"


class TestTheOffsetIsRight:
    def test_the_first_bar_has_no_line(self):
        """`close - close[1]` is na on bar 0, whatever the
        length."""
        for n in (1, 2, 8):
            assert il.line([100.0, 101.0, 102.0], length=n)[0] is None

    def test_the_line_starts_exactly_where_pine_starts_it(self):
        px = walk(40, 1)
        want, _, _ = _pine_line(px)
        got = il.line(px)
        first_w = next(i for i, v in enumerate(want) if v is not NA)
        first_g = next(i for i, v in enumerate(got) if v is not None)
        assert first_g == first_w == il.LENGTH

    def test_the_first_direction_needs_one_bar_more(self):
        """A direction is a comparison, so it needs two values."""
        px = walk(40, 2)
        assert il.read(px[:il.LENGTH + 1])["dir"] == ""
        assert il.read(px[:il.MIN_CLOSES])["ready"] is True
        assert il.MIN_CLOSES == il.LENGTH + 2

    def test_a_shifted_series_reads_the_same_as_pine_shifted(self):
        """OFF BY ONE HERE MOVES EVERY VALUE AFTER IT, and on a
        trending series it would still look plausible."""
        px = walk(60, 4)
        for cut in (20, 35, 60):
            want, up, down = _pine_line(px[:cut])
            got = il.read(px[:cut])
            i = cut - 1
            if want[i] is NA:
                assert got["dir"] == ""
            else:
                assert got["line"] == pytest.approx(round(want[i], 4))
                assert got["dir"] == ("up" if up[i] else
                                      "down" if down[i] else "")


class TestTheWordAndTheBlank:
    def test_a_rising_line_reads_up(self):
        px = [7000.0 + i * 0.25 for i in range(30)]
        assert il.read(px)["dir"] == "up"

    def test_a_falling_line_reads_down(self):
        px = [7000.0 - i * 0.25 for i in range(30)]
        assert il.read(px)["dir"] == "down"

    def test_a_dead_flat_series_reads_neither(self):
        """GRAY IS A STATE. Pine's `core_up` and `core_down` are
        both false when the line has not moved, and holding the
        last direction through it would be a reading of a bar
        that has passed."""
        out = il.read([7000.0] * 30)
        assert out["dir"] == ""
        assert out["ready"] is True
        assert out["why"] == "the line has not moved"

    def test_too_little_history_says_what_is_missing(self):
        """NOT A WAITING PERIOD. Chris: "the intent was read
        immediately not after a set number of bar closes". The
        eight bars are HISTORY the line is measured over, and the
        first wording read like a gate on bar closes -- which is
        what sent him back to say so."""
        out = il.read([7000.0, 7000.25])
        assert out["dir"] == ""
        assert out["ready"] is False
        assert "only 2 candles of history" in out["why"]
        assert "measured over 8" in out["why"]
        for gate in ("more candles before", "wait", "until"):
            assert gate not in out["why"], \
                f"the blank still reads as a gate: {out['why']}"

    def test_it_counts_the_history_it_actually_has(self):
        out = il.read(walk(il.MIN_CLOSES - 1, 5))
        assert f"only {il.MIN_CLOSES - 1} candles" in out["why"]

    def test_the_move_is_carried_beside_the_word(self):
        """A SIGN WITH NO SIZE BEHIND IT cannot be told from a
        stuck reading -- which is how the first turning row
        shipped broken and looked fine."""
        px = [7000.0 + i * 0.25 for i in range(30)]
        out = il.read(px)
        assert out["move"] > 0
        assert out["line"] > out["prev"]

    @pytest.mark.parametrize("bad", [None, [], [None], ["x"], 0, "abc",
                                     [7000.0, None, 7001.0],
                                     [float("nan")] * 20])
    def test_junk_never_raises(self, bad):
        out = il.read(bad)
        assert out["dir"] in ("", "up", "down")

    def test_a_single_close_is_not_a_line(self):
        assert il.line([7000.0]) == [None]
        assert il.line([]) == []


class TestItSuggestsAndDoesNotExecute:
    """THE STANDING RULE FOR EVERY MODULE HERE."""

    def test_nothing_in_it_can_place_an_order(self):
        tree = ast.parse((SRC / "intentline.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in ("submit", "execute", "place",
                                         "order"), node.name

    def test_it_fetches_nothing(self):
        """IT IS HANDED CLOSES. A module that fetched its own
        series could read a different one from the panel beside
        it, which this engine has done twice."""
        src = (SRC / "intentline.py").read_text()
        for bad in ("import requests", "urllib", "httpx", "socket",
                    "sqlite3", "open("):
            assert bad not in src, bad


class TestItReachesThePanel:
    @staticmethod
    def _fn(name: str) -> str:
        src = (SRC / "web.py").read_text()
        i = src.index(f"    def {name}(")
        return src[i:src.index("\n    def ", i + 10)]

    def test_the_gate_reads_it_on_the_fifteen(self):
        """HIS CHOICE, ASKED DIRECTLY: "The 15m you trade" -- the
        same candle that is already the fourth voter, so the two
        rows cannot describe different bars."""
        fn = self._fn("_fused_gate")
        assert '_intent = _intent_now(rt_, "15m")' in fn

    def test_both_payloads_carry_it(self):
        """ONE SHAPE, WHETHER OR NOT A BAR IS BUILDING. The key
        was asserted against the WHOLE function once, which
        `_nothing` satisfied on its own -- so dropping it from the
        building payload, the one that is on screen every second
        of a live session, changed nothing and broke no test."""
        fn = self._fn("_fused_gate")
        i = fn.index('return {**out, "pair": list(key), "label"')
        building = fn[i:fn.index('"summary": bld.summary()}', i)]
        assert '"intent": _intent,' in building, \
            "the building payload does not carry the intent line"
        j = fn.index("def _nothing(key, why):")
        nothing = fn[j:fn.index('"bar_ts": 0.0, "decides": True}', j)]
        assert '"intent": _intent,' in nothing, \
            "the not-building payload does not carry it"

    def test_it_includes_the_forming_candle(self):
        """WHAT TRADINGVIEW DRAWS. The line moves with the bar in
        progress rather than stepping once every fifteen
        minutes."""
        fn = self._fn("_intent_now")
        assert "include_current=False" not in fn

    def test_a_zero_close_is_dropped_not_passed_through(self):
        """A hole in the history makes a delta the size of the
        whole market, and the EMA carries it for dozens of bars."""
        fn = self._fn("_intent_now")
        assert "if c > 0:" in fn

    def test_every_path_returns_the_same_shape(self):
        fn = self._fn("_intent_now")
        assert fn.count("return _blank(") >= 2
        assert '"length": int(_il.LENGTH)' in fn

    def test_the_row_is_drawn_beside_the_turning(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        j = fn.index("leg('intent'")
        k = fn.index("leg('turning'")
        assert k < j, "the intent row is not beside the turning row"
        # DRAWN UNCONDITIONALLY, like turning. A row that vanishes
        # when quiet reads as one that is not there.
        line = fn[fn.rindex("\n", 0, j):j]
        assert "?" not in line, "the row is drawn behind a condition"

    def test_the_panel_says_the_rule_does_not_read_it(self):
        """SHOWN ONLY, HIS CHOICE. A row that looks like a voter
        and is not has cost him a day already."""
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        assert "the rule does not read it" in fn

    def test_it_renders(self, page_js):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders

        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR,
                       "tick_dir": "up", "ofi_dir": "up",
                       "where": "together", "agree": True, "side": "up",
                       "turning": {"dir": "up", "ticks_off": 3.0,
                                   "travel": 6.0, "band": 4.0,
                                   "decides": True},
                       "intent": {"dir": "up", "line": 7301.25,
                                  "prev": 7300.5, "move": 0.75,
                                  "ready": True, "n": 200,
                                  "why": "", "interval": "15m",
                                  "length": 8, "mult": 2.0}})
        assert "intent" in html
        assert "intent line on the 15m" in html
        assert "moved +0.75" in html
        assert "EMA 8 of the close change" in html
        assert "shown only" in html

    def test_a_blank_reading_says_why(self, page_js):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders

        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR,
                       "tick_dir": "up", "ofi_dir": "up",
                       "where": "together", "agree": True, "side": "up",
                       "turning": {"dir": "up", "ticks_off": 3.0,
                                   "travel": 6.0, "band": 4.0,
                                   "decides": True},
                       "intent": {"dir": "", "line": None, "prev": None,
                                  "move": 0.0, "ready": False, "n": 3,
                                  "why": "7 more candles before the "
                                         "line has a direction",
                                  "interval": "15m", "length": 8,
                                  "mult": 2.0}})
        assert "no direction" in html
        assert "7 more candles" in html


from tests.test_stack_strip import page_js  # noqa: E402,F401


class TestItReadsFromTheFirstSecond:
    """Chris: "the way it worked on trading view was intrabar the
    intent was read immediately not after a set number of bar
    closes i want it to read the way it would normally just put
    the results up or down on the intent space".

    TWO SEPARATE CLAIMS, both pinned here.

      1. IT MOVES INSIDE THE BAR. The newest line value is the
         forming candle's, compared against the last CLOSED bar's
         -- `core_line > core_line[1]` on a live bar. The word can
         flip several times inside one fifteen-minute candle with
         nothing closing.

      2. IT DOES NOT WAIT FOR BAR CLOSES TO START. The eight bars
         are history the line is measured over, not a warm-up
         period, and on a series with history behind it the blank
         never appears.
    """

    def test_the_word_flips_inside_one_forming_bar(self):
        closed = walk(60, 11)
        seen = []
        for live in (closed[-1] + 2.0, closed[-1] + 0.25,
                     closed[-1] - 1.0, closed[-1] - 4.0):
            seen.append(il.read(closed + [live])["dir"])
        assert "up" in seen and "down" in seen, seen
        # NOTHING CLOSED between those readings. Every one of them
        # is the same 60 closed bars with a different live price.

    def test_every_print_moves_the_reading(self):
        closed = walk(60, 12)
        a = il.read(closed + [closed[-1]])
        b = il.read(closed + [closed[-1] + 0.25])
        assert a["line"] != b["line"]
        assert b["move"] > a["move"]

    def test_with_history_behind_it_there_is_never_a_blank(self):
        """THE STATE HE OBJECTED TO, ABSENT. Over a long series
        the only bars with no direction are the first few, which
        on a chart with history are long past."""
        px = walk(400, 13)
        blanks = [i for i in range(il.MIN_CLOSES, len(px))
                  if not il.read(px[:i + 1])["dir"]]
        # A dead-flat bar is the only legitimate blank left, and a
        # random walk makes few of them.
        assert len(blanks) < len(px) * 0.12, len(blanks)

    def test_the_first_reading_needs_history_not_time(self):
        """HANDED 200 BARS AT ONCE it reads immediately -- there
        is no notion of elapsed time in here at all."""
        out = il.read(walk(200, 14))
        assert out["ready"] is True
        assert out["dir"] in ("up", "down")
        assert out["n"] == 200


class TestTheColdStartFallsBackToTheDisk:
    @staticmethod
    def _fn(name: str) -> str:
        src = (SRC / "web.py").read_text()
        i = src.index(f"    def {name}(")
        return src[i:src.index("\n    def ", i + 10)]

    def test_it_reads_the_store_when_the_builder_is_short(self):
        """A CONTAINER THAT JUST STARTED has a builder with a
        handful of bars, and the row would sit blank for two
        hours of session -- the one state Chris has objected to
        every time it has appeared."""
        fn = self._fn("_intent_now")
        assert "if len(closes) < _il.MIN_CLOSES:" in fn
        assert 'getattr(rt_, "_candlerec", None)' in fn
        assert "store.recent(" in fn

    def test_the_live_bars_win_when_there_are_enough(self):
        """STORED BARS END AT THE LAST FLUSH. The builder has the
        bar in progress, and that is the one the whole reading
        moves on -- so the disk is a fallback, never a
        replacement."""
        fn = self._fn("_intent_now")
        i = fn.index("if len(closes) < _il.MIN_CLOSES:")
        j = fn.index("closes = kept", i)
        assert "if len(kept) > len(closes):" in fn[i:j]

    def test_the_forming_bar_is_put_back_on_the_end(self):
        """The disk has no bar in progress. Dropping it would
        make the reading step once every fifteen minutes, which
        is the exact thing he said it must not do."""
        fn = self._fn("_intent_now")
        assert "kept = kept + [closes[-1]]" in fn

    def test_the_panel_says_which_source_it_used(self):
        fn = self._fn("_intent_now")
        assert '"source": src' in fn
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        js = src[i:src.index("\nfunction ", i + 10)]
        assert "FG.intent.source" in js
        assert "FG.intent.n" in js

    def test_the_blank_path_carries_the_key_too(self):
        """ONE SHAPE EITHER WAY."""
        fn = self._fn("_intent_now")
        i = fn.index("def _blank(")
        assert '"source": ""' in fn[i:fn.index("try:", i)]

    def test_the_depth_renders(self, page_js):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders

        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR,
                       "tick_dir": "up", "ofi_dir": "up",
                       "where": "together", "agree": True, "side": "up",
                       "turning": {"dir": "up", "ticks_off": 3.0,
                                   "travel": 6.0, "band": 4.0,
                                   "decides": True},
                       "intent": {"dir": "up", "line": 7301.25,
                                  "prev": 7300.5, "move": 0.75,
                                  "ready": True, "n": 192,
                                  "why": "", "interval": "15m",
                                  "length": 8, "mult": 2.0,
                                  "source": "the live builder"}})
        assert "over 192 candles" in html
        assert "from the live builder" in html

    def test_an_old_server_says_so_instead_of_vanishing(self, page_js):
        """Chris: "its currently not doing anything at all". A
        line that renders only when it has something to say looks
        exactly like a server that never sent the key -- and
        those are opposite problems. Missing history is a cold
        start; a missing key is a deploy that did not land."""
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders

        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR,
                       "tick_dir": "up", "ofi_dir": "up",
                       "where": "together", "agree": True, "side": "up",
                       "turning": {"dir": "up", "ticks_off": 3.0,
                                   "travel": 6.0, "band": 4.0,
                                   "decides": True}})
        assert "not in this reading" in html
        assert "older than the intent row" in html

    def test_a_blank_with_history_blames_the_history(self, page_js):
        """THE OTHER HALF OF THE SAME QUESTION. The key is there
        and the line has no direction -- that is bars, not a
        build."""
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders

        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR,
                       "tick_dir": "up", "ofi_dir": "up",
                       "where": "together", "agree": True, "side": "up",
                       "turning": {"dir": "up", "ticks_off": 3.0,
                                   "travel": 6.0, "band": 4.0,
                                   "decides": True},
                       "intent": {"dir": "", "line": None, "prev": None,
                                  "move": 0.0, "ready": False, "n": 3,
                                  "why": "only 3 candles of history "
                                         "-- the line is measured over 8",
                                  "interval": "15m", "length": 8,
                                  "mult": 2.0, "source": ""}})
        assert "only 3 candles of history" in html
        assert "not in this reading" not in html

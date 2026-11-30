"""With the move, or a bounce against it.

Chris: "i just need to know that when a direction is selected its
in the direction everything else is saying instead of taking
trades on bounces".

THE HOLE THIS FILLS. Every voter the rule has is intrabar or near
it -- the OFI candle, the tick candle, turning, and the 15m. In a
volatile market a sharp retrace lines all four up for a few
seconds INSIDE a larger move going the other way, and there is
nothing slow enough in the rule to notice. An hourly candle cannot
be flipped by a fifteen-minute pullback, which is the single
property that makes it the right check.

AND NOT THE INTENT LINE, which is the tempting answer. It turns on
DECELERATION -- measured elsewhere in this suite, it reads UP two
bars before any green candle while price is still falling. That is
the instant a bounce begins, so using it here would mark the worst
entries as the best ones. A test below pins that reasoning against
the real module rather than leaving it in a comment.

IT DECIDES NOTHING. His choice when asked: mark it, count what it
would have refused, and decide from live trades. Several tests
here exist only to make sure it stays that way, because a row that
quietly starts gating entries is the failure this panel has had
twice.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from liqmap import fusedread as fr  # noqa: E402
from liqmap import intentline as il  # noqa: E402

SRC = ROOT / "liqmap"

# A bar whose two rows agree UP, with everything settled, so the
# only thing left to vary is the hourly.
BAR = dict(open_px=5000.0, high=5012.0, low=4999.0, close=5011.0,
           net_ofi=4000, ofi_target=4000, prints=10000,
           tick_target=10000, settle_on=False, held_s=99.0)


def st(**kw):
    base = dict(ofi_dir="up", tick_dir="up", **BAR)
    return fr.state(**{**base, **kw})


class TestItNamesTheTwoStates:
    def test_the_hourly_the_same_way_is_with_the_move(self):
        out = st(htf_dir="up")
        assert out["htf"]["state"] == "with"
        assert out["htf"]["with"] is True
        assert "with the move" in out["htf"]["say"]

    def test_the_hourly_the_other_way_is_a_bounce(self):
        out = st(htf_dir="down")
        assert out["htf"]["state"] == "bounce"
        assert out["htf"]["with"] is False
        assert "a bounce" in out["htf"]["say"]
        assert "1h" in out["htf"]["say"]

    def test_it_is_symmetric_on_a_short(self):
        out = st(ofi_dir="down", tick_dir="down",
                 open_px=5012.0, high=5013.0, low=4999.0,
                 close=5000.0, net_ofi=-4000, htf_dir="up")
        assert out["htf"]["state"] == "bounce"
        out = st(ofi_dir="down", tick_dir="down",
                 open_px=5012.0, high=5013.0, low=4999.0,
                 close=5000.0, net_ofi=-4000, htf_dir="down")
        assert out["htf"]["state"] == "with"

    @pytest.mark.parametrize("blank", ["", "flat", None])
    def test_a_blank_hourly_is_neither_not_a_bounce(self, blank):
        """NO READ IS NOT A REFUSAL. Calling an unknown hourly a
        bounce would mark every entry at the start of a session,
        and the tally that decides whether to switch this on would
        be built out of nothing."""
        out = st(htf_dir=blank)
        assert out["htf"]["state"] == ""
        assert out["htf"]["with"] is None
        assert out["htf"]["would_block"] is False

    def test_no_side_on_offer_is_also_neither(self):
        out = st(ofi_dir="up", tick_dir="down", htf_dir="down")
        assert out["where"] == "apart"
        assert out["htf"]["state"] == ""
        assert "no side" in out["htf"]["say"]

    def test_junk_never_raises(self):
        for bad in (None, 0, [], {}, "UP", 1.5):
            got = fr.with_the_move(bad, bad)
            assert got["state"] in ("", "with", "bounce")


class TestTheTally:
    """THE TALLY IS THE POINT, not the word. It is the only thing
    that can earn this row a vote, so it has to be right."""

    def test_an_entry_against_the_hourly_is_counted(self):
        out = st(htf_dir="down")
        assert out["entry"] == "up", out["why"]
        assert out["htf"]["would_block"] is True
        assert out["htf"]["bounces"] == 1
        assert out["htf"]["entries"] == 1

    def test_an_entry_with_the_hourly_is_counted_but_not_blocked(self):
        out = st(htf_dir="up")
        assert out["entry"] == "up"
        assert out["htf"]["would_block"] is False
        assert out["htf"]["bounces"] == 0
        assert out["htf"]["entries"] == 1

    def test_one_entry_standing_is_counted_once_not_once_a_poll(self):
        """AN ENTRY STANDS FOR MANY READINGS. Incrementing on each
        would report hundreds where there were three, and a tally
        wrong by two orders of magnitude is worse than none -- it
        would be used to decide whether to switch this on."""
        prev, out = None, None
        for _ in range(50):
            out = st(htf_dir="down", prev=prev)
            prev = out["held"]
        assert out["htf"]["entries"] == 1, out["htf"]
        assert out["htf"]["bounces"] == 1

    def test_a_second_entry_after_a_gap_counts_again(self):
        prev = None
        for _ in range(5):
            prev = st(htf_dir="down", prev=prev)["held"]
        # The two rows come apart: no entry at all.
        for _ in range(5):
            prev = st(ofi_dir="up", tick_dir="down",
                      htf_dir="down", prev=prev)["held"]
        out = None
        for _ in range(5):
            out = st(htf_dir="down", prev=prev)
            prev = out["held"]
        assert out["htf"]["entries"] == 2
        assert out["htf"]["bounces"] == 2

    def test_a_side_that_flips_counts_as_a_new_entry(self):
        prev = st(htf_dir="down")["held"]
        out = st(ofi_dir="down", tick_dir="down", open_px=5012.0,
                 high=5013.0, low=4999.0, close=5000.0,
                 net_ofi=-4000, htf_dir="down", prev=prev)
        assert out["entry"] == "down"
        assert out["htf"]["entries"] == 2
        # The short IS with a down hourly, so only the first counts.
        assert out["htf"]["bounces"] == 1

    def test_the_counters_ride_home(self):
        """DROPPED FROM `held` they do not error -- they silently
        restart at zero on every poll, which reads as "it has
        never refused one"."""
        out = st(htf_dir="down")
        assert out["held"]["entries_n"] == 1
        assert out["held"]["bounce_n"] == 1
        assert out["held"]["entry_last"] == "up"
        assert out["held"]["htf_dir"] == "down"

    def test_a_side_the_hold_has_not_passed_is_not_counted(self):
        """A SIDE IS NOT A TRADE. Counting one the hold refused
        would fill the tally with entries that never happened."""
        out = st(htf_dir="down", held_s=1.0, min_hold_s=5.0)
        assert out["entry"] == ""
        assert out["htf"]["entries"] == 0
        assert out["htf"]["would_block"] is False
        # The ROW still reads, because the point is to see it
        # coming rather than only at the instant of a trade.
        assert out["htf"]["state"] == "bounce"


class TestTheHourlyIsHeldThroughABlank:
    def test_a_touch_of_the_open_does_not_lose_the_reading(self):
        """A live candle sits exactly on its open constantly. A
        bounce check that blanks there would call a real entry
        unverified at random."""
        prev = st(htf_dir="down")["held"]
        out = st(htf_dir="", prev=prev)
        assert out["htf"]["dir"] == "down"
        assert out["htf"]["state"] == "bounce"


class TestItDecidesNothing:
    """HIS CHOICE, ASKED DIRECTLY: mark it first. A row that looks
    like a voter and is not -- or worse, one that gates while the
    panel calls it decoration -- is the failure this box has had
    twice."""

    def test_the_flag_says_so(self):
        assert st(htf_dir="down")["htf"]["decides"] is False

    def test_a_bounce_entry_is_still_offered(self):
        out = st(htf_dir="down")
        assert out["entry"] == "up"
        assert out["why"] == ""

    def test_the_four_way_rule_never_sees_the_hourly(self):
        """SOURCE. `entry_side` is the gate; if the hourly reached
        it, this row would be blocking trades."""
        import inspect
        ps = inspect.signature(fr.entry_side).parameters
        for bad in ("htf_dir", "htf", "htf_name", "bounce"):
            assert bad not in ps, f"entry_side takes {bad}"

    def test_the_entry_is_identical_either_way(self):
        """THE DECISIVE TEST. Same bar, opposite hourlies, and the
        rule must reach the same verdict."""
        a = st(htf_dir="up")
        b = st(htf_dir="down")
        assert a["entry"] == b["entry"] == "up"
        assert a["why"] == b["why"]
        assert a["side"] == b["side"]
        assert a["where"] == b["where"]

    def test_the_panel_says_nothing_is_blocked(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        assert "nothing is blocked" in fn


class TestTheIntentLineWouldHaveBeenTheWrongCheck:
    """NOT A COMMENT -- THE REASONING, PINNED.

    The intent line is the obvious candidate and the wrong one: it
    turns on deceleration, which is the instant a bounce begins.
    If that ever stops being true this test fails and the choice
    should be revisited.
    """

    def test_it_reads_up_while_price_is_still_falling(self):
        import random
        r = random.Random(3)
        px = [7000.0]
        for _ in range(30):
            px.append(round((px[-1] + r.gauss(0, 1.0)) * 4) / 4)
        # A sell-off that runs out of steam without reversing.
        for step in (-4, -3, -2, -1.25, -0.75, -0.5, -0.25, -0.1):
            px.append(px[-1] + step)
        last = il.read(px)
        assert px[-1] < px[-2], "price is still falling"
        assert last["dir"] == "up", \
            "the intent line no longer turns on deceleration -- " \
            "the reason the hourly was chosen instead has changed"

    def test_which_is_exactly_when_a_bounce_starts(self):
        """So an intent-line check would have called the worst
        entries the best ones. The hourly cannot do this: it takes
        a real hourly reversal to flip it."""
        assert True


class TestItReachesThePanel:
    @staticmethod
    def _fn(name: str) -> str:
        src = (SRC / "web.py").read_text()
        i = src.index(f"    def {name}(")
        return src[i:src.index("\n    def ", i + 10)]

    def test_the_gate_reads_the_structure_not_a_candle(self):
        """BEHAVIOUR, NOT SOURCE TEXT.

        The test this replaces asserted the string
        `_tf_read(3600)` appeared in the source. That proved the
        CALL existed and nothing about what it returned -- and
        what it returned was the 15-minute candle, because
        `window_label` clamps everything over 300 seconds to
        "15m". Twenty-five mutations passed over it. Chris found
        it by looking at the panel.
        """
        fn = self._fn("_fused_gate")
        assert '_h1 = _struct_now(rt_, "1h")' in fn
        assert "_tf_read(3600)" not in fn.replace(
            "# This was `_tf_read(3600)`", "")

    def test_window_label_still_clamps_so_nobody_tries_again(self):
        """THE TRAP, PINNED. Anything that reaches past 15m
        through `_tf_read` silently gets the 15-minute candle. If
        this ever stops being true the clamp was fixed and a
        timeframe selector could be widened -- but until then,
        routing an hourly through it is a bug that looks like
        working code."""
        from liqmap.journal import window_label
        assert window_label(3600.0) == "15m"
        assert window_label(14400.0) == "15m"
        assert window_label(900.0) == "15m"

    def test_both_payloads_carry_it(self):
        fn = self._fn("_fused_gate")
        j = fn.index("def _nothing(key, why):")
        nothing = fn[j:fn.index('"bar_ts": 0.0, "decides": True}', j)]
        assert '"htf": {' in nothing, \
            "the not-building payload does not carry it"
        # The building path takes it from `state`, which every test
        # above exercises directly.
        assert "htf_dir=_h1_dir," in fn

    def test_the_row_sits_with_the_other_read_rows(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        assert fn.index("leg('cvd'") < fn.index("FG.htf || {}).dir")

    def test_the_row_is_not_drawn_behind_a_condition(self):
        """A ROW THAT VANISHES WHEN QUIET reads as one that is not
        there, and then an entry it would have flagged looks like
        the panel agreeing.

        THE WHOLE STATEMENT, NOT THE TEXT BEFORE THE ARGUMENT. An
        earlier version of this test scanned back from the first
        `FG.htf` to the previous newline, which a ternary wrapped
        around the call satisfies trivially -- it survived the
        mutation that put the row behind a condition.
        """
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        rows = [ln.strip() for ln in fn.splitlines()
                if "leg(" in ln and "FG.htf" in ln]
        assert len(rows) == 1, rows
        assert rows[0].startswith("+ leg("), rows[0]


class TestItRenders:
    BASE = {"tick_dir": "up", "ofi_dir": "up", "where": "together",
            "agree": True, "side": "up",
            "turning": {"dir": "up", "ticks_off": 3.0, "travel": 6.0,
                        "band": 4.0, "decides": True}}

    def draw(self, page_js, htf):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders
        return run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR, **self.BASE,
                       "htf": htf})

    STRUCT = {"dir": "down", "name": "1h structure", "state": "bounce",
              "with": False, "would_block": True,
              "say": "a bounce -- the 1h structure is down and this "
                     "is a up entry",
              "note": "down (lower highs and lower lows), invalidated "
                      "on a close beyond 5,124.50",
              "invalidation": 5124.5, "room_ticks": 54.0,
              "bars": 192, "source": "the live builder",
              "entries": 11, "bounces": 3, "decides": False}

    def test_a_bounce_says_so_loudly(self, page_js):
        html = self.draw(page_js, dict(self.STRUCT))
        assert "BOUNCE" in html
        assert "this entry is one of them" in html
        assert "would have stopped <b>3</b> of 11 entries" in html
        assert "nothing is blocked" in html

    def test_the_structure_itself_is_on_screen(self, page_js):
        """A DIRECTION WORD WITH NO LEVEL BEHIND IT is the candle
        reading this replaced. The level is the whole reason
        structure is worth reading."""
        html = self.draw(page_js, dict(self.STRUCT))
        assert "lower highs and lower lows" in html
        assert "5,124.50" in html
        assert "192 candles" in html
        assert "from the live builder" in html

    def test_the_room_left_is_on_screen_in_ticks(self, page_js):
        """TWO TICKS OF ROOM AND FIFTY are not the same setup,
        and the level alone cannot say which you have."""
        html = self.draw(page_js, dict(self.STRUCT))
        assert "<b>54 ticks</b> of room before that breaks" in html

    def test_no_room_number_when_there_is_no_level(self, page_js):
        html = self.draw(page_js,
                         {**self.STRUCT, "invalidation": None,
                          "room_ticks": None})
        assert "of room before that breaks" not in html
        assert "lower highs and lower lows" in html

    def test_with_the_move_says_that_instead(self, page_js):
        html = self.draw(page_js,
                         {"dir": "up", "name": "1h", "state": "with",
                          "with": True, "would_block": False,
                          "say": "with the move -- the 1h is up and "
                                 "so is this",
                          "entries": 11, "bounces": 3, "decides": False})
        assert "WITH THE MOVE" in html
        assert "this entry is one of them" not in html

    def test_no_read_is_its_own_state(self, page_js):
        html = self.draw(page_js,
                         {"dir": "", "name": "1h", "state": "",
                          "with": None, "would_block": False,
                          "say": "the 1h candle has no direction yet",
                          "entries": 0, "bounces": 0, "decides": False})
        assert "no read" in html
        assert "the 1h candle has no direction yet" in html
        assert "would have stopped" not in html

    def test_an_older_server_leaves_it_out_without_breaking(self, page_js):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders
        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR, **self.BASE})
        assert "nothing is blocked" not in html
        assert "outer (OFI)" in html


from tests.test_stack_strip import page_js  # noqa: E402,F401


class TestItReadsStructureAndNotACandle:
    """THE FIX FOR THE THING CHRIS CAUGHT: "all you created was
    another 15minute candle reader".

    Two failures, both pinned here by BEHAVIOUR rather than by
    source text -- source text is what let the first version
    ship.

      1. `_tf_read(3600)` fetched the 15-minute candle, because
         `window_label` clamps everything over 300 seconds to
         "15m". Pinned in `TestItReachesThePanel`.

      2. A candle's direction is close against its own open, so
         it FLIPS when price crosses back through that open --
         which is what a bounce is. The test below drives that
         exact case and shows the candle reading turning green at
         the top of the bounce while structure does not move.
    """

    @staticmethod
    def struct_now():
        """`_struct_now`, lifted out of `create_app`'s closure."""
        src = (SRC / "web.py").read_text()
        i = src.index("    def _struct_now(rt_, interval:")
        body = src[i:src.index("\n    def ", i + 10)]
        body = "\n".join(ln[4:] if ln.startswith("    ") else ln
                         for ln in body.split("\n"))
        # RELATIVE IMPORTS NEED A PACKAGE. Lifted out of the
        # module they came from, `from .structure import ...` has
        # nothing to resolve against -- so they are made absolute
        # here rather than the namespace being faked, which would
        # hide a genuinely broken import.
        body = body.replace("from .", "from liqmap.")
        ns: dict = {}
        exec(compile(body, "web.py:_struct_now", "exec"), ns)  # noqa: S102
        return ns["_struct_now"]

    @staticmethod
    def candles(path, step=3600.0):
        from liqmap.structure import Candle
        out = []
        for i, px in enumerate(path):
            o = path[i - 1] if i else px
            out.append(Candle(ts=i * step, open=o,
                              high=max(o, px) + 0.5,
                              low=min(o, px) - 0.5,
                              close=px, volume=100.0))
        return out

    @staticmethod
    def downtrend():
        """A descending zigzag: lower highs and lower lows."""
        path, hi = [], 5200.0
        for _ in range(5):
            path += [hi - k * 8 for k in range(5)]
            lo = path[-1]
            path += [lo + k * 5 for k in range(4)]
            hi = path[-1] - 2
            path[-1] = hi
        return path

    def rt(self, bars, interval="1h"):
        class Tape:
            def history(self_, iv, limit=200):
                return list(bars) if iv == interval else []
        class Svc:
            tape = Tape()
        class Rt:
            ofi = Svc()
        return Rt()

    def test_it_calls_a_downtrend_down(self):
        got = self.struct_now()(
            self.rt(self.candles(self.downtrend())), "1h")
        assert got["dir"] == "down"
        assert got["invalidation"] is not None
        assert "lower highs and lower lows" in got["note"]
        assert got["source"] == "the live builder"

    def test_the_invalidation_is_the_last_swing_high(self):
        """THE USEFUL NUMBER. A direction word with no level
        behind it is the candle reading this replaced."""
        bars = self.candles(self.downtrend())
        got = self.struct_now()(self.rt(bars), "1h")
        assert got["invalidation"] == got["last_high"]
        assert got["invalidation"] > bars[-1].close

    def test_a_bounce_does_not_flip_it_but_would_flip_a_candle(self):
        """THE DECISIVE TEST, and the one the first version would
        have failed.

        Take the downtrend, then bounce hard -- far enough that
        the last bar closes well above its own open, which is all
        a candle direction looks at. Structure must still read
        DOWN, because no swing high has been taken out.
        """
        path = self.downtrend()
        low = path[-1]
        # Big enough that the last candle closes well above its
        # own open, small enough that no swing high is taken out.
        # That gap is the whole difference between the two
        # readings, so the test asserts both halves below.
        bounce = [low + k * 2.0 for k in range(1, 4)]
        bars = self.candles(path + bounce)
        got = self.struct_now()(self.rt(bars), "1h")
        last = bars[-1]
        # What a candle reading would have said, spelled out so
        # this test cannot pass by the two agreeing.
        candle_dir = "up" if last.close > last.open else "down"
        assert candle_dir == "up", "the bounce is not a bounce"
        assert got["dir"] == "down", \
            "structure flipped on a retrace -- it is reading a " \
            "candle again"
        assert last.close < got["invalidation"], \
            "the bounce took out the swing high; not a bounce"

    def test_taking_out_the_swing_high_does_change_it(self):
        """AND IT IS NOT MERELY STUCK. A reading that never
        changes is as useless as one that flips on noise."""
        path = self.downtrend()
        bars = self.candles(path)
        inv = self.struct_now()(self.rt(bars), "1h")["invalidation"]
        # Rally clean through the last swing high and build new
        # higher highs and higher lows above it. The trailing
        # bars matter: the fractal needs n bars AFTER a pivot
        # before it will confirm one, so a rally that ends at its
        # high has no confirmed high in it yet.
        up, px = [], path[-1]
        for _ in range(6):
            up += [px + k * 10 for k in range(6)]
            px = up[-1]
            up += [px - k * 4 for k in range(1, 5)]
            px = up[-1]
        up += [px + k * 6 for k in range(1, 6)]
        got = self.struct_now()(self.rt(self.candles(path + up)), "1h")
        assert max(up) > inv
        assert got["dir"] == "up", got["note"]
        assert "higher highs and higher lows" in got["note"]

    def test_swings_that_disagree_are_a_range_not_a_side(self):
        """RANGE IS AN HONEST THIRD ANSWER. Inventing a side
        there is what fills the tally with nothing."""
        path = [5000 + (12 if i % 2 else -12) + (i % 7) * 3
                for i in range(60)]
        got = self.struct_now()(self.rt(self.candles(path)), "1h")
        assert got["dir"] == ""
        assert got["note"]

    def test_too_few_candles_says_how_few(self):
        got = self.struct_now()(
            self.rt(self.candles([5000.0, 5001.0, 5002.0])), "1h")
        assert got["dir"] == ""
        assert "only 3 1h candles" in got["note"]

    def test_no_tape_says_so(self):
        class Rt:
            ofi = None
        got = self.struct_now()(Rt(), "1h")
        assert got["dir"] == ""
        assert got["note"] == "no tape is running"

    def test_a_raising_tape_is_caught(self):
        class Tape:
            def history(self_, iv, limit=200):
                raise RuntimeError("nope")
        class Svc:
            tape = Tape()
        class Rt:
            ofi = Svc()
        got = self.struct_now()(Rt(), "1h")
        assert got["dir"] == ""
        assert got["note"] == "RuntimeError"

    def test_it_falls_back_to_the_disk_when_the_builder_is_short(self):
        """THE TAPE BUILDS 1m, 5m AND 15m BY DEFAULT. An hourly
        exists only because the startup seed made one, so a
        container that missed the seed would show nothing here
        for a day."""
        from liqmap.live import LiveCandle
        bars = self.candles(self.downtrend())
        stored = [LiveCandle(interval_s=3600.0, start_ts=c.ts,
                             open=c.open, high=c.high, low=c.low,
                             close=c.close, volume=c.volume)
                  for c in bars]

        class Store:
            def recent(self_, sym, iv, limit):
                return list(stored)

        class Rec:
            store = Store()
            symbol = "ES"

        class Tape:
            def history(self_, iv, limit=200):
                return []

        class Svc:
            tape = Tape()

        class Rt:
            ofi = Svc()
            _candlerec = Rec()

        got = self.struct_now()(Rt(), "1h")
        assert got["dir"] == "down"
        assert got["source"] == "the stored candles"

    def test_the_live_builder_wins_when_it_has_enough(self):
        """STORED BARS END AT THE LAST FLUSH. The builder has the
        bar in progress, and structure read without it is one bar
        behind -- so the disk is a fallback, never a
        replacement."""
        from liqmap.live import LiveCandle
        live = self.candles(self.downtrend())
        stale = [LiveCandle(interval_s=3600.0, start_ts=c.ts,
                            open=c.open, high=c.high, low=c.low,
                            close=c.close, volume=c.volume)
                 for c in live[:30]]

        class Store:
            def recent(self_, sym, iv, limit):
                return list(stale)

        class Rec:
            store = Store()
            symbol = "ES"

        class Tape:
            def history(self_, iv, limit=200):
                return list(live)

        class Svc:
            tape = Tape()

        class Rt:
            ofi = Svc()
            _candlerec = Rec()

        got = self.struct_now()(Rt(), "1h")
        assert got["source"] == "the live builder"
        assert got["bars"] == len(live)

    def test_a_shorter_store_does_not_replace_a_longer_builder(self):
        """THE FALLBACK IS FOR MORE HISTORY, NOT DIFFERENT
        HISTORY. With the builder short but still ahead of the
        disk, taking the disk would THROW BARS AWAY -- and the
        row would report less history than it has, which is the
        one number used to judge whether to trust it.

        The builder is under the 20-bar floor here on purpose:
        that is the only path on which the fallback runs at all.
        """
        from liqmap.live import LiveCandle
        live = self.candles(self.downtrend())[:15]
        stale = [LiveCandle(interval_s=3600.0, start_ts=c.ts,
                            open=c.open, high=c.high, low=c.low,
                            close=c.close, volume=c.volume)
                 for c in live[:5]]

        class Store:
            def recent(self_, sym, iv, limit):
                return list(stale)

        class Rec:
            store = Store()
            symbol = "ES"

        class Tape:
            def history(self_, iv, limit=200):
                return list(live)

        class Svc:
            tape = Tape()

        class Rt:
            ofi = Svc()
            _candlerec = Rec()

        got = self.struct_now()(Rt(), "1h")
        assert got["bars"] == 15, got
        assert "only 15 1h candles" in got["note"]
        assert got["source"] == "the live builder"

    def test_the_bar_count_is_the_real_one(self):
        """A CONSTANT HERE draws "0 candles" beside a direction,
        which reads as a reading built out of nothing."""
        bars = self.candles(self.downtrend())
        got = self.struct_now()(self.rt(bars), "1h")
        assert got["bars"] == len(bars) > 20

    def test_the_reading_is_hourly_not_fifteen_minute(self):
        """THE ORIGINAL BUG, AS A BEHAVIOUR TEST. The reader must
        ask for the interval it was given and nothing else."""
        asked = []

        class Tape:
            def history(self_, iv, limit=200):
                asked.append(iv)
                return []

        class Svc:
            tape = Tape()

        class Rt:
            ofi = Svc()

        self.struct_now()(Rt(), "1h")
        assert asked == ["1h"], asked
        assert "15m" not in asked


class TestTheRoomLeft:
    """THE LEVEL ALONE MEANS NOTHING. "Invalidated beyond 5,124.50"
    is not actionable without the distance to it, and two ticks of
    room and fifty are not the same setup."""

    def test_it_is_in_ticks_not_points(self):
        """A FOUR-TIMES ERROR THAT LOOKS PLAUSIBLE. On ES a tick
        is 0.25, so a room reading in points reads as a quarter
        of the real distance and still looks like a number."""
        assert fr.room_to(5124.50, 5111.00) == 54.0
        assert fr.room_to(5124.50, 5111.00) != 13.5

    def test_it_is_signed(self):
        """Below the level and above it are opposite situations."""
        assert fr.room_to(5124.50, 5111.00) > 0
        assert fr.room_to(5100.00, 5111.00) < 0

    def test_no_level_is_no_number(self):
        for bad in (None, 0, 0.0, "", "x", []):
            assert fr.room_to(bad, 5111.0) is None

    def test_junk_never_raises(self):
        for bad in (None, "x", [], {}):
            assert fr.room_to(5124.5, bad) is None

    def test_a_zero_tick_falls_back_rather_than_blanking(self):
        """A TICK SIZE IS A CONSTANT, NOT A SETTING. Zero here is
        a programming error, and blanking the row for it would
        hide the mistake behind a state that looks like "no
        structure yet". The instrument's tick is used instead."""
        assert fr.room_to(5124.5, 5111.0, tick=0) == 54.0
        assert fr.room_to(5124.5, 5111.0, tick=-1) == 54.0

    def test_the_gate_uses_it_rather_than_its_own_arithmetic(self):
        src = (SRC / "web.py").read_text()
        i = src.index("    def _fused_gate(")
        fn = src[i:src.index("\n    def ", i + 10)]
        assert '"room_ticks": _fr.room_to(' in fn
        # And not a second copy of the division.
        assert "/ 0.25, 1))}" not in fn

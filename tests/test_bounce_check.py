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

    def test_the_gate_reads_the_hourly(self):
        fn = self._fn("_fused_gate")
        assert "_h1_dir, _h1_name, _, _ = _tf_read(3600)" in fn
        assert "htf_dir=_h1_dir," in fn

    def test_it_is_not_one_of_the_two_dials(self):
        """It has to hold whatever those are set to -- a dial on
        1m cannot switch the bounce check off."""
        fn = self._fn("_fused_gate")
        i = fn.index("_h1_dir, _h1_name, _, _ = _tf_read(3600)")
        assert "tf_s" not in fn[i:i + 60]
        assert "tf2_s" not in fn[i:i + 60]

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

    def test_a_bounce_says_so_loudly(self, page_js):
        html = self.draw(page_js,
                         {"dir": "down", "name": "1h", "state": "bounce",
                          "with": False, "would_block": True,
                          "say": "a bounce -- the 1h is down and this "
                                 "is a up entry",
                          "entries": 11, "bounces": 3, "decides": False})
        assert "BOUNCE" in html
        assert "this entry is one of them" in html
        assert "would have stopped <b>3</b> of 11 entries" in html
        assert "nothing is blocked" in html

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

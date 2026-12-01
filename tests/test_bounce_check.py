"""With the move, or a trade on a bounce.

Chris: "i just need to know that when a direction is selected its
in the direction everything else is saying instead of taking
trades on bounces".

THREE VERSIONS OF THIS SHIPPED BEFORE ONE WORKED, and the two
failures came from opposite ends of the same mistake -- picking a
timescale without measuring it. Both are pinned below so neither
comes back.

    A 15-MINUTE CANDLE DIRECTION. Reached through
    `_tf_read(3600)`, which Chris spotted was not hourly at all:
    `window_label` clamps every value over 300 seconds to "15m",
    so it fetched the same candle the fourth voter reads. And a
    candle direction is close-against-open, which FLIPS when
    price crosses back through the open -- which is what a
    bounce is. It would have turned green at the top of every
    one.

    1-HOUR SWING STRUCTURE. Fixed the flipping and replaced it
    with half-day resolution: measured, a real turn was called
    THIRTEEN HOURS late and the direction changed three times in
    four and a half days. Chris: "this isnt good for trading a
    15 minute candle intrabar".

WHAT THE REQUIREMENT ACTUALLY IS: fast enough to tell one entry
from the next, and still still enough to survive the five-second
hold. That rules out anything built on a bar's open and anything
built on confirmed pivots. A travelling extreme over a band of
ticks has neither problem, and the band sets the dwell directly.

THE NUMBERS THAT CHOSE THE DEFAULT, on simulated ES tape at 2.7
prints a second:

    band    chop             trend
      0t    295 chg/hr   1s   75 chg/hr   2s   <- the raw tick bar
      4t    153 chg/hr  18s   98 chg/hr  19s
      8t     45 chg/hr  65s   10 chg/hr  56s
     12t     21 chg/hr 126s    2 chg/hr  46s   <- default
     16t     11 chg/hr 200s    0 chg/hr  42s

His target and stop are 10 bps, about 29 ticks, so a trade lives
minutes. 12 is the smallest band on that scale.
"""

from __future__ import annotations

import pathlib
import random
import statistics
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from liqmap import fusedread as fr  # noqa: E402
from liqmap import tapeintent as ti  # noqa: E402
from liqmap.journal import BOUNCE_BAND_CHOICES  # noqa: E402
from liqmap.journal import _snap_band_ticks  # noqa: E402
from liqmap.tickbar import TickBars  # noqa: E402

SRC = ROOT / "liqmap"
TICK = 0.25

# A bar whose two rows agree UP with everything settled, so the
# only thing left to vary is the bounce check.
BAR = dict(open_px=5000.0, high=5012.0, low=4999.0, close=5011.0,
           net_ofi=4000, ofi_target=4000, prints=10000,
           tick_target=10000, settle_on=False, held_s=99.0)


def st(**kw):
    base = dict(ofi_dir="up", tick_dir="up", **BAR)
    return fr.state(**{**base, **kw})


class TestItNamesTwoStates:
    def test_the_leg_the_same_way_is_with_the_move(self):
        out = st(htf_dir="up")
        assert out["htf"]["state"] == "with"
        assert out["htf"]["with"] is True
        assert "with the move" in out["htf"]["say"]

    def test_the_leg_the_other_way_is_a_bounce(self):
        out = st(htf_dir="down")
        assert out["htf"]["state"] == "bounce"
        assert out["htf"]["with"] is False
        assert "a bounce" in out["htf"]["say"]

    def test_it_is_symmetric_on_a_short(self):
        short = dict(ofi_dir="down", tick_dir="down", open_px=5012.0,
                     high=5013.0, low=4999.0, close=5000.0,
                     net_ofi=-4000)
        assert st(**short, htf_dir="up")["htf"]["state"] == "bounce"
        assert st(**short, htf_dir="down")["htf"]["state"] == "with"

    @pytest.mark.parametrize("blank", ["", "flat", None])
    def test_a_blank_leg_is_neither_not_a_bounce(self, blank):
        """NO READ IS NOT A REFUSAL. Calling an unknown leg a
        bounce would mark every entry at the start of a session
        and fill the tally that decides whether to switch this on
        with entries that were never against anything."""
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
            assert fr.with_the_move(bad, bad)["state"] in (
                "", "with", "bounce")
            assert fr.with_the_move("up", "up", bad, bad)["state"] \
                in ("", "with", "bounce")


class TestTheRetraceIsReportedNotRuledOn:
    """A THIRD STATE WAS TRIED AND MEASURED OUT.

    Splitting "with" into at-the-extreme and retracing read well
    and churned: on the same tape the verdict changed 225 times
    an hour with a median dwell of two SECONDS, against 21 times
    an hour and 126 seconds for two states. `at_extreme` is true
    only while price sits exactly on the high, so any tick off it
    toggled the word.
    """

    def test_a_pullback_does_not_change_the_verdict(self):
        at_extreme = fr.with_the_move("up", "up", "continuation", 0.0)
        pulling = fr.with_the_move("up", "up", "pullback", 0.40)
        assert at_extreme["state"] == pulling["state"] == "with"

    def test_but_it_is_said_in_the_sentence(self):
        """THE DEPTH IS A NUMBER BESIDE THE VERDICT, which is
        where a measurement that cannot hold still belongs."""
        pulling = fr.with_the_move("up", "up", "pullback", 0.40)
        assert "back 40%" in pulling["say"]
        assert "back" not in fr.with_the_move(
            "up", "up", "continuation", 0.0)["say"]

    def test_the_depth_rides_on_the_payload(self):
        out = st(htf_dir="up", htf_state="pullback", htf_depth=0.4)
        assert out["htf"]["depth"] == pytest.approx(0.4)

    def test_a_pullback_against_the_entry_is_still_a_bounce(self):
        assert fr.with_the_move(
            "up", "down", "pullback", 0.4)["state"] == "bounce"

    def test_two_states_are_materially_steadier_than_three(self):
        """THE MEASUREMENT, AS A TEST. If a third verdict is ever
        added back, this fails rather than the churn being
        rediscovered on the screen."""
        three = _dwell(12, three_state=True)
        two = _dwell(12, three_state=False)
        assert two[1] > three[1] * 10, (two, three)
        assert two[0] < three[0] / 5, (two, three)


def _tape(band, drift, three_state, seed=11, seconds=1800.0):
    """Drive a real tick builder and read the verdict on every
    print. Returns the sequence of verdicts."""
    r = random.Random(seed)
    b = TickBars(per_bar=1000)
    px, t, prev, bturn, out = 7000.0, 0.0, {}, {}, []
    for _ in range(int(2.7 * seconds)):
        t += 1.0 / 2.7
        px = round((px + r.gauss(drift, 0.12)) / TICK) * TICK
        b.on_trade(t, px, 1.0, "B" if r.random() < 0.5 else "S")
        c = b.current
        if c is None:
            continue
        rd = ti.read(c.direction, c.open, c.high, c.low, c.close,
                     volume=c.volume, bar_ts=c.start_ts, prev=prev)
        prev = rd
        if band > 0:
            bturn = fr.turn_state(c.close, float(band), bturn,
                                  open_px=c.open, bar_ts=0.0)
            d = bturn["dir"]
        else:
            d = c.direction
        got = fr.with_the_move("up", d, rd["state"], rd["depth"])
        if three_state and got["state"] == "with" \
                and rd["state"] == "pullback":
            out.append("retracing")
        else:
            out.append(got["state"])
    return out


def _dwell(band, drift=0.0, three_state=False, seed=11):
    """(changes per hour, median dwell in seconds)."""
    seq = _tape(band, drift, three_state, seed)
    runs, n, last = [], 0, None
    for s in seq:
        if s != last:
            if n:
                runs.append(n)
            last, n = s, 1
        else:
            n += 1
    secs = [x / 2.7 for x in runs]
    hours = len(seq) / 2.7 / 3600.0
    return (len(runs) / hours if hours else 0.0,
            statistics.median(secs) if secs else 0.0)


class TestTheBandSetsHowLongItHoldsStill:
    """THE DIAL IS THE WHOLE MECHANISM. Chris has rejected two
    readings for being the wrong speed; this one exposes the
    speed as a control with a measured default."""

    def test_a_wider_band_holds_longer(self):
        a = _dwell(4)[1]
        b = _dwell(8)[1]
        c = _dwell(12)[1]
        assert a < b < c, (a, b, c)

    def test_the_default_survives_the_entry_hold(self):
        """THE REQUIREMENT, STATED AS A NUMBER. The entry hold is
        five seconds; a verdict that changes faster than that is
        decided by which print you happened to read."""
        _, median_s = _dwell(12)
        assert median_s > fr.DWELL_S * 4, median_s

    def test_the_raw_tick_bar_does_not(self):
        """HIS LITERAL ANSWER, MEASURED. Kept reachable at band
        zero, and this is why it is not the default."""
        _, median_s = _dwell(0)
        assert median_s < fr.DWELL_S, median_s

    def test_the_default_is_the_smallest_band_on_a_trades_scale(self):
        from liqmap.journal import Settings
        assert Settings().fused_bounce_band == 12
        assert 12 in BOUNCE_BAND_CHOICES

    def test_zero_is_a_choice_not_an_absence(self):
        """OFF IS NOT A SETTING HERE; ZERO IS. An `or` anywhere on
        this path silently restores the default and the dial
        appears to do nothing at its tightest setting -- the
        exact trap the OFI band dial already had."""
        assert _snap_band_ticks(0) == 0
        assert 0 in BOUNCE_BAND_CHOICES

    def test_a_junk_band_snaps_to_the_default(self):
        for bad in (None, "x", [], 7, 99, -3):
            assert _snap_band_ticks(bad) == 12

    def test_every_offered_band_round_trips(self, tmp_path):
        from liqmap.journal import Journal
        j = Journal(str(tmp_path / "j.db"))
        for want in BOUNCE_BAND_CHOICES:
            s = j.settings("ES")
            s.fused_bounce_band = want
            j.save_settings(s)
            assert j.settings("ES").fused_bounce_band == want


class TestItIsNotAnotherCandleReader:
    """THE TWO FAILURES, PINNED."""

    def test_window_label_still_clamps_so_nobody_tries_again(self):
        """Anything reaching past 15m through `_tf_read` silently
        gets the 15-minute candle. Chris found that on the panel
        after twenty-five mutations passed over it."""
        from liqmap.journal import window_label
        assert window_label(3600.0) == "15m"
        assert window_label(14400.0) == "15m"

    def test_the_gate_no_longer_reads_a_timeframe_candle(self):
        fn = _fn("_fused_gate")
        assert "_tf_read(3600)" not in fn.replace(
            "#   `_tf_read(3600)` fetched the FIFTEEN-MINUTE candle --",
            "")
        assert "_fr.turn_state(" in fn

    def test_chop_around_the_open_flips_a_candle_and_not_a_leg(self):
        """THE ACTUAL FAILURE MODE OF A CANDLE DIRECTION.

        Close-against-open flips every time price crosses the
        open, so price oscillating a tick or two either side of
        it changes the reading on nearly every print. A band of
        travel has no such reference: it needs a real retrace off
        the extreme, whatever arbitrary price the bar happened to
        start at.

        NOT "the band is always slower". It is SCALE-FREE, which
        is a different and better property -- on a forty-tick leg
        a twelve-tick band turns sooner than the open does, and
        that is correct.
        """
        open_px = 7000.0
        path = [open_px + v * 0.25
                for v in (-1, 1, -2, 2, -1, 1, -2, 1, -1, 2, -1, 1)]
        bturn, leg_flips, candle_flips = {}, 0, 0
        leg_last, candle_last = None, None
        for px in path:
            bturn = fr.turn_state(px, 12.0, bturn, open_px=open_px,
                                  bar_ts=0.0)
            if bturn["dir"] != leg_last:
                leg_flips += 1
                leg_last = bturn["dir"]
            cd = "up" if px > open_px else "down"
            if cd != candle_last:
                candle_flips += 1
                candle_last = cd
        assert candle_flips >= 10, candle_flips
        assert leg_flips <= 1, \
            "the leg flipped on chop around the open -- it is " \
            "reading a candle"

    def test_but_a_real_reversal_does_flip_it(self):
        """AND IT IS NOT MERELY STUCK. A reading that never
        changes is as useless as one that flips on noise."""
        bturn = {}
        for px in [7000.0 - k * 0.25 for k in range(41)]:
            bturn = fr.turn_state(px, 12.0, bturn, open_px=7000.0,
                                  bar_ts=0.0)
        assert bturn["dir"] == "down"
        low = 7000.0 - 40 * 0.25
        for px in [low + k * 0.25 for k in range(30)]:
            bturn = fr.turn_state(px, 12.0, bturn, open_px=7000.0,
                                  bar_ts=0.0)
        assert bturn["dir"] == "up"


class TestTheTally:
    """THE TALLY IS THE POINT, not the word. It is the only thing
    that can earn this row a vote, so it has to be right."""

    def test_an_entry_against_the_leg_is_counted(self):
        out = st(htf_dir="down")
        assert out["entry"] == "up", out["why"]
        assert out["htf"]["would_block"] is True
        assert out["htf"]["bounces"] == 1
        assert out["htf"]["entries"] == 1

    def test_an_entry_with_the_leg_is_counted_but_not_blocked(self):
        out = st(htf_dir="up")
        assert out["entry"] == "up"
        assert out["htf"]["would_block"] is False
        assert out["htf"]["bounces"] == 0
        assert out["htf"]["entries"] == 1

    def test_one_entry_standing_is_counted_once_not_once_a_poll(self):
        """AN ENTRY STANDS FOR MANY READINGS. Incrementing on
        each would report hundreds where there were three, and a
        tally wrong by two orders of magnitude is worse than
        none -- it is what decides whether to switch this on."""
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
        for _ in range(5):
            prev = st(ofi_dir="up", tick_dir="down",
                      htf_dir="down", prev=prev)["held"]
        out = None
        for _ in range(5):
            out = st(htf_dir="down", prev=prev)
            prev = out["held"]
        assert out["htf"]["entries"] == 2
        assert out["htf"]["bounces"] == 2

    def test_a_retrace_is_not_tallied_as_a_bounce(self):
        """"With the move but retracing" is WITH the move. Counting
        it against would make the number that decides this count
        the wrong thing -- which is how the last two versions
        looked useful."""
        out = st(htf_dir="up", htf_state="pullback", htf_depth=0.5)
        assert out["htf"]["state"] == "with"
        assert out["htf"]["bounces"] == 0
        assert out["htf"]["entries"] == 1

    def test_the_counters_ride_home(self):
        out = st(htf_dir="down")
        assert out["held"]["entries_n"] == 1
        assert out["held"]["bounce_n"] == 1
        assert out["held"]["entry_last"] == "up"
        assert out["held"]["htf_dir"] == "down"

    def test_a_side_the_hold_has_not_passed_is_not_counted(self):
        """A SIDE IS NOT A TRADE."""
        out = st(htf_dir="down", held_s=1.0, min_hold_s=5.0)
        assert out["entry"] == ""
        assert out["htf"]["entries"] == 0
        assert out["htf"]["would_block"] is False
        # The ROW still reads, because the point is to see it
        # coming rather than only at the instant of a trade.
        assert out["htf"]["state"] == "bounce"

    def test_the_leg_is_held_through_a_blank(self):
        prev = st(htf_dir="down")["held"]
        out = st(htf_dir="", prev=prev)
        assert out["htf"]["dir"] == "down"
        assert out["htf"]["state"] == "bounce"


class TestItDecidesNothing:
    """HIS CHOICE, ASKED DIRECTLY: mark it first, count what it
    would have refused, decide from live trades."""

    def test_the_flag_says_so(self):
        assert st(htf_dir="down")["htf"]["decides"] is False

    def test_a_bounce_entry_is_still_offered(self):
        out = st(htf_dir="down")
        assert out["entry"] == "up"
        assert out["why"] == ""

    def test_the_four_way_rule_never_sees_it(self):
        import inspect
        ps = inspect.signature(fr.entry_side).parameters
        for bad in ("htf_dir", "htf", "htf_name", "bounce", "leg"):
            assert bad not in ps, f"entry_side takes {bad}"

    def test_the_entry_is_identical_either_way(self):
        """THE DECISIVE TEST. Same bar, opposite legs, and the
        rule must reach the same verdict."""
        a = st(htf_dir="up")
        b = st(htf_dir="down")
        assert a["entry"] == b["entry"] == "up"
        assert a["why"] == b["why"]
        assert a["side"] == b["side"]
        assert a["where"] == b["where"]

    def test_the_panel_says_nothing_is_blocked(self):
        assert "nothing is blocked" in _paint()


def _fn(name: str) -> str:
    src = (SRC / "web.py").read_text()
    i = src.index(f"    def {name}(")
    return src[i:src.index("\n    def ", i + 10)]


def _paint() -> str:
    src = (SRC / "web.py").read_text()
    i = src.index("function paintFusedGate(")
    return src[i:src.index("\nfunction ", i + 10)]


class TestItReachesThePanel:
    def test_the_gate_reads_the_tick_bar_and_bands_it(self):
        fn = _fn("_fused_gate")
        assert "_tkb = _tick_now(rt_, per_bar=int(tick_bar or 0))" in fn
        assert "_ti = _tape_intent(_tkb, prev)" in fn
        assert "_bb = float(bounce_band or 0.0)" in fn

    def test_band_zero_falls_back_to_the_raw_body(self):
        """HIS LITERAL ANSWER, REACHABLE."""
        fn = _fn("_fused_gate")
        i = fn.index("_bb = float(bounce_band or 0.0)")
        seg = fn[i:i + 900]
        assert 'if _bb > 0:' in seg
        assert '_h1_dir = str(_tkb.get("body_dir") or "")' in seg

    def test_the_leg_rides_home(self):
        fn = _fn("_fused_gate")
        assert 'out["held"]["bturn"] = _bturn' in fn
        assert '(prev or {}).get("bturn")' in fn, \
            "the leg is built from a fresh reference every poll"

    def test_without_that_memory_there_is_no_leg_at_all(self):
        """WHY THAT LINE MATTERS, as behaviour rather than a
        claim.

        A travelling extreme rebuilt from nothing each poll has
        no extreme to travel from. It measures against the bar's
        OPEN instead, so it reads BLANK while price is inside the
        band of the open and a coarse close-against-open outside
        it -- and `travel` is zero on every single reading,
        because there is no leg behind any of them.

        The row would be blank most of the time with a dial on
        the page that appears to be working.
        """
        open_px = 7000.0
        carried = {}
        travels = []
        for v in [open_px - k * 0.25 for k in range(60)]:
            carried = fr.turn_state(v, 12.0, carried, open_px=open_px,
                                    bar_ts=0.0)
            fresh = fr.turn_state(v, 12.0, None, open_px=open_px,
                                  bar_ts=0.0)
            travels.append(fresh["travel"])
        assert carried["dir"] == "down"
        assert carried["travel"] > 0
        assert set(travels) == {0.0}, \
            "a memoryless leg grew a travel -- this test is dead"

        # And near the open a memoryless reading says nothing at
        # all, because it has not travelled a band from the only
        # reference it has left.
        for v in [open_px + d * 0.25 for d in (-1, 1, -2, 2, -1)]:
            assert fr.turn_state(v, 12.0, None, open_px=open_px,
                                 bar_ts=0.0)["dir"] == ""

    def test_both_payloads_carry_it(self):
        fn = _fn("_fused_gate")
        j = fn.index("def _nothing(key, why):")
        nothing = fn[j:fn.index('"bar_ts": 0.0, "decides": True}', j)]
        assert '"htf": {' in nothing

    def test_the_row_is_drawn_unconditionally(self):
        fn = _paint()
        rows = [ln.strip() for ln in fn.splitlines()
                if "leg(" in ln and "FG.htf" in ln]
        assert len(rows) == 1, rows
        assert rows[0].startswith("+ leg("), rows[0]


class TestItRenders:
    BASE = {"tick_dir": "up", "ofi_dir": "up", "where": "together",
            "agree": True, "side": "up",
            "turning": {"dir": "up", "ticks_off": 3.0, "travel": 6.0,
                        "band": 4.0, "decides": True}}
    HTF = {"dir": "down", "name": "12-tick leg", "state": "bounce",
           "with": False, "would_block": True, "depth": 0.35,
           "worst": 0.52, "ratio": 1.8, "heavy": True,
           "at_extreme": False, "per_bar": 1000, "prints": 420,
           "band": 12, "travel": 31.0,
           "say": "a bounce -- the 12-tick leg is down and this is "
                  "a up entry",
           "entries": 11, "bounces": 3, "decides": False}

    def draw(self, page_js, htf):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders
        return run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR, **self.BASE,
                       "htf": htf})

    def test_a_bounce_says_so_loudly(self, page_js):
        html = self.draw(page_js, dict(self.HTF))
        # THE COLOUR FOLLOWS THE VERDICT. A bounce drawn in the
        # long colour reads as approval at a glance, which is the
        # opposite of what it says.
        assert '<b class="short">BOUNCE</b>' in html
        assert "this entry is one of them" in html
        assert "would have stopped <b>3</b> of 11 entries" in html
        assert "nothing is blocked" in html

    def test_with_the_move_says_that_instead(self, page_js):
        html = self.draw(page_js, {**self.HTF, "state": "with",
                                   "with": True, "dir": "up",
                                   "would_block": False,
                                   "say": "with the move"})
        assert "WITH THE MOVE" in html
        assert "this entry is one of them" not in html

    def test_the_retrace_depth_is_on_screen(self, page_js):
        """THE NUMBER BESIDE THE VERDICT. Drift and a fight look
        identical on a word and are opposite situations."""
        html = self.draw(page_js, dict(self.HTF))
        assert "back <b>35%</b> of the move" in html
        assert "worst 52%" in html
        assert "the retrace is being paid for" in html

    def test_at_the_extreme_says_that_instead_of_a_depth(self, page_js):
        html = self.draw(page_js, {**self.HTF, "at_extreme": True,
                                   "depth": 0.0, "worst": 0.0,
                                   "heavy": False})
        assert "at its extreme" in html
        assert "of the move" not in html
        assert "paid for" not in html

    def test_the_bar_size_is_named(self, page_js):
        html = self.draw(page_js, dict(self.HTF))
        assert "1,000-print bar" in html
        assert "420 in" in html

    def test_no_read_is_its_own_state(self, page_js):
        html = self.draw(page_js, {**self.HTF, "dir": "", "state": "",
                                   "with": None, "would_block": False,
                                   "entries": 0, "bounces": 0,
                                   "say": "the 12-tick leg has no "
                                          "direction yet"})
        assert "no read" in html
        assert "has no direction yet" in html
        assert "would have stopped" not in html

    def test_an_older_server_leaves_it_out_without_breaking(self, page_js):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders
        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR, **self.BASE})
        assert "nothing is blocked" not in html
        assert "outer (OFI)" in html


from tests.test_stack_strip import page_js  # noqa: E402,F401


class TestTheDialIsOnThePage:
    def test_the_selector_exists_with_every_choice(self):
        src = (SRC / "web.py").read_text()
        i = src.index('id="jnlBounceBand"')
        seg = src[i:src.index("</select>", i)]
        for band in BOUNCE_BAND_CHOICES:
            assert f'value="{band}"' in seg, band
        assert 'value="12" selected' in seg

    def test_the_raw_bar_choice_is_labelled_as_such(self):
        """HIS LITERAL ANSWER, FINDABLE. A bare "0" on a dial
        reads as off, and off is not what this is."""
        src = (SRC / "web.py").read_text()
        i = src.index('id="jnlBounceBand"')
        seg = src[i:src.index("</select>", i)]
        assert "raw bar" in seg

    def test_the_page_restores_a_zero_rather_than_the_default(self):
        """A TRUTHINESS TEST HERE puts the dial back on 12 every
        time the page loads with it set to 0, and the setting
        looks like it will not stick."""
        src = (SRC / "web.py").read_text()
        i = src.index("set('jnlBounceBand'")
        guard = src[src.rindex("if (", 0, i):i]
        assert "!== undefined" in guard and "!== null" in guard

    def test_the_route_takes_a_zero(self, client, monkeypatch):
        from liqmap import web
        from tests.test_cme_panels import _cme
        _cme(monkeypatch)
        r = client.post("/api/journal/settings",
                        params={"coin": "ES", "fused_bounce_band": 0},
                        headers={"Authorization": "Bearer t0ken"}).json()
        assert r["settings"]["fused_bounce_band"] == 0
        r = client.post("/api/journal/settings",
                        params={"coin": "ES", "fused_bounce_band": 16},
                        headers={"Authorization": "Bearer t0ken"}).json()
        assert r["settings"]["fused_bounce_band"] == 16

    def test_sending_another_field_does_not_clear_it(self, client,
                                                     monkeypatch):
        """EACH FIELD READ WITH ITS OWN `is None`, so a page that
        sends one dial does not quietly reset the rest."""
        from liqmap import web
        from tests.test_cme_panels import _cme
        _cme(monkeypatch)
        auth = {"Authorization": "Bearer t0ken"}
        client.post("/api/journal/settings",
                    params={"coin": "ES", "fused_bounce_band": 24},
                    headers=auth)
        r = client.post("/api/journal/settings",
                        params={"coin": "ES", "fused_turn": 8},
                        headers=auth).json()
        assert r["settings"]["fused_bounce_band"] == 24


from tests.test_cme_panels import client  # noqa: E402,F401

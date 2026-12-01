"""What the tick chart is doing INSIDE the fused bar.

Chris: "on my chart there is a hybrid that was created its a
10000tick x 4000 contract OFI and it works its a tick chart inside
a OFI candle what i want to see is what the tick chart is doing
inside the OFI, like moving down together, moving up together ofi
remaining down but tick is bouncing from bottom or top or read it
like normal candle and OFI trying to go up or down".

A fused bar carries two readings of the same stretch of tape and
they do not have to agree:

    THE BOOK -- the signed OFI accumulator since the bar opened,
    and how far it has pushed toward its target. This is the bar's
    direction and its colour; `fusedbar` already says so.

    THE PRICE -- open, high, low and close of the prints that
    arrived in the same window. Its own direction, and crucially
    WHERE IN ITS OWN RANGE it currently sits.

This module answers one question off those two: are they going the
same way, and if they are, is price still at the business end of
the move or has it come back off it. That is the difference
between "moving down together" and "OFI remaining down but tick is
bouncing from bottom", which are the two states he named and which
look identical if you only read directions.

IT READS THE CANDLE THE CHART DRAWS. Chris, on the first version:
"its goal is to read the chart the way it is if you look at the
chart there is a outside OFI candle and a inside tick candle it
should read what that is doing".

    THE OUTSIDE IS THE OFI CANDLE -- the high-low range, coloured
    by the sign of the book's accumulator, washed gray when the
    book and price disagree. That is literally what the renderer
    does: `b.dir` picks the colour and `b.tradeable` picks the
    wash.

    THE INSIDE IS THE TICK CANDLE -- the body, open to close, of
    the prints that arrived in the same window.

PRICE IS THE ROLLING DIRECTION, NOT THE BODY. Chris, on the swing
pair: "the tick candle (price) that sits inside of the OFI candle
(book) isnt really saying whats going on at all until tick candle
completely flips the other direction im trying to see that
upwards move the whole time its happening".

    He is right, and it gets worse the longer the bar. `close vs
    open` only changes when price crosses back through ONE old
    number. On a 10,000-print bar that number is ninety seconds
    old; on a 100,000-print bar it is a quarter of an hour old and
    possibly twenty points away. A bar that opened high, sold off
    and is now ripping back up reads DOWN the whole way up.

    So the price leg is `RollingDir` -- which way the last N
    prints went, recomputed on every print, never reset at a
    close. The body is still carried and still drawn, because it
    is the candle's shape and the pullback is measured off it, but
    it no longer decides anything.

So the pullback here is read the way anyone reads a candle: an up
candle with a long upper wick has come back off the top. It is the
distance from the close to the extreme the body ran to, over the
WHOLE range of the outer candle.

WHY NOT `tapeintent.depth`, WHICH THIS USED TO USE. That measures
against the move from the OPEN, and framed on the book's
direction. On a bar where the book was down 6.5 points while price
ran 23.5 up, it divided by the 6.5 and saturated: the panel told
Chris "100% of the move given back" about a bar quietly fading off
its high. The denominator has to be the candle's own range, which
cannot be small relative to its own wick.

BOUNCE_AT IS A LABEL BOUNDARY, NOT A FINDING. It decides which
word the panel prints and nothing else; the raw percentage is
drawn beside it either way, so nothing is hidden behind the
threshold and no trade turns on it.

THE RULE, IN ONE PLACE. In when the outer candle and the inner
body point the same way and have done for five seconds, on a bar
that has settled. Out on the take profit, or on the two coming
apart. Nothing else opens a trade and nothing else closes one.

IT DECIDES NOW, AND IT DID NOT BEFORE. It shipped as a panel --
"Agreeing, bounce shown only" -- he watched it, and then wrote the
rules off what he saw: "the auto trader will then trade the
direction that is set for example: ( book down or up, price down
or up and says moving together) and exit the trade on bounces
never trade when book and price are apart or nothing settled".

So `decides` is True, the panel no longer says SHOWN ONLY, and the
tests that enforced the old promise have been replaced rather than
deleted -- what they guarded was a claim on the screen, and the
screen now makes the opposite claim.

SETTLING, AND WHY IT IS NOT A DETAIL.

    Chris: "everytime a new tick ofi candle prints instead allowing
    it to bounce up and down or not sure of direction let it settle
    and then pick true direction."

    A fused bar's first prints have almost no range and an
    accumulator near zero, so both legs flicker. Reading a
    direction there is reading noise, and a rule that enters on it
    enters at random. Below `MIN_SETTLE` of BOTH legs this reports
    "settling" and offers no direction at all -- the same 10% the
    fused strategy's `live_signal` already waits for, so the two
    warm-ups cannot disagree.

    Once settled, the direction is HELD through a tie, exactly as
    the tick gates hold theirs. A bar that ticks back to flat for
    an instant has not changed its mind.

    THE MEMORY DIES AT THE BAR BOUNDARY. Holding a direction into a
    new bar would defeat the settling it was added for, so `prev`
    carries the bar it belongs to and is dropped when that changes.
"""

from __future__ import annotations

from .stackwin import Dwell, hold_dir  # noqa: F401
from .tapeintent import EPS

SIDES = ("up", "down")

# How much of its run off the open a candle has given back.
#
# IT GATES NOTHING NOW, and that is worth stating rather than
# leaving to be discovered. It was the bounce threshold, then the
# band that decided when price counted as turned; price is the
# inner candle itself again -- "simple downs and ups only i dont
# care how much just what it actually reads" -- so there is
# nothing left for a percentage to decide.
#
# The number is still computed and still rides in the payload,
# because it is a true fact about the candle and costs nothing.
# The selector that set it is off the page: a control that
# changes no reading is worse than no control.
BOUNCE_AT = 0.33
BOUNCE_CHOICES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.33)

# How far along BOTH legs a bar has to be before any direction is
# read off it. The same 10% `fusedbar.live_signal` already waits
# for, imported rather than restated so the two cannot drift.
MIN_SETTLE = 0.10

# The turn has to stand this long before it opens a trade. Chris:
# "after the moving together holds for 5 seconds then reenter the
# trade" -- the same five seconds his tick strategy runs on.
DWELL_S = 5.0

# Where in its own high-low range the close has to sit before the
# panel will say "at the top" or "at the bottom" of the bar.
EDGE = 0.25


def position(high: float, low: float, close: float) -> float | None:
    """Where the close sits in the bar's range, 0 at the low.

    `None` when there is no range yet -- a bar whose prints have
    all landed on one price. That is a real state in thin tape and
    must not read as "at the bottom", which is what 0.0 would.
    """
    try:
        h, lo, c = float(high or 0.0), float(low or 0.0), float(close or 0.0)
    except (TypeError, ValueError):
        return None
    span = h - lo
    if span <= EPS:
        return None
    return max(0.0, min(1.0, (c - lo) / span))


class AgreeHold:
    """How long the two legs have been moving together THIS run.

    NOT `stackwin.Dwell`, and the difference is the whole reason
    this exists. There a flat is an ABSENCE -- the candle sitting
    exactly on its open for an instant -- and ignoring it is what
    finally made a hold elapse at all.

    Here a break is an EVENT. The bar bounced, or the two came
    apart, or a new one started settling; the agreement stopped,
    and Chris's rule is that it has to stand again from scratch:
    "if it bounces but then starts moving together again after the
    moving together holds for 5 seconds then reenter the trade".

    Fed `Dwell` instead, a bounce lasting two minutes left the
    clock untouched and the next `together` reading opened a trade
    on the same instant it appeared.

    A clock that jumps backwards makes `held_s` zero rather than
    negative.
    """

    __slots__ = ("_side", "_since", "runs")

    def __init__(self) -> None:
        self._side = ""
        self._since = 0.0
        self.runs = 0

    def on_tick(self, side: str, now: float) -> None:
        d = side if side in SIDES else ""
        try:
            t = float(now or 0.0)
        except (TypeError, ValueError):
            return
        if not d:
            # THE BREAK RESTARTS IT. This is the one line that
            # differs from `Dwell`, and it is the line Chris's
            # rule lives in.
            self._side = ""
            self._since = 0.0
            return
        if d != self._side:
            self._side = d
            self._since = t
            self.runs += 1

    @property
    def side(self) -> str:
        return self._side

    def held_s(self, now: float) -> float:
        try:
            t = float(now or 0.0)
        except (TypeError, ValueError):
            return 0.0
        if not self._side or self._since <= 0 or t < self._since:
            return 0.0
        return t - self._since


def _num(v) -> float:
    """A number, or 0.0 -- never an exception.

    THE PAYLOAD CARRIES THE RAW FIGURES NOW so they can be lined up
    against the chart header, and the first version wrote
    `int(net_ofi or 0)` straight into it. That raises on a string,
    and the one caller is a route whose exceptions get swallowed
    into `journal.error` where nothing is looking. A test that
    feeds junk to every entry point is what caught it.
    """
    try:
        return float(v or 0.0)
    except (TypeError, ValueError):
        return 0.0


def run_from_open(open_px: float, high: float, low: float
                  ) -> tuple[str, float]:
    """Which way this candle ran off its open, and how far.

    THE OPEN IS THE ANCHOR, not the extremes. Chris: "the extremes
    dont matter what is is doing is it moving to tick charts
    opening or away". The furthest point from the open is used
    only to answer how far away it got -- which way is up or down
    off ONE price, the one the candle started at.
    """
    try:
        o, h, lo = float(open_px or 0.0), float(high or 0.0), \
            float(low or 0.0)
    except (TypeError, ValueError):
        return "", 0.0
    if o <= 0.0:
        return "", 0.0
    up_run, dn_run = max(0.0, h - o), max(0.0, o - lo)
    if up_run <= EPS and dn_run <= EPS:
        return "", 0.0
    return ("up", up_run) if up_run >= dn_run else ("down", dn_run)


def back_to_open(open_px: float, high: float, low: float,
                 close: float) -> float:
    """How much of the run back toward the open, 0 to 1.

    0.0 is price at its furthest from the open -- still going. 1.0
    is all the way back to the open, the whole run given up.

    AGAINST THE RUN, NOT THE RANGE. The question is "is it moving
    to the open or away", so the denominator is how far it got
    from the open, and nothing else enters it.
    """
    d, run = run_from_open(open_px, high, low)
    if not d or run <= EPS:
        return 0.0
    try:
        h, lo, c = float(high or 0.0), float(low or 0.0), \
            float(close or 0.0)
    except (TypeError, ValueError):
        return 0.0
    gone = (h - c) if d == "up" else (c - lo)
    return max(0.0, min(1.0, gone / run))


# THE TURNING ROW'S BAND, IN TICKS, AND WHAT YOU CAN PICK.
#
# THE FIRST VERSION OF THIS ROW WAS WRONG AND THE WAY IT WAS WRONG
# IS WORTH KEEPING WRITTEN DOWN. It measured the close against the
# CANDLE'S HIGH -- a number that only moves when a new high prints.
# So on a bar that ran up and pulled back, it said "down" and went
# on saying "down" while price rallied fourteen points, because
# every one of those closes was still below a high set minutes
# earlier. Chris: "thoss one has a turning but its stuck in place
# doing nothing". It was not frozen. It was anchored.
#
# THE EXTREME HAS TO TRAVEL. While this reads up, the high it
# measures from moves up with every new high; it flips to down only
# when price comes `band` ticks back off THAT high, and then the
# low becomes the reference and travels down. Chris: "it should
# read what the chart is doing in real time", and a reference that
# stopped moving an hour ago is not real time.
#
# TICKS, NOT A PERCENTAGE. A third of a 94-tick run is 31 ticks,
# which is no faster than the thing this was added to fix. A fixed
# few ticks off the live extreme is the same answer on every bar
# however far it ran.
TURN_TICKS = 4.0
TICK = 0.25

# WHAT THE DIAL OFFERS. Chris picked a selector over a fixed
# number -- the right call, because the band that reads as a turn
# and the band that reads as noise is a property of his tape and
# not of this module. In ticks, because that is what the chart is
# ruled in.
TURN_CHOICES = (2, 4, 6, 8, 12, 16, 24)


# HOW FAR PAST ZERO A SIGNED ACCUMULATOR HAS TO GET before it
# counts as a side, AS A SHARE OF THE BAR'S OWN TARGET.
#
# A FRACTION, NOT A NUMBER OF CONTRACTS. The OFI chart's own call
# level is a flat 500 whatever the bar is: a quarter of a
# 2,000-contract bar, and LARGER THAN THE WHOLE TARGET on the 125
# and 250 bars, where it can therefore never call a side at all.
# An accumulator's noise scales with the size it is accumulating
# toward, so the band has to as well.
OFI_BAND = 0.10
OFI_BAND_CHOICES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)


def ofi_side(net_ofi: float, target: float,
             band: float = OFI_BAND, prev: str = "") -> str:
    """Which way the book has committed, held until it reverses.

    HYSTERESIS, NOT A DEADBAND, and the difference is the whole
    point. Chris has now complained about both halves of the same
    dial: with no band, "the OFI is bouncing all over the place
    when im looking at the chart OFI is pretty stable"; with a
    symmetric deadband, "these goes flat when there is actual
    movement ... there is no reason for them to be flat almost
    ever".

    Both are true of a plain threshold. A signed accumulator
    resets every bar and wanders through zero, so a bare sign
    chatters; a deadband stops the chatter by going FLAT in the
    middle, which is the other complaint.

    SO THE BAND IS ASYMMETRIC AGAINST ITSELF. A side is called
    when the accumulator clears +band or -band, and then it is
    KEPT until the accumulator clears the band on the OTHER side.
    Between those two it reads what it already read. The result
    chatters on neither edge and is flat only before the first
    call of a bar, which is the one moment the book genuinely has
    not committed to anything.

    A BAND OF ZERO IS THE BARE SIGN, deliberately. It is on the
    dial so the old behaviour can be put back and compared rather
    than argued about.
    """
    try:
        acc = float(net_ofi or 0.0)
        tgt = abs(float(target or 0.0))
        frac = max(0.0, min(1.0, float(band)))
    except (TypeError, ValueError):
        return ""
    was = str(prev or "")
    if was not in SIDES:
        was = ""
    edge = tgt * frac
    if edge <= EPS:
        # NO BAND: the bare sign, and flat only at exactly zero.
        return "up" if acc > 0 else "down" if acc < 0 else ""
    if acc >= edge:
        return "up"
    if acc <= -edge:
        return "down"
    # INSIDE THE BAND. Hold what it already said; say nothing only
    # if it has not said anything yet this bar.
    return was


def body_share(open_px: float, high: float, low: float,
               close: float) -> float:
    """How much of the bar is body rather than wick, 0 to 1.

    Chris: "the direction shows but its strength dont -- is the
    move strong or just a micro pull back or whatever". A bar that
    closed near one end of its own range committed to a direction;
    a small body between two long wicks went nowhere however
    certain its direction label looks.

    AGAINST THE BAR'S OWN RANGE, so it means the same thing on a
    1-minute candle and a 3,500-tick bar. Nothing outside the bar
    enters it.

    NO RANGE, NO READING. A bar whose prints have all landed on one
    price has no shape to measure, and 0.0 there is the truth
    rather than a placeholder -- it has no body because it has
    nothing at all.
    """
    try:
        o, h = float(open_px or 0.0), float(high or 0.0)
        lo, c = float(low or 0.0), float(close or 0.0)
    except (TypeError, ValueError):
        return 0.0
    span = h - lo
    if span <= EPS:
        return 0.0
    return max(0.0, min(1.0, abs(c - o) / span))


def leg_travel(close: float, direction: str,
               prev: dict | None = None,
               tick: float = TICK) -> dict:
    """How far a direction has carried since it last changed.

    Returns {"dir", "from_px", "ticks"}. The companion to
    `body_share`: one says whether this BAR has conviction, the
    other says how far the current MOVE has run. Chris asked for
    both, as two numbers.

    SIGNED ALONG THE LEG AND FLOORED AT ZERO. A move that has
    given everything back has carried nothing; counting the
    distance it travelled the wrong way as strength is the
    opposite of the question.
    """
    prev = prev or {}
    try:
        c = float(close or 0.0)
        t = float(tick or TICK) or TICK
    except (TypeError, ValueError):
        return {"dir": "", "from_px": 0.0, "ticks": 0.0}
    d = str(direction or "")
    was = str(prev.get("dir") or "")
    try:
        frm = float(prev.get("from_px"))
    except (TypeError, ValueError):
        frm = c
    if d != was or d not in SIDES:
        frm = c
    if d == "up":
        n = max(0.0, c - frm) / t
    elif d == "down":
        n = max(0.0, frm - c) / t
    else:
        n = 0.0
    return {"dir": d, "from_px": frm, "ticks": round(n, 1)}


def turn_state(close: float, band_ticks: float = TURN_TICKS,
               prev: dict | None = None,
               open_px: float = 0.0, bar_ts: float = 0.0,
               tick: float = TICK) -> dict:
    """Which way price is going right now, off a travelling extreme.

    Returns {"dir", "ticks_off", "hi", "lo", "bar_ts"}. `ticks_off`
    is how far price has already come back off the extreme it is
    measured from -- a countdown to the flip, not a size of move.

    INTRABAR, AND IT STARTS BLANK. Asked what this should do when a
    new fused candle prints, Chris chose "Start blank each candle":
    the reference resets to the new candle's open and the row names
    no direction until price has travelled the band off it. That
    blank is the honest state -- a direction carried in from the
    previous bar is a claim about a bar that has not happened yet.

    BOTH EXTREMES ARE TRACKED WHILE IT IS BLANK, so the first
    direction comes off whichever end price actually left, rather
    than off the open it happened to start at.

    SHOWN, NEVER TRADED. The rule reads the inner candle, which is
    what the chart greys on. This answers a different question and
    sits beside it. Three attempts to make a derived reading into
    the price leg each put the panel into contradiction with the
    candle next to it, so it does not get a fourth.
    """
    prev = prev or {}
    try:
        c = float(close or 0.0)
        o = float(open_px or 0.0)
        t = float(tick or TICK) or TICK
        band_t = max(0.0, float(band_ticks or 0.0)) * t
        ts = float(bar_ts or 0.0)
    except (TypeError, ValueError):
        # EVERY KEY THE GOOD PATH RETURNS. A short dict here does
        # not fail quietly -- the payload reads it by name and
        # raises KeyError inside a route whose exceptions are
        # swallowed into `journal.error`, where nothing is looking.
        return {"dir": "", "ticks_off": 0.0, "travel": 0.0,
                "from_px": 0.0, "hi": 0.0, "lo": 0.0, "bar_ts": 0.0}

    # A NEW BAR RESTARTS THE REFERENCE BUT NOT THE DIRECTION.
    #
    # It used to blank the direction as well -- Chris had asked
    # for "Start blank each candle" -- and then, having watched
    # it: "turning and the 2 time frames goes blank before
    # deciding instead of just rolling into the direction". A row
    # that goes silent reads as broken, and the silence was
    # telling him nothing he did not already know.
    #
    # SO THE EXTREMES RESET TO THE NEW OPEN AND THE DIRECTION
    # CARRIES. It stays an intrabar reading -- the band is still
    # measured inside this candle -- and the row never goes blank
    # once it has said anything at all.
    #
    # `hi`/`lo` MISSING IS NOT ZERO. It is "nothing has been seen
    # yet", and treating it as zero would put the low at zero and
    # the row would never flip again.
    fresh = bool(float(prev.get("bar_ts") or 0.0) != ts
                 or prev.get("hi") is None or prev.get("lo") is None)
    if fresh:
        d = str(prev.get("dir") or "")
        hi = lo = (o or c)
    else:
        d = str(prev.get("dir") or "")
        try:
            hi = float(prev.get("hi"))
            lo = float(prev.get("lo"))
        except (TypeError, ValueError):
            d, hi, lo = "", c, c
    # WHERE THIS LEG STARTED. Carried through a new bar with the
    # direction, because the leg did not end just because the
    # candle did -- that is the whole point of not blanking.
    try:
        frm = float(prev.get("from_px"))
    except (TypeError, ValueError):
        frm = o or c

    if d == "up":
        if c >= hi:
            hi = c                       # the extreme travels
        elif band_t > 0.0 and (hi - c) >= band_t:
            d, lo, frm = "down", c, c    # and hands over
    elif d == "down":
        if c <= lo:
            lo = c
        elif band_t > 0.0 and (c - lo) >= band_t:
            d, hi, frm = "up", c, c
    else:
        hi, lo = max(hi, c), min(lo, c)
        if band_t > 0.0 and (c - lo) >= band_t:
            d, hi, frm = "up", c, c
        elif band_t > 0.0 and (hi - c) >= band_t:
            d, lo, frm = "down", c, c

    if d == "up":
        off = max(0.0, hi - c) / t
    elif d == "down":
        off = max(0.0, c - lo) / t
    else:
        off = 0.0
    # HOW FAR THIS LEG HAS CARRIED, in ticks from where it turned.
    # Chris: "the direction shows but its strength dont -- is the
    # move strong or just a micro pull back". `ticks_off` is the
    # countdown to the next flip; this is the size of the move
    # that is running, and they are different questions.
    # SIGNED ALONG THE LEG, NOT AN ABSOLUTE DISTANCE. `abs()` here
    # read 1 tick of progress on an UP leg that had fallen a tick
    # BELOW where it turned -- a move going the wrong way counted
    # as strength, which is the opposite of the question being
    # asked. Floored at zero: a leg that has given everything back
    # has carried nothing.
    if d == "up":
        travel = max(0.0, c - frm) / t
    elif d == "down":
        travel = max(0.0, frm - c) / t
    else:
        travel = 0.0
    return {"dir": d, "ticks_off": round(off, 1),
            "travel": round(travel, 1), "from_px": frm,
            "hi": hi, "lo": lo, "bar_ts": ts}


def pullback(body_dir: str, high: float, low: float,
             close: float) -> float:
    """How far off its extreme the candle has come, 0 to 1.

    THE UPPER WICK, AS A FRACTION OF THE WHOLE CANDLE. On an up
    body: 0.0 is the close sitting on the high and 1.0 is the close
    back at the low. Down body, the other way round.

    THE INNER BODY PICKS THE EXTREME, the outer candle supplies the
    range. A body that closed up ran to the high, so the high is
    what it can come back from -- which is what "pulling back from
    the top" means when you look at the chart.

    FLAT BODY, NO READING. A candle that closed where it opened has
    not run anywhere, so there is no extreme to have come off and
    0.0 would be a claim rather than an answer.
    """
    try:
        h, lo, c = float(high or 0.0), float(low or 0.0), float(close or 0.0)
    except (TypeError, ValueError):
        return 0.0
    span = h - lo
    if span <= EPS or body_dir not in SIDES:
        return 0.0
    if body_dir == "up":
        return max(0.0, min(1.0, (h - c) / span))
    return max(0.0, min(1.0, (c - lo) / span))


def at_edge(pos: float | None, edge: float = EDGE) -> str:
    """"top", "bottom" or "" for the middle of the range."""
    if pos is None:
        return ""
    if pos >= 1.0 - edge:
        return "top"
    if pos <= edge:
        return "bottom"
    return ""


def legs(net_ofi: float, ofi_target: float,
         prints: float, tick_target: float) -> dict:
    """How far along each leg the forming bar is.

    BOTH NUMBERS, NEVER ONE. A bar can sit at 98% on one leg and 4%
    on the other, and that is the whole reason this bar type
    exists -- `fusedbar.progress` says the same thing and this
    mirrors it so the gate panel does not have to call back into
    the builder for two divisions.
    """
    try:
        no, ot = abs(float(net_ofi or 0.0)), float(ofi_target or 0.0)
        pr, tt = float(prints or 0.0), float(tick_target or 0.0)
    except (TypeError, ValueError):
        return {"ofi_pct": 0.0, "tick_pct": 0.0, "waiting_on": "both"}
    ofi_pct = min(1.0, no / ot) if ot > 0 else 0.0
    tick_pct = min(1.0, pr / tt) if tt > 0 else 0.0
    waiting = ("" if ofi_pct >= 1.0 and tick_pct >= 1.0 else
               "the book" if tick_pct >= 1.0 else
               "prints" if ofi_pct >= 1.0 else "both")
    return {"ofi_pct": round(100.0 * ofi_pct, 1),
            "tick_pct": round(100.0 * tick_pct, 1),
            "waiting_on": waiting}


def settled(net_ofi: float, ofi_target: float,
            prints: float, tick_target: float,
            min_settle: float = MIN_SETTLE) -> tuple[bool, str]:
    """Has enough of this bar arrived to read a direction off it?

    BOTH LEGS, NOT EITHER. A bar can be 90% of the way along its
    print count with an accumulator sitting on zero -- busy and
    uncommitted -- and that is precisely the bar whose direction
    means nothing.

    Chris: "everytime a new tick ofi candle prints instead allowing
    it to bounce up and down or not sure of direction let it settle
    and then pick true direction."
    """
    try:
        no, ot = abs(float(net_ofi or 0.0)), float(ofi_target or 0.0)
        pr, tt = float(prints or 0.0), float(tick_target or 0.0)
        frac = float(min_settle or 0.0)
    except (TypeError, ValueError):
        return False, "nothing has arrived in this bar yet"
    if frac <= 0.0:
        return True, ""
    pct = int(round(100.0 * frac))
    need_o, need_t = ot * frac, tt * frac
    if ot > 0 and no < need_o:
        return False, (f"the book has moved {int(no):,} of the "
                       f"{int(need_o):,} ({pct}% of the bar) it takes "
                       "before a direction counts")
    if tt > 0 and pr < need_t:
        return False, (f"{int(pr):,} prints in -- {int(need_t):,} "
                       f"({pct}% of the bar) before a direction "
                       "counts")
    return True, ""


def two_row(ofi_dir: str, tick_dir: str) -> dict:
    """What the two chart rows add up to, in Chris's words.

    Chris: "instead of it the fused saying settling when the ofI
    is down and the inner tick id down as well that will be
    considered a sell continuation and if the OFI is down and tick
    is up that is considered a sell pullback vise versa for the
    buy".

    THE OFI NAMES THE SIDE. It is the slower of the two and the
    one he treats as the trend; the tick is what runs with it or
    against it. So the OFI being down makes this a SELL whatever
    the tick is doing, and the tick decides only whether the sell
    is a continuation or a pullback.

    A PULLBACK IS NAMED, NOT TRADED. It is the two rows
    disagreeing -- the state this rule has always refused -- and
    naming it changes nothing about that. What it changes is that
    the panel says which way the pullback is against instead of
    saying "apart", which is the same fact with the useful half
    left out.

    NO SETTLING IN HERE. Both rows are colours of candles on
    screen; there is no stretch where they have not arrived yet.
    """
    if ofi_dir not in SIDES:
        return {"side": "", "kind": "", "name": ""}
    way = "buy" if ofi_dir == "up" else "sell"
    if tick_dir not in SIDES:
        # THE OFI ALONE IS NOT A STATE. One chart with no candle
        # on it is a missing reading, and a name built on half the
        # evidence reads exactly like one built on all of it.
        return {"side": ofi_dir, "kind": "", "name": ""}
    kind = "continuation" if tick_dir == ofi_dir else "pullback"
    return {"side": ofi_dir, "kind": kind, "name": f"{way} {kind}"}


def with_the_move(side: str, bar_dir: str, state: str = "",
                  depth: float = 0.0, name: str = "tick bar") -> dict:
    """Is the side on offer WITH the move, or a trade on a bounce?

    Chris: "i just need to know that when a direction is selected
    its in the direction everything else is saying instead of
    taking trades on bounces".

    MEASURED ON THE BAR HE IS ACTUALLY IN. This has been wrong
    twice and both times for one reason: a reading slow enough
    that a retrace cannot undo it is also too slow to tell one
    entry from the next. A 15-minute candle direction flips at
    the top of every bounce; hourly swing structure called a real
    turn thirteen hours late and changed three times in four and
    a half days. Neither can discriminate between two entries in
    the same session, which is the only thing this is for.

    TWO STATES, AND THE RETRACE DEPTH BESIDE THEM.

        BOUNCE   the entry is AGAINST the direction the leg has
                 been travelling. Price has run one way and this
                 is a trade in the retrace -- his words, exactly.

        WITH     the entry is with the leg.

    A THIRD STATE WAS TRIED AND MEASURED OUT. Splitting "with"
    into at-the-extreme and retracing read well and churned: the
    verdict changed 225 times an hour with a median dwell of two
    SECONDS, against 21 times an hour and 126 seconds for the two
    states on the same tape. `at_extreme` is true only while
    price sits exactly on the high, so any tick off it toggled
    the word. The depth is still carried -- it is a number the
    panel draws beside the verdict, which is where a measurement
    that cannot hold still belongs.

    THE DIRECTION IS A TRAVELLING EXTREME, NOT A BAR'S BODY. A
    close-against-open reading flips when price crosses back
    through the open, which is what a bounce IS: the 15-minute
    candle did it, and so did the tick bar at 1.5 seconds of
    dwell. A band of travel has no open to cross, and the band
    sets the dwell directly -- 8 ticks gives about a minute, 12
    about two, 16 about three.

    `depth` IS CARRIED, NOT GATED. How far off the extreme price
    has come is the difference between a tick of give-back and
    half the move handed over, and a word cannot say which.
    """
    if side not in SIDES:
        return {"state": "", "with": None, "depth": 0.0,
                "say": "no side is being offered"}
    if bar_dir not in SIDES:
        return {"state": "", "with": None, "depth": 0.0,
                "say": f"the {name} has no direction yet"}
    try:
        d = max(0.0, float(depth or 0.0))
    except (TypeError, ValueError):
        d = 0.0
    if bar_dir != side:
        return {"state": "bounce", "with": False, "depth": d,
                "say": (f"a bounce -- the {name} is {bar_dir} and "
                        f"this is a {side} entry")}
    # THE RETRACE IS REPORTED, NOT RULED ON. It is the same
    # `tapeintent` reading the panel already draws; making it a
    # third verdict is what churned.
    back = (f", though it is back {d * 100:.0f}% of the move"
            if str(state or "") == "pullback" and d > 0 else "")
    return {"state": "with", "with": True, "depth": d,
            "say": f"with the move -- the {name} is {bar_dir}{back}"}


def _say(where: str, ofi_dir: str, tick_dir: str) -> str:
    """One sentence about the two candles, and no numbers in it.

    Chris: "it should be simple downs and ups only i dont care how
    much just what it actually reads".
    """
    if where == "settling":
        return "settling -- not enough of this bar yet"
    nm = two_row(ofi_dir, tick_dir)["name"]
    if where == "together":
        return (f"the OFI candle is {ofi_dir} and the tick candle "
                f"is {tick_dir} -- a {nm}" if nm else
                f"the OFI candle is {ofi_dir} and the tick candle "
                f"is {tick_dir} -- they agree")
    if where == "apart":
        return (f"the OFI candle is {ofi_dir} and the tick candle "
                f"is {tick_dir} -- a {nm}, so no trade: the tick "
                "is running against the OFI" if nm else
                f"the OFI candle is {ofi_dir} and the tick candle "
                f"is {tick_dir} -- they disagree, and the chart "
                "greys this bar")
    if ofi_dir not in SIDES:
        return "the OFI candle has no direction yet"
    return "the tick candle has no direction yet"


def read(ofi_dir: str = "", tick_dir: str = "",
         open_px: float = 0.0, high: float = 0.0, low: float = 0.0,
         close: float = 0.0,
         net_ofi: float = 0.0, ofi_target: float = 0.0,
         prints: float = 0.0, tick_target: float = 0.0,
         bounce_at: float = BOUNCE_AT,
         min_settle: float = MIN_SETTLE,
         bar_ts: float = 0.0,
         tradeable: bool | None = None,
         prev: dict | None = None,
         # THE BOUNCE, BEHIND ITS OWN SWITCH. Restored from
         # f175c20 at Chris's ask after he ran without it: "when
         # we kept upgrading the chart it disappeared and dont
         # work like that anymore". OFF by default, because that
         # is how the rule has traded since `7d961a9`, and a
         # restored feature that turns itself on is a rule change
         # nobody asked for.
         bounce_on: bool = False,
         # ON THE END, NOT IN THE MIDDLE. Inserting a parameter
         # above `prev` once silently turned every existing
         # caller's `tradeable` into something else; ten tests
         # caught it and nothing else would have.
         turn_ticks: float = TURN_TICKS,
         # WHETHER THE TWO LEGS ARE HELD THROUGH A BLANK.
         #
         # True is right when they ARE the fused bar's own legs: a
         # forming bar sits exactly on its open constantly and an
         # absence must not read as a reversal.
         #
         # False is right when they come from somewhere else.
         # Chris, running the rows off the OFI chart: "the OFI 2000
         # contracts can be up and the 2 charts reading will blank
         # out or still be showing down". That was this hold. The
         # OFI chart returns "flat" inside its own call-level
         # deadband -- a real third state, not a tie -- and holding
         # the PREVIOUS direction through it showed DOWN while the
         # chart he was looking at was UP. A row sourced from a
         # chart has to follow that chart, including when the chart
         # says neither.
         hold_legs: bool = True,
         # WHETHER THERE IS ANYTHING TO SETTLE.
         #
         # The settle gate holds the rule off until enough of the
         # FUSED BAR has arrived, because its two legs are
         # fractions of that bar's targets and both read noise
         # when the bar is young.
         #
         # Rows sourced from two charts have no such stretch. Each
         # is the colour of a candle already on the screen, and it
         # says something from its first print. Chris, naming the
         # four states he wants instead: "instead of it the fused
         # saying settling". So the caller turns this off on that
         # path and the state is never reported there.
         #
         # IT ALSO SILENCES THE SETTLE EXIT. A rule that cannot
         # enter the settling state must not be able to exit on
         # leaving it, or every new bar closes the trade.
         settle_on: bool = True) -> dict:
    """The whole reading of one forming fused bar.

    `where` is the headline and it is one of:

        "settling"  too little of the bar has arrived to read a
                    direction off it at all
        "together"  both legs the same way, price still at the end
                    of the move it made
        "bounce"    both legs the same way, price has come back off
                    that extreme by more than the dial
        "apart"     the book and the traded price disagree
        ""          settled, but neither leg has said anything

    ONLY "together" IS TRADEABLE, and only after it has held. The
    rest are reasons not to be in: "never trade when book and price
    are apart or nothing settled".
    """
    ofi_dir = str(ofi_dir or "")
    # PRICE IS THE INNER CANDLE. Chris, pointing at the chart:
    # "the outer shale is the body the OFI the inner candle is the
    # tick candle what this is supposed to do it tell me whats
    # actually happening between the 2" -- and then "it should be
    # simple downs and ups only i dont care how much just what it
    # actually reads".
    #
    # SO IT IS `close vs open` AND NOTHING DERIVED. Three readings
    # were tried in its place -- the body's own retrace, a rolling
    # window over the last N prints, and the run off the open --
    # and the last of them put the panel into open contradiction
    # with the candle beside it: on a bar the chart GREYED for the
    # book and price disagreeing, the panel said "together" and
    # offered a short. The chart greys on the body. So does this.
    body_dir = str(tick_dir or "")
    # NOT ASSIGNED TWICE. `tick_dir` is set from the body BELOW,
    # after the hold, and a copy here would be dead -- overwritten
    # on every path. It was, and a mutation inverting it changed
    # nothing and broke no test: dead code absorbs the check that
    # was meant to land on the live line.
    bounce_at = float(bounce_at if bounce_at is not None else BOUNCE_AT)
    prev = prev or {}
    # THE TURNING ROW, READ FROM ITS OWN MEMORY. Its state rides
    # home in `held["turn"]` and comes back in `prev`, the same way
    # every other held reading here does -- this module stays pure
    # and the caller keeps the one copy.
    try:
        turn_band = max(0.0, float(turn_ticks
                                   if turn_ticks is not None
                                   else TURN_TICKS))
    except (TypeError, ValueError):
        turn_band = TURN_TICKS
    turn = turn_state(close, turn_band, (prev or {}).get("turn"),
                      open_px=open_px, bar_ts=bar_ts)
    # THE MEMORY BELONGS TO ONE BAR. Carrying a held direction into
    # a new bar would defeat the settling it was added for -- the
    # new bar would open already pointing somewhere.
    same_bar = bool(float(prev.get("bar_ts") or 0.0)
                    == float(bar_ts or 0.0))
    ok, settle_why = settled(net_ofi, ofi_target, prints,
                             tick_target, min_settle)
    # NOTHING TO SETTLE WHEN THE ROWS ARE CHART COLOURS. Forced
    # rather than branched on below, so every reader of `settled`
    # -- the state ladder, the exit, the panel -- sees one answer
    # instead of three places each deciding again.
    if not settle_on:
        ok, settle_why = True, ""
    if same_bar and hold_legs:
        # HELD THROUGH A TIE. A candle sitting exactly on its open
        # for an instant has not turned, and an absence must never
        # read as a reversal. This is the only guard the reading
        # needs now: there is nothing else between the print and
        # the word on the screen.
        #
        # THE BODY IS HELD WHETHER OR NOT THE BAR HAS SETTLED.
        #
        # Chris: "the body (shape) keeps blinking in and out its
        # supposed to be as accurate as it is right now just a
        # constant reading never fading".
        #
        # It is drawn and it decides nothing, so the settling gate
        # -- which exists to stop a RULE reading noise -- has no
        # business over it. Behind that gate it fell back to the
        # raw close-against-open on every poll of an unsettled
        # bar, and a candle sits exactly on its open often enough
        # that the row flickered.
        body_dir = hold_dir(body_dir, str(prev.get("body_dir") or ""))
    if ok and same_bar and hold_legs:
        # HELD THROUGH A TIE, once the bar has settled. A bar that
        # ticks back to flat for an instant has not changed its
        # mind, and an absence must never read as a reversal.
        #
        # THESE TWO DECIDE, so they stay behind the gate: a
        # direction held from before the bar settled is a
        # direction read off noise.
        ofi_dir = hold_dir(ofi_dir, str(prev.get("ofi_dir") or ""))
    # PRICE FOLLOWS THE BODY EXACTLY, held the same way and from
    # the same print. They are one reading under two names: the
    # body is what the panel draws and price is what the rule
    # reads, and the day they differ the panel is lying.
    tick_dir = body_dir

    pos = position(high, low, close)
    edge = at_edge(pos)
    # THE INNER BODY PICKS THE EXTREME, the outer candle supplies
    # the range. Framed on the body rather than the book because
    # the body is the thing that bounces: "ofi remaining down but
    # tick is bouncing from bottom or top".
    agree = bool(ofi_dir in SIDES and ofi_dir == tick_dir)
    # BOUND BEFORE THE LADDER THAT READS IT, not inline in the
    # payload below. It was only in the payload, and the bounce
    # rung raised `NameError: back` the first time it ran -- in a
    # route whose exceptions are swallowed into `journal.error`
    # where nothing is looking. FIFTH time this exact shape has
    # been written here; caught by an execution test, as the
    # previous four were, and by nothing else.
    back = back_to_open(open_px, high, low, close)

    if not ok:
        where = "settling"
    elif ofi_dir not in SIDES:
        where = ""
    elif tick_dir not in SIDES:
        # NO RUN OFF THE OPEN YET -- every print on one price, or
        # the candle sitting exactly where it started. An absence,
        # not a disagreement.
        where = ""
    elif not agree:
        where = "apart"
    elif bounce_on and back > 0.0 and back >= bounce_at:
        # `back > 0.0` IS NOT REDUNDANT WITH THE DIAL. Zero per
        # cent is an offered choice and it means "any give-back at
        # all" -- the TIGHTEST setting, not off. Without this
        # guard, a dial at zero makes `back >= 0` true on every
        # bar including one that has not moved, and the rule never
        # trades again. Off is the switch; zero is a setting.
        where = "bounce"
    else:
        where = "together"

    return {
        "where": where,
        "settled": ok,
        "settle_why": settle_why,
        # THE SIDE THIS OFFERS, AND ONLY FROM "together". Every
        # other state returns no side at all rather than a side with
        # a flag beside it -- a side that exists is a side something
        # eventually trades.
        "side": ofi_dir if where == "together" else "",
        "agree": agree,
        "ofi_dir": ofi_dir,
        "tick_dir": tick_dir,
        # DRAWN, NOT TRADED. The candle's shape, beside the live
        # direction, so the two can be seen disagreeing -- which is
        # the whole case for the change.
        "body_dir": body_dir,
        # WHICH WAY IT RAN OFF THE OPEN AND HOW FAR, carried for
        # anyone reading the payload. Nothing decides on it and
        # the panel no longer draws it: "i dont care how much just
        # what it actually reads".
        # WHICH WAY PRICE IS GOING RIGHT NOW, off an extreme that
        # travels with it, and how far back off that extreme it has
        # already come. Drawn beside the inner candle, never read
        # by the rule: `decides` is False and a test asserts it.
        "turning": {
            "dir": turn["dir"],
            "ticks_off": turn["ticks_off"],
            # HOW FAR THIS LEG HAS CARRIED. `ticks_off` counts
            # down to the next flip; this counts up from the last
            # one. A row showing only the first says a turn is
            # near without ever saying whether what it would be
            # turning out of was worth anything.
            "travel": turn["travel"],
            "band": float(turn_band),
            "decides": False,
        },
        "run_dir": run_from_open(open_px, high, low)[0],
        "run_pts": round(run_from_open(open_px, high, low)[1], 2),
        # WHERE PRICE SITS IN ITS OWN RANGE, and how much of the
        # bar's move it has given back. Two different questions and
        # the panel draws both: the first is "top or bottom of the
        # candle", the second is "is this still pushing".
        "pos": pos,
        "at": edge,
        # WHAT THE CHART ITSELF SHOWS about this bar. `grayed` is
        # the wash the renderer puts over a bar whose book and
        # price disagree, carried here so the panel and the candle
        # cannot say different things about the same bar.
        "grayed": (None if tradeable is None else not bool(tradeable)),
        "open": _num(open_px),
        "high": _num(high),
        "low": _num(low),
        "close": _num(close),
        "net_ofi": int(_num(net_ofi)),
        "back": round(back, 3),
        "bounce_at": float(bounce_at or 0.0),
        # WHETHER THE RUNG IS LIVE AT ALL. Carried so the panel
        # can say "bounce off" rather than drawing a percentage
        # that decides nothing -- which is what that dial has
        # been doing since `7d961a9`.
        "bounce_on": bool(bounce_on),
        "legs": legs(net_ofi, ofi_target, prints, tick_target),
        # THE FOUR STATES, NAMED. Chris reads the pair as a buy or
        # a sell off the OFI, continuing or pulling back by the
        # tick. Carried whole rather than as a string so the panel
        # can colour the side and the rule can read the kind
        # without parsing a sentence.
        "two_row": two_row(ofi_dir, tick_dir),
        "settle_on": bool(settle_on),
        "say": _say(where, ofi_dir, tick_dir),
        # WHAT THE NEXT READING NEEDS BACK. A field dropped from
        # here does not error -- it silently resets that part of the
        # reading on every poll, which is how a hold that never
        # elapsed and a direction that chattered both got shipped.
        "held": {"ofi_dir": ofi_dir, "tick_dir": tick_dir,
                 "body_dir": body_dir,
                 # THE TURNING ROW'S TRAVELLING EXTREME. Dropped
                 # from here it does not error -- it silently
                 # resets the reference on every poll, which is a
                 # row that can never flip and looks exactly like
                 # the bug this replaced.
                 "turn": turn,
                 "bar_ts": float(bar_ts or 0.0)},
        "decides": True,
    }


def entry_side(where: str, side: str,
               held_s: float | None = None,
               min_hold_s: float = DWELL_S,
               tf_dir: str = "", tf_on: bool = False,
               tf_name: str = "5m",
               tf2_dir: str = "", tf2_on: bool = False,
               tf2_name: str = "15m",
               # THE OTHER TWO OF THE FOUR. Chris: "all 4 must
               # agree on the auto trader before any trade is
               # taken 15 minute, turning, inner tick, outer OFI".
               #
               # The inner tick and the outer OFI are already the
               # whole of `where == "together"`. These are the two
               # that were being drawn and not counted.
               #
               # THE 15-MINUTE IS ITS OWN VOTER, not one of the
               # two dials. He named it as part of the rule, so it
               # has to hold whatever those dials are set to --
               # they are extra filters on top and stay exactly as
               # they were. A dial also set to 15m asks the same
               # question twice and gets the same answer.
               turn_dir: str = "", turn_on: bool = False,
               tf15_dir: str = "",
               tf15_on: bool = False) -> tuple[str, str]:
    """The side this bar is offering, and why not.

    Chris: "the auto trader will then trade the direction that is
    set for example: ( book down or up, price down or up and says
    moving together) ... never trade when book and price are apart
    or nothing settled".

    SO ONLY "together" OPENS ANYTHING. A bounce does not -- it is
    what closes a trade, and entering on one would be entering
    against the retrace that just stopped the last one.

    THE HOLD IS ON THE AGREEMENT ITSELF. "after the moving together
    holds for 5 seconds then reenter the trade" -- it is the
    together STATE that has to stand, not either leg on its own, so
    a bar that flickers in and out of agreement never accumulates
    five seconds of it.
    """
    if where == "settling":
        return "", "the bar has not settled -- no direction yet"
    if where == "apart":
        return "", "the book and price are apart"
    # A BOUNCE DOES NOT OPEN ANYTHING. Entering on one is entering
    # against the retrace that just stopped the last trade. This
    # state only exists while the bounce switch is on.
    if where == "bounce":
        return "", "price is bouncing off this bar's extreme"
    if where != "together" or side not in SIDES:
        return "", "nothing settled -- neither leg has committed"
    if held_s is not None and min_hold_s > 0 and held_s < min_hold_s:
        return "", (f"they have been moving {side} together for "
                    f"{held_s:.0f}s -- it has to hold "
                    f"{min_hold_s:.0f}s")
    # THE TIMEFRAME, AS A FILTER AND ONLY A FILTER. Chris: "use it
    # as a trade filter to only make a trade if the 5 minute agrees
    # with the book and price".
    #
    # CHECKED AFTER THE HOLD, not folded into it. The five seconds
    # is on the book-and-price agreement, which is what he asked
    # for by name; the timeframe is consulted at the moment of
    # entry. Folding it in would mean a timeframe that turned
    # green five seconds ago restarts a clock that has been
    # running for a minute.
    #
    # ON MEANS ON. A filter switched on with nothing to say must
    # block, or switching it on does nothing until the candle
    # happens to have a body -- which is the gate-3 fault again.
    # TWO OF THEM, EACH ITS OWN GATE. Chris: "lets add another
    # timeframe on the side of that one", same rule. They are
    # checked in order so the panel blames the one that actually
    # refused rather than "a timeframe".
    for d, on, nm in ((tf_dir, tf_on, tf_name),
                      (tf2_dir, tf2_on, tf2_name)):
        if not on:
            continue
        if d not in SIDES:
            return "", f"the {nm} candle has no direction yet"
        if d != side:
            return "", (f"the {nm} candle is {d} against a "
                        f"{side} entry")
    # THE 15-MINUTE AND THE TURNING, THE OTHER HALF OF THE FOUR.
    #
    # BLANK BLOCKS, and that is a choice Chris made when asked:
    # the turning row starts blank at each new candle, and
    # treating that as "no objection" would make a four-way rule a
    # three-way one for the first part of every bar. Same rule the
    # two dials above already use.
    #
    # CHECKED LAST so the reason names what actually refused. A
    # rule that blames the wrong leg is worse than one that says
    # nothing, because it sends you to tune a control that was
    # never in the way.
    if tf15_on:
        if tf15_dir not in SIDES:
            return "", "the 15m candle has no direction yet"
        if tf15_dir != side:
            return "", (f"the 15m candle is {tf15_dir} against a "
                        f"{side} entry")
    if turn_on:
        if turn_dir not in SIDES:
            return "", "the turning row has no direction yet"
        if turn_dir != side:
            return "", (f"price is turning {turn_dir} against a "
                        f"{side} entry")
    return side, ""


def exit_reason(trade_side: str, where: str,
                tick_dir: str = "", tf_dir: str = "",
                tf_on: bool = False, tf_name: str = "5m",
                tf2_dir: str = "", tf2_on: bool = False,
                tf2_name: str = "15m",
                # THE THREE THAT CAME BACK, each behind its own
                # switch and ALL ON THE END of the signature. Every
                # caller passes the nine above positionally, and
                # slotting one in among them re-reads a timeframe
                # name as a direction -- which has happened here
                # once already and cost ten tests to find.
                bar_ts: float = 0.0, open_bar_ts: float = 0.0,
                bar_exit: bool = False,
                settle_exit: bool = False) -> str:
    """Why this trade should end now, or "" to hold it.

    ONE THING CLOSES IT HERE, and the take profit closes the other
    kind. Chris: "the only exit is TP or when book and price
    disagree ... thats the only exit strategy".

    WHAT WAS REMOVED, AND DELIBERATELY. A bounce closed trades for
    one revision and no longer does: the pullback is a reading he
    wants to SEE, and taking him out on it was cutting winners
    that the take profit was already sized to collect. The bar
    closing closed trades too, and does not: a position now rides
    across bar boundaries, through the settling stretch on the far
    side, because a bar ending is bookkeeping and not a change in
    the market.

    THAT LEAVES NO CLOCK AND NO BAR ON THIS TRADE AT ALL. The only
    things that end it are the take profit, the two legs coming
    apart, a stop if one is set, and the journal's own rule that
    closes a position when the strategy actively offers the
    opposite side.

    SETTLING IS NOT AN EXIT EITHER. A new bar has no direction for
    a while by construction; reading that absence as a reason to
    be out would close every trade at every bar boundary, which is
    the bar-close exit wearing a different name.
    """
    if trade_side not in SIDES:
        return ""
    # THE BAR CLOSING, FIRST. Both this and a direction change can
    # be true on the same poll and only one of them is the reason
    # the trade ended; the clock-like one is read first so the log
    # says the bar ended rather than blaming the legs.
    #
    # A MISSING STAMP IS NOT A CLOSED BAR. Zero means "we do not
    # know which bar this opened in", and closing every such
    # position at the first boundary is acting on missing data --
    # the same guard `stackwin.expired` carries, for the same
    # reason.
    if (bar_exit and open_bar_ts and bar_ts
            and float(bar_ts) != float(open_bar_ts)):
        return "the fused bar this trade opened in has closed"
    # THE BOUNCE. This state only exists while the bounce switch
    # is on, so no second flag is read here -- one switch, one
    # place, or the panel and the rule drift.
    if where == "bounce":
        return "price is bouncing off this bar's extreme"
    if where == "apart":
        return "the book and price have come apart"
    # THE BAR NO LONGER SETTLED. In practice this fires at each
    # new bar, because a fresh bar is unsettled by construction --
    # which makes it very close to the bar-close exit above, and
    # the two are separate switches so that is a choice rather
    # than a surprise.
    if settle_exit and where == "settling":
        return "the bar is no longer settled"
    # PRICE AGAINST THE TIMEFRAME. Chris: "exit a trade when price
    # disagrees with the 5 minute".
    #
    # PRICE, NOT THE BOOK, and that asymmetry is his: the entry
    # wants all three pointing one way, the exit watches the body
    # against the timeframe. The book coming apart from price is
    # already the line above.
    #
    # FLAT IS NOT A DISAGREEMENT. A timeframe candle sits exactly
    # on its open constantly, and reading that as a reversal would
    # close trades on nothing -- the mistake this engine has made
    # three times.
    if tick_dir in SIDES:
        for d, on, nm in ((tf_dir, tf_on, tf_name),
                          (tf2_dir, tf2_on, tf2_name)):
            if on and d in SIDES and d != tick_dir:
                return (f"price is {tick_dir} against the {nm} "
                        f"candle, which is {d}")
    return ""


def state(ofi_dir: str = "", tick_dir: str = "",
          open_px: float = 0.0, high: float = 0.0, low: float = 0.0,
          close: float = 0.0,
          net_ofi: float = 0.0, ofi_target: float = 0.0,
          prints: float = 0.0, tick_target: float = 0.0,
          bounce_at: float = BOUNCE_AT,
          min_settle: float = MIN_SETTLE,
          bar_ts: float = 0.0,
          tf_dir: str = "", tf_on: bool = False, tf_name: str = "5m",
          tf_left_s: float | None = None,
          tf2_dir: str = "", tf2_on: bool = False,
          tf2_name: str = "15m",
          tradeable: bool | None = None,
          held_s: float | None = None,
          min_hold_s: float = DWELL_S,
          prev: dict | None = None,
          turn_ticks: float = TURN_TICKS,
          bounce_on: bool = False,
          # WHETHER EACH FILTER IS A TICK BAR RATHER THAN A CLOCK
          # CANDLE. Passed, not sniffed off the label: the panel
          # draws "closes in 2:14" for one and "412 prints to go"
          # for the other, and deciding that by looking at the last
          # character of a name is a rule nobody can see. ON THE
          # END, like everything else added to this signature.
          tf_ticks: bool = False, tf2_ticks: bool = False,
          # STRENGTH, BESIDE EACH DIRECTION. Chris: "the direction
          # shows but its strength dont is the move strong or just
          # a micro pull back or whatever" -- and, asked what it
          # should measure, "Both, as two numbers". Computed by the
          # caller from the live bar and passed in, because this
          # module never fetches anything. ON THE END.
          tf_body: float = 0.0, tf_travel: float = 0.0,
          tf2_body: float = 0.0, tf2_travel: float = 0.0,
          hold_legs: bool = True,
          # THE FOURTH VOTER, AND THE SETTLE SWITCH. Chris: "all 4
          # must agree on the auto trader before any trade is
          # taken 15 minute, turning, inner tick, outer OFI". ON
          # THE END, like everything else added here.
          turn_on: bool = False,
          tf15_dir: str = "", tf15_on: bool = False,
          settle_on: bool = True,
          # THE BOUNCE CHECK, AND IT DECIDES NOTHING YET. ON THE
          # END, like everything else added to this signature.
          htf_dir: str = "", htf_name: str = "tick bar",
          htf_state: str = "", htf_depth: float = 0.0) -> dict:
    """The reading and the rule's verdict on it, from one place.

    ONE READING, NOT TWO. The panel is handed what the rule decided
    rather than the inputs to decide it again. A screen that
    recomputes a direction is a screen that eventually disagrees
    with the rule beside it, and that has happened here with the
    5-minute cell and with the OFI bar already.
    """
    # THE FILTERS ARE HELD THROUGH A TIE, like every other
    # direction in this engine.
    #
    # They were the only readings without a hold. A live candle
    # sits exactly on its open constantly -- `_candle_now` returns
    # "flat" for it -- and `entry_side` reads anything that is not
    # a side as a refusal, so the filter blanked and blocked the
    # entry every time price touched the open, and again at every
    # new candle. Chris: "the 2 time frames goes blank before
    # deciding instead of just rolling into the direction".
    #
    # `hold_dir` ONLY FILLS A BLANK. The moment the candle has a
    # body of its own it takes over, so this bridges the gap
    # rather than carrying a dead candle's opinion forward.
    _p = prev or {}
    tf_dir = hold_dir(str(tf_dir or ""), str(_p.get("tf_dir") or ""))
    tf2_dir = hold_dir(str(tf2_dir or ""), str(_p.get("tf2_dir") or ""))
    out = read(ofi_dir=ofi_dir, tick_dir=tick_dir, open_px=open_px,
               high=high, low=low, close=close, net_ofi=net_ofi,
               ofi_target=ofi_target, prints=prints,
               tick_target=tick_target, bounce_at=bounce_at,
               min_settle=min_settle, bar_ts=bar_ts,
               tradeable=tradeable, prev=prev,
               turn_ticks=turn_ticks, bounce_on=bounce_on,
               hold_legs=hold_legs, settle_on=settle_on)
    # THE TURNING ROW'S OWN DIRECTION, taken from the reading that
    # just produced it rather than recomputed. The panel draws
    # this number; the rule now votes on it; they must be one
    # value or the row will say UP beside a refusal that blames
    # the turning.
    _turn_dir = str((out.get("turning") or {}).get("dir") or "")
    tf15_dir = hold_dir(str(tf15_dir or ""),
                        str(_p.get("tf15_dir") or ""))
    # THE HOURLY, HELD THROUGH A BLANK like every other filter
    # here. A live candle sits exactly on its open constantly, and
    # a bounce check that blanks there would call a real entry
    # unverified at random.
    htf_dir = hold_dir(str(htf_dir or ""),
                       str(_p.get("htf_dir") or ""))
    side, why = entry_side(out["where"], out["side"],
                           held_s=held_s, min_hold_s=min_hold_s,
                           tf_dir=tf_dir, tf_on=tf_on,
                           tf_name=tf_name, tf2_dir=tf2_dir,
                           tf2_on=tf2_on, tf2_name=tf2_name,
                           turn_dir=_turn_dir, turn_on=turn_on,
                           tf15_dir=tf15_dir, tf15_on=tf15_on)
    ready = not (held_s is not None and min_hold_s > 0
                 and held_s < min_hold_s)
    # WITH THE MOVE, OR A BOUNCE AGAINST IT.
    #
    # Read against the side the two rows are OFFERING rather than
    # against the entry, so the row says something continuously
    # instead of only in the instant a trade opens -- the whole
    # point is to see it coming.
    _bounce = with_the_move(out["side"], htf_dir, htf_state,
                            htf_depth, htf_name)
    # WOULD THIS ENTRY HAVE BEEN REFUSED? Only a real entry
    # counts: a side the hold has not passed yet is not a trade
    # that was taken, and counting it would inflate the tally with
    # trades that never happened.
    # ONLY A TRUE BOUNCE COUNTS AS ONE. "Retracing" is with the
    # move and must not be tallied against it, or the number that
    # decides whether to switch this on is counting the wrong
    # thing -- which is how the last two versions looked useful.
    _blocked = bool(side and htf_dir in SIDES and htf_dir != side)
    # COUNTED ONCE PER ENTRY, NOT ONCE PER POLL.
    #
    # An entry stands for many consecutive readings; incrementing
    # on each would report hundreds where there were three, and a
    # tally that is wrong by two orders of magnitude is worse than
    # no tally -- it would be used to decide whether to switch
    # this on.
    _el = str(_p.get("entry_last") or "")
    _en = int(_p.get("entries_n") or 0)
    _bn = int(_p.get("bounce_n") or 0)
    if side and side != _el:
        _en += 1
        if _blocked:
            _bn += 1
    return {**out,
            # THE FILTERS' HELD DIRECTIONS RIDE HOME TOO. Dropped
            # from here they do not error -- the hold silently
            # resets on every poll and the rows blank again,
            # exactly the bug this fixes, with nothing to show for
            # it but a filter that refuses entries at random.
            "held": {**(out.get("held") or {}),
                     "tf_dir": tf_dir, "tf2_dir": tf2_dir,
                     # THE 15-MINUTE RIDES HOME TOO. Without it
                     # the hold resets on every poll and the
                     # fourth voter blanks at every touch of the
                     # candle's open -- which blocks the trade,
                     # silently, for the one reason the panel
                     # would not be showing.
                     "tf15_dir": tf15_dir,
                     # THE HOURLY AND THE TALLY. Dropped from here
                     # the hold resets every poll and the counters
                     # restart at zero on every reading, which
                     # would read as "it has never refused one".
                     "htf_dir": htf_dir,
                     "entry_last": (side or ""),
                     "entries_n": _en, "bounce_n": _bn},
            "entry": side,
            "why": why,
            "held_s": (None if held_s is None else float(held_s)),
            "min_hold_s": float(min_hold_s or 0.0),
            "ready": ready,
            # THE TIMEFRAME ROW, for the panel. Carried whether or
            # not it is on, so the screen can say "off" rather than
            # going silent -- a filter that is invisible when
            # switched off reads as one that is not there.
            "tf": {"dir": str(tf_dir or ""), "on": bool(tf_on),
                   "name": str(tf_name or ""),
                   "ticks": bool(tf_ticks),
                   # IS THE MOVE STRONG, OR A MICRO PULLBACK. Two
                   # numbers because they answer two questions:
                   # how much of THIS BAR is body, and how far the
                   # MOVE has carried since it turned.
                   "body": round(float(tf_body or 0.0), 3),
                   "travel": round(float(tf_travel or 0.0), 1),
                   "agrees": bool(tf_dir in SIDES
                                  and tf_dir == out["side"]),
                   # HOW LONG THIS CANDLE HAS LEFT. Chris: "a
                   # candle countdown that way we aren't making
                   # trades in the middle of nowhere" -- asked
                   # what it should DO, he said "Just show it".
                   # So it is drawn and nothing is gated on it:
                   # `decides` on this field would be a lie the
                   # next revision gets built on.
                   "left_s": (None if tf_left_s is None
                              else max(0.0, float(tf_left_s))),
                   "decides": bool(tf_on)},
            "tf2": {"dir": str(tf2_dir or ""), "on": bool(tf2_on),
                    "name": str(tf2_name or ""),
                    "ticks": bool(tf2_ticks),
                    "body": round(float(tf2_body or 0.0), 3),
                    "travel": round(float(tf2_travel or 0.0), 1),
                    "agrees": bool(tf2_dir in SIDES
                                   and tf2_dir == out["side"]),
                    # ONE COUNTDOWN, ON THE FIRST TIMEFRAME. His
                    # choice: two clocks on one panel is two
                    # numbers to read and neither gates anything.
                    "left_s": None,
                    "decides": bool(tf2_on)},
            # THE TURNING ROW NOW DECIDES, when it is switched on.
            # `read` cannot know that -- it has no switch -- so
            # the flag is set here, where the vote is actually
            # cast. A row drawn as "shown only" while it blocks
            # entries is the worst version of this panel.
            "turning": {**(out.get("turning") or {}),
                        "decides": bool(turn_on)},
            # THE FOUR, AND WHICH OF THEM AGREE.
            #
            # Chris: "all 4 must agree on the auto trader before
            # any trade is taken 15 minute, turning, inner tick,
            # outer OFI". Drawn as four rows against one side so
            # that "no trade" is never a bare refusal -- you can
            # see which one is the odd one out and whether it is
            # blank or actually opposed, which are different
            # problems with different fixes.
            #
            # NAMED OFF THE OFI. It is the side the rule would
            # take; the other three either back it or do not.
            "four": {
                "want": str(out["ofi_dir"] or ""),
                "name": (out.get("two_row") or {}).get("name") or "",
                "rows": [
                    {"name": "outer OFI",
                     "dir": str(out["ofi_dir"] or ""),
                     "on": True},
                    {"name": "inner tick",
                     "dir": str(out["tick_dir"] or ""),
                     "on": True},
                    {"name": "15m", "dir": str(tf15_dir or ""),
                     "on": bool(tf15_on)},
                    {"name": "turning", "dir": str(_turn_dir or ""),
                     "on": bool(turn_on)},
                ],
                "agreed": sum(
                    1 for d in (out["ofi_dir"], out["tick_dir"],
                                tf15_dir, _turn_dir)
                    if d in SIDES and d == out["ofi_dir"]),
                "of": 4,
                # ALL FOUR ARE ACTUALLY REQUIRED, or this is a
                # weaker rule wearing the same words. Off means
                # the panel must stop claiming four.
                "all_on": bool(tf15_on and turn_on)},
            # WITH THE MOVE, OR A BOUNCE. Chris: "i just need to
            # know that when a direction is selected its in the
            # direction everything else is saying instead of
            # taking trades on bounces".
            #
            # `decides` IS FALSE AND A TEST ASSERTS IT. His
            # choice: mark it first, count what it would have
            # refused, and decide from live trades.
            "htf": {"dir": str(htf_dir or ""),
                    "name": str(htf_name or "1h"),
                    "state": _bounce["state"],
                    "with": _bounce["with"],
                    "depth": _bounce["depth"],
                    "say": _bounce["say"],
                    # THE ENTRY ON THE TABLE RIGHT NOW, not the
                    # side being offered. Those differ for the
                    # whole length of the hold.
                    "would_block": _blocked,
                    "entries": _en, "bounces": _bn,
                    "decides": False},
            "bar_ts": float(bar_ts or 0.0)}

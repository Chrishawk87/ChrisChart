"""A time candle laid over a count chart, and read against it.

Chris: "what if we took a timeframe chart and hyper imposed the
chart on the tick chart ... lets say a new 15 minute or whatever
timeframe i choose closes and opens a new time frame candle it
will automatically line up with the tick candle and the same will
happen when a new tick candle opens it will auto align with the
time candle then the reader can read them together whats
happening when they are not the same itll say not the same but
when they are itll say both up or both down thats all".

THE TWO ARE PITTED AGAINST EACH OTHER, CONTINUOUSLY.

Chris: "what its supposed to do is look at the timeframe and the
5000x2000 or whichever one i choose and pit them against each
other continuously ... when a new 15 opens it recalculate the
same way it will do if a new 5000x2000 opens continuously reading
what both are doing".

    REAL UP / REAL DOWN      the bar is going one way and the time
                             candle is going the same way.
    TRUE PULLBACK            the bar is coming back off its
                             extreme, and the way it is coming
                             back is the way the time candle
                             points -- so the leg behind it was
                             the retrace.
    PULLING BACK IN TREND    they agree on the move, and the bar
                             is against it this second.
    NOT THE SAME             they point opposite ways.

THE BAR'S STATE IS THE READER'S OWN, not a second opinion. What
goes into the left of the table is the state the sentence directly
above this verdict is already showing, so the two cannot describe
different candles. Every reading on this panel that worked out its
own direction has ended up contradicting the one beside it.

NOTHING WHEN EITHER HAS NOTHING TO SAY. A bucket one print old has
its close ON its open, and a bar going nowhere is going nowhere.
The cell shows a dash, like every other reader on that line.

IT IS BUILT FROM THE CHART'S OWN ROWS, not from the candle store.

That is the whole of "it will automatically line up". A time
candle assembled out of the bars already on the screen cannot
begin or end anywhere except on one of their edges, so the
alignment is not computed, maintained or checked -- there is no
arrangement in which it can drift. Reading the 15-minute candle
out of the store instead would be a second measurement of the
same market, and this file has watched three of those end up
saying something the chart underneath them did not.

THE PRICE OPENS AND CLOSES THE TIME CANDLE, not the book.

A fused bar is coloured by its OFI accumulator, and deliberately:
green there means the book committed up. But a 15-minute candle
is a PRICE candle everywhere it has ever been drawn, and one
coloured by anything else would be read wrong by everyone who
has ever looked at one -- including by Chris, who is comparing it
against the chart he already trades. So it is close against open,
and nothing else enters it.

THE OLDEST BUCKET IS A LIE AND IS MARKED AS ONE. The chart holds
a few hundred bars, so whatever period the first of them falls
in, most of it happened before the window. It is returned with
`partial` set so the renderer can draw it faintly and the reading
can ignore it.

AND IT DECIDES NOTHING. Asked whether this should gate, Chris
said watch only. Nothing here is read by the rule.
"""

from __future__ import annotations

import time as _time

# The periods the selector offers, in seconds. These are the
# timeframes the rest of the engine already speaks in -- see
# `journal.TF_SECONDS` -- so a reading taken here and a row
# elsewhere mean the same thing by "15m".
PERIODS: tuple[int, ...] = (60, 300, 900)

LABELS: dict[int, str] = {60: "1m", 300: "5m", 900: "15m"}

REAL_UP = "real_up"
REAL_DOWN = "real_down"
TRUE_PULLBACK = "true_pullback"
IN_TREND = "in_trend"
APART = "apart"

WORDS: dict[str, str] = {
    REAL_UP: "REAL UP",
    REAL_DOWN: "REAL DOWN",
    TRUE_PULLBACK: "TRUE PULLBACK",
    IN_TREND: "PULLING BACK IN TREND",
    APART: "NOT THE SAME",
}

# THE WHOLE RULE, AS A TABLE.
#
# Chris: "lets say the 5000x2000 says sell pulling back and the
# actual timeframe is green and going up thats a true pullback if
# the 5000x2000 or whichever i select says going down or up and
# the 15 minute candle is doing the same thats a real down".
#
# The left key is the candle reader's own state -- the words
# already on the screen above this one -- and the right key is
# which way the time candle is pointing. Written out rather than
# derived, because every attempt in this file to compute a verdict
# from two directions has needed a special case within a day, and
# a table is the one shape where the special case IS the entry.
#
#   bar went down and is still going      + time down  -> REAL DOWN
#   bar went down and is coming back up   + time up    -> TRUE PULLBACK
#       the down leg was the retrace, and it is resolving the way
#       the timeframe is pointing.
#   bar went down and is coming back up   + time down  -> PULLING BACK
#       IN TREND: they agree on the move, the bar is against it
#       this second.
#   bar went down and is still going      + time up    -> NOT THE SAME
#
# and the mirror of each.
VERDICTS: dict[tuple[str, str], str] = {
    ("down", "down"): REAL_DOWN,
    ("up", "up"): REAL_UP,
    ("down", "up"): APART,
    ("up", "down"): APART,
    ("down_pullback", "up"): TRUE_PULLBACK,
    ("up_pullback", "down"): TRUE_PULLBACK,
    ("down_pullback", "down"): IN_TREND,
    ("up_pullback", "up"): IN_TREND,
}

def label(period_s: int | float) -> str:
    """What to call a period on screen."""
    p = int(period_s or 0)
    if p in LABELS:
        return LABELS[p]
    if p and p % 3600 == 0:
        return f"{p // 3600}h"
    if p and p % 60 == 0:
        return f"{p // 60}m"
    return f"{p}s" if p else ""


def _n(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _live_row(rows: list | None) -> dict | None:
    """The forming bar out of a list, or nothing."""
    rs = [r for r in (rows or ()) if isinstance(r, dict)]
    if not rs or not _live(rs[-1]):
        return None
    return rs[-1]


def _live(row) -> bool:
    """A row still forming carries no close reason."""
    return not str((row or {}).get("close_reason") or "")


def way(o: float, c: float) -> str:
    """Up, down, or nothing. Price only."""
    if o <= 0 or c <= 0 or o == c:
        return ""
    return "up" if c > o else "down"


def buckets(rows: list | None, period_s: int | float) -> list[dict]:
    """The time candles the rows on the chart add up to.

    Each carries the span of chart bars it covers, so the renderer
    can draw it across exactly those and nowhere else. `i0`/`i1`
    are indices into the list that was passed in -- the same list
    the chart draws -- which is what keeps the two in step without
    a timestamp lookup on either side.
    """
    p = int(period_s or 0)
    rs = [r for r in (rows or ()) if isinstance(r, dict)]
    if p <= 0 or not rs:
        return []

    out: list[dict] = []
    cur: dict | None = None
    for i, r in enumerate(rs):
        o, h, lo, c = (_n(r.get("o")), _n(r.get("h")),
                       _n(r.get("l")), _n(r.get("c")))
        if o <= 0 or c <= 0:
            continue
        # THE BAR'S OWN START DECIDES ITS BUCKET. A bar that spans
        # a boundary belongs to the period it opened in: moving it
        # to the one it closed in would make the time candle open
        # at a price that printed before it.
        b = int(_n(r.get("ts")) // p)
        if cur is None or b != cur["bucket"]:
            if cur is not None:
                out.append(cur)
            cur = {"bucket": b, "i0": i, "i1": i, "o": o, "h": h,
                   "l": lo, "c": c, "ts": float(b * p), "bars": 1,
                   "live": _live(r)}
            continue
        cur["i1"] = i
        cur["h"] = max(cur["h"], h) if h > 0 else cur["h"]
        cur["l"] = min(cur["l"], lo) if lo > 0 else cur["l"]
        cur["c"] = c
        cur["bars"] += 1
        cur["live"] = _live(r)
    if cur is not None:
        out.append(cur)

    for n, bk in enumerate(out):
        bk["dir"] = way(bk["o"], bk["c"])
        # THE FIRST ONE STARTED BEFORE THE WINDOW unless the chart
        # happens to begin exactly on a boundary, which it almost
        # never does.
        bk["partial"] = (n == 0 and _n(rs[0].get("ts")) > bk["ts"])
    return out


def live_dir(rows: list | None, period_s: int | float) -> str:
    """Which way the time candle in progress is pointing.

    ONE TIME CANDLE, READ ONCE. There is a single 15-minute candle
    on the market, so when several count series are being pitted
    against it they must all be pitted against the SAME reading of
    it -- four rows disagreeing about what the 15-minute is doing
    would be indefensible on screen, and it is the kind of thing
    this panel has shipped before.

    So this takes the rows of ONE series -- the finest one built,
    whose bars subdivide the period most finely and therefore
    reconstruct its open most faithfully -- and every verdict uses
    what it returns.
    """
    bks = buckets(rows, period_s)
    return str(bks[-1]["dir"]) if bks else ""


def _state_of(last_row: dict, state: str) -> str:
    """The bar's state: the reader's where given, else its price.

    A caller that passed NOTHING has not read the bar. A caller
    that passed `nowhere` HAS read it and the answer was that the
    bar is doing nothing -- falling back to close-against-open
    there would manufacture a REAL UP out of a bar the sentence
    beside it calls GOING NOWHERE.
    """
    st = str(state or "")
    if not st:
        return way(_n(last_row.get("o")), _n(last_row.get("c")))
    if st not in ("up", "down", "up_pullback", "down_pullback"):
        return ""
    return st


# The tick on ES. Distances are read in ticks because that is
# what he sizes and stops in -- points would need converting in
# his head every time he looked at the line.
TICK = 0.25


def steps(minutes: list | None, period_s: int | float,
          read=None) -> list[dict]:
    """The states the block has moved THROUGH, in order.

    Chris, asked what "step by step" meant: the sequence of states
    within the candle -- "GOING UP, UP PULLING BACK, GOING UP" --
    so the swings the candle has already made are visible rather
    than only where it ended up.

    IT IS THE RUNNING CANDLE, NOT EACH MINUTE ON ITS OWN. The open
    is the block's open and never moves; the high, the low and the
    close accumulate. So every step is the same question the
    headline asks -- what is this candle doing -- asked at an
    earlier moment. Reading each minute standalone would answer a
    different question at every step and the trail would not join
    up.

    CONSECUTIVE REPEATS COLLAPSE. A candle that reads GOING UP for
    eleven minutes is one step, not eleven; the trail is the
    turns, and leaving the repeats in buries them.

    `read` IS INJECTED so this file does not import the reader and
    the reader does not import this one. In the engine it is
    always `fusedsay.read`; there is no second vocabulary.
    """
    ms = [m for m in (minutes or ()) if isinstance(m, dict)]
    if not ms or read is None:
        return []
    o = h = lo = c = 0.0
    out: list[dict] = []
    for m in ms:
        mo, mh, ml, mc = (_n(m.get("o")), _n(m.get("h")),
                          _n(m.get("l")), _n(m.get("c")))
        if mo <= 0 or mc <= 0:
            continue
        if o <= 0:
            o, h, lo = mo, mh or mo, ml or mo
        h = max(h, mh or mc)
        lo = min(lo, ml or mc) if lo > 0 else (ml or mc)
        c = mc
        r = read([{"ts": _n(m.get("ts")), "o": o, "h": h, "l": lo,
                   "c": c, "close_reason": ""}]) or {}
        st = str(r.get("state") or "")
        if not st:
            continue
        if out and out[-1]["state"] == st:
            # SAME STATE, LONGER. The step records when it began
            # and how long it has held, not a new entry.
            out[-1]["until"] = _n(m.get("ts"))
            out[-1]["bars"] += 1
            continue
        out.append({"state": st, "word": str(r.get("word") or ""),
                    "way": str(r.get("way") or ""),
                    "ts": _n(m.get("ts")), "until": _n(m.get("ts")),
                    "bars": 1})
    return out


def anchored(win: dict | None, tick: float = TICK,
             now: float | None = None) -> dict:
    """Where price is against the block's own opening price.

    Chris: "anchor it to the exact opening price of every new
    15-minute candle (at :00, :15, :30, and :45), you turn each
    15-minute block into a self-contained trading window ... just
    show me the distance -- I'll call the setup".

    SO IT CALLS NOTHING. There is no trigger here and no verdict:
    where price is now against the open, and the furthest it has
    been each way since the open. He reads the setup off those
    three numbers; inventing a fourth that says "take it" is the
    thing he asked for the opposite of.

    IT RESETS BY ITSELF. The window it reads IS the block -- a new
    one opens at :00, :15, :30 and :45 and these numbers are taken
    from whichever is current, so there is nothing to reset and no
    boundary for a reset to be missed at.
    """
    w = win or {}
    o = float(w.get("o") or 0.0)
    c = float(w.get("c") or 0.0)
    h = float(w.get("h") or 0.0)
    lo = float(w.get("l") or 0.0)
    t = float(tick) or TICK
    if o <= 0 or c <= 0:
        return {"on": False}
    # THE EXTREMES ARE CLAMPED TO THE OPEN, so a block that has
    # only gone up reports nothing below it rather than a negative
    # depth made of the open against itself.
    up = max(0.0, (h - o) / t) if h > 0 else 0.0
    dn = max(0.0, (o - lo) / t) if lo > 0 else 0.0
    # ---- HOW FAR THROUGH THE BLOCK -------------------------------
    #
    # Nothing on the page said where in the fifteen minutes he was.
    # With eleven minutes left a ten-tick target is a different
    # proposition from the same target with ninety seconds, and he
    # takes one trade per block -- so this is a fact the decision
    # needs and did not have.
    #
    # THE WALL CLOCK, NOT THE TAPE'S LAST PRINT. The boundaries are
    # :00, :15, :30 and :45 on a clock, and a countdown driven off
    # the last print would stop counting down whenever the tape went
    # quiet -- which is exactly when someone would be staring at it.
    per = float(win.get("period_s") or 0.0)
    start = float(win.get("start_ts") or 0.0)
    left = elapsed = None
    pct = None
    if per > 0 and start > 0:
        n = float(now if now is not None else _time.time())
        elapsed = max(0.0, min(per, n - start))
        left = max(0.0, per - elapsed)
        pct = round(elapsed / per, 3)

    # ---- WHO PAID FOR THE MOVE -----------------------------------
    #
    # Twelve ticks off the open on positive delta is being bought.
    # Twelve ticks off the open on NEGATIVE delta is the same
    # distance with sellers hitting into it -- the shape that
    # fails. Both read identically without this.
    delta = float(win.get("delta") or 0.0)
    unknown = float(win.get("unknown") or 0.0)
    sized = abs(float(win.get("buy") or 0.0)) + abs(
        float(win.get("sell") or 0.0)) + unknown

    return {"on": True, "open": o, "px": c,
            "from_open": round((c - o) / t, 1),
            "up": round(up, 1), "down": round(dn, 1),
            "left": None if left is None else round(left, 1),
            "elapsed": None if elapsed is None else round(elapsed, 1),
            "pct": pct,
            "delta": round(delta, 1),
            # WITH THE MOVE OR AGAINST IT. The sign of the delta
            # against the sign of the distance -- one word rather
            # than two numbers to compare in your head.
            "paid": _paid((c - o) / t, delta),
            # THE SHARE WITH NO SIDE ON IT, so a tape that cannot
            # attribute its prints cannot quietly read as balanced.
            "unknown": (round(unknown / sized, 3) if sized > 0 else 0.0),
            # HOW MUCH OF THE EXCURSION IS STILL HELD, on whichever
            # side price is. It is the same two numbers he is
            # already being shown, divided -- not a new reading,
            # and it is what "moving to or away from" is.
            "held": _held((c - o) / t, up, dn)}


def _paid(from_open: float, delta: float) -> str:
    """Is the move from the open being paid for, or absorbed?

    `with` -- price and the aggressors point the same way.
    `against` -- they do not, which is the absorbed shape.
    Blank where either has nothing to say, because "against" on a
    bar sitting on its open is a warning about nothing.
    """
    if not from_open or not delta:
        return ""
    return "with" if (from_open > 0) == (delta > 0) else "against"


def _held(from_open: float, up: float, dn: float) -> float | None:
    """The share of the move from the open still held, 0 to 1."""
    far = up if from_open > 0 else dn if from_open < 0 else 0.0
    if far <= 0:
        return None
    return round(min(1.0, abs(from_open) / far), 2)


def verdict(state: str, tf_dir: str) -> str:
    """The table, for one count series against the time candle.

    Blank where there is nothing to say: a bar going nowhere, a
    time candle sitting on its open, or a state this does not
    recognise. A verdict invented for those is a verdict printed
    at the top of every period.
    """
    st, d = str(state or ""), str(tf_dir or "")
    if st not in ("up", "down", "up_pullback", "down_pullback"):
        return ""
    if d not in ("up", "down"):
        return ""
    return VERDICTS.get((st, d), "")


def read(rows: list | None, period_s: int | float,
         on: bool = True, state: str = "",
         tf_dir: str | None = None) -> dict:
    """The time candle pitted against the bar on the chart.

    `state` IS THE CANDLE READER'S OWN -- `fusedsay.read`'s, which
    is the sentence already on the line above this verdict.
    Passing it in rather than working it out again is the whole
    reason the two cannot disagree about one candle.

    IT IS RECOMPUTED EVERY TIME IT IS ASKED, off the rows as they
    stand. That is what "continuously" and "when a new 15 opens it
    recalculate" come to: no state is carried between calls, so a
    new time candle and a new count bar both land simply by being
    in the rows the next call reads.
    """
    off = {"on": False, "period_s": 0, "label": "", "tf_dir": "",
           "bar_dir": "", "bar_state": "", "state": "", "word": "",
           "say": "", "buckets": []}
    p = int(period_s or 0)
    if not on or p <= 0:
        return off

    bks = buckets(rows, p)
    base = {**off, "on": True, "period_s": p, "label": label(p),
            "buckets": bks}
    rs = [r for r in (rows or ()) if isinstance(r, dict)]
    if not bks or not rs:
        return {**base, "say": "nothing on the chart yet"}

    last = rs[-1]
    if not _live(last):
        return {**base, "say": "between bars"}

    # THE REAL TIME CANDLE WHERE THE CALLER HAS ONE.
    #
    # Chris: "its not looking at the real time 15 minute timeframe
    # and the realtime 10,000 by 4000 this is suppose to be
    # synergistic reading in tune with each other".
    #
    # He is right, and the reconstruction below was the mistake.
    # A 15-minute candle assembled out of count bars is only as
    # good as how finely they cut the period, and on the coarse
    # pairs one bar can BE most of the period -- which is why the
    # cell went blank on 10,000x4,000 and said nothing at all.
    # The engine keeps the real window, built off the tape event
    # by event; when the caller passes its direction in, that is
    # the timeframe, and none of the reconstruction's problems
    # exist.
    if tf_dir is not None:
        d = str(tf_dir or "")
        st_ = _state_of(last, state)
        base2 = {**base, "tf_dir": d, "bar_state": st_,
                 "bar_dir": ("up" if st_.startswith("up")
                             else "down" if st_ else "")}
        if not d or not st_:
            return {**base2, "say": "nothing to compare yet"}
        v = verdict(st_, d)
        if not v:
            return {**base2, "say": "nothing to compare yet"}
        return {**base2, "state": v, "word": WORDS[v],
                "say": WORDS[v].lower()}

    here = bks[-1]
    # A BUCKET HOLDING ONLY THE LIVE BAR IS NOT A TIME CANDLE.
    #
    # It has the same open and the same close as the bar itself,
    # so its direction is that bar's direction and the verdict is
    # the bar being compared with itself -- which comes out REAL
    # UP or REAL DOWN every time and can never say pullback. It
    # happens on the coarse pairs: a 10,000-print bar can be most
    # of a quiet 15 minutes, and on the one-minute period it is
    # the normal case.
    #
    # Saying nothing is the honest answer. There is no second
    # opinion in these rows to have.
    if here["bars"] <= 1:
        return {**base, "tf_dir": "",
                "say": "the bar is the whole period -- nothing to "
                       "compare it with"}
    tf_dir = here["dir"]
    # THE READER'S STATE WHERE THERE IS ONE.
    #
    # A caller that passed NOTHING has not read the bar, so the
    # bar's own close against its open is the most this can
    # honestly say. A caller that passed `nowhere` HAS read it and
    # the answer was that the bar is doing nothing -- falling back
    # to close-against-open there would manufacture a REAL UP out
    # of a bar the reader beside it is calling GOING NOWHERE.
    st = str(state or "")
    if not st:
        st = way(_n(last.get("o")), _n(last.get("c")))
    elif st not in ("up", "down", "up_pullback", "down_pullback"):
        st = ""
    bar_dir = "up" if st.startswith("up") else "down" if st else ""

    base = {**base, "tf_dir": tf_dir, "bar_dir": bar_dir,
            "bar_state": st}
    if not tf_dir or not st:
        # NOT A DISAGREEMENT, AN ABSENCE. A bucket one print old
        # has its close on its open and a bar going nowhere is
        # going nowhere; calling either a verdict would print one
        # at the top of every period.
        return {**base, "say": "nothing to compare yet"}

    # NOT `verdict` AS A NAME -- it shadows the function of that
    # name for the whole body, including the branch above, which
    # is an UnboundLocalError at runtime and nothing at all at
    # import time.
    v = VERDICTS.get((st, tf_dir))
    if v is None:
        return {**base, "say": "nothing to compare yet"}
    return {**base, "state": v, "word": WORDS[v],
            "say": WORDS[v].lower()}

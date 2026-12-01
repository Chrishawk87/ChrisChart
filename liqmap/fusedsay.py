"""What the candle is doing. Intrabar, and nothing else.

Chris, cutting the first two versions down: "all i care about is
what the candle is doing thats all is it going up down is it down
but pulling back or up and pulling back, this is a intrabar
reading just like it would read a normal candle".

SO THERE ARE FOUR WORDS, and they are his:

    UP                  it went up and it is still at the high
                        it made.
    UP, PULLING BACK    it went up and has come off that high
                        without giving the move back.
    DOWN                the mirror.
    DOWN, PULLING BACK  the mirror.

plus GOING NOWHERE, for a bar sitting on its open or too small to
read, because inventing one of the four there would be a reading
of noise.

WHAT WAS REMOVED, AND WHY.

    The run of closed bars behind it. Not what the CANDLE is
    doing, and he said "thats all".

    The stack restated in the sentence. Those rows are drawn
    directly underneath this line in the same panel. He asked for
    the reading to be PAIRED with them, and it is -- positionally.
    Saying them twice is not pairing, it is duplication.

    Print counts, budget shares, percentages. He has said the
    same thing about every reading on this panel: "it should be
    simple downs and ups only i dont care how much just what it
    actually reads".

IT READS THE CHART'S OWN ROW. The live bar out of the list
`/api/chart` hands the renderer -- `FusedBars.rows()` -- so the
candle described and the candle drawn are one object. Three
readings on this panel were parallel computations of something
the chart was already drawing, and every one eventually said
something the chart did not.

AND IT CHANGES NOTHING. "we are not making any changes to the
chart itself." It takes rows and returns a word.
"""

from __future__ import annotations

from .fusedread import TICK, at_edge, position

# A bar with less range than this has nothing to read. Four ticks
# on ES is one point: below that, "off the high" is a single
# print and a pullback read into it is a reading of noise.
MIN_RANGE_TICKS = 4.0


def _n(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def live_row(rows: list | None) -> dict | None:
    """The bar still forming, out of the chart's own rows.

    THE LIVE BAR IS THE ONE WITHOUT A `close_reason`, not the one
    at the end. A list that happens to end on a closed bar must
    not have it read as the candle in progress.
    """
    rs = [r for r in (rows or ()) if isinstance(r, dict)]
    if not rs:
        return None
    last = rs[-1]
    return None if str(last.get("close_reason") or "") else last


def read(rows: list | None = None) -> dict:
    """What the candle on the right-hand edge is doing.

    `position` AND `at_edge` ARE THE ENGINE'S OWN, deliberately.
    "At the top of the bar" has to mean the same thing here as it
    does in the rule, or the line and the rows beneath it
    disagree about the candle they are both looking at.
    """
    row = live_row(rows)
    if row is None:
        return {"state": "", "way": "", "word": "",
                "say": "no candle open", "ticks": 0.0, "range": 0.0,
                "off": 0.0, "at": "", "building": False, "bar_ts": 0.0}
    o, h, lo, c = (_n(row.get("o")), _n(row.get("h")),
                   _n(row.get("l")), _n(row.get("c")))
    if o <= 0 or c <= 0 or h <= 0 or lo <= 0:
        return {"state": "", "way": "", "word": "",
                "say": "nothing has printed on it yet", "ticks": 0.0,
                "range": 0.0, "off": 0.0, "at": "", "building": True,
                "bar_ts": _n(row.get("ts"))}

    ticks = (c - o) / TICK
    rng = (h - lo) / TICK
    at = at_edge(position(h, lo, c))
    base = {"ticks": round(ticks, 1), "range": round(rng, 1),
            "at": at, "building": True,
            # WHICH CANDLE THIS IS. The page chirps when it
            # changes, so it is the bar's own open time and not a
            # poll counter -- two polls inside one bar must not
            # look like two bars, and a poll missed across a
            # boundary must not hide one.
            "bar_ts": _n(row.get("ts"))}

    if rng < MIN_RANGE_TICKS or abs(ticks) < 1.0:
        return {**base, "state": "nowhere", "way": "", "off": 0.0,
                "word": "GOING NOWHERE", "say": "going nowhere"}

    up = ticks > 0
    way = "up" if up else "down"
    off = (h - c) / TICK if up else (c - lo) / TICK

    # STILL AT THE EXTREME IT MADE, in the direction it went.
    # The edge test is the rule's, not a new threshold.
    if (up and at == "top") or (not up and at == "bottom"):
        return {**base, "state": way, "way": way, "off": round(off, 1),
                "word": f"GOING {way.upper()}", "say": f"going {way}"}

    # IT CAME OFF THAT EXTREME. Still the right side of its own
    # open, so the move has not been undone -- which is the whole
    # difference between a pullback and a turn.
    return {**base, "state": f"{way}_pullback", "way": way,
            "off": round(off, 1),
            "word": f"{way.upper()}, PULLING BACK",
            "say": f"{way} but pulling back"}

"""A time candle laid over a count chart, and read against it.

Chris: "what if we took a timeframe chart and hyper imposed the
chart on the tick chart ... lets say a new 15 minute or whatever
timeframe i choose closes and opens a new time frame candle it
will automatically line up with the tick candle and the same will
happen when a new tick candle opens it will auto align with the
time candle then the reader can read them together whats
happening when they are not the same itll say not the same but
when they are itll say both up or both down thats all".

THREE WORDS, AND THEY ARE HIS:

    BOTH UP        the time candle and the bar on the chart are
                   both up.
    BOTH DOWN      the mirror.
    NOT THE SAME   one is up and the other is down.

and nothing when either has no direction yet, because a bucket
one print old has its close ON its open and calling that a
disagreement would print NOT THE SAME at the top of every single
period. An absence is not a disagreement; the cell shows a dash,
the same as every other reader on that line.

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

# The periods the selector offers, in seconds. These are the
# timeframes the rest of the engine already speaks in -- see
# `journal.TF_SECONDS` -- so a reading taken here and a row
# elsewhere mean the same thing by "15m".
PERIODS: tuple[int, ...] = (60, 300, 900)

LABELS: dict[int, str] = {60: "1m", 300: "5m", 900: "15m"}

BOTH_UP = "both_up"
BOTH_DOWN = "both_down"
APART = "apart"

WORDS: dict[str, str] = {
    BOTH_UP: "BOTH UP",
    BOTH_DOWN: "BOTH DOWN",
    APART: "NOT THE SAME",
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


def read(rows: list | None, period_s: int | float,
         on: bool = True) -> dict:
    """The live time candle against the live bar on the chart.

    THE BAR'S DIRECTION IS ITS OWN. A fused bar is read by the
    colour it is painted -- `dir` -- because that is what is on
    the screen beside the word; a tick or time bar with no such
    field falls back to close against open, which is the same
    thing for those series.
    """
    off = {"on": False, "period_s": 0, "label": "", "tf_dir": "",
           "bar_dir": "", "state": "", "word": "", "say": "",
           "buckets": []}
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

    tf_dir = bks[-1]["dir"]
    # `dir` IS THE PAINTED COLOUR where the series has one, so the
    # word and the candle beside it cannot disagree.
    bar_dir = str(last.get("dir") or "")
    if bar_dir not in ("up", "down"):
        bar_dir = way(_n(last.get("o")), _n(last.get("c")))

    base = {**base, "tf_dir": tf_dir, "bar_dir": bar_dir}
    if not tf_dir or not bar_dir:
        # NOT A DISAGREEMENT, AN ABSENCE. A bucket one print old
        # has its close on its open, and calling that NOT THE SAME
        # would print it at the top of every period.
        return {**base, "say": "nothing to compare yet"}

    if tf_dir == bar_dir:
        state = BOTH_UP if tf_dir == "up" else BOTH_DOWN
    else:
        state = APART
    return {**base, "state": state, "word": WORDS[state],
            "say": WORDS[state].lower()}

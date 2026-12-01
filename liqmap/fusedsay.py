"""The hybrid chart, read out loud, in plain words.

Chris: "its actually really good i want something that can read
that chart like a book completely exactly what it is doing in
real time" -- then "i want this to read the chart itself" -- and
then, when the first attempt came back full of arithmetic: "we
are not making any changes to the chart itself i just want
something that can physically read it like a book and say exactly
whats happening its going down its going up its pulling back and
so on".

SO THE OUTPUT IS MOVEMENT, IN WORDS. Going up. Going down.
Pulling back. Turning. Going nowhere. Not percentages, not budget
shares, not print counts -- he has said the same thing about
every reading on this panel: "it should be simple downs and ups
only i dont care how much just what it actually reads".

IT READS THE CHART'S OWN ROWS. The same list `/api/chart` hands
the renderer -- `FusedBars.rows()`, closed bars first, the live
one last. Not a second reading of the same tape: the rows the
candles are drawn from. The outer OFI row, the inner tick row and
the bounce check were each a parallel computation of something
the chart was already drawing, and every one of them eventually
said something the chart did not.

NOTHING IS CHANGED ON THE CHART. His words, and the reason this
is a reader and not a renderer: it takes rows and returns
sentences, and it cannot draw, colour, resize or close anything.

AND IT DOES NOT ADVISE. The rule decides; this describes. A
description that drifts into a recommendation is the thing that
gets trusted without ever being measured.

WHAT A BAR IS DOING, in the five words the chart can actually
support, decided off the SAME helpers the rest of the engine
uses -- `position` and `at_edge` from `fusedread`, so "at the top
of the bar" means here exactly what it means in the rule:

    GOING UP        price is in the top quarter of the bar and
                    above the open: still pushing.
    GOING DOWN      the mirror.
    PULLING BACK    it ran one way and has come off that extreme
                    without giving the whole move back.
    TURNING         it has given the move back and is now the
                    other side of its own open.
    GOING NOWHERE   it is sitting on the open, or the bar has
                    barely any range to read.
"""

from __future__ import annotations

from .fusedread import TICK, at_edge, position

# How many closed bars the "behind it" sentence reads. Enough to
# see a run, few enough that it describes now rather than today.
WINDOW = 10

# A bar with less range than this has nothing to read. Four ticks
# on ES is a point: below that, "off the high" is one print.
MIN_RANGE_TICKS = 4.0


def _n(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def split(rows: list | None) -> tuple[list, dict | None]:
    """The chart's rows, as closed bars and the one still forming.

    THE LIVE BAR IS THE LAST ROW -- how `rows()` builds the list
    and how the renderer draws it. A closed bar carries a
    `close_reason`, so that is the test rather than the position:
    a list that happens to end on a closed bar must not have it
    read as live.
    """
    rs = [r for r in (rows or ()) if isinstance(r, dict)]
    if not rs:
        return [], None
    if str(rs[-1].get("close_reason") or ""):
        return rs, None
    return rs[:-1], rs[-1]


def doing(row: dict | None) -> dict:
    """What one bar is doing, in words.

    `position` AND `at_edge` ARE THE ENGINE'S OWN, deliberately.
    "At the top of the bar" has to mean the same thing here as it
    does in the rule, or the sentence and the row disagree about
    the candle they are both looking at.
    """
    r = row or {}
    o, h, lo, c = (_n(r.get("o")), _n(r.get("h")),
                   _n(r.get("l")), _n(r.get("c")))
    if o <= 0 or c <= 0 or h <= 0 or lo <= 0:
        return {"state": "", "say": "nothing has printed on it yet",
                "ticks": 0.0, "range": 0.0, "at": ""}
    ticks = (c - o) / TICK
    rng = (h - lo) / TICK
    at = at_edge(position(h, lo, c))
    if rng < MIN_RANGE_TICKS:
        return {"state": "nowhere", "ticks": round(ticks, 1),
                "range": round(rng, 1), "at": at,
                "say": "it is going nowhere -- it has barely moved"}
    if abs(ticks) < 1.0:
        return {"state": "nowhere", "ticks": round(ticks, 1),
                "range": round(rng, 1), "at": at,
                "say": ("it is going nowhere -- back at the open after "
                        f"a {rng:.0f}-tick range")}
    up = ticks > 0
    off = (h - c) / TICK if up else (c - lo) / TICK
    # STILL PUSHING: at the extreme it made, in the direction it
    # went. The edge test is the rule's, not a new threshold.
    if (up and at == "top") or (not up and at == "bottom"):
        return {"state": "up" if up else "down",
                "ticks": round(ticks, 1), "range": round(rng, 1),
                "at": at,
                "say": ("it is going up" if up else "it is going down")
                + (" and sitting right on its "
                   + ("high" if up else "low") if off < 1.0
                   else f", {off:.0f} ticks off its "
                        + ("high" if up else "low"))}
    # IT CAME OFF THE EXTREME but is still the right side of the
    # open: the retrace has not undone the move.
    return {"state": "pullback", "ticks": round(ticks, 1),
            "range": round(rng, 1), "at": at,
            "say": (f"it is pulling back -- it went {'up' if up else 'down'} "
                    f"and has come {off:.0f} ticks back off its "
                    + ("high" if up else "low"))}


def turned(live: dict | None, closed: list | None) -> str:
    """Has the bar given its move back and gone the other way?

    A SEPARATE SENTENCE FROM `doing`, because it is about the bar
    AGAINST THE ONE BEFORE IT rather than about the bar alone --
    and that is what "turning" means when you are reading a chart
    rather than a candle.
    """
    if not live:
        return ""
    prev = [r for r in (closed or ()) if isinstance(r, dict)]
    if not prev:
        return ""
    was = str(prev[-1].get("dir") or "")
    o, c = _n(live.get("o")), _n(live.get("c"))
    if o <= 0 or c <= 0 or was not in ("up", "down"):
        return ""
    now = "up" if c > o else "down" if c < o else ""
    if not now or now == was:
        return ""
    return (f"it has turned {now} -- the bar before it closed "
            f"{'green' if was == 'up' else 'red'} and this one is "
            f"{'green' if now == 'up' else 'red'}")


def behind(closed: list | None, window: int = WINDOW) -> str:
    """What the chart has been doing, in the same plain words.

    ONE BAR IS A SENTENCE; THE RUN OF THEM IS THE BOOK. Read off
    the rows the renderer draws, so the colours described are the
    colours on screen.
    """
    rs = [r for r in (closed or ()) if isinstance(r, dict)][-max(1, window):]
    if not rs:
        return "nothing has closed on this chart yet"
    ways = [str(r.get("dir") or "") for r in rs]
    greens = sum(1 for w in ways if w == "up")
    reds = sum(1 for w in ways if w == "down")
    run_way, run = ways[-1], 0
    for w in reversed(ways):
        if w != run_way or not w:
            break
        run += 1
    # THE SEQUENCE IS WHAT A TREND IS ON A CHART. Not an average,
    # not a slope: where the highs and lows are going.
    seq = ""
    if len(rs) >= 4:
        half = len(rs) // 2
        his = [_n(r.get("h")) for r in rs]
        los = [_n(r.get("l")) for r in rs]
        # EQUAL IS NEITHER. A boolean `>` makes flat extremes
        # read as LOWER highs and lows, so a chart holding one
        # range gets described as a downtrend -- which is the
        # opposite of what it is doing.
        def _cmp(a, b):
            return 1 if a > b else -1 if a < b else 0
        hi = _cmp(max(his[half:]), max(his[:half]))
        lo = _cmp(min(los[half:]), min(los[:half]))
        seq = ("making higher highs and higher lows" if hi > 0 and lo > 0
               else "making lower highs and lower lows"
               if hi < 0 and lo < 0
               else "holding the same range" if hi == 0 and lo == 0
               else "ranging -- its highs and lows disagree")
    if run >= 2 and run_way:
        colour = "green" if run_way == "up" else "red"
        head = f"the last {run} bars closed {colour}"
    else:
        head = ("the one bar behind it closed "
                + ("green" if ways[0] == "up" else "red"
                   if ways[0] == "down" else "flat")
                if len(rs) == 1 else
                f"the last {len(rs)} bars are {greens} green and "
                f"{reds} red")
    return head + (f", {seq}" if seq else "")


def stack(rungs: list | None, bar_way: str) -> str:
    """The 1-minute, 5-minute and 15-minute, against the bar.

    HIS PAIRING, ASKED FOR BY NAME: "pairing the reading with the
    stack under your timeframe 1,5, and 15M". The rows already
    exist and already have a direction each; this reads them
    beside the chart rather than in a panel of their own.
    """
    said, agree, against, blank = [], 0, 0, 0
    for r in (rungs or ()):
        if not isinstance(r, dict):
            continue
        tf = str(r.get("timeframe") or "?")
        way = str(r.get("qualified") or "")
        if way not in ("up", "down"):
            blank += 1
            said.append(f"the {tf} is flat")
            continue
        if bar_way in ("up", "down"):
            if way == bar_way:
                agree += 1
            else:
                against += 1
        said.append(f"the {tf} is {way}")
    if not said:
        return "the stack has not read yet"
    line = ", ".join(said)
    if bar_way not in ("up", "down"):
        return line
    # NOBODY VOTED. Every row flat is not agreement and it is not
    # an argument -- it is a stack with nothing to say, and
    # calling it either would be inventing a reading.
    if not agree and not against:
        return line
    if against == 0 and agree:
        return line + (" -- all with the bar" if not blank
                       else " -- the ones with a direction are with the bar")
    if agree == 0 and against:
        return line + " -- all against the bar"
    return line + " -- the stack is arguing with itself"


def read(rows: list | None = None, rungs: list | None = None,
         window: int = WINDOW) -> dict:
    """The paragraph, rebuilt every poll, from the chart's rows.

    HIS SHAPE, CHOSEN WHEN ASKED: one paragraph that rewrites
    itself, not a running feed.
    """
    closed, live = split(rows)
    back = behind(closed, window)
    if live is None:
        # NO ROWS AT ALL IS NOT "the last print closed one". That
        # sentence claims a print happened; an empty chart has had
        # none, and the two look identical to anyone reading it.
        head = ("the chart has no bars yet" if not closed
                else "no bar is open -- the last print closed one. "
                     + back[0].upper() + back[1:])
        return {"say": head,
                "now": "", "behind": back, "stack": "", "state": "",
                "building": False, "bar_way": "", "doing": {}}
    d = doing(live)
    o, c = _n(live.get("o")), _n(live.get("c"))
    bar_way = ("up" if c > o else "down" if c < o else "flat") \
        if o > 0 and c > 0 else ""
    turn = turned(live, closed)
    st = stack(rungs, bar_way)
    # A SEMICOLON, NOT ANOTHER "and". Two clauses joined by
    # "and ... and" read as one run-on and the turn gets lost in
    # the middle of it.
    now = d["say"] + (f"; {turn}" if turn else "")
    return {"say": f"{now}. Behind it, {back}. Underneath it, {st}.",
            "now": now, "behind": back, "stack": st,
            "state": d["state"], "doing": d, "turned": bool(turn),
            "building": True, "bar_way": bar_way}

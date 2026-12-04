"""UP / DOWN / NOWHERE from the flow, not from the candle's shape.

Chris: "tick charts and our tick with ofi chart are to wicky and
you definitely cant tell a candles true direction well until after
that happens".

HE IS DESCRIBING THE READER, NOT THE BARS. A count bar closes at
print N, wherever price happens to be standing at that moment, so
when trade is two-way the range fills out while the net
displacement stays small. That is not a defect to correct -- the
wick IS the two-way trade, showing up honestly -- and no bar type
removes it, because the close is an arbitrary moment by
construction.

WHAT WAS WRONG IS WHICH NUMBERS THE WORD CAME FROM. `fusedsay`
reads open, high, low and close and nothing else, and on a count
bar the open and the close are the two most arbitrary numbers on
it: the open is wherever the previous bar quit, the close is
wherever print 5,000 landed. So the candle was being COLOURED by
flow -- `FusedBar.direction` is the OFI sign, his own rule -- and
READ by shape, and shape is the half the wicks corrupt.

SO THE WORD COMES OFF THE FLOW INSTEAD. No price enters this
module anywhere. There is no open in it, no close, no high, no
low, and so nothing a wick can move.

THE BOOK DECIDES, BECAUSE THE BOOK IS WHAT COLOURS THE BAR.

    the book    `net_ofi`, through the engine's own `ofi_side`,
                so "the book has committed" means here exactly
                what it means in the rule. THIS IS THE WORD.
    the tape    signed aggressor volume as a share of the volume
                that had a side at all. Reported, never decisive.

THE FIRST VERSION OF THIS REQUIRED BOTH TO AGREE, AND THAT WAS
WRONG TWICE OVER.

Wrong once because `FusedBar.direction` IS the OFI sign -- Chris's
own rule, and what paints the candle green or red. A headline
stricter than the candle beside it says NOWHERE over a green bar,
which is not a careful reading, it is two answers to one question.

Wrong twice because of the band it used. The tape's threshold was
borrowed from `delta.py`, where 0.15 is applied to delta scaled
against EXPECTED volume. Applied instead to a raw share of the
bar's own sided volume it demands that aggressors outweigh each
other by 15% across the whole bar -- which a 10,000x4,000 bar,
spanning minutes and averaging over every regime inside them,
almost never does. The result was a reading that went grey most
often on the longest bar, and Chris trades the longest bar:
"when a 10,000x4,000 candle finds its direction it stays grey
and dont turn red or green even though the 10,000x4000 OFI is
incredibly accurate".

SO NOWHERE NOW MEANS ONE THING ONLY: the book has not committed.
That is a real state and a rare one -- the opening of a bar,
before the accumulator has cleared its band -- rather than a
verdict on a disagreement.

THE TAPE IS STILL MEASURED and still rides in the payload beside
the word, so a bar whose aggressors are pulling against the book
can be seen. It just does not get a vote. Its band is still the
borrowed 0.15 and is still too strict for this measure; what it
should be is a question for Chris's own flow data, not for
another guess here.

IT WORKS ON ALL THREE KINDS, because all three carry the flow:

    fused   `net_ofi` + `ofi_target`, `buy`/`sell`
    time    `ofi` (no target -- `ofi_side` degrades to the bare
            sign, which is what a 15-minute accumulation wants),
            `buy`/`sell`
    tick    no book accumulator at all, so `path_dir` stands in
            for it -- one print, one vote, and the open never
            enters that either.
"""

from __future__ import annotations

from .fusedread import OFI_BAND, ofi_side

# HOW LOPSIDED THE TAPE HAS TO BE before it is saying a direction
# rather than a balance. `delta.FLAT_BAND`'s value, and for the
# same reason -- below this, buyers and sellers are both there and
# neither is winning.
FLAT_BAND = 0.15

# HOW MUCH OF THE VOLUME HAS TO HAVE HAD A SIDE before a share of
# it is worth anything.
#
# A share is no protection on its own. One sided print against ten
# thousand contracts of unknown-side volume is a share of 1.000
# and a reading of nothing -- the same trap `tickbar` guards with
# a minimum vote count beside its `PATH_BAND`. A quarter is a
# judgement, not a measurement; it is here as a named constant so
# it can be moved rather than argued about.
SIDED_MIN = 0.25

_FLIP = {"up": "down", "down": "up"}


def _n(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def unsided(row: dict) -> float:
    """How much VOLUME had no side, across the three bar shapes.

    `unknown` MEANS TWO DIFFERENT THINGS and reading it blind gets
    the wrong one twice out of three times. On a fused bar and on
    a tick bar it is a COUNT of prints (`bar.unknown += 1`) and
    the volume is in `unknown_size`; on a clock window there is no
    count at all and `unknown` IS the size. Taking `unknown`
    first put a print count where a contract count belonged, which
    on any busy bar is a number hundreds of times too small --
    so the gate below let through exactly the lopsided-share-on-
    no-volume reading it exists to stop.
    """
    if "unknown_size" in row:
        return _n(row.get("unknown_size"))
    return _n(row.get("unknown"))


def tape_side(buy, sell, unknown=0.0, band: float = FLAT_BAND) -> str:
    """Which way the aggressors leaned, or "".

    UNKNOWN-SIDE VOLUME IS IN THE DENOMINATOR OF THE GATE AND OUT
    OF THE SHARE. It cannot vote, because nothing says which way
    it went; but it is counted when asking whether enough of the
    tape voted at all.
    """
    b, s, u = _n(buy), _n(sell), _n(unknown)
    if b < 0 or s < 0:
        return ""
    sided = b + s
    if sided <= 0:
        return ""
    if sided / (sided + max(0.0, u)) < SIDED_MIN:
        return ""
    share = (b - s) / sided
    if share >= band:
        return "up"
    if share <= -band:
        return "down"
    return ""


def book_side(row: dict, band: float = OFI_BAND, prev: str = "") -> str:
    """Which way the book committed, or "".

    `ofi_side` IS THE ENGINE'S, deliberately, hysteresis and all.
    A second opinion about when an accumulator has taken a side
    is a second thing to keep in step with the rule.

    NO TARGET IS NOT A PROBLEM. `ofi_side` with a target of zero
    is the bare sign, which is the right reading for a clock
    window: it accumulates for a quarter of an hour and has no
    budget to be a share of.

    A ROW WITH NO ACCUMULATOR AT ALL falls back to the print
    path. Tick bars keep no OFI, and `path_dir` is the nearest
    thing they have that a wick cannot move -- one print, one
    vote, with its own one-sidedness band already applied.
    """
    if "net_ofi" in row or "ofi" in row:
        acc = _n(row.get("net_ofi", row.get("ofi")))
        return ofi_side(acc, _n(row.get("ofi_target")), band, prev)
    path = str(row.get("path_dir") or "")
    return path if path in _FLIP else ""


def read(src, band: float = OFI_BAND, prev: str = "") -> dict:
    """The headline word, from the flow of one bar.

    `prev` is the book's last call on THIS bar, carried so
    `ofi_side`'s hysteresis has something to hold.
    """
    if not isinstance(src, dict):
        return {"word": "", "way": "", "why": "no bar to read",
                "book": "", "tape": ""}

    book = book_side(src, band, prev)
    tape = tape_side(src.get("buy"), src.get("sell"), unsided(src))
    out = {"book": book, "tape": tape,
           "ofi": _n(src.get("net_ofi", src.get("ofi"))),
           "delta": _n(src.get("delta"))}

    if book:
        # THE TAPE CANNOT VETO IT. It is returned in `tape` above,
        # disagreement and all, for anything that wants to look --
        # but the word is the same rule that painted the candle,
        # so the two can never contradict each other.
        return {**out, "word": book.upper(), "way": book, "why": ""}

    # THE ONLY NOWHERE THERE IS.
    return {**out, "word": "NOWHERE", "way": "",
            "why": "the book has not committed"}

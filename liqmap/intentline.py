"""The CORE intent line, exactly as Chris wrote it on TradingView.

HIS PINE, THE WHOLE OF IT:

    core_len  = input.int(8, "CORE Momentum Length", minval=1)
    core_mom  = ta.ema(close - close[1], core_len)
    core_line = close + core_mom * 2.0

    core_up   = core_line > core_line[1]
    core_down = core_line < core_line[1]

    plot(core_line, "CORE Intent Line",
         color = core_up ? color.lime : core_down ? color.red
                 : color.gray, linewidth = 2)

Chris: "the only thing i want this to show is the core intent not
the line just telling if the line is green the that is considered
up is its red then its considered down ... this is one of the most
accurate indicators that i have ever created".

SO THE LINE IS NOT DRAWN AND THE MATH IS NOT TOUCHED. What comes
out of here is one word, and the only way that word can be right
is for every number behind it to be the number TradingView would
have produced. The rest of his indicator -- the multi-timeframe
structure levels and the support/resistance accept/reject labels
-- is not here, because he asked for the intent line and this
engine already draws levels of its own.

WHY THIS IS A MODULE AND NOT FOUR LINES IN THE ROUTE.

    `ta.ema` IS NOT THE TEXTBOOK EMA. Pine seeds it with the
    SIMPLE average of the first `length` values and only then goes
    recursive:

        alpha = 2 / (length + 1)
        sum := na(sum[1]) ? ta.sma(source, length)
                          : alpha * source + (1 - alpha) * sum[1]

    An EMA seeded with the first value instead -- which is what
    almost every implementation does, including pandas' `ewm` with
    `adjust=False` -- produces a DIFFERENT NUMBER for dozens of
    bars, and the sign of a difference between two consecutive
    values of it can differ for longer than that. The row would be
    subtly not his indicator and there would be nothing on the
    screen to say so.

    `close - close[1]` IS `na` ON THE FIRST BAR, so the EMA's
    window starts at the second one. Off by one bar here shifts
    every value that follows.

    `core_line` IS `na` UNTIL THE EMA SEEDS, so `core_up` and
    `core_down` are both false and Pine draws the line GRAY. That
    is a real state -- not enough history yet -- and it is
    reported as no direction rather than guessed at.

NOTHING HERE FETCHES ANYTHING. It is handed closes and hands back
a word, like every other reader in this package, so the number the
panel draws and the number the rule would read cannot come from
two different series.
"""

from __future__ import annotations

# HIS DEFAULTS, AS NAMED IN THE PINE. Carried as constants rather
# than hard-coded at the call site so the panel can say what they
# are, and so changing one changes the reading and the label
# together.
LENGTH = 8
MULT = 2.0

# The first direction needs two line values, the first line value
# needs `length` deltas, and the first delta needs two closes.
MIN_CLOSES = LENGTH + 2


def ema(values: list[float], length: int = LENGTH) -> list[float | None]:
    """Pine's `ta.ema`, including its seed.

    Returns one entry per input, `None` until the window fills --
    the `na` Pine carries and the reason the line starts gray.

    THE SEED IS A SIMPLE AVERAGE of the first `length` values.
    This is the whole reason this function exists; see the module
    docstring.
    """
    n = max(1, int(length))
    alpha = 2.0 / (n + 1.0)
    out: list[float | None] = []
    run: float | None = None
    for i, v in enumerate(values):
        try:
            x = float(v)
        except (TypeError, ValueError):
            # A JUNK VALUE IS NOT A ZERO. Zero is a real delta --
            # an unchanged close -- and substituting it would
            # quietly pull the average toward nothing.
            out.append(run)
            continue
        if run is None:
            if i + 1 >= n:
                seed = values[i + 1 - n:i + 1]
                try:
                    run = sum(float(s) for s in seed) / float(n)
                except (TypeError, ValueError):
                    out.append(None)
                    continue
            else:
                out.append(None)
                continue
        else:
            run = alpha * x + (1.0 - alpha) * run
        out.append(run)
    return out


def line(closes: list[float], length: int = LENGTH,
         mult: float = MULT) -> list[float | None]:
    """`close + ta.ema(close - close[1], length) * mult`, per bar.

    One entry per close, `None` where Pine would hold `na`. The
    first close has no delta behind it, so it is `None` whatever
    the length is.
    """
    try:
        px = [float(c) for c in closes]
    except (TypeError, ValueError):
        return []
    if len(px) < 2:
        return [None] * len(px)
    deltas = [px[i] - px[i - 1] for i in range(1, len(px))]
    mom = ema(deltas, length)
    out: list[float | None] = [None]
    for i, m in enumerate(mom):
        # `mom[i]` belongs to close `i + 1`: the delta at index i
        # is px[i + 1] - px[i]. This offset is the one that shifts
        # every value after it when it is wrong, so it is written
        # once, here.
        out.append(None if m is None else px[i + 1] + m * float(mult))
    return out


def read(closes: list[float], length: int = LENGTH,
         mult: float = MULT) -> dict:
    """The line's colour, as a word.

    GREEN IS UP, RED IS DOWN, and the gray in between is reported
    as no direction rather than as either of them. Chris: "if the
    line is green the that is considered up is its red then its
    considered down".

    EQUAL IS GRAY, NOT HELD. Pine's `core_up` and `core_down` are
    both false when the line has not moved, and holding the last
    direction through that would be a reading of a bar that has
    passed -- the same mistake the OFI row made for a revision.
    """
    vals = line(closes, length, mult)
    now = vals[-1] if vals else None
    was = vals[-2] if len(vals) > 1 else None
    if now is None or was is None:
        need = max(0, MIN_CLOSES - len(closes or []))
        return {"dir": "", "line": None, "prev": None, "move": 0.0,
                "ready": False, "n": len(closes or []),
                # NOT A WAITING PERIOD. Chris: "the intent was
                # read immediately not after a set number of bar
                # closes". He is right, and the first wording here
                # read like a gate -- the eight bars are HISTORY
                # the line is measured over, and on a chart with
                # history behind it this state never appears. So
                # the sentence says what is actually missing.
                "why": (f"only {len(closes or [])} candles of history "
                        f"-- the line is measured over {LENGTH}"
                        if need else
                        "no usable candles behind this reading")}
    move = now - was
    return {"dir": "up" if move > 0 else "down" if move < 0 else "",
            "line": round(now, 4),
            "prev": round(was, 4),
            # HOW FAR IT MOVED, beside the word. The word is the
            # reading; this is what lets a flat-looking row be told
            # apart from a broken one.
            "move": round(move, 4),
            "ready": True, "n": len(closes or []),
            "why": "" if move else "the line has not moved"}

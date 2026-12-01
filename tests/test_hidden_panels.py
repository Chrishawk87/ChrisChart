"""The panels Chris hid, and the one switch that brings them back.

His list, in his words: "the Candle read section, the Fusion - The
tick bar and the 5 min bar section, the fifteen-minute windows
section, orderflow - the candle in layers section, is it right
section, order flow imbalance, book cvd the reader ... the only
things that should be visible is trades on this rule section with
the auto and manual trader, the Chart, and the OFI chart at the
top of the page".

WHAT STAYS, and why each one:

    fpPanel     the footprint -- "the OFI chart at the top of the
                page", the one the outer row mirrors.
    agentPanel  the chart.
    stackPanel  it CONTAINS the journal. Its own cascade rows stay
                too: he was asked directly and said to keep them.

A SWITCH RATHER THAN A DELETION, his choice when asked, so he can
look at one without asking for a patch. HIDDEN IS THE DEFAULT --
a page that restores them on the next load has not hidden them.

AND THE ENGINES BEHIND THEM KEEP RUNNING. Hiding a panel must not
stop the rule: the fused gate reads the OFI bars, the tick bars
and the tape whether or not anything is drawing them. Tests at
the bottom pin that.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SRC = ROOT / "liqmap"

HIDDEN = ["readPanel", "fusionPanel", "clockPanel", "layerPanel",
          "scorePanel", "ofiPanel", "mgPanel"]
KEPT = ["fpPanel", "agentPanel", "stackPanel", "jnlBox"]


def _page() -> str:
    return (SRC / "web.py").read_text()


class TestTheListIsHis:
    def test_every_panel_he_named_is_on_the_list(self):
        """Mapped from his words to the panel titles on the page,
        so a rename cannot silently drop one."""
        page = _page()
        titles = {
            "readPanel": "Candle read",
            "fusionPanel": "Fusion",
            "clockPanel": "Fifteen-minute windows",
            "layerPanel": "Order flow — the candle in",
            "scorePanel": "Is it right?",
            "ofiPanel": "Order flow imbalance",
            "mgPanel": "Book CVD",
        }
        for pid, title in titles.items():
            i = page.index(f'id="{pid}"')
            assert title in page[i:i + 260], (pid, title)

    def test_the_switch_names_exactly_those_seven(self):
        page = _page()
        i = page.index("const EXTRA_PANELS = [")
        seg = page[i:page.index("]", i)]
        for pid in HIDDEN:
            assert f"'{pid}'" in seg, pid
        for pid in KEPT:
            assert f"'{pid}'" not in seg, f"{pid} is meant to stay"

    def test_the_three_he_keeps_are_never_touched(self):
        """THE CHART, THE FOOTPRINT AND THE TRADER. If one of
        these ever lands on the hide list the page loses the only
        things he said should be visible."""
        page = _page()
        i = page.index("const EXTRA_PANELS = [")
        seg = page[i:page.index("]", i)]
        assert "fpPanel" not in seg
        assert "agentPanel" not in seg
        assert "stackPanel" not in seg

    def test_the_dashboard_has_no_other_panels_to_decide_about(self):
        """Everything in the dashboard tab is either on his hide
        list or on his keep list. A new panel added later is NOT
        covered by either, and this test says so loudly."""
        page = _page()
        tab = page[page.index('id="tab-dash"'):
                   page.index('id="tab-test"')]
        import re
        found = set(re.findall(r'class="panel full" id="(\w+)"', tab))
        assert found == set(HIDDEN) | {"fpPanel", "agentPanel",
                                       "stackPanel"}, found


class TestItActuallyHidesThem:
    """THE DOM THE PAGE PRODUCES, not its source text."""

    def test_they_start_hidden_and_the_kept_ones_do_not(self, page_js):
        from tests.test_stack_strip import run_js
        first = run_js(page_js, "extra", [])[0]
        for pid in HIDDEN:
            assert first[pid] is False, pid
        for pid in KEPT:
            assert first[pid] is True, pid

    def test_the_switch_brings_them_back_and_puts_them_away(self, page_js):
        from tests.test_stack_strip import run_js
        start, on, off = run_js(page_js, "extra", [True, False])
        for pid in HIDDEN:
            assert start[pid] is False
            assert on[pid] is True, pid
            assert off[pid] is False, pid

    def test_the_kept_panels_survive_every_flip(self, page_js):
        from tests.test_stack_strip import run_js
        for frame in run_js(page_js, "extra", [True, False, True, False]):
            for pid in KEPT:
                assert frame[pid] is True, pid

    def test_the_box_matches_the_state_on_load(self, page_js):
        """A SWITCH THAT DISAGREES WITH THE PAGE is worse than no
        switch: you click it to turn something on and it turns
        off."""
        from tests.test_stack_strip import run_js
        assert run_js(page_js, "extraBox", False) is False
        assert run_js(page_js, "extraBox", True) is True


class TestHiddenIsTheDefault:
    def test_the_checkbox_is_not_checked_in_the_markup(self):
        page = _page()
        i = page.index('id="showExtra"')
        seg = page[i:page.index(">", page.index("onchange", i))]
        # `this.checked` IS THE HANDLER'S ARGUMENT, not the
        # attribute. The attribute is what would start it on.
        assert " checked" not in seg.replace("this.checked", "")

    def test_nothing_on_the_list_is_hidden_by_a_style(self):
        """`hidden` RATHER THAN A STYLE, so a panel that sets its
        own display when it loads cannot quietly reappear."""
        page = _page()
        i = page.index("function applyExtra()")
        seg = page[i:page.index("function setExtra", i)]
        assert "el.hidden = !on" in seg
        assert "style.display" not in seg

    def test_it_is_applied_before_the_first_paint(self):
        """Applied late, the hidden panels flash on screen on
        every load."""
        page = _page()
        i = page.index("function restoreTab()")
        seg = page[i:page.index("}", page.index("showTab(TAB_KEYS", i))]
        assert "applyExtra()" in seg

    def test_the_state_is_remembered(self):
        page = _page()
        assert "localStorage.setItem('liqmap_extra'" in page
        assert "localStorage.getItem('liqmap_extra')" in page

    def test_storage_failures_do_not_break_the_page(self):
        """Private windows throw on localStorage, and a page that
        dies there shows nothing at all."""
        page = _page()
        i = page.index("function extraOn()")
        assert "catch (e) { return false; }" in page[i:i + 300]


class TestTheyStopPollingWhenHidden:
    """A hidden panel that keeps fetching costs exactly what a
    visible one does, and competes with the rule's own polling.
    One of these ran twice a second."""

    def test_the_book_cvd_loader_checks_its_panel(self):
        page = _page()
        i = page.index("async function mgLoad()")
        assert "panelOn('mgPanel')" in page[i:i + 420]

    def test_the_imbalance_loader_checks_its_panel(self):
        page = _page()
        i = page.index("async function ofiTick(")
        assert "panelOn('ofiPanel')" in page[i:i + 520]

    def test_the_element_check_alone_was_not_enough(self):
        """`hidden` LEAVES THE ELEMENT IN THE DOM, so the guards
        those loaders already had still pass on a panel nobody
        can see. This is why `panelOn` exists."""
        page = _page()
        i = page.index("function panelOn(id)")
        seg = page[i:i + 200]
        assert "!el.hidden" in seg

    def test_switching_them_on_fills_them_at_once(self):
        """Their timers skip hidden panels, so a panel switched
        back on would sit empty until the next tick -- half a
        second for one, two for the other, and both read as
        broken rather than loading."""
        page = _page()
        i = page.index("function setExtra(on)")
        seg = page[i:page.index("function showTab", i)]
        assert "mgLoad()" in seg and "ofiTick()" in seg


class TestTheRuleStillRuns:
    """HIDING A PANEL MUST NOT STOP THE ENGINE. The fused gate
    reads the OFI bars, the tick bars and the tape whether or not
    anything is drawing them -- and the journal steps server-side
    with no browser at all."""

    def test_the_gate_reads_the_tape_not_the_panels(self):
        page = _page()
        i = page.index("    def _fused_gate(")
        fn = page[i:page.index("\n    def ", i + 10)]
        for feed in ("_ofi_bar_read(", "_tick_now(", "_tape_intent(",
                     "_tape_lag("):
            assert feed in fn, feed

    def test_nothing_was_removed_from_the_page(self):
        """HIDDEN, NOT DELETED -- his choice. Every panel is still
        rendered, so the switch has something to bring back."""
        page = _page()
        for pid in HIDDEN:
            assert f'id="{pid}"' in page, pid

    def test_the_stepper_runs_without_a_browser(self):
        """The journal steps on prints server-side, so a hidden
        panel cannot stop a trade being journalled."""
        page = _page()
        assert "_JournalStepper" in page

    def test_the_fused_gate_still_answers(self, client, monkeypatch):
        from tests.test_cme_panels import _cme
        _cme(monkeypatch)
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        jr = d.get("journal") or {}
        assert "error" not in jr, jr.get("error")
        assert jr.get("fusedgate") is not None


from tests.test_cme_panels import client  # noqa: E402,F401
from tests.test_stack_strip import page_js  # noqa: E402,F401

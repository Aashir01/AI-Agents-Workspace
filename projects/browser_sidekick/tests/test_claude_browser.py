"""Claude browser toolset executor against real headless Chromium, plus the agent loop with a scripted API."""
from __future__ import annotations

import re
from types import SimpleNamespace as NS

import pytest

from browser_sidekick.browser import chromium_path

pytestmark = pytest.mark.skipif(not chromium_path(), reason="Chromium not available")

from agentkit.hitl import AutoApprover  # noqa: E402
from browser_sidekick.claude_browser import HALT, BrowserToolsetExecutor, ClaudeBrowserAgent  # noqa: E402
from browser_sidekick.sidekick import serve_demo_site  # noqa: E402


@pytest.fixture(scope="module")
def site():
    with serve_demo_site() as base:
        yield base


def call(i, name, **inp):
    return {"id": f"toolu_{i}", "name": name, "input": inp}


def text(result):
    return "\n".join(b["text"] for b in result["content"] if isinstance(result["content"], list) and b["type"] == "text") \
        if isinstance(result["content"], list) else result["content"]


def ref(results_text, pattern):
    m = re.search(pattern + r'.*?\[(ref_\d+)\]', results_text)
    assert m, results_text
    return m.group(1)


def test_read_find_form_and_click_with_refs(site):
    with BrowserToolsetExecutor(["127.0.0.1"]) as ex:
        r = ex.run_batch([call(1, "navigate", url=f"{site}/contact.html"), call(2, "read_page", filter="interactive")])
        assert all(x["toolset_name"] == "browser" and not x.get("is_error") for x in r)
        assert any(b["type"] == "browser_state" for b in r[0]["content"])        # url/title changed
        tree = text(r[1])
        assert 'textbox "Full name' in tree and 'combobox "Topic' in tree and 'button "Send message"' in tree
        found = text(ex.run_batch([call(3, "find", query="email field")])[0])
        assert found.splitlines()[0].startswith('textbox "Email')
        name, email, topic, msg = (ref(tree, p) for p in ('"Full name', '"Email', '"Topic', '"Message'))
        r = ex.run_batch([call(4, "form_input", target={"type": "ref", "ref": name}, value="Ana Lima"),
                          call(5, "left_click", target={"type": "ref", "ref": email}),
                          call(6, "type", text="ana@example.com"),
                          call(7, "form_input", target={"type": "ref", "ref": topic}, value="Support"),
                          call(8, "form_input", target={"type": "ref", "ref": msg}, value="Need help with my order"),
                          call(9, "left_click", target={"type": "ref", "ref": ref(tree, '"Send message')}),
                          call(10, "get_page_text")])
        assert not any(x.get("is_error") for x in r), [text(x) for x in r]
        assert re.search(r"Thanks Ana Lima, ticket #C-\d+ created", text(r[-1]))
        assert {"action": "approval", "element": "Send message", "approved": True} in ex.actions  # submit gated


def test_batch_halts_after_first_failure_and_refs_go_stale(site):
    with BrowserToolsetExecutor(["127.0.0.1"]) as ex:
        tree = text(ex.run_batch([call(1, "navigate", url=f"{site}/index.html"), call(2, "read_page")])[1])
        link = ref(tree, 'link "TechMart"')
        ex.run_batch([call(3, "navigate", url=f"{site}/contact.html")])
        r = ex.run_batch([call(4, "left_click", target={"type": "ref", "ref": link}),
                          call(5, "type", text="x"), call(6, "key", text="Enter")])
        assert r[0]["is_error"] and "stale or not found" in r[0]["content"]
        assert [x["content"] for x in r[1:]] == [HALT, HALT] and all(x["is_error"] for x in r)
        assert not any(isinstance(x["content"], list) for x in r)  # no browser_state on errors


def test_navigation_safety(site):
    with BrowserToolsetExecutor(["127.0.0.1"]) as ex:
        for url, why in [("javascript:alert(1)", "Only http and https"), ("file:///etc/passwd", "Only http and https"),
                         ("evil.example.com", "not on this session's allowed domains")]:
            r = ex.run_batch([call(1, "navigate", url=url)])[0]
            assert r["is_error"] and why in r["content"], r
        r = ex.run_batch([call(2, "javascript_exec", text="1+1")])[0]
        assert r["is_error"] and "not enabled" in r["content"]


def test_card_field_needs_vault_and_declined_booking(site, monkeypatch):
    monkeypatch.setenv("SIDEKICK_SECRET_CARD", "4111111111111111")
    with BrowserToolsetExecutor(["127.0.0.1"], approver=AutoApprover(False)) as ex:
        tree = text(ex.run_batch([call(1, "navigate", url=f"{site}/booking.html"), call(2, "read_page")])[1])
        card = ref(tree, '"Card number')
        assert "[sensitive]" in tree
        r = ex.run_batch([call(3, "form_input", target={"type": "ref", "ref": card}, value="4111111111111111")])[0]
        assert r["is_error"] and "vault placeholder" in r["content"]
        r = ex.run_batch([call(4, "form_input", target={"type": "ref", "ref": card}, value="{{secret:card}}"),
                          call(5, "read_page")])
        assert not r[0].get("is_error") and "4111" not in text(r[1]) and 'value="•••"' in text(r[1])
        r = ex.run_batch([call(5, "left_click", target={"type": "ref", "ref": card}), call(6, "type", text="4111 1111")])
        assert r[1]["is_error"] and "vault placeholder" in r[1]["content"]          # focus path is guarded too
        r = ex.run_batch([call(6, "left_click", target={"type": "ref", "ref": ref(tree, '"Confirm booking')})])[0]
        assert r["is_error"] and "declined" in r["content"]


def test_tabs_screenshot_zoom_and_coordinates(site):
    with BrowserToolsetExecutor(["127.0.0.1"]) as ex:
        r = ex.run_batch([call(1, "navigate", url=f"{site}/index.html"), call(2, "screenshot"),
                          call(3, "zoom", region=[0, 0, 400, 200]), call(4, "new_tab")])
        img = r[1]["content"][0]
        assert img["type"] == "image" and img["source"]["media_type"] == "image/png"
        assert r[2]["content"][0]["type"] == "image" and len(r[2]["content"]) == 1  # zoom: image only
        state = r[3]["content"]
        assert len(state) == 1 and state[0]["type"] == "browser_state"
        tabs = state[0]["tabs"]
        assert len(tabs) == 2 and tabs[1]["active"] and state[0]["state_changes"] == [{"type": "tab_opened", "tab_id": tabs[1]["tab_id"]}]
        first = tabs[0]["tab_id"]
        r = ex.run_batch([call(5, "switch_tab", tab_id=first), call(6, "close_tab", tab_id=tabs[1]["tab_id"]),
                          call(7, "list_tabs"), call(8, "switch_tab", tab_id="tab-99")])
        assert [t["tab_id"] for t in r[2]["content"][0]["tabs"]] == [first] and r[2]["content"][0]["tabs"][0]["active"]
        assert r[3]["is_error"] and "No tab with tab_id" in r[3]["content"]
        r = ex.run_batch([call(9, "scroll", target={"type": "coordinate", "x": 640, "y": 400}, scroll_direction="down"),
                          call(10, "left_click", target={"type": "coordinate", "x": 5000, "y": 10})])
        assert not r[0].get("is_error") and r[1]["is_error"] and "outside the 1280x800 viewport" in r[1]["content"]


class ScriptedClient:
    """Stands in for anthropic.Anthropic(): returns scripted turns shaped like real API responses."""

    def __init__(self, script):
        self.script, self.requests = script, []
        self.messages = self

    def stream(self, **params):
        self.requests.append(params)
        content, stop = self.script(params["messages"])
        msg = NS(content=content, stop_reason=stop, usage=NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0))
        return _Stream(msg)


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.msg


def tu(i, name, **inp):
    return NS(type="tool_use", id=f"toolu_{i}", name=name, input=inp, toolset_name="browser")


def test_agent_loop_compares_prices(site):
    def script(messages):
        turn = len([m for m in messages if m["role"] == "assistant"])
        results = messages[-1]["content"] if messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list) else []
        if turn == 0:
            return [NS(type="thinking", thinking="", signature="sig"),
                    tu(1, "navigate", url=f"{site}/shop_a.html"), tu(2, "get_page_text")], "tool_use"
        if turn in (1, 2):
            prev = text(results[-1])
            prices = script.prices
            prices.append(re.search(r"Volt 65W[^$]*\$(\d+\.\d\d)", prev).group(1))
            nxt = ["shop_b.html", "shop_c.html"][turn - 1]
            return [tu(3 + turn, "navigate", url=f"{site}/{nxt}"), tu(9 + turn, "get_page_text")], "tool_use"
        script.prices.append(re.search(r"Volt 65W[^$]*\$(\d+\.\d\d)", text(results[-1])).group(1))
        return [NS(type="text", text=f"Prices: {script.prices}")], "end_turn"

    script.prices = []
    client = ScriptedClient(script)
    with BrowserToolsetExecutor(["127.0.0.1"]) as ex:
        run = ClaudeBrowserAgent(ex, client=client).run("Compare the Volt 65W charger across the three shops")
    assert run.stop_reason == "end_turn" and run.turns == 4 and len(script.prices) == 3
    req = client.requests[0]
    assert req["tools"] == [{"type": "browser_toolset_20260801"}] and "name" not in req["tools"][0]
    second = client.requests[1]["messages"]
    assert second[1]["content"][0].type == "thinking"                     # assistant content passed back unchanged
    assert all(r["toolset_name"] == "browser" for r in second[2]["content"])  # results echo toolset_name
    assert run.usage.input_tokens == 4000

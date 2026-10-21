"""Wire-level test: drive the real Anthropic SDK against a local fake Messages API.

Verifies the live code path (streaming, tool loop, structured outputs, betas) without network or API key.
"""
import http.server
import json
import threading

import anthropic
import pytest
from pydantic import BaseModel

from agentkit import Agent, ClaudeLLM, tool
REQS=[]
def sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
def msg_events(blocks, stop):
    ev=[{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":10,"output_tokens":1}}}]
    for i,b in enumerate(blocks):
        if b["type"]=="text":
            ev+= [{"type":"content_block_start","index":i,"content_block":{"type":"text","text":""}},
                  {"type":"content_block_delta","index":i,"delta":{"type":"text_delta","text":b["text"]}}]
        else:
            ev+= [{"type":"content_block_start","index":i,"content_block":{"type":"tool_use","id":b["id"],"name":b["name"],"input":{}}},
                  {"type":"content_block_delta","index":i,"delta":{"type":"input_json_delta","partial_json":json.dumps(b["input"])}}]
        ev.append({"type":"content_block_stop","index":i})
    ev+=[{"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":None},"usage":{"output_tokens":5}},{"type":"message_stop"}]
    return ev
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["content-length"])))
        REQS.append({"path":self.path,"headers":dict(self.headers),"body":body})
        if body.get("stream"):
            has_result=any(isinstance(m["content"],list) and any(c.get("type")=="tool_result" for c in m["content"]) for m in body["messages"])
            if body.get("tools") and not has_result:
                ev=msg_events([{"type":"text","text":"checking"},{"type":"tool_use","id":"toolu_1","name":"add","input":{"a":2,"b":3}}],"tool_use")
            else:
                ev=msg_events([{"type":"text","text":"The answer is 5."}],"end_turn")
            out=sse(ev); self.send_response(200); self.send_header("content-type","text/event-stream")
        else:
            out=json.dumps({"id":"msg_2","type":"message","role":"assistant","model":"claude-opus-5-5","stop_reason":"end_turn","stop_sequence":None,
               "content":[{"type":"text","text":json.dumps({"value":7})}],"usage":{"input_tokens":3,"output_tokens":3}}).encode()
            self.send_response(200); self.send_header("content-type","application/json")
        self.send_header("content-length",str(len(out))); self.end_headers(); self.wfile.write(out)


@pytest.fixture
def fake_api():
    REQS.clear()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield anthropic.Anthropic(api_key="test", base_url=f"http://127.0.0.1:{srv.server_address[1]}")
    srv.shutdown()


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class Out(BaseModel):
    value: int


def test_live_path_over_the_wire(fake_api):
    llm = ClaudeLLM(client=fake_api)
    web = {"type": "web_search_20260209", "name": "web_search", "max_uses": 2}
    r = Agent("t", "sys", llm, [add], server_tools=[web]).run("2+3?")
    assert r.status == "completed" and r.text == "The answer is 5." and r.used("add")
    first, second = REQS[0], REQS[1]
    b = first["body"]
    assert b["model"] == "claude-opus-5-5" and b["thinking"] == {"type": "adaptive"} and b["stream"] is True
    assert b["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in first["headers"]["anthropic-beta"]
    assert b["system"][0]["cache_control"] == {"type": "ephemeral"}
    tools = {t["name"]: t for t in b["tools"]}
    assert tools["add"]["eager_input_streaming"] is True and "eager_input_streaming" not in tools["web_search"]
    roles = [(m["role"], [c["type"] for c in m["content"]] if isinstance(m["content"], list) else "text")
             for m in second["body"]["messages"]]
    assert roles == [("user", "text"), ("assistant", ["text", "tool_use"]), ("user", ["tool_result"])]
    assert llm.structured(system="s", messages=[{"role": "user", "content": "x"}], schema=Out).value == 7
    fmt = REQS[2]["body"]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["required"] == ["value"]

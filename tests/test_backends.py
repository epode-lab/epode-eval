"""CPU tests of the server backend against a local stand-in server: a request that fails is reported as timeout or server_error and is
never turned into an empty answer; and of the rule for code shipped with a model (no network, no model)."""
import inspect
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from epode_eval.backends import SERVER_ERROR, TIMEOUT, HFBackend, OpenAIBackend, check_remote_code


class Stub:
    """An OpenAI-shaped server whose behaviour is chosen by the first word of the last user message."""

    def __init__(self):
        self.hits, self.bodies, self.lock = {}, [], threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = body["messages"][-1]["content"]; kind = text.split()[0]
                with stub.lock:
                    stub.hits[text] = k = stub.hits.get(text, 0) + 1; stub.bodies.append(body)
                if kind == "boom": return self._send(500, {"error": {"message": "internal"}})
                if kind == "bad": return self._send(400, {"error": {"message": "messages: unsupported role"}})
                if kind == "slow": time.sleep(1.5)
                if kind == "flaky" and k < 3: return self._send(503, {"error": {"message": "busy"}})
                if kind == "garbage":
                    self.send_response(200); self.send_header("Content-Length", "9"); self.end_headers(); self.wfile.write(b"not json!"); return
                msg = {"role": "assistant", "content": "echo " + text}
                fin = "stop"
                if kind == "call":
                    msg = {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'}},
                        {"id": "c2", "type": "function", "function": {"name": "add", "arguments": '{"a": 1, '}}]}
                    fin = "tool_calls"
                self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": fin}], "usage": {"completion_tokens": 3}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H); self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def close(self):
        self.httpd.shutdown(); self.httpd.server_close()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def U(t): return [{"role": "user", "content": t}]


def test_answers_and_tool_calls(stub):
    be = OpenAIBackend(stub.url, "m", backoff=0)
    ok, call = be.chat([U("hello there"), U("call it")], 16, tools=[None, [{"type": "function", "function": {"name": "add"}}]])
    assert (ok.text, ok.stopped, ok.error, ok.n_tokens) == ("echo hello there", True, None, 3)
    assert call.stopped and call.error is None
    assert call.tool_calls[0] == {"name": "add", "arguments": {"a": 1, "b": 2}}
    assert call.tool_calls[1]["arguments"] is None and call.tool_calls[1]["raw"] == '{"a": 1, '      # the model's mistake, kept as such
    assert "tools" in stub.bodies[-1] or "tools" in stub.bodies[-2]


def test_server_failure_is_not_an_empty_answer(stub):
    be = OpenAIBackend(stub.url, "m", retries=2, backoff=0)
    r, = be.chat([U("boom now")], 16)
    assert r.error == SERVER_ERROR and "HTTP 500" in r.detail and r.text == "" and not r.stopped
    assert stub.hits["boom now"] == 3                            # tried again, then reported


def test_refused_request_is_not_retried(stub):
    be = OpenAIBackend(stub.url, "m", retries=4, backoff=0)
    r, = be.chat([U("bad request")], 16)
    assert r.error == SERVER_ERROR and "HTTP 400" in r.detail and "unsupported role" in r.detail
    assert stub.hits["bad request"] == 1


def test_timeout_is_reported_as_timeout(stub):
    be = OpenAIBackend(stub.url, "m", retries=1, backoff=0, timeout=0.3)
    r, = be.chat([U("slow reply")], 16)
    assert r.error == TIMEOUT and r.text == ""
    assert stub.hits["slow reply"] == 2


def test_recovers_after_temporary_failures(stub):
    be = OpenAIBackend(stub.url, "m", retries=4, backoff=0)
    r, = be.chat([U("flaky one")], 16)
    assert r.error is None and r.text == "echo flaky one" and stub.hits["flaky one"] == 3


def test_unreadable_response_and_closed_port(stub):
    r, = OpenAIBackend(stub.url, "m", retries=0, backoff=0).chat([U("garbage out")], 16)
    assert r.error == SERVER_ERROR
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()          # a port nobody listens on
    r, = OpenAIBackend(f"http://127.0.0.1:{port}/v1", "m", retries=1, backoff=0, timeout=5).chat([U("hello")], 16)
    assert r.error == SERVER_ERROR and r.text == ""


def test_several_replicas_cover_for_a_dead_one(stub):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    be = OpenAIBackend(f"http://127.0.0.1:{port}/v1,{stub.url}", "m", retries=2, backoff=0, timeout=5)
    out = be.chat([U("hello a"), U("hello b")], 16)
    assert [r.error for r in out] == [None, None]


def test_remote_code_is_off_by_default_and_needs_a_commit():
    assert inspect.signature(HFBackend.__init__).parameters["trust_remote_code"].default is False
    check_remote_code("org/model", False, None)                                                   # nothing to check
    with pytest.raises(ValueError, match="commit hash"):
        check_remote_code("org/model", True, None)
    with pytest.raises(ValueError, match="commit hash"):
        check_remote_code("org/model", True, "main")                                              # a branch can change
    check_remote_code("org/model", True, "0123456789abcdef0123456789abcdef01234567")


def test_remote_code_from_a_local_directory_needs_no_revision(tmp_path):
    check_remote_code(str(tmp_path), True, None)


def test_hf_backend_refuses_before_loading_anything():
    with pytest.raises(ValueError, match="commit hash"):                                          # raised before torch is imported
        HFBackend("org/model-with-code", trust_remote_code=True)


def test_served_weights_come_from_the_server_models_list():
    """An epode-inference server lists the SHA-256 of the weights it serves on GET /v1/models; the backend reads them (every replica
    must report the same) and a server that lists none gives None."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from epode_eval.backends import OpenAIBackend

    def server(models):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"object": "list", "data": models}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        h = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=h.serve_forever, daemon=True).start()
        return h, f"http://127.0.0.1:{h.server_address[1]}/v1"
    a, ua = server([{"id": "m", "checkpoint": {"sha256": ["a" * 64]}}])
    b, ub = server([{"id": "m", "checkpoint": {"sha256": ["b" * 64]}}])
    c, uc = server([{"id": "m"}])
    try:
        assert OpenAIBackend(ua, "m").served_weights() == ["a" * 64]
        assert OpenAIBackend(f"{ua},{ua}", "m").served_weights() == ["a" * 64]
        assert OpenAIBackend(f"{ua},{ub}", "m").served_weights() is None          # replicas that serve different weights
        assert OpenAIBackend(uc, "m").served_weights() is None
        assert OpenAIBackend(ua, "other").served_weights() is None
    finally:
        for h in (a, b, c):
            h.shutdown()
            h.server_close()

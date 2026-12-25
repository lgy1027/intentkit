"""MCP adapter tests: protocol handling without a real client."""
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, Taxonomy
from intentkit.adapters.mcp import MCPServer, serve_stdio

ROOT = Path(__file__).resolve().parents[1]


def make_server() -> MCPServer:
    taxonomy = Taxonomy.load(ROOT / "examples" / "voice-assistant" / "intents.json")
    return MCPServer(Engine(taxonomy), allow_unsigned_state=True)


def rpc(server, method, params=None, msg_id=1):
    return server.handle(
        {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}
    )


class TestMCPAdapter(unittest.TestCase):
    def test_initialize_and_tools_list(self):
        server = make_server()
        init = rpc(server, "initialize", {"protocolVersion": "2024-11-05"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "intentkit")
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")
        tools = rpc(server, "tools/list")["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["recognize", "list_intents"])

    def test_recognize_clarify_then_slot_fill_via_state(self):
        server = make_server()
        first = rpc(
            server,
            "tools/call",
            {"name": "recognize", "arguments": {"text": "我想听歌"}},
        )["result"]["structuredContent"]
        self.assertEqual(first["intent"], "play_music")
        self.assertEqual(first["action"], "clarify")
        second = rpc(
            server,
            "tools/call",
            {
                "name": "recognize",
                "arguments": {"text": "晴天", "state": first["next_state"]},
            },
            msg_id=2,
        )["result"]["structuredContent"]
        self.assertEqual(second["intent"], "play_music")
        self.assertEqual(second["slots"].get("song"), "晴天")
        self.assertEqual(second["action"], "execute")

    def test_list_intents_and_errors(self):
        server = make_server()
        payload = rpc(
            server, "tools/call", {"name": "list_intents", "arguments": {}}
        )["result"]["structuredContent"]
        self.assertEqual(len(payload["intents"]), 10)
        bad = rpc(server, "tools/call", {"name": "nope", "arguments": {}})
        self.assertTrue(bad["result"]["isError"])
        missing = rpc(server, "tools/call", {"name": "recognize", "arguments": {}})
        self.assertTrue(missing["result"]["isError"])
        unknown_method = rpc(server, "resources/list")
        self.assertEqual(unknown_method["error"]["code"], -32601)

    def test_notification_gets_no_reply_and_stdio_roundtrip(self):
        server = make_server()
        self.assertIsNone(
            server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "recognize",
                        "arguments": {"text": "明天天气怎么样"},
                    },
                }
            )
            + "\n"
        )
        stdout = io.StringIO()
        serve_stdio(server, stdin, stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([line["id"] for line in lines], [1, 2])
        self.assertEqual(lines[1]["result"]["structuredContent"]["intent"], "query_weather")


if __name__ == "__main__":
    unittest.main()

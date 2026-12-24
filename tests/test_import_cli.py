"""``intentkit import`` CLI: tool JSON -> taxonomy JSON.

Fake chat only for --enrich (env endpoint monkeypatched); the
import path itself is offline and deterministic.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intentkit import Taxonomy
from intentkit.cli import main as cli_main

OPENAI_TOOL = {
    "type": "function",
    "function": {
        "name": "query_weather",
        "description": "查询城市天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市"},
                "days": {"type": "integer", "description": "天数"},
            },
            "required": ["city"],
        },
    },
}
MCP_TOOL = {
    "name": "music.play",
    "description": "播放歌曲",
    "inputSchema": {
        "type": "object",
        "properties": {"song": {"type": "string", "description": "歌名"}},
        "required": ["song"],
    },
}
PLAIN_TOOL = {
    "name": "send_email",
    "description": "发送邮件",
    "parameters": {
        "type": "object",
        "properties": {"to": {"type": "string", "description": "收件人"}},
        "required": ["to"],
    },
}

GENERATED = {
    "query_weather": {
        "examples": ["查一下北京天气", "北京天气怎么样", "帮我查天气",
                     "明天上海会下雨吗", "天气查询", "看看广州的天气"],
        "keywords": ["查天气", "天气怎么样", "天气查询"],
        "slot_patterns": {},
    },
    "music_play": {
        "examples": ["播放东风破", "播放音乐", "帮我放歌",
                     "放歌听听", "播放周杰伦的歌", "我想听你放歌"],
        "keywords": ["播放", "放歌", "播放音乐"],
        "slot_patterns": {},
    },
}


def fake_chat(system, user):
    for name, payload in GENERATED.items():
        if user.startswith(f"意图: {name}"):
            return json.dumps(payload, ensure_ascii=False)
    return "{}"


class ImportCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name, data):
        path = self.dir / name
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_text(json.dumps(data, ensure_ascii=False),
                            encoding="utf-8")
        return path

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_mixed_shapes_to_file(self):
        tools = self._write("tools.json",
                            [OPENAI_TOOL, MCP_TOOL, PLAIN_TOOL])
        out_path = self.dir / "taxonomy.json"
        code, out, _ = self._run(
            ["import", str(tools), "-o", str(out_path)])
        self.assertEqual(code, 0, out)
        taxonomy = Taxonomy.load(out_path)
        self.assertEqual(taxonomy.names(),
                         ["query_weather", "music_play", "send_email"])
        weather = taxonomy.get("query_weather")
        self.assertEqual(weather.tool, "query_weather")
        self.assertEqual([s.name for s in weather.slots
                          if s.required], ["city"])
        # Undeclared tools default to low without a risk warning.
        self.assertEqual(weather.risk, "low")
        self.assertNotIn("warning[query_weather]", out)
        self.assertNotIn("risk defaulted", out)
        self.assertIn(f"wrote {out_path}", out)

    def test_risk_option_and_declared_risk_precedence(self):
        declared = dict(PLAIN_TOOL, risk="medium")
        tools = self._write("tools.json", [OPENAI_TOOL, declared])
        out_path = self.dir / "taxonomy.json"
        code, out, _ = self._run(
            ["import", str(tools), "--risk", "high",
             "-o", str(out_path), "--json"])
        self.assertEqual(code, 0, out)
        taxonomy = Taxonomy.load(out_path)
        self.assertEqual(taxonomy.get("query_weather").risk, "high")
        # A tool's own declaration wins over the CLI default.
        self.assertEqual(taxonomy.get("send_email").risk, "medium")
        self.assertEqual(json.loads(out)["risk"], "high")

    def test_invalid_risk_option_rejected(self):
        tools = self._write("tools.json", [PLAIN_TOOL])
        with self.assertRaises(SystemExit) as ctx:
            self._run(["import", str(tools), "--risk", "critical"])
        self.assertEqual(ctx.exception.code, 2)

    def test_tools_wrapper_and_single_tool(self):
        wrapped = self._write("wrapped.json", {"tools": [MCP_TOOL]})
        code, out, err = self._run(["import", str(wrapped)])
        self.assertEqual(code, 0, err)
        self.assertEqual(
            [i["name"] for i in json.loads(out)["intents"]],
            ["music_play"])
        single = self._write("single.json", OPENAI_TOOL)
        code, out, err = self._run(["import", str(single)])
        self.assertEqual(code, 0, err)
        self.assertEqual(
            [i["name"] for i in json.loads(out)["intents"]],
            ["query_weather"])

    def test_stdout_taxonomy_report_on_stderr(self):
        tools = self._write("tools.json", [PLAIN_TOOL])
        code, out, err = self._run(["import", str(tools), "--json"])
        self.assertEqual(code, 0)
        # stdout is pure taxonomy JSON (pipe-able), report on stderr.
        self.assertEqual(json.loads(out)["intents"][0]["name"],
                         "send_email")
        report = json.loads(err)
        self.assertEqual(report["tools"], 1)
        self.assertEqual(report["risk"], "low")
        self.assertIsNone(report["out"])
        self.assertEqual(report["warnings"], {})

    def test_name_version_written(self):
        tools = self._write("tools.json", [PLAIN_TOOL])
        out_path = self.dir / "t.json"
        code, _, _ = self._run(
            ["import", str(tools), "-o", str(out_path),
             "--name", "mail", "--version", "3"])
        self.assertEqual(code, 0)
        taxonomy = Taxonomy.load(out_path)
        self.assertEqual((taxonomy.name, taxonomy.version),
                         ("mail", "3"))

    def test_errors_write_nothing(self):
        out_path = self.dir / "t.json"
        bad = self._write("bad.json", "{not json")
        code, _, err = self._run(
            ["import", str(bad), "-o", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)
        code, _, _ = self._run(
            ["import", str(self.dir / "missing.json"),
             "-o", str(out_path)])
        self.assertEqual(code, 2)
        empty = self._write("empty.json", [])
        code, _, err = self._run(
            ["import", str(empty), "-o", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("没有工具", err)
        clash = self._write("clash.json", [
            {"name": "music.play", "description": "a"},
            {"name": "music-play", "description": "b"},
        ])
        code, _, err = self._run(
            ["import", str(clash), "-o", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("music_play", err)
        self.assertFalse(out_path.exists())

    def test_out_same_as_input_refused(self):
        tools = self._write("tools.json", [PLAIN_TOOL])
        before = tools.read_text(encoding="utf-8")
        code, _, err = self._run(
            ["import", str(tools), "-o", str(tools)])
        self.assertEqual(code, 2)
        self.assertEqual(tools.read_text(encoding="utf-8"), before)

    def test_enrich_without_env_fails_fast(self):
        tools = self._write("tools.json", [OPENAI_TOOL])
        out_path = self.dir / "t.json"
        with mock.patch.dict(os.environ, {}, clear=True):
            code, _, err = self._run(
                ["import", str(tools), "--enrich",
                 "-o", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("INTENTKIT_LLM_BASE_URL", err)
        self.assertFalse(out_path.exists())

    def test_enrich_drafts_examples_keywords(self):
        tools = self._write("tools.json", [OPENAI_TOOL, MCP_TOOL])
        out_path = self.dir / "t.json"
        with mock.patch("intentkit.tools.enrich._env_chat",
                           return_value=fake_chat):
            code, out, _ = self._run(
                ["import", str(tools), "--enrich",
                 "-o", str(out_path)])
        self.assertEqual(code, 0, out)
        taxonomy = Taxonomy.load(out_path)
        for name in ("query_weather", "music_play"):
            spec = taxonomy.get(name)
            self.assertTrue(spec.examples, name)
            self.assertTrue(spec.keywords, name)
        self.assertIn("gate: PASSED", out)

    def test_enrich_gate_fail_writes_but_exit_1(self):
        tools = self._write("tools.json", [OPENAI_TOOL])
        out_path = self.dir / "t.json"
        garbage = lambda system, user: json.dumps({  # noqa: E731
            "examples": ["完全无关的话", "另一句无关的话"],
            "keywords": ["无关词"], "slot_patterns": {}},
            ensure_ascii=False)
        with mock.patch("intentkit.tools.enrich._env_chat",
                        return_value=garbage):
            code, out, _ = self._run(
                ["import", str(tools), "--enrich",
                 "-o", str(out_path)])
        self.assertEqual(code, 1, out)
        self.assertTrue(out_path.exists())
        self.assertIn("gate: FAILED", out)


    def test_prompt_file_replaces_system_prompt(self):
        tools = self._write("tools.json", [OPENAI_TOOL, MCP_TOOL])
        prompt = self._write("prompt.txt", "宿主自己的生成提示词")
        out_path = self.dir / "t.json"
        seen = []

        def chat(system, user):
            seen.append(system)
            return fake_chat(system, user)

        with mock.patch("intentkit.tools.enrich._env_chat",
                        return_value=chat):
            code, out, _ = self._run(
                ["import", str(tools), "--enrich",
                 "--prompt-file", str(prompt),
                 "-o", str(out_path)])
        self.assertEqual(code, 0, out)
        self.assertTrue(seen)
        self.assertEqual(set(seen), {"宿主自己的生成提示词"})

    def test_prompt_file_without_enrich_rejected(self):
        tools = self._write("tools.json", [PLAIN_TOOL])
        prompt = self._write("prompt.txt", "宿主自己的生成提示词")
        out_path = self.dir / "t.json"
        code, _, err = self._run(
            ["import", str(tools), "--prompt-file", str(prompt),
             "-o", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("--enrich", err)
        self.assertFalse(out_path.exists())

    def test_prompt_file_missing_fails_fast(self):
        tools = self._write("tools.json", [OPENAI_TOOL])
        out_path = self.dir / "t.json"
        with mock.patch("intentkit.tools.enrich._env_chat",
                        return_value=fake_chat):
            code, _, err = self._run(
                ["import", str(tools), "--enrich",
                 "--prompt-file", str(self.dir / "missing.txt"),
                 "-o", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)
        self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()

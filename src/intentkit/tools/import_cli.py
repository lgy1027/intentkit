"""``intentkit import``: tool-description JSON -> taxonomy JSON.

The first-mile counterpart of ``intentkit lint`` / ``eval`` /
``report``: point it at the tool registry export you already have
and get the intent-definition file intentkit consumes, instead of
writing the ``import_tools`` glue yourself.

    intentkit import tools.json -o taxonomy.json
    intentkit import tools.json --risk high -o taxonomy.json
    intentkit import tools.json --enrich -o taxonomy.json
    intentkit import tools.json --enrich --prompt-file p.txt -o taxonomy.json
    intentkit import tools.json > taxonomy.json   # no -o: stdout

Input shapes (auto-detected; per-tool MCP / OpenAI-function /
plain shapes may be mixed, see ``intentkit.importer``):

    [ {tool}, {tool}, ... ]        bare tool list
    {"tools": [ {tool}, ... ]}     registry / MCP tools/list wrapper
    {tool}                         a single tool object

The output is the importer draft: name/description/slots mapped.
Tools that declare their own ``risk`` keep it; undeclared tools use
``--risk`` (``low`` / ``medium`` / ``high``, default ``low``).
Schema-repair warnings are printed and kept in
``metadata.import_warnings``. ``--enrich`` additionally
runs ``enrich_taxonomy`` to draft examples/keywords, using the
OpenAI-compatible endpoint from ``INTENTKIT_LLM_*`` env (same
convention as eval / the MCP adapter); without that env it fails
fast and writes nothing, rather than silently shipping a skeleton.
``--prompt-file`` replaces the built-in generation system prompt
with the file's contents (only valid with ``--enrich``).

Exit codes: 0 = written (enrich gate passed when --enrich),
1 = written but enrich gate failed (review the flagged intents),
2 = usage / IO / import error (nothing written).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from ..importer import import_tools
from ..models import META_IMPORT_WARNINGS
from ..taxonomy import Taxonomy


def _tool_list(data: object) -> list:
    """Normalize the accepted top-level shapes to a tool list."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        tools = data.get("tools")
        if isinstance(tools, list):
            return tools
        if "name" in data or isinstance(data.get("function"), dict):
            return [data]  # a single tool object
    raise ValueError(
        "expected a tool list, a {\"tools\": [...]} object, or a "
        f"single tool object; got {type(data).__name__}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="intentkit import",
        description="工具描述 JSON（OpenAI function / MCP 格式自动识别）"
                    "导出为意图识别 taxonomy JSON")
    parser.add_argument("tools", help="工具描述 JSON 路径")
    parser.add_argument("-o", "--out", default=None,
                        help="输出 taxonomy JSON 路径（默认打到 stdout）")
    parser.add_argument("--name", default="",
                        help="taxonomy name（写入输出文件）")
    parser.add_argument("--version", default="",
                        help="taxonomy version（写入输出文件）")
    parser.add_argument("--risk", choices=("low", "medium", "high"),
                        default="low",
                        help="未声明 risk 的工具的默认风险等级"
                             "（默认 low；工具自身声明的 risk 优先）")
    parser.add_argument("--enrich", action="store_true",
                        help="用 LLM 生成 keywords/examples 草稿"
                             "（需 INTENTKIT_LLM_BASE_URL/MODEL 环境变量）")
    parser.add_argument("--gate-threshold", type=float, default=0.8,
                        help="--enrich 自检门槛（默认 0.8）")
    parser.add_argument("--prompt-file", default=None,
                        help="替换内置生成提示词（文件内容为 system "
                             "prompt，须保留输出 JSON 约定；"
                             "仅与 --enrich 一起用）")
    parser.add_argument("--json", action="store_true",
                        help="报告输出 JSON 而不是文本")
    args = parser.parse_args(argv)

    if args.out and Path(args.out).resolve() == \
            Path(args.tools).resolve():
        print("error: --out 不能与输入文件相同（会覆盖工具描述源文件）",
              file=sys.stderr)
        return 2

    if args.prompt_file and not args.enrich:
        print("error: --prompt-file 仅与 --enrich 一起用"
              "（不生成素材时提示词无处生效）", file=sys.stderr)
        return 2

    chat = None
    system_prompt = None
    if args.enrich:
        from .enrich import _env_chat, _load_prompt_file
        if args.prompt_file:
            try:
                system_prompt = _load_prompt_file(args.prompt_file)
            except (OSError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        chat = _env_chat()
        if chat is None:
            print("error: --enrich 需要 LLM 端点：设置 "
                  "INTENTKIT_LLM_BASE_URL 和 INTENTKIT_LLM_MODEL"
                  "（+ INTENTKIT_LLM_API_KEY），或去掉 --enrich "
                  "只导出骨架", file=sys.stderr)
            return 2

    try:
        data = json.loads(Path(args.tools).read_text(encoding="utf-8"))
        tools = _tool_list(data)
        if not tools:
            print(f"error: {args.tools} 里没有工具", file=sys.stderr)
            return 2
        taxonomy = import_tools(tools, name=args.name,
                                version=args.version, risk=args.risk)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    enrich_report = None
    if chat is not None:
        from .enrich import enrich_taxonomy
        enrich_report = enrich_taxonomy(
            taxonomy, chat, gate_threshold=args.gate_threshold,
            system_prompt=system_prompt)

    # Sanity: the draft must round-trip through the loader before
    # it lands on disk / stdout as a file other commands consume.
    try:
        Taxonomy.from_dict(taxonomy.to_dict())
    except ValueError as exc:
        print(f"error: 生成的 taxonomy 校验失败: {exc}",
              file=sys.stderr)
        return 2

    warnings = {
        spec.name: list(spec.metadata.get(META_IMPORT_WARNINGS, []))
        for spec in taxonomy.all()
        if spec.metadata.get(META_IMPORT_WARNINGS)
    }
    report = {
        "tools": len(tools),
        "intents": taxonomy.names(),
        "risk": args.risk,
        "warnings": warnings,
        "enriched": enrich_report is not None,
        "gate_passed": (enrich_report.gate_passed
                        if enrich_report is not None else None),
        # Self-check numbers live in the report, not in the
        # exported taxonomy metadata.
        "enrich": (enrich_report.to_dict()
                   if enrich_report is not None else None),
        "out": args.out,
    }

    if args.out:
        try:
            taxonomy.save_json(args.out)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        report_stream = sys.stdout
    else:
        print(json.dumps(taxonomy.to_dict(), ensure_ascii=False,
                         indent=2))
        report_stream = sys.stderr

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2),
              file=report_stream)
    else:
        lines = [f"imported {len(tools)} 个工具 -> "
                 f"{len(taxonomy)} 个意图: "
                 + ", ".join(taxonomy.names())]
        for intent, items in warnings.items():
            for item in items:
                lines.append(f"  warning[{intent}]: {item}")
        if enrich_report is not None:
            lines.append(enrich_report.summary())
        lines.append(f"wrote {args.out}" if args.out
                     else "taxonomy 已打到 stdout（-o 写文件）")
        print("\n".join(lines), file=report_stream)

    if enrich_report is not None and not enrich_report.gate_passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""``intentkit`` console entry point. Only offline subcommands
live here; importing this module never loads the runtime core
beyond what the subcommand needs."""
from __future__ import annotations

import sys
from typing import Optional


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "lint":
        from .tools.lint import main as lint_main
        return lint_main(args[1:])
    if args and args[0] == "eval":
        from .tools.evaluate import main as eval_main
        return eval_main(args[1:])
    if args and args[0] == "report":
        from .tools.report import main as report_main
        return report_main(args[1:])
    if args and args[0] == "import":
        from .tools.import_cli import main as import_main
        return import_main(args[1:])
    if args and args[0] == "enrich":
        from .tools.enrich import main as enrich_main
        return enrich_main(args[1:])
    print("usage: intentkit import <tools.json> [-o taxonomy.json] "
          "[--risk low|medium|high] [--enrich] "
          "[--name X] [--version Y] [--json]\n"
          "       intentkit lint <taxonomy.json> "
          "[--threshold X] [--top N] [--json]\n"
          "       intentkit report <logs.jsonl> [...] "
          "[--profile prod|dogfood] [--taxonomy taxonomy.json] "
          "[--json]\n"
          "       intentkit eval <taxonomy.json> <blind_eval.jsonl> "
          "[--top-k 8] [--max-misexec-rate 0.02] [--json]\n"
          "       intentkit enrich --tools tools.json --out taxonomy.json "
          "[--sync] [--force]",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

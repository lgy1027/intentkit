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
    if args and args[0] == "report":
        from .tools.report import main as report_main
        return report_main(args[1:])
    print("usage: intentkit lint <taxonomy.json> "
          "[--threshold X] [--top N] [--json]\n"
          "       intentkit report <logs.jsonl> [...] "
          "[--profile prod|dogfood] [--taxonomy taxonomy.json] "
          "[--json]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

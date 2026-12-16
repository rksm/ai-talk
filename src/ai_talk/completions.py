"""Generate shell completion scripts from the CLI argument parser."""

from __future__ import annotations

import sys
from argparse import SUPPRESS, Action, ArgumentParser
from typing import Callable, Dict, List

from .config import build_parser


def _actions(parser: ArgumentParser) -> List[Action]:
    return [a for a in parser._actions if a.option_strings and a.help is not SUPPRESS]


def _summary(action: Action) -> str:
    return (action.help or "").strip().splitlines()[0]


def _fish(parser: ArgumentParser) -> str:
    lines = []
    for action in _actions(parser):
        parts = ["complete -c ai-talk"]
        for flag in action.option_strings:
            parts.append(f"-l {flag[2:]}" if flag.startswith("--") else f"-s {flag[1:]}")
        if action.nargs != 0:
            if action.choices:
                values = " ".join(str(c) for c in action.choices)
                parts.append(f"-x -a '{values}'")
            else:
                parts.append("-r")
        desc = _summary(action).replace("\\", "\\\\").replace("'", "\\'")
        parts.append(f"-d '{desc}'")
        lines.append(" ".join(parts))
    return "\n".join(lines) + "\n"


def _bash(parser: ArgumentParser) -> str:
    flags = " ".join(f for a in _actions(parser) for f in a.option_strings)
    cases = []
    for action in _actions(parser):
        if not action.choices:
            continue
        values = " ".join(str(c) for c in action.choices)
        pattern = "|".join(action.option_strings)
        cases.append(
            f'    {pattern}) COMPREPLY=( $(compgen -W "{values}" -- "$cur") ); return;;'
        )
    case_block = "\n".join(cases)
    return f"""_ai_talk_complete() {{
  local cur="${{COMP_WORDS[COMP_CWORD]}}"
  local prev="${{COMP_WORDS[COMP_CWORD-1]}}"
  case "$prev" in
{case_block}
  esac
  COMPREPLY=( $(compgen -W "{flags}" -- "$cur") )
}}
complete -F _ai_talk_complete ai-talk
"""


def _zsh(parser: ArgumentParser) -> str:
    specs = []
    for action in _actions(parser):
        desc = (
            _summary(action)
            .replace("\\", "\\\\")
            .replace("'", "'\\''")
            .replace("[", "\\[")
            .replace("]", "\\]")
        )
        for flag in action.option_strings:
            if action.nargs == 0:
                specs.append(f"    '{flag}[{desc}]'")
            elif action.choices:
                values = " ".join(str(c) for c in action.choices)
                specs.append(f"    '{flag}[{desc}]:value:({values})'")
            else:
                specs.append(f"    '{flag}[{desc}]:value:'")
    body = "\n".join(specs)
    return f"""#compdef ai-talk

_ai_talk() {{
  local -a opts
  opts=(
{body}
  )
  _arguments -s $opts
}}

_ai_talk "$@"
"""


_SHELLS: Dict[str, Callable[[ArgumentParser], str]] = {
    "bash": _bash,
    "zsh": _zsh,
    "fish": _fish,
}


def main(argv: List[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in _SHELLS:
        sys.stderr.write(f"usage: python -m ai_talk.completions {{{','.join(_SHELLS)}}}\n")
        return 2
    sys.stdout.write(_SHELLS[args[0]](build_parser()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from ai_talk.completions import _SHELLS
from ai_talk.config import build_parser


def test_completions_cover_options_and_choices():
    parser = build_parser()
    flags = {f for a in parser._actions for f in a.option_strings}
    for shell, render in _SHELLS.items():
        out = render(parser)
        for flag in flags:
            if shell == "fish":
                expected = f"-l {flag[2:]}" if flag.startswith("--") else f"-s {flag[1:]}"
            else:
                expected = flag
            assert expected in out, f"{shell} completion missing {flag}"
        assert "codex pi" in out, f"{shell} completion missing --agent choices"
        assert "caramel-2" in out, f"{shell} completion missing --tts-model choices"

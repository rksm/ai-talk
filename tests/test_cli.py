from ai_talk.cli import _clear_status, _write_status


def test_live_transcript_replaces_all_wrapped_rows(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "40")
    # Two visible prefix cells plus 118 text cells fill exactly three rows.
    text = "hello " * 19 + "done"
    _write_status(f"\x1b[1;31m●\x1b[0m {text}")
    assert capsys.readouterr().err.endswith(text)

    _write_status("corrected")
    assert capsys.readouterr().err == "\r\x1b[2A\x1b[Jcorrected"
    _clear_status()
    assert capsys.readouterr().err == "\r\x1b[J"

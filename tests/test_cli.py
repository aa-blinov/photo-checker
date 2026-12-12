# -*- coding: utf-8 -*-
"""CLI: JSON в stdout, коды выхода, выбор проверок, батч-режим."""

import json

import cv2
from conftest import make_image

from photo_checker.cli import main


def write_photo(tmp_path, name="photo.jpg", value=255):
    path = tmp_path / name
    assert cv2.imwrite(str(path), make_image(value=value))
    return path


def test_single_file_json_and_exit_1_on_failure(tmp_path, capsys):
    path = write_photo(tmp_path)  # белое фото без лица
    code = main([str(path), "--no-debug"])
    out = capsys.readouterr().out
    payload = json.loads(out)  # stdout — только JSON, первая строка тоже JSON
    assert payload["success"] is False
    assert payload["code"] == "face_not_recognized"
    assert code == 1


def test_passing_check_selection_exits_0(tmp_path, capsys):
    path = write_photo(tmp_path)
    code = main([str(path), "--no-debug", "--check", "background"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert code == 0


def test_missing_file_exits_2(tmp_path, capsys):
    code = main([str(tmp_path / "nope.jpg")])
    captured = capsys.readouterr()
    assert code == 2
    assert json.loads(captured.out)["code"] == "load_error"
    assert "not found" in captured.err


def test_exit_zero_restores_legacy_behaviour(tmp_path, capsys):
    path = write_photo(tmp_path)
    assert main([str(path), "--no-debug", "--exit-zero"]) == 0
    capsys.readouterr()


def test_text_format(tmp_path, capsys):
    path = write_photo(tmp_path, value=0)
    code = main([str(path), "--no-debug", "--format", "text"])
    out = capsys.readouterr().out
    assert "FAIL" in out and "background_not_white" in out
    assert code == 1


def test_list_checks(tmp_path, capsys):
    assert main(["--list-checks"]) == 0
    out = capsys.readouterr().out
    assert "background" in out and "centering" in out

    assert main(["--list-checks", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["name"] for r in rows} >= {"background", "face", "centering", "tilt"}


def test_unknown_check_exits_2(tmp_path, capsys):
    path = write_photo(tmp_path)
    code = main([str(path), "--check", "no_such_check"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "no_such_check" in captured.err


def test_no_paths_exits_2(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_batch_directory(tmp_path, capsys):
    write_photo(tmp_path, "a.jpg")
    write_photo(tmp_path, "b.jpg", value=0)
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    code = main([str(tmp_path), "--no-debug", "--check", "background"])
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list) and len(payload) == 2
    assert {p["success"] for p in payload} == {True, False}
    assert code == 1


def test_config_file_and_exclude(tmp_path, capsys):
    path = write_photo(tmp_path, value=0)
    config = tmp_path / "cfg.json"
    config.write_text('{"checks": [{"name": "background"}]}', encoding="utf-8")
    code = main([str(path), "--no-debug", "--config", str(config)])
    assert code == 1
    capsys.readouterr()

    code = main([str(path), "--no-debug", "--exclude-check", "background,face,centering,tilt"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True  # не осталось ни одной проверки
    assert code == 0


def test_jobs_and_max_dimension_flags(tmp_path, capsys):
    write_photo(tmp_path, "a.jpg")
    write_photo(tmp_path, "b.jpg", value=0)
    code = main(
        [
            str(tmp_path),
            "--no-debug",
            "--check",
            "background",
            "--jobs",
            "2",
            "--max-dimension",
            "640",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list) and len(payload) == 2
    assert code == 1

    path = write_photo(tmp_path, "c.jpg")
    assert main([str(path), "--no-debug", "--check", "background", "--max-dimension", "0"]) == 0
    capsys.readouterr()
    assert main([str(path), "--jobs", "0"]) == 2
    assert "--jobs" in capsys.readouterr().err


def test_collect_all_via_cli(tmp_path, capsys):
    path = write_photo(tmp_path, value=0)
    code = main([str(path), "--no-debug", "--mode", "collect_all"])
    payload = json.loads(capsys.readouterr().out)
    codes = [f["code"] for f in payload["failures"]]
    assert "background_not_white" in codes and "face_not_recognized" in codes
    assert code == 1

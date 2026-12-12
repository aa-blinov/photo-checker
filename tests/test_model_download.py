# -*- coding: utf-8 -*-
"""Скачивание модели: бакет по умолчанию, sha256-проверка, фолбэк, env URL."""

import hashlib

import pytest

from photo_checker import detectors
from photo_checker.detectors import YuNetFaceDetector

GOOD = b"fake-yunet-model-bytes"
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()


def make_detector(tmp_path, monkeypatch):
    monkeypatch.setattr(detectors, "_MODEL_SHA256", GOOD_SHA)
    monkeypatch.delenv("PHOTO_CHECKER_MODEL_URL", raising=False)
    monkeypatch.delenv("PHOTO_CHECKER_MODEL_SHA256", raising=False)
    return YuNetFaceDetector(model_path=tmp_path / "model.onnx")


def fake_retrieve(content_by_call):
    calls = []

    def retrieve(url, filename):
        calls.append(url)
        content = content_by_call[min(len(calls) - 1, len(content_by_call) - 1)]
        if isinstance(content, Exception):
            raise content
        with open(filename, "wb") as handle:
            handle.write(content)
        return str(filename), None

    retrieve.calls = calls
    return retrieve


def test_downloads_from_bucket_and_checks_hash(tmp_path, monkeypatch):
    detector = make_detector(tmp_path, monkeypatch)
    fake = fake_retrieve([GOOD])
    monkeypatch.setattr(detectors.urllib.request, "urlretrieve", fake)
    detector._ensure_model()
    assert detector.model_path.read_bytes() == GOOD
    assert fake.calls[0] == detectors._MODEL_URL
    assert fake.calls[0].startswith("https://f003.backblazeb2.com/file/photo-checker-models/")


def test_hash_mismatch_falls_back_to_next_url(tmp_path, monkeypatch):
    detector = make_detector(tmp_path, monkeypatch)
    fake = fake_retrieve([b"tampered", GOOD])
    monkeypatch.setattr(detectors.urllib.request, "urlretrieve", fake)
    detector._ensure_model()
    assert detector.model_path.read_bytes() == GOOD
    assert len(fake.calls) == 2


def test_all_sources_down_raises_clear_error(tmp_path, monkeypatch):
    detector = make_detector(tmp_path, monkeypatch)
    fake = fake_retrieve([OSError("network down")])
    monkeypatch.setattr(detectors.urllib.request, "urlretrieve", fake)
    with pytest.raises(RuntimeError, match="PHOTO_CHECKER_YUNET_MODEL"):
        detector._ensure_model()
    assert not detector.model_path.exists()


def test_env_url_takes_priority(tmp_path, monkeypatch):
    detector = make_detector(tmp_path, monkeypatch)
    monkeypatch.setenv("PHOTO_CHECKER_MODEL_URL", "https://example.invalid/model.onnx")
    monkeypatch.setenv("PHOTO_CHECKER_MODEL_SHA256", GOOD_SHA)
    fake = fake_retrieve([GOOD])
    monkeypatch.setattr(detectors.urllib.request, "urlretrieve", fake)
    detector._ensure_model()
    assert fake.calls[0] == "https://example.invalid/model.onnx"
    assert detector.model_path.read_bytes() == GOOD


def test_existing_model_is_not_redownloaded(tmp_path, monkeypatch):
    detector = make_detector(tmp_path, monkeypatch)
    detector.model_path.write_bytes(GOOD)

    def explode(url, filename):
        raise AssertionError("скачивать нечего — файл уже на месте")

    monkeypatch.setattr(detectors.urllib.request, "urlretrieve", explode)
    detector._ensure_model()
    assert detector.model_path.read_bytes() == GOOD

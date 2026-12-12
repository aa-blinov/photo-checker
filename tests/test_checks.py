# -*- coding: utf-8 -*-
"""Встроенные проверки: пороги по умолчанию и коды неудач."""

import numpy as np
import pytest
from conftest import GOOD_LANDMARKS, FakeDetector, make_context, make_face, make_image

from photo_checker.checks import (
    BackgroundCheck,
    CenteringCheck,
    FaceDetectionCheck,
    FaceSizeCheck,
    ImageSizeCheck,
    SharpnessCheck,
    TiltCheck,
)


def shifted_landmarks(dx=0.0, dy=0.0):
    landmarks = GOOD_LANDMARKS.copy()
    landmarks[2] += [dx, dy]  # нос
    return landmarks


class TestBackground:
    def test_white_image_passes_and_records_ratio(self):
        context = make_context(make_image(value=255))
        assert BackgroundCheck().validate(context) is None
        assert context.metadata.background_white_ratio_percent == 100.0

    def test_black_image_fails(self):
        context = make_context(make_image(value=0))
        failure = BackgroundCheck().validate(context)
        assert failure.code == "background_not_white"
        assert context.metadata.background_white_ratio_percent == 0.0

    def test_custom_threshold(self):
        image = make_image(value=255)
        image[:, 200:] = 0  # половина кадра белая
        context = make_context(image)
        assert BackgroundCheck(min_white_ratio=0.3).validate(context) is None
        assert BackgroundCheck(min_white_ratio=0.6).validate(context).code == "background_not_white"
        assert context.metadata.background_white_ratio_percent == 50.0

    def test_invalid_threshold_rejected(self):
        with pytest.raises(ValueError):
            BackgroundCheck(min_white_ratio=1.5)


class TestFaceDetection:
    def test_one_face_passes(self):
        context = make_context(face=None)
        outcome = FaceDetectionCheck(FakeDetector([make_face()])).validate(context)
        assert outcome is None
        assert context.metadata.faces_count == 1
        assert context.face_data is not None

    def test_no_face(self):
        context = make_context()
        failure = FaceDetectionCheck(FakeDetector([])).validate(context)
        assert failure.code == "face_not_recognized"
        assert context.metadata.faces_count == 0

    def test_multiple_faces_records_actual_count(self):
        context = make_context()
        failure = FaceDetectionCheck(FakeDetector([make_face(), make_face()])).validate(context)
        assert failure.code == "multiple_faces"
        assert context.metadata.faces_count == 2


class TestCentering:
    @pytest.mark.parametrize(
        "dx,dy,code",
        [
            (80, 0, "centering_right"),
            (-80, 0, "centering_left"),
            (0, -120, "centering_up"),
            (0, 120, "centering_down"),
        ],
    )
    def test_directions(self, dx, dy, code):
        context = make_context(face=make_face(shifted_landmarks(dx, dy)))
        assert CenteringCheck().validate(context).code == code

    def test_centered_passes(self):
        context = make_context(face=make_face())
        assert CenteringCheck().validate(context) is None
        assert context.metadata.centering_horizontal_percent == 0.0
        # np.float32 в метаданных вызывал ворнинг pydantic и 3.2999999 в JSON
        assert isinstance(context.metadata.centering_horizontal_percent, float)
        assert isinstance(context.metadata.centering_vertical_percent, float)
        assert (
            context.metadata.model_dump(mode="json", exclude_unset=True)[
                "centering_horizontal_percent"
            ]
            == 0.0
        )
        shifted = make_context(face=make_face(shifted_landmarks(dx=6.6)))
        assert CenteringCheck().validate(shifted) is None
        assert (
            shifted.metadata.model_dump(mode="json", exclude_unset=True)[
                "centering_horizontal_percent"
            ]
            == 3.3
        )

    def test_without_face_is_failure_not_silent_pass(self):
        context = make_context(face=None)
        assert CenteringCheck().validate(context).code == "face_not_recognized"

    def test_relaxed_threshold_passes(self):
        context = make_context(face=make_face(shifted_landmarks(dx=50)))
        assert CenteringCheck(horizontal_threshold=0.5).validate(context) is None


class TestTilt:
    def test_roll_left(self):
        landmarks = GOOD_LANDMARKS.copy()
        landmarks[0] = [160, 160]
        landmarks[1] = [240, 200]  # угол глаз ≈ +26.6°
        context = make_context(face=make_face(landmarks))
        assert TiltCheck().validate(context).code == "tilt_left"

    def test_roll_right(self):
        landmarks = GOOD_LANDMARKS.copy()
        landmarks[0] = [160, 200]
        landmarks[1] = [240, 160]
        context = make_context(face=make_face(landmarks))
        assert TiltCheck().validate(context).code == "tilt_right"

    def test_pitch_down(self):
        landmarks = GOOD_LANDMARKS.copy()
        landmarks[2] = [150, 280]
        context = make_context(face=make_face(landmarks))
        assert TiltCheck().validate(context).code == "tilt_down"

    def test_pitch_up(self):
        landmarks = GOOD_LANDMARKS.copy()
        landmarks[2] = [250, 280]
        context = make_context(face=make_face(landmarks))
        assert TiltCheck().validate(context).code == "tilt_up"

    def test_pitch_threshold_can_be_relaxed_separately(self):
        # Pitch на фронтальных портретах шумный (p90 ≈ 21° на датасете),
        # поэтому у него свой порог: с pitch_max_angle=30 тот же наклон проходит.
        landmarks = GOOD_LANDMARKS.copy()
        landmarks[2] = [150, 280]
        context = make_context(face=make_face(landmarks))
        assert TiltCheck().validate(context).code == "tilt_down"
        assert TiltCheck(pitch_max_angle=30.0).validate(context) is None

    def test_straight_passes(self):
        context = make_context(face=make_face())
        assert TiltCheck().validate(context) is None
        assert context.metadata.eye_angle_degrees == 0.0


class TestImageSize:
    def test_too_small(self):
        context = make_context(make_image(100, 100))
        assert (
            ImageSizeCheck(min_width=300, min_height=300).validate(context).code
            == "image_too_small"
        )

    def test_too_large(self):
        context = make_context(make_image(400, 400))
        assert ImageSizeCheck(max_width=300).validate(context).code == "image_too_large"

    def test_ok(self):
        context = make_context(make_image(400, 400))
        assert ImageSizeCheck().validate(context) is None


class TestFaceSize:
    def test_too_small_face(self):
        context = make_context(face=make_face(bbox=(190, 190, 20, 20)))
        assert FaceSizeCheck(min_face_height_ratio=0.25).validate(context).code == "face_too_small"
        assert context.metadata.face_area_percent is not None

    def test_ok(self):
        context = make_context(face=make_face())
        assert FaceSizeCheck().validate(context) is None


class TestSharpness:
    def test_solid_frame_is_blurry(self):
        context = make_context(make_image(value=128))
        failure = SharpnessCheck(min_sharpness=100.0).validate(context)
        assert failure.code == "image_too_blurry"
        assert context.metadata.sharpness_laplacian == 0.0

    def test_noisy_frame_is_sharp(self):
        rng = np.random.default_rng(42)
        noisy = rng.integers(0, 256, size=(400, 400, 3), dtype=np.uint8)
        context = make_context(noisy)
        assert SharpnessCheck(min_sharpness=100.0).validate(context) is None


class TestMissingImage:
    @pytest.mark.parametrize("check", [BackgroundCheck(), ImageSizeCheck(), SharpnessCheck()])
    def test_no_image_is_load_error_not_pass(self, check):
        from photo_checker.models import PhotoContext

        assert check.validate(PhotoContext()).code == "load_error"

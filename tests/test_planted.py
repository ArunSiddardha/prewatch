"""Every planted mistake in bad_short.mp4 must be found, and good_short.mp4 must pass.
Builds the fixtures on first run (needs an ffmpeg with drawtext, and macOS `say` or espeak-ng)."""
import os
import subprocess
import sys

import pytest

from prewatch import check
from prewatch.checks import captions as cap_check
from prewatch.checks import text as text_check

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "_fixtures")


@pytest.fixture(scope="session")
def fixtures():
    if not os.path.exists(os.path.join(FIX, "good_short.mp4")):
        subprocess.run([sys.executable, os.path.join(HERE, "fixtures.py"), FIX], check=True)
    return FIX


def _has(rep, check_id, lo=None, hi=None, severity=None):
    for f in rep.findings:
        if f.check != check_id or (severity and f.severity != severity):
            continue
        if lo is None or (f.start is not None and lo <= f.start <= hi):
            return f
    return None


@pytest.fixture(scope="session")
def bad(fixtures):
    return check(os.path.join(fixtures, "bad_short.mp4"), "shorts")


@pytest.fixture(scope="session")
def bad_srt(fixtures):
    return check(os.path.join(fixtures, "bad_short.mp4"), "shorts", only=["captions"],
                 captions=os.path.join(fixtures, "bad_short.srt"))


def test_black_opening(bad):
    assert _has(bad, "black", 0, 0.1, "error")


def test_frozen(bad):
    f = _has(bad, "frozen", 6.8, 7.3)
    assert f and 2.2 <= f.data["duration"] <= 2.8


def test_too_quiet(bad):
    assert _has(bad, "loudness", severity="error")


def test_loud_beep(bad):
    assert _has(bad, "volume_jump", 10.4, 11.3)


def test_cut_audio_end(bad):
    assert _has(bad, "audio_edge", 13.5, 14.5)  # reported (as a note on vertical video, since Shorts loop)


@pytest.mark.skipif(not text_check.available(), reason="needs prewatch[ocr]")
def test_text_off_edge(bad):
    f = _has(bad, "text_clipped", 1.5, 2.6)
    assert f and "right" in f.data["sides"]


@pytest.mark.skipif(not text_check.available(), reason="needs prewatch[ocr]")
def test_text_under_ui(bad):
    f = _has(bad, "safe_zone", 1.5, 2.6)
    assert f and "title" in f.data["ui"]


@pytest.mark.skipif(not text_check.available(), reason="needs prewatch[ocr]")
def test_flash_text(bad):
    assert _has(bad, "reading_time", 2.5, 3.5)


@pytest.mark.skipif(not (text_check.available() and cap_check.available()), reason="needs prewatch[all]")
def test_burned_in_caption_wrong_word(bad):
    f = _has(bad, "caption_text", 3.5, 4.5)
    assert f and "rest" in f.data["caption"] and "test" in f.data["speech"].lower()


@pytest.mark.skipif(not cap_check.available(), reason="needs prewatch[asr]")
def test_srt_late_caption(bad_srt):
    f = _has(bad_srt, "caption_sync", 8.5, 9.5)
    assert f and 0.8 <= f.data["offset_s"] <= 1.2


@pytest.mark.skipif(not cap_check.available(), reason="needs prewatch[asr]")
def test_srt_wrong_word(bad_srt):
    assert _has(bad_srt, "caption_text", 3.5, 4.5)


def test_good_passes(fixtures):
    rep = check(os.path.join(fixtures, "good_short.mp4"), "shorts",
                captions=os.path.join(fixtures, "good_short.srt"))
    assert rep.passed, [f.message for f in rep.findings if f.severity == "error"]
    assert not [f for f in rep.findings if f.severity == "warn"], [f.message for f in rep.findings]

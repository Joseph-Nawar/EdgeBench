import pytest

from conftest import FakeTokenizer
from edgebench.workload import build_context_prompt, encode_chat, filler_text


@pytest.mark.parametrize("n", [64, 256, 1024, 2048, 4096])
def test_exact_token_count(n):
    assert len(build_context_prompt(FakeTokenizer(), n)) == n


def test_deterministic():
    t = FakeTokenizer()
    assert build_context_prompt(t, 512) == build_context_prompt(t, 512)


def test_longer_context_shares_prefix_and_suffix():
    t = FakeTokenizer()
    a, b = build_context_prompt(t, 256), build_context_prompt(t, 1024)
    assert a[:5] == b[:5] and a[-5:] == b[-5:]


def test_too_short_target_rejected():
    with pytest.raises(ValueError):
        build_context_prompt(FakeTokenizer(), 5)


def test_filler_and_chat():
    assert len(filler_text(500).split()) >= 500
    assert encode_chat(FakeTokenizer(), "hi")

import pytest

from edgebench.metrics import accuracy, decode_tps, pct_change, percentile, prefill_tps, summarize


def test_decode_tps_excludes_first_token():
    # 129 tokens; first at t=1.0, last at t=5.0 -> 128 tokens / 4 s
    assert decode_tps(129, 1.0, 5.0) == pytest.approx(32.0)


def test_decode_tps_undefined_cases():
    assert decode_tps(1, 1.0, 1.0) is None
    assert decode_tps(10, 2.0, 2.0) is None


def test_prefill_tps():
    assert prefill_tps(2048, 0.5) == pytest.approx(4096)
    assert prefill_tps(0, 1.0) is None and prefill_tps(10, 0) is None


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 25) == 5
    assert percentile([1, 2, 3, 4, 5], 25) == 2
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_basic_and_none():
    s = summarize([10, 12, None, 11, 13, 9])
    assert s["n"] == 5 and s["median"] == 11 and s["min"] == 9 and s["max"] == 13
    assert s["iqr"] == pytest.approx(2.0) and s["cv"] > 0
    e = summarize([None])
    assert e["n"] == 0 and e["median"] is None


def test_single_value_has_zero_spread():
    s = summarize([7.0])
    assert s["stdev"] == 0 and s["iqr"] == 0


def test_accuracy_and_pct_change():
    assert accuracy([True, False, True, True]) == 0.75
    assert accuracy([]) is None
    assert pct_change(50, 100) == -50
    assert pct_change(None, 1) is None and pct_change(1, 0) is None

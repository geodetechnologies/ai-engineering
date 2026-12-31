"""Latency summary of the Session 10 retrieval evaluation.

The course method: discard the cold run, then take the MEDIAN of the measured
runs, so a single slow outlier (GC pause, cold cache) does not move the number.
"""

from scripts.eval_retrieval_s10 import summarize_latency_ms


def test_per_query_latency_is_the_median_of_its_runs():
    # One outlier (900 ms) must not drag the query's latency up, as a mean would.
    assert summarize_latency_ms([[10.0, 12.0, 900.0]]) == 12.0


def test_config_latency_is_the_median_of_the_per_query_medians():
    samples = [
        [10.0, 12.0, 900.0],  # median 12
        [20.0, 21.0, 22.0],  # median 21
        [30.0, 31.0, 5000.0],  # median 31
    ]
    assert summarize_latency_ms(samples) == 21.0

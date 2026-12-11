# TestS2Pacing.py
# Semantic Scholar lookups made while fetching papers.  Without an API key, Semantic Scholar allows
# about one request a second, and fetch_papers() looks papers up from up to ten threads at once:
# keyless lookups from every thread share one pace (S2_RATE_LIMIT seconds apart, 1.1 by default).
# A 429 is waited out (Retry-After when the response gives one) rather than counted as "no data".
#
# Runs offline: every request is answered by `responses`.  No API keys, no network.
#
#     python tests/TestS2Pacing.py

import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import responses

import theorizer as th  # noqa: F401  (puts src/ on the path)  # isort: skip

import SemanticScholar as s2mod  # noqa: E402  # isort: skip

PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper/CorpusID:"


class env:
    # Set (or remove, with value None) one environment variable for the length of a block
    def __init__(self, name, value):
        self.name, self.value = name, value

    def __enter__(self):
        self.saved = os.environ.pop(self.name, None)
        if (self.value is not None):
            os.environ[self.name] = self.value
        return self

    def __exit__(self, *exc):
        os.environ.pop(self.name, None)
        if (self.saved is not None):
            os.environ[self.name] = self.saved
        return False


def client(api_key):
    # The client reads and writes a cache file in the working directory; keep it out of the repo
    os.chdir(tempfile.mkdtemp())
    return s2mod.SemanticScholar(api_key=api_key)


def lookup_times(api_key, n):
    # Look up n papers from n threads at once; return when each request reached the server, sorted
    times = []

    def answer(request):
        times.append(time.time())
        return (200, {}, '{"corpusId": 1, "title": "A paper"}')

    s2 = client(api_key)
    with responses.RequestsMock() as mock:
        for i in range(n):
            mock.add_callback(responses.GET, PAPER_URL + str(i), callback=answer)
        threads = [threading.Thread(target=s2.find_paper_by_corpusid, args=(str(i),)) for i in range(n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    return sorted(times)


def test_keyless_lookups_from_many_threads_are_paced():
    with env("S2_RATE_LIMIT", "0.3"):
        times = lookup_times(None, 4)
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert (len(times) == 4), times
    assert all(gap >= 0.27 for gap in gaps), gaps


def test_lookups_with_a_key_are_not_paced():
    with env("S2_RATE_LIMIT", "0.3"):
        times = lookup_times("a-key", 4)
    assert (times[-1] - times[0]) < 0.3, times


def test_a_429_is_waited_out_and_the_paper_found():
    s2 = client(None)
    waits = []
    saved_sleep = s2mod.time.sleep
    s2mod.time.sleep = lambda seconds: waits.append(seconds)
    try:
        with env("S2_RATE_LIMIT", "0"), responses.RequestsMock() as mock:
            mock.add(responses.GET, PAPER_URL + "7", status=429, headers={"Retry-After": "12"}, json={"message": "Too Many Requests"})
            mock.add(responses.GET, PAPER_URL + "7", status=429, json={"message": "Too Many Requests"})
            mock.add(responses.GET, PAPER_URL + "7", json={"corpusId": 7, "title": "Paper 7"})
            found = s2.find_paper_by_corpusid("7")
    finally:
        s2mod.time.sleep = saved_sleep
    assert (found is not None) and (found["corpusId"] == 7), found
    # The first wait honors Retry-After; the second, with none given, is the first backoff step
    assert (12 in waits) and (s2mod.RATE_LIMIT_BACKOFF_SECONDS[1] in waits), waits


def test_a_paper_refused_through_every_backoff_is_given_up_once():
    # After the 429 waits are used up the lookup gives up; the separate retries for other errors
    # must not start the whole wait over again (that held one paper for a quarter of an hour)
    s2 = client(None)
    saved_sleep = s2mod.time.sleep
    s2mod.time.sleep = lambda seconds: None
    try:
        with env("S2_RATE_LIMIT", "0"), responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
            mock.add(responses.GET, PAPER_URL + "9", status=429, json={"message": "Too Many Requests"})
            found = s2.find_paper_by_corpusid("9")
            calls = len(mock.calls)
    finally:
        s2mod.time.sleep = saved_sleep
    assert (found is None), found
    assert (calls == len(s2mod.RATE_LIMIT_BACKOFF_SECONDS) + 1), calls


def test_rate_limit_backoff_outlasts_a_busy_minute():
    # Five tries spread over less than a minute were not enough in practice: about one paper in
    # five was lost to 429s during a keyless fetch
    assert (sum(s2mod.RATE_LIMIT_BACKOFF_SECONDS) >= 120), s2mod.RATE_LIMIT_BACKOFF_SECONDS


if __name__ == "__main__":
    tests = [test_keyless_lookups_from_many_threads_are_paced, test_lookups_with_a_key_are_not_paced,
             test_a_429_is_waited_out_and_the_paper_found,
             test_a_paper_refused_through_every_backoff_is_given_up_once, test_rate_limit_backoff_outlasts_a_busy_minute]
    for test in tests:
        test()
        print("  " + test.__name__ + ": OK")
    print("TestS2Pacing.py: " + str(len(tests)) + " test(s) passed")

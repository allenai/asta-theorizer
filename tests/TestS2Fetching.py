# TestS2Fetching.py
# How fetching papers uses Semantic Scholar, which allows about one request a second (shared among
# everyone, without a key).
#
#   - Every paper waiting to be fetched is looked up in one batch request (500 papers at most per
#     request), asking only for the fields Theorizer uses: not the citation and reference lists.
#   - Every Semantic Scholar request in the process waits its turn at one gate: S2_RATE_LIMIT
#     seconds apart (1.1 by default), with or without a key.  A refusal (429) or a server error
#     pauses every request, not just the one refused, and is retried patiently; past the patience
#     it is an error that says why and what to do.
#   - A paper's timeout covers only its download and conversion.  A paper that timed out, or that
#     Semantic Scholar would not look up, is fetched again by the next fetch in the same store; a
#     paper Semantic Scholar does not know is not.
#   - arXiv title searches are spaced across threads too (arXiv asks for one every 3 seconds).
#
# Runs offline: every request is answered by `responses`.  No API keys, no network.
#
#     python tests/TestS2Fetching.py

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import responses

import theorizer as th  # noqa: F401  (puts src/ on the path)  # isort: skip

import PaperStore as ps  # noqa: E402  # isort: skip
import SemanticScholar as s2mod  # noqa: E402  # isort: skip

BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper/CorpusID:"
ARXIV_URL = "https://export.arxiv.org/api/query"


class env:
    # Set (or remove, with value None) environment variables for the length of a block
    def __init__(self, **values):
        self.values = values

    def __enter__(self):
        self.saved = {name: os.environ.get(name) for name in self.values}
        for name, value in self.values.items():
            os.environ.pop(name, None)
            if (value is not None):
                os.environ[name] = value
        return self

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            os.environ.pop(name, None)
            if (value is not None):
                os.environ[name] = value
        return False


NO_KEYS = {"SEMANTIC_SCHOLAR_API_KEY": None, "S2_API_KEY": None, "MISTRAL_API_KEY": None}


def in_a_temp_dir():
    # The Semantic Scholar client keeps a cache file in the working directory: keep it out of the repo
    os.chdir(tempfile.mkdtemp())


def reset_gate():
    s2mod.GATE.next_slot = 0.0
    s2mod.GATE.paused_until = 0.0


def record(corpus_id):
    # What Semantic Scholar returns for a paper, with an open-access link so no arXiv search is needed
    return {"paperId": "sha" + str(corpus_id), "corpusId": int(corpus_id), "title": "Paper number " + str(corpus_id),
            "openAccessPdf": {"url": "https://example.org/" + str(corpus_id) + ".pdf"}, "externalIds": {}}


class fake_clock:
    # Replace the client's clock and sleep: sleeping moves the clock on at once
    def __enter__(self):
        self.t = 1000.0
        self.slept = []
        self.saved = (s2mod.now, s2mod.sleep)
        s2mod.now = lambda: self.t
        s2mod.sleep = self.sleep
        reset_gate()
        return self

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds

    def __exit__(self, *exc):
        s2mod.now, s2mod.sleep = self.saved
        reset_gate()
        return False


#
#   The batch lookup
#

def test_batch_lookup_is_one_request_without_citation_lists():
    in_a_temp_dir()
    with env(S2_RATE_LIMIT="0", **NO_KEYS), responses.RequestsMock() as mock:
        mock.add(responses.POST, BATCH_URL, json=[record(1), None, record(3)])
        found = s2mod.SemanticScholar(api_key=None).find_papers_by_corpusids(["1", "2", "3"])
        calls = list(mock.calls)
    assert (len(calls) == 1), len(calls)
    assert (json.loads(calls[0].request.body) == {"ids": ["CorpusID:1", "CorpusID:2", "CorpusID:3"]}), calls[0].request.body
    fields = calls[0].request.params["fields"].split(",")
    assert ("citations" not in fields) and ("references" not in fields), fields
    for needed in ("paperId", "corpusId", "title", "abstract", "venue", "authors", "year", "openAccessPdf", "externalIds", "tldr", "url"):
        assert (needed in fields), needed
    assert (found["1"]["title"] == "Paper number 1") and (found["2"] is None) and (found["3"]["corpusId"] == 3), found


def test_batch_lookup_sends_at_most_500_ids_per_request():
    in_a_temp_dir()
    ids = [str(i) for i in range(1, 502)]
    with env(S2_RATE_LIMIT="0", **NO_KEYS), responses.RequestsMock() as mock:
        mock.add(responses.POST, BATCH_URL, json=[record(i) for i in range(1, 501)])
        mock.add(responses.POST, BATCH_URL, json=[record(501)])
        found = s2mod.SemanticScholar(api_key=None).find_papers_by_corpusids(ids)
        sizes = [len(json.loads(call.request.body)["ids"]) for call in mock.calls]
    assert (sizes == [500, 1]), sizes
    assert (len(found) == 501) and (found["501"]["corpusId"] == 501), len(found)


#
#   The gate: pace and shared backoff
#

def request_times(api_key, n):
    # Make n paper lookups from n threads at once; return when each reached the server, sorted
    in_a_temp_dir()
    reset_gate()
    times = []

    def answer(request):
        times.append(time.time())
        return (200, {}, json.dumps(record(1)))

    s2 = s2mod.SemanticScholar(api_key=api_key)
    with responses.RequestsMock() as mock:
        for i in range(n):
            mock.add_callback(responses.GET, PAPER_URL + str(i), callback=answer)
        threads = [threading.Thread(target=s2.find_paper_by_corpusid, args=(str(i),)) for i in range(n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    return sorted(times)


def test_requests_from_many_threads_are_paced():
    with env(S2_RATE_LIMIT="0.3", **NO_KEYS):
        times = request_times(None, 4)
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert (len(times) == 4) and all(gap >= 0.27 for gap in gaps), gaps


def test_requests_with_a_key_are_paced_too():
    with env(S2_RATE_LIMIT="0.3", **NO_KEYS):
        times = request_times("a-key", 3)
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert all(gap >= 0.27 for gap in gaps), gaps


def test_a_429_pauses_every_thread():
    # Thread A is refused with Retry-After: 1.  Thread B, starting meanwhile, must wait too.
    in_a_temp_dir()
    reset_gate()
    sent = {"A": [], "B": []}
    refused = threading.Event()

    def answer_a(request):
        sent["A"].append(time.time())
        if (len(sent["A"]) == 1):
            refused.set()
            return (429, {"Retry-After": "1"}, '{"message": "Too Many Requests"}')
        return (200, {}, json.dumps(record(1)))

    def answer_b(request):
        sent["B"].append(time.time())
        return (200, {}, json.dumps(record(2)))

    s2 = s2mod.SemanticScholar(api_key="a-key")
    with env(S2_RATE_LIMIT="0"), responses.RequestsMock() as mock:
        mock.add_callback(responses.GET, PAPER_URL + "1", callback=answer_a)
        mock.add_callback(responses.GET, PAPER_URL + "2", callback=answer_b)
        a = threading.Thread(target=s2.find_paper_by_corpusid, args=("1",))
        a.start()
        refused.wait(5)
        time.sleep(0.2)
        b = threading.Thread(target=s2.find_paper_by_corpusid, args=("2",))
        b.start()
        a.join()
        b.join()
    refused_at = sent["A"][0]
    assert (sent["B"][0] - refused_at >= 0.95), sent
    assert (sent["A"][1] - refused_at >= 0.95), sent


def test_refusals_are_waited_out_then_given_up_with_a_clear_error():
    in_a_temp_dir()
    s2 = s2mod.SemanticScholar(api_key=None)
    with env(S2_RATE_LIMIT="0", **NO_KEYS), fake_clock() as clock, responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add(responses.POST, BATCH_URL, status=429, json={"message": "Too Many Requests"})
        try:
            s2.find_papers_by_corpusids(["1"], patience_seconds=600)
        except s2mod.SemanticScholarUnavailable as e:
            message = str(e)
        else:
            raise AssertionError("a batch refused for longer than its patience did not raise")
        tries = len(mock.calls)
    assert (tries > 3) and (sum(clock.slept) <= 600), (tries, clock.slept)
    assert all(wait in clock.slept for wait in s2mod.BACKOFF_SECONDS), clock.slept
    assert ("429" in message) and (s2mod.KEY_FORM_URL in message), message


def test_a_server_error_is_retried_like_a_refusal():
    in_a_temp_dir()
    s2 = s2mod.SemanticScholar(api_key=None)
    with env(S2_RATE_LIMIT="0", **NO_KEYS), fake_clock(), responses.RequestsMock() as mock:
        mock.add(responses.POST, BATCH_URL, status=503, body="unavailable")
        mock.add(responses.POST, BATCH_URL, json=[record(1)])
        found = s2.find_papers_by_corpusids(["1"])
    assert (found["1"]["corpusId"] == 1), found


#
#   The paper store
#

def new_store():
    in_a_temp_dir()
    reset_gate()
    store = ps.PaperStore()
    store.LOG_ENABLED = False
    return store


def test_a_fetch_makes_one_semantic_scholar_request():
    with env(S2_RATE_LIMIT="0", **NO_KEYS), responses.RequestsMock() as mock:
        store = new_store()
        mock.add(responses.POST, BATCH_URL, json=[record(1), record(2), record(3)])
        th.Config.init(project_dir=None, verbose=False)
        os.environ.pop("MISTRAL_API_KEY", None)     # init() loads it from the key file; this test sends nothing to Mistral
        out = th.Pipeline.fetch_papers([{"corpus_id": c} for c in ("1", "2", "3")], paper_store=store, show_progress=False, poll_seconds=0.2)
        calls = len([c for c in mock.calls if "semanticscholar.org" in c.request.url])
        store.stop_thread()
    assert (calls == 1), calls
    # No Mistral key: each paper is kept with its metadata, without full text
    statuses = sorted(r.get("status") for r in store.paperstore.values())
    assert (statuses == ["metadata-only"] * 3), statuses
    assert (out["num_requested"] == 3), out["num_requested"]


def test_a_timed_out_paper_is_fetched_again_in_the_same_store():
    with env(S2_RATE_LIMIT="0", **NO_KEYS):
        store = new_store()
        store.stop_thread()
        saved = (ps.ADD_PAPER_TIMEOUT_SECONDS, store._get_fulltext_from_legacy_path)
        ps.ADD_PAPER_TIMEOUT_SECONDS = 0.3
        try:
            store._get_fulltext_from_legacy_path = lambda **kwargs: (time.sleep(1), ps.LegacyFullTextResult())[1]
            key = store.add_paper_start(corpus_id="5", s2_metadata=record(5))
            first = dict(store.get_paper_by_key(key))
            store._get_fulltext_from_legacy_path = lambda **kwargs: ps.LegacyFullTextResult()
            key = store.add_paper_start(corpus_id="5", s2_metadata=record(5))
            second = store.get_paper_by_key(key)
        finally:
            ps.ADD_PAPER_TIMEOUT_SECONDS = saved[0]
    assert (first.get("status") == "failed") and first.get("retryable") and (first.get("reason") == "timeout"), first
    assert (second.get("status") == "metadata-only"), second
    assert all(r.get("status") != "failed" for r in store.paperstore.values()), store.paperstore


def test_the_metadata_lookup_does_not_count_against_the_timeout():
    with env(S2_RATE_LIMIT="0", **NO_KEYS):
        store = new_store()
        store.stop_thread()
        saved = ps.ADD_PAPER_TIMEOUT_SECONDS
        ps.ADD_PAPER_TIMEOUT_SECONDS = 0.3
        try:
            store.s2_api.find_paper_by_corpusid = lambda corpus_id: (time.sleep(0.6), record(corpus_id))[1]
            store._get_fulltext_from_legacy_path = lambda **kwargs: ps.LegacyFullTextResult()
            key = store.add_paper_start(corpus_id="6")
        finally:
            ps.ADD_PAPER_TIMEOUT_SECONDS = saved
    assert (store.get_paper_by_key(key).get("status") == "metadata-only"), store.get_paper_by_key(key)


def test_a_refused_batch_leaves_papers_to_fetch_again_and_says_why():
    saved = s2mod.BATCH_PATIENCE_SECONDS
    s2mod.BATCH_PATIENCE_SECONDS = 0
    printed = io.StringIO()
    try:
        with env(S2_RATE_LIMIT="0", **NO_KEYS), responses.RequestsMock() as mock:
            store = new_store()
            mock.add(responses.POST, BATCH_URL, status=429, json={"message": "Too Many Requests"})
            th.Config.init(project_dir=None, verbose=False)
            os.environ.pop("MISTRAL_API_KEY", None)
            with contextlib.redirect_stdout(printed):
                out = th.Pipeline.fetch_papers([{"corpus_id": c} for c in ("1", "2")], paper_store=store, show_progress=True, poll_seconds=0.2)
            store.stop_thread()
    finally:
        s2mod.BATCH_PATIENCE_SECONDS = saved
    records = list(store.paperstore.values())
    assert (len(records) == 2) and all(r.get("retryable") for r in records), records
    assert (out["num_to_retry"] == 2), out
    text = printed.getvalue()
    assert ("2 paper(s) could not be fetched for now" in text) and (s2mod.KEY_FORM_URL in text), text[-1500:]


def test_a_paper_semantic_scholar_does_not_know_is_not_looked_up_again():
    with env(S2_RATE_LIMIT="0", **NO_KEYS), responses.RequestsMock() as mock:
        store = new_store()
        store.stop_thread()
        mock.add(responses.GET, PAPER_URL + "8", status=404, json={"error": "Paper not found"})
        key = store.add_paper_start(corpus_id="8")
        again = store.add_paper_start(corpus_id="8")
        calls = len(mock.calls)
    assert (again == key) and (calls == 1), (key, again, calls)
    found = store.get_paper_by_key(key)
    assert (found.get("status") == "failed") and (not found.get("retryable")), found


#
#   arXiv
#

def test_arxiv_title_searches_are_spaced_across_threads():
    times = []

    def answer(request):
        times.append(time.time())
        return (200, {}, '<feed xmlns="http://www.w3.org/2005/Atom"></feed>')

    saved = ps.ARXIV_SECONDS_BETWEEN_REQUESTS
    ps.ARXIV_SECONDS_BETWEEN_REQUESTS = 0.3
    try:
        with responses.RequestsMock() as mock:
            mock.add_callback(responses.GET, ARXIV_URL, callback=answer)
            threads = [threading.Thread(target=ps.find_pdf_arxiv, args=("A title about sea ice " + str(i),)) for i in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        ps.ARXIV_SECONDS_BETWEEN_REQUESTS = saved
    times.sort()
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert (len(times) == 3) and all(gap >= 0.27 for gap in gaps), gaps


if __name__ == "__main__":
    tests = [test_batch_lookup_is_one_request_without_citation_lists, test_batch_lookup_sends_at_most_500_ids_per_request,
             test_requests_from_many_threads_are_paced, test_requests_with_a_key_are_paced_too, test_a_429_pauses_every_thread,
             test_refusals_are_waited_out_then_given_up_with_a_clear_error, test_a_server_error_is_retried_like_a_refusal,
             test_a_fetch_makes_one_semantic_scholar_request, test_a_timed_out_paper_is_fetched_again_in_the_same_store,
             test_the_metadata_lookup_does_not_count_against_the_timeout, test_a_refused_batch_leaves_papers_to_fetch_again_and_says_why,
             test_a_paper_semantic_scholar_does_not_know_is_not_looked_up_again, test_arxiv_title_searches_are_spaced_across_threads]
    failed = []
    for test in tests:
        try:
            test()
            print("  " + test.__name__ + ": OK")
        except Exception as e:
            failed.append(test.__name__)
            print("  " + test.__name__ + ": FAILED: " + type(e).__name__ + ": " + str(e)[:300])
    if failed:
        print("TestS2Fetching.py: " + str(len(failed)) + " of " + str(len(tests)) + " test(s) FAILED")
        sys.exit(1)
    print("TestS2Fetching.py: " + str(len(tests)) + " test(s) passed")

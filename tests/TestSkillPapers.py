# TestSkillPapers.py
# skills/asta-theorizer/scripts/papers.py turns any paper source -- a Paper Finder result, a Semantic
# Scholar search, an author, a list of DOIs, ids or titles -- into the candidates
# Pipeline.fetch_papers() takes, saved in the run directory and never overwritten.  It also downloads
# open-access PDFs and converts PDFs locally, for runs without a Mistral key.
#
# Semantic Scholar is faked with `responses` (a dev dependency).  Runs offline.
#
#     python tests/TestSkillPapers.py

import contextlib
import io
import json
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "skills", "asta-theorizer", "scripts"))

try:
    import responses
except ImportError:
    print("TestSkillPapers.py: skipped (needs the dev dependency `responses`: pip install -e '.[dev]')")
    sys.exit(0)

import papers  # noqa: E402  (the scripts folder is put on sys.path above)

S2 = "https://api.semanticscholar.org/graph/v1"
S2_KEY_VARS = ("SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY")


def no_sleep(seconds):
    pass


def cli(argv, env=None):
    saved = {name: os.environ.pop(name, None) for name in S2_KEY_VARS}
    os.environ.update(env or {})
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = papers.main(argv, sleep=no_sleep)
    finally:
        for name in S2_KEY_VARS:
            os.environ.pop(name, None)
            if saved[name] is not None:
                os.environ[name] = saved[name]
    return code, out.getvalue()


def candidate_files(run_dir):
    folder = os.path.join(run_dir, "papers")
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def latest_candidates(run_dir):
    name = candidate_files(run_dir)[-1]
    with open(os.path.join(run_dir, "papers", name)) as f:
        return json.load(f)


def paperfinder_file(folder, results, narrative=None):
    path = os.path.join(folder, "pf.json")
    with open(path, "w") as f:
        json.dump({"query": "q", "results": results, "thread_id": "t", "narrative": narrative}, f)
    return path


def pf_paper(corpus_id, score):
    return {"corpusId": corpus_id, "title": "Paper " + str(corpus_id), "year": 2020, "relevanceScore": score}


def test_paperfinder_ranks_by_relevance_and_top_n():
    with tempfile.TemporaryDirectory() as tmp:
        # The asta CLI writes Paper Finder's papers in no particular order (it reads them from a
        # dict of entities); the relevance score is the ranking. Unscored papers go last, in file order.
        no_score = {"corpusId": 7, "title": "Paper 7", "year": 2020}
        path = paperfinder_file(tmp, [pf_paper(5, 0.2), no_score, pf_paper(3, 0.9), pf_paper(8, 0.5), pf_paper(1, 0.1)])
        found = papers.load_paperfinder(path)
        assert [p["corpus_id"] for p in found] == ["3", "8", "5", "1", "7"], found
        assert [p["corpus_id"] for p in papers.load_paperfinder(path, top=2)] == ["3", "8"]
        assert found[0] == {"corpus_id": "3", "title": "Paper 3", "year": 2020}, found[0]


def test_paperfinder_with_no_results_prints_the_narrative():
    with tempfile.TemporaryDirectory() as tmp:
        path = paperfinder_file(tmp, [], narrative="Could you say which organism you mean?")
        code, out = cli(["paperfinder", path, "--run", tmp])
        assert (code == 1) and ("which organism" in out) and (candidate_files(tmp) == []), (code, out)


def test_save_never_overwrites():
    with tempfile.TemporaryDirectory() as tmp:
        a = papers.save_candidates(tmp, "s2-search", "q", [{"corpus_id": "1", "title": "A", "year": None}])
        b = papers.save_candidates(tmp, "s2-search", "q", [{"corpus_id": "2", "title": "B", "year": None}])
        assert (a.name == "candidates-001-s2-search.json") and (b.name == "candidates-002-s2-search.json"), (a, b)
        with open(a) as f:
            saved = json.load(f)
        assert saved["candidates"] == [{"corpus_id": "1", "title": "A", "year": None}] and saved["unresolved"] == [], saved
        assert saved["source"] == "s2-search" and saved["input"] == "q" and saved["created"], saved


@responses.activate
def test_ambiguous_author_exits_2_and_writes_nothing():
    responses.get(S2 + "/author/search", json={"data": [
        {"authorId": "11", "name": "J. Smith", "affiliations": ["MIT"], "paperCount": 40, "hIndex": 12},
        {"authorId": "22", "name": "J. Smith", "affiliations": [], "paperCount": 3, "hIndex": 1}]})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["author", "J. Smith", "--run", tmp])
        assert (code == 2) and ("11" in out) and ("22" in out) and ("MIT" in out), (code, out)
        assert candidate_files(tmp) == [], candidate_files(tmp)


@responses.activate
def test_author_id_skips_search():
    responses.get(S2 + "/author/123/papers", json={"data": [{"corpusId": 7, "title": "T", "year": 2019}]})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["author", "123", "--run", tmp])
        assert code == 0, out
        assert latest_candidates(tmp)["candidates"] == [{"corpus_id": "7", "title": "T", "year": 2019}]


@responses.activate
def test_ids_reports_unresolved_and_saves_the_rest():
    responses.post(S2 + "/paper/batch", json=[{"corpusId": 9, "title": "Found", "year": 2021}, None])
    responses.get(S2 + "/paper/search/match", status=404, json={"error": "Title match not found"})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["ids", "10.1/abc", "10.1/missing", "Some Title Nobody Wrote", "--run", tmp])
        saved = latest_candidates(tmp)
        assert code == 0, out
        assert saved["candidates"] == [{"corpus_id": "9", "title": "Found", "year": 2021}], saved
        assert saved["unresolved"] == ["10.1/missing", "Some Title Nobody Wrote"], saved
        assert json.loads(responses.calls[0].request.body)["ids"] == ["DOI:10.1/abc", "DOI:10.1/missing"]


@responses.activate
def test_ids_accepts_doi_urls():
    responses.post(S2 + "/paper/batch", json=[{"corpusId": 4, "title": "D", "year": 2022}, {"corpusId": 5, "title": "E", "year": 2023}])
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["ids", "https://doi.org/10.1/abc", "doi.org/10.1/def", "--run", tmp])
        assert code == 0, out
        assert json.loads(responses.calls[0].request.body)["ids"] == ["DOI:10.1/abc", "DOI:10.1/def"]


@responses.activate
def test_ids_with_nothing_resolved_fails():
    responses.get(S2 + "/paper/search/match", status=404, json={"error": "Title match not found"})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["ids", "No Such Paper", "--run", tmp])
        assert (code == 1) and (candidate_files(tmp) == []), (code, out)


@responses.activate
def test_rate_limited_after_retries():
    responses.get(S2 + "/paper/search", status=429, json={"message": "Too Many Requests"})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["s2-search", "q", "--run", tmp])
        assert (code == 1) and ("rate-limited" in out) and ("API key" in out), (code, out)
        assert len(responses.calls) == 6, len(responses.calls)


@responses.activate
def test_api_key_header_sent_when_set():
    responses.get(S2 + "/paper/search", json={"total": 0, "data": []})
    with tempfile.TemporaryDirectory() as tmp:
        cli(["s2-search", "q", "--run", tmp], env={"S2_API_KEY": "k"})
        assert responses.calls[0].request.headers["x-api-key"] == "k"


@responses.activate
def test_s2_search_open_access_filter_and_limit():
    responses.get(S2 + "/paper/search", json={"total": 3, "data": [
        {"corpusId": 1, "title": "A", "year": 2001}, {"corpusId": 2, "title": "B", "year": 2002},
        {"corpusId": 3, "title": "C", "year": 2003}]})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["s2-search", "gain control", "--limit", "2", "--open-access", "--run", tmp])
        assert code == 0, out
        assert [c["corpus_id"] for c in latest_candidates(tmp)["candidates"]] == ["1", "2"]
        assert "openAccessPdf" in responses.calls[0].request.params, responses.calls[0].request.params


@responses.activate
def test_download_saves_pdfs_and_reports_failures():
    responses.post(S2 + "/paper/batch", json=[
        {"corpusId": 1, "openAccessPdf": {"url": "https://arxiv.org/pdf/1.pdf"}},
        {"corpusId": 2, "openAccessPdf": {"url": "https://publisher.example/2.pdf"}},
        {"corpusId": 3, "openAccessPdf": None}])
    responses.get("https://arxiv.org/pdf/1.pdf", body=b"%PDF-1.7 fake")
    responses.get("https://publisher.example/2.pdf", body=b"<html>Access denied</html>")
    with tempfile.TemporaryDirectory() as tmp:
        cands = papers.save_candidates(tmp, "ids", "x", [{"corpus_id": c, "title": c, "year": None} for c in ("1", "2", "3")])
        code, out = cli(["download", str(cands), "--run", tmp])
        assert code == 0, out
        assert os.listdir(os.path.join(tmp, "pdfs")) == ["1.pdf"], os.listdir(os.path.join(tmp, "pdfs"))
        assert ("2" in out) and ("3" in out) and ("not a PDF" in out) and ("no open-access PDF" in out), out


@responses.activate
def test_s2_search_asks_for_300_candidates_by_default():
    # Many papers have no open-access full text, so a 100-paper target needs more candidates than that.
    page = [{"corpusId": i, "title": str(i), "year": None} for i in range(100)]
    responses.get(S2 + "/paper/search", json={"total": 1000, "data": page})
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["s2-search", "q", "--run", tmp])
        assert code == 0, out
        assert (len(latest_candidates(tmp)["candidates"]) == 300) and (len(responses.calls) == 3), len(responses.calls)


@responses.activate
def test_author_asks_for_300_papers_by_default():
    responses.get(S2 + "/author/123/papers", json={"data": [{"corpusId": 7, "title": "T", "year": 2019}]})
    with tempfile.TemporaryDirectory() as tmp:
        cli(["author", "123", "--run", tmp])
        assert responses.calls[0].request.params["limit"] == "300", responses.calls[0].request.params


@responses.activate
def test_ids_sends_batches_of_at_most_500():
    def batch(request):
        ids = json.loads(request.body)["ids"]
        assert len(ids) <= 500, len(ids)
        return (200, {}, json.dumps([{"corpusId": int(i.split("/")[-1]), "title": i, "year": None} for i in ids]))
    responses.add_callback(responses.POST, S2 + "/paper/batch", callback=batch)
    with tempfile.TemporaryDirectory() as tmp:
        code, out = cli(["ids"] + ["10.1/" + str(i) for i in range(501)] + ["--run", tmp])
        assert code == 0, out
        assert (len(responses.calls) == 2) and (len(latest_candidates(tmp)["candidates"]) == 501), len(responses.calls)


def test_convert_without_pymupdf4llm_says_how_to_install():
    saved = sys.modules.get("pymupdf4llm")
    sys.modules["pymupdf4llm"] = None   # makes `import pymupdf4llm` raise ImportError
    try:
        with tempfile.TemporaryDirectory() as tmp:
            code, out = cli(["convert", tmp, "--run", tmp])
            assert (code == 1) and ("pip install pymupdf4llm" in out), (code, out)
    finally:
        sys.modules.pop("pymupdf4llm")
        if saved is not None:
            sys.modules["pymupdf4llm"] = saved


def test_convert_writes_markdown_and_never_overwrites():
    saved = sys.modules.get("pymupdf4llm")
    sys.modules["pymupdf4llm"] = types.SimpleNamespace(to_markdown=lambda path: "# " + os.path.basename(path))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pdfs = os.path.join(tmp, "in")
            os.makedirs(pdfs)
            for name in ("a.pdf", "b.pdf"):
                open(os.path.join(pdfs, name), "wb").close()
            os.makedirs(os.path.join(tmp, "markdown"))
            with open(os.path.join(tmp, "markdown", "a.md"), "w") as f:
                f.write("kept")
            code, out = cli(["convert", pdfs, "--run", tmp])
            assert code == 0, out
            with open(os.path.join(tmp, "markdown", "a.md")) as f:
                assert f.read() == "kept"
            with open(os.path.join(tmp, "markdown", "b.md")) as f:
                assert f.read() == "# b.pdf"
    finally:
        sys.modules.pop("pymupdf4llm")
        if saved is not None:
            sys.modules["pymupdf4llm"] = saved


def test_convert_reports_a_bad_pdf_and_converts_the_rest():
    def to_markdown(path):
        if path.endswith("bad.pdf"):
            raise RuntimeError("cannot open broken document")
        return "# " + os.path.basename(path)
    saved = sys.modules.get("pymupdf4llm")
    sys.modules["pymupdf4llm"] = types.SimpleNamespace(to_markdown=to_markdown)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pdfs = os.path.join(tmp, "in")
            os.makedirs(pdfs)
            for name in ("a.pdf", "bad.pdf", "c.pdf"):
                open(os.path.join(pdfs, name), "wb").close()
            code, out = cli(["convert", pdfs, "--run", tmp])
            assert code == 0, out
            assert sorted(os.listdir(os.path.join(tmp, "markdown"))) == ["a.md", "c.md"]
            assert ("bad.pdf" in out) and ("cannot open broken document" in out), out
    finally:
        sys.modules.pop("pymupdf4llm")
        if saved is not None:
            sys.modules["pymupdf4llm"] = saved


def main():
    print("TestSkillPapers.py")
    tests = [test_paperfinder_ranks_by_relevance_and_top_n, test_paperfinder_with_no_results_prints_the_narrative,
             test_save_never_overwrites, test_ambiguous_author_exits_2_and_writes_nothing, test_author_id_skips_search,
             test_ids_reports_unresolved_and_saves_the_rest, test_ids_accepts_doi_urls, test_ids_with_nothing_resolved_fails,
             test_rate_limited_after_retries, test_api_key_header_sent_when_set, test_s2_search_open_access_filter_and_limit,
             test_s2_search_asks_for_300_candidates_by_default, test_author_asks_for_300_papers_by_default,
             test_ids_sends_batches_of_at_most_500,
             test_download_saves_pdfs_and_reports_failures, test_convert_without_pymupdf4llm_says_how_to_install,
             test_convert_writes_markdown_and_never_overwrites,
             test_convert_reports_a_bad_pdf_and_converts_the_rest]
    for test in tests:
        test()
        print("  " + test.__name__ + ": OK")
    print("TestSkillPapers.py: " + str(len(tests)) + " test(s) passed")
    return 0


if (__name__ == "__main__"):
    sys.exit(main())

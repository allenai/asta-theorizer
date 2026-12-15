"""Deterministic unit test for Mistral OCR failure classification and logging.

Covers the structured `MISTRAL_OCR_ERROR` / `MISTRAL_OCR_OK` lines added so that a billing
refusal (402), a rate limit, a bad PDF and a Mistral-side outage are distinguishable in the
logs instead of all collapsing to one generic "Error processing PDF" line, which is what let a
whole run of 402s go unnoticed.

The Mistral SDK is stubbed, so this runs without network access or an API key:

    .venv/bin/python tests/test_mistral_ocr_error_logging.py
"""

import io
import logging
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# --- Stub the Mistral SDK -------------------------------------------------------------------
# Mirrors the real shape MistralOCRStore depends on: `mistralai.Mistral` and the
# `mistralai.models.MistralError` base class carrying `status_code`.

class _StubMistralError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.message = message
        self.status_code = status_code

    def __str__(self):
        return self.message


class _StubMistral:
    def __init__(self, api_key=None):
        self.ocr = types.SimpleNamespace(process=None)


if "mistralai" not in sys.modules:
    _stub_root = types.ModuleType("mistralai")
    _stub_root.Mistral = _StubMistral
    _stub_models = types.ModuleType("mistralai.models")
    _stub_models.MistralError = _StubMistralError
    _stub_root.models = _stub_models
    sys.modules["mistralai"] = _stub_root
    sys.modules["mistralai.models"] = _stub_models

import MistralOCRStore as M  # noqa: E402


def _store():
    """An OCR store with the network, throttle and cache stubbed out."""
    store = M.MistralOCRStore(api_key="test-key", generation_id="gen-20260831-14f9b043")
    store._ocr_throttle = types.SimpleNamespace(wait=lambda url: None)
    store.load_cache = lambda url: None
    store.save_cache = lambda url, response_json: M.MistralOCRStore.get_markdown_from_ocr_response(store, response_json)
    return store


def _run_process_pdf(store, url="https://arxiv.org/pdf/2001.02007.pdf"):
    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    handler.setFormatter(logging.Formatter("%(message)s"))
    previous_level = M.logger.level
    M.logger.setLevel(logging.INFO)
    M.logger.addHandler(handler)
    try:
        result = store.process_pdf(url)
    finally:
        M.logger.removeHandler(handler)
        M.logger.setLevel(previous_level)
    return result, captured.getvalue()


def test_extract_http_status_prefers_the_sdk_attribute():
    assert M.extract_http_status(_StubMistralError("boom", 402)) == 402


def test_extract_http_status_falls_back_to_the_message():
    # A wrapped/re-raised SDK error keeps the status only in its rendered message.
    wrapped = RuntimeError('API error occurred: Status 429. Body: {"detail":"rate limited"}')
    assert M.extract_http_status(wrapped) == 429


def test_extract_http_status_is_none_without_a_response():
    assert M.extract_http_status(OSError("connection reset by peer")) is None


def test_classify_ocr_error_separates_the_actionable_failures():
    cases = {
        401: "auth_or_billing",
        402: "auth_or_billing",
        403: "auth_or_billing",
        429: "rate_limit",
        404: "client_error",
        413: "client_error",
        500: "server_error",
        503: "server_error",
    }
    for status_code, expected_category in cases.items():
        error = _StubMistralError("boom", status_code)
        status, category = M.classify_ocr_error(status_code, error)
        assert status == str(status_code), f"{status_code}: got status {status}"
        assert category == expected_category, f"{status_code}: got category {category}"


def test_classify_ocr_error_labels_transport_failures_as_network():
    class ConnectTimeout(Exception):
        pass

    status, category = M.classify_ocr_error(None, ConnectTimeout("timed out"))
    assert (status, category) == ("none", "network")


def test_classify_ocr_error_labels_anything_else_as_unexpected():
    status, category = M.classify_ocr_error(None, ValueError("not an HTTP failure at all"))
    assert (status, category) == ("none", "unexpected")


def test_process_pdf_logs_a_greppable_line_for_a_billing_refusal():
    store = _store()

    def _refuse(**kwargs):
        raise _StubMistralError(
            'API error occurred: Status 402. Body: {"detail":"Check your subscription on '
            'https://admin.mistral.ai/subscription"}',
            402,
        )

    store.client.ocr.process = _refuse
    result, output = _run_process_pdf(store)

    assert result is None, "a refused OCR call must still return None to the caller"
    line = next((l for l in output.splitlines() if l.startswith(M.LOG_TOKEN_OCR_ERROR)), None)
    assert line is not None, f"no {M.LOG_TOKEN_OCR_ERROR} line emitted:\n{output}"
    assert "status=402" in line, line
    assert "category=auth_or_billing" in line, line
    assert "generation_id=gen-20260831-14f9b043" in line, line
    assert "url=https://arxiv.org/pdf/2001.02007.pdf" in line, line
    assert "Check your subscription" in line, line


def test_process_pdf_logs_the_same_shape_for_a_non_sdk_failure():
    # The generic catch stays, but a failure mode we didn't anticipate is now visible too.
    store = _store()

    def _explode(**kwargs):
        raise ValueError("unexpected response shape")

    store.client.ocr.process = _explode
    result, output = _run_process_pdf(store)

    assert result is None
    line = next((l for l in output.splitlines() if l.startswith(M.LOG_TOKEN_OCR_ERROR)), None)
    assert line is not None, f"no {M.LOG_TOKEN_OCR_ERROR} line emitted:\n{output}"
    assert "status=none" in line, line
    assert "category=unexpected" in line, line
    assert "error_type=ValueError" in line, line


def test_process_pdf_logs_a_success_line_so_the_error_rate_has_a_denominator():
    store = _store()
    page = {"markdown": "# Title\n\n" + ("Some extracted body text. " * 8).strip()}
    store.client.ocr.process = lambda **kwargs: types.SimpleNamespace(dict=lambda: {"pages": [page]})

    result, output = _run_process_pdf(store)

    assert result == page["markdown"]
    line = next((l for l in output.splitlines() if l.startswith(M.LOG_TOKEN_OCR_OK)), None)
    assert line is not None, f"no {M.LOG_TOKEN_OCR_OK} line emitted:\n{output}"
    assert "pages=1" in line, line
    assert "generation_id=gen-20260831-14f9b043" in line, line
    assert M.LOG_TOKEN_OCR_ERROR not in output, "a successful call must not log an error line"


def test_log_detail_is_single_line_and_bounded():
    detail = M._log_detail(RuntimeError("a\nb\n" + "x" * 5000))
    assert "\n" not in detail, "a multi-line body would break one-line log parsing"
    assert len(detail) <= M._MAX_DETAIL_LEN + len("...(truncated)")


# --- When Mistral cannot fetch a link, Theorizer downloads the PDF and sends the file -----------

import base64  # noqa: E402

import responses  # noqa: E402

PDF_URL = "https://publisher.example/paper.pdf"
PDF_BYTES = b"%PDF-1.7\n" + b"0" * 2000
PAPER_TEXT = "# A paper\n\n" + ("Sleep loss impairs working memory updating. " * 6).strip()


def _cannot_fetch(url):
    return _StubMistralError(
        'API error occurred: Status 400. Body: {"message":"File could not be fetched from url \'' + url + '\': upstream returned HTTP 403","code":"3310"}',
        400,
    )


def _page(markdown):
    return types.SimpleNamespace(dict=lambda: {"pages": [{"markdown": markdown}]})


def _ocr_reading_only_files(sent):
    # Mistral as a publisher sees it: it cannot fetch the link, but reads a file sent to it
    def process(**kwargs):
        url = kwargs["document"]["document_url"]
        sent.append(url)
        if url.startswith("data:application/pdf;base64,") or url.startswith("https://signed.example/"):
            return _page(PAPER_TEXT)
        raise _cannot_fetch(url)
    return process


def test_a_link_mistral_cannot_fetch_is_downloaded_and_sent_as_a_file():
    store = _store()
    sent = []
    store.client.ocr.process = _ocr_reading_only_files(sent)
    with responses.RequestsMock() as mock:
        mock.add(responses.GET, PDF_URL, body=PDF_BYTES, content_type="application/pdf")
        result, output = _run_process_pdf(store, PDF_URL)
    assert result == PAPER_TEXT, result
    assert (sent[0] == PDF_URL) and (sent[1] == "data:application/pdf;base64," + base64.b64encode(PDF_BYTES).decode()), [u[:60] for u in sent]
    assert M.LOG_TOKEN_OCR_OK in output, output


def test_a_link_that_gives_a_web_page_is_downloaded():
    store = _store()
    sent = []

    def process(**kwargs):
        url = kwargs["document"]["document_url"]
        sent.append(url[:30])
        if url == PDF_URL:
            return _page("<!DOCTYPE html><html><body>" + "x" * 500 + "</body></html>")
        return _page(PAPER_TEXT)

    store.client.ocr.process = process
    with responses.RequestsMock() as mock:
        mock.add(responses.GET, PDF_URL, body=PDF_BYTES, content_type="application/pdf")
        result, _ = _run_process_pdf(store, PDF_URL)
    assert (result == PAPER_TEXT) and (len(sent) == 2), sent


def test_a_link_mistral_reads_is_not_downloaded():
    store = _store()
    store.client.ocr.process = lambda **kwargs: _page(PAPER_TEXT)
    with responses.RequestsMock() as mock:    # no routes: any download would fail the test
        result, _ = _run_process_pdf(store, PDF_URL)
        calls = len(mock.calls)
    assert (result == PAPER_TEXT) and (calls == 0), calls


def test_a_download_that_is_not_a_pdf_fails_with_both_reasons():
    store = _store()
    sent = []
    store.client.ocr.process = _ocr_reading_only_files(sent)
    with responses.RequestsMock() as mock:
        mock.add(responses.GET, PDF_URL, status=403, body="<html>Access denied</html>", content_type="text/html")
        result, output = _run_process_pdf(store, PDF_URL)
    assert (result is None) and (len(sent) == 1), sent
    error = next((l for l in output.splitlines() if l.startswith(M.LOG_TOKEN_OCR_ERROR)), "")
    assert ("status=400" in error) and ("could not be fetched" in error), output
    assert ("download" in output) and ("HTTP 403" in output), output


def test_a_billing_refusal_is_not_tried_again_by_download():
    store = _store()

    def refuse(**kwargs):
        raise _StubMistralError('API error occurred: Status 402. Body: {"detail":"Check your subscription"}', 402)

    store.client.ocr.process = refuse
    with responses.RequestsMock() as mock:    # no routes: a download would fail the test
        result, _ = _run_process_pdf(store, PDF_URL)
        calls = len(mock.calls)
    assert (result is None) and (calls == 0), calls


def test_a_large_download_is_uploaded_and_the_upload_deleted():
    store = _store()
    sent, deleted = [], []
    store.client.ocr.process = _ocr_reading_only_files(sent)
    store.client.files = types.SimpleNamespace(
        upload=lambda file, purpose: types.SimpleNamespace(id="file-1"),
        get_signed_url=lambda file_id: types.SimpleNamespace(url="https://signed.example/" + file_id),
        delete=lambda file_id: deleted.append(file_id),
    )
    saved = M.MAX_INLINE_PDF_MB
    M.MAX_INLINE_PDF_MB = 0.001
    try:
        with responses.RequestsMock() as mock:
            mock.add(responses.GET, PDF_URL, body=PDF_BYTES, content_type="application/pdf")
            result, _ = _run_process_pdf(store, PDF_URL)
    finally:
        M.MAX_INLINE_PDF_MB = saved
    assert (result == PAPER_TEXT) and (sent[-1] == "https://signed.example/file-1") and (deleted == ["file-1"]), (sent, deleted)


def test_downloads_say_they_are_theorizer():
    store = _store()
    store.client.ocr.process = _ocr_reading_only_files([])
    with responses.RequestsMock() as mock:
        mock.add(responses.GET, PDF_URL, body=PDF_BYTES, content_type="application/pdf")
        _run_process_pdf(store, PDF_URL)
        agent = mock.calls[0].request.headers.get("User-Agent", "")
    assert agent.startswith("Theorizer") and ("github.com/allenai/asta-theorizer" in agent), agent


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except Exception as e:
                failures += 1
                print(f"FAIL  {name}: {e}")
    print(f"\n{'FAILED' if failures else 'OK'} ({failures} failure(s))")
    sys.exit(1 if failures else 0)

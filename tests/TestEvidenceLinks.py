# TestEvidenceLinks.py
# The HTML export marks a cited evidence ID with no extraction record as missing, counts it, and
# warns at the end of the export.  Before, such an ID fell back to a link to a file named after the
# ID, which doesn't exist, so the page showed a dead link and nothing said so.
#
# Runs offline.  No API keys, no LLM calls, no cost.
#
#     python tests/TestEvidenceLinks.py

import contextlib
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import theorizer as th  # noqa: F401  (puts the engine modules on the path)

import ExportTheoryStoreAsHTML
import ExportTheoryStoreAsHTML_NoPaperstore
import ExportTheoryStoreAsHTML_NoPaperstore_attribution

EXPORTERS = [ExportTheoryStoreAsHTML, ExportTheoryStoreAsHTML_NoPaperstore, ExportTheoryStoreAsHTML_NoPaperstore_attribution]

MAP = {"e2232.0": "extraction-result-2232", "e2232.1": "extraction-result-2232"}
EVIDENCE = [{"text": "A finding.", "uuids": ["e2232.0", "e2232.5"]}]


#
#   Tests
#

def test_a_mapped_id_links_to_its_extraction_result(directory):
    for exporter in EXPORTERS:
        exporter.UNMAPPED_EVIDENCE_IDS.clear()
        html = exporter.format_evidence_list(EVIDENCE, "../results/", MAP)
        assert '<a href="../results/extraction-result-2232.html#e2232.0" class="evidence-link">[e2232.0]</a>' in html, exporter.__name__


def test_an_unmapped_id_is_marked_missing_and_not_linked(directory):
    for exporter in EXPORTERS:
        exporter.UNMAPPED_EVIDENCE_IDS.clear()
        html = exporter.format_evidence_list(EVIDENCE, "../results/", MAP)
        assert "e2232.5.html" not in html, exporter.__name__ + " still links to a file that doesn't exist"
        assert "[e2232.5: not in this export]" in html, exporter.__name__
        assert exporter.UNMAPPED_EVIDENCE_IDS == {"e2232.5": 1}, exporter.__name__


def test_without_a_map_links_are_unchanged(directory):
    for exporter in EXPORTERS:
        exporter.UNMAPPED_EVIDENCE_IDS.clear()
        html = exporter.format_evidence_list(EVIDENCE, "../results/", None)
        assert '<a href="../results/e2232.5.html#e2232.5" class="evidence-link">[e2232.5]</a>' in html, exporter.__name__
        assert exporter.UNMAPPED_EVIDENCE_IDS == {}, exporter.__name__


def test_the_attribution_block_marks_missing_ids_too(directory):
    exporter = ExportTheoryStoreAsHTML_NoPaperstore_attribution
    exporter.UNMAPPED_EVIDENCE_IDS.clear()
    attribution = [{"sentence": "A law.", "supporting_evidence": [{"what_it_says": "It says so.", "uuid": "e2232.5"}], "inference_description": "Direct."}]
    html = exporter.format_attribution(attribution, "../results/", MAP)
    assert "e2232.5.html" not in html
    assert exporter.UNMAPPED_EVIDENCE_IDS == {"e2232.5": 1}


def test_the_export_warns_with_the_count(directory):
    for exporter in EXPORTERS:
        exporter.UNMAPPED_EVIDENCE_IDS.clear()
        exporter.format_evidence_list(EVIDENCE + EVIDENCE, "../results/", MAP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exporter.report_unmapped_evidence_ids()
        assert "WARNING: 2 evidence citation(s) to 1 ID(s)" in out.getvalue(), exporter.__name__
        assert "e2232.5" in out.getvalue(), exporter.__name__


def test_no_warning_when_every_id_is_mapped(directory):
    for exporter in EXPORTERS:
        exporter.UNMAPPED_EVIDENCE_IDS.clear()
        exporter.format_evidence_list([{"text": "A finding.", "uuids": ["e2232.0"]}], "../results/", MAP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exporter.report_unmapped_evidence_ids()
        assert out.getvalue() == "", exporter.__name__


def main():
    print("TestEvidenceLinks.py")
    tests = [
        test_a_mapped_id_links_to_its_extraction_result,
        test_an_unmapped_id_is_marked_missing_and_not_linked,
        test_without_a_map_links_are_unchanged,
        test_the_attribution_block_marks_missing_ids_too,
        test_the_export_warns_with_the_count,
        test_no_warning_when_every_id_is_mapped,
    ]
    for test in tests:
        directory = tempfile.mkdtemp()
        try:
            test(directory)
            print("  " + test.__name__ + ": OK")
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    print("TestEvidenceLinks.py: " + str(len(tests)) + " test(s) passed")
    return 0


if (__name__ == "__main__"):
    sys.exit(main())

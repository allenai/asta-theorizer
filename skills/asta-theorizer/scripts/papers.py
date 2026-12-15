#!/usr/bin/env python3
"""Turn any paper source into the candidates Pipeline.fetch_papers() takes, saved in the run directory.

    papers.py paperfinder RESULT_JSON [--top N]      --run RUN_DIR   # `asta literature interactive|find -o` output
    papers.py s2-search "QUERY" [--limit N] [--open-access] --run RUN_DIR
    papers.py author "NAME_OR_ID" [--limit N]        --run RUN_DIR   # exits 2, listing them, if a name matches several authors
    papers.py ids ITEM... | --from FILE              --run RUN_DIR   # DOIs, ARXIV:/CorpusId:/PMID: ids, S2 paper ids, or titles
    papers.py download CANDIDATES_JSON               --run RUN_DIR   # open-access PDFs -> RUN_DIR/pdfs/<corpus_id>.pdf
    papers.py convert PDF_DIR                        --run RUN_DIR   # PDFs -> RUN_DIR/markdown/<stem>.md with pymupdf4llm

Every command that finds papers writes RUN_DIR/papers/candidates-NNN-<source>.json, numbered on from
the last one (nothing is overwritten), and prints its path:

    {"source": ..., "input": ..., "created": ..., "candidates": [{"corpus_id", "title", "year"}], "unresolved": [...]}

`candidates` is in ranked order; pass it to th.Pipeline.fetch_papers().  Semantic Scholar is called with
the key in SEMANTIC_SCHOLAR_API_KEY or S2_API_KEY when one is set.
"""

import argparse
import datetime
import json
import os
import pathlib
import re
import sys
import time

import requests

S2 = "https://api.semanticscholar.org/graph/v1"
PAPER_FIELDS = "title,year,corpusId"
BACKOFF_SECONDS = (1, 2, 4, 8, 16)
BATCH_SIZE = 500   # the most ids /paper/batch takes in one request
DEFAULT_CANDIDATES = 300   # many papers have no open-access full text, so ask for more than a 100-paper target
ID_PREFIXES = ("DOI:", "ARXIV:", "CORPUSID:", "PMID:", "PMCID:", "MAG:", "ACL:", "URL:")


class RateLimited(Exception):
    pass


class AmbiguousAuthor(Exception):
    def __init__(self, matches):
        super().__init__(str(len(matches)) + " authors match")
        self.matches = matches


class NoResults(Exception):
    pass


# ── Semantic Scholar ─────────────────────────────────────────────────────

def headers():
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def s2_request(method, path, params=None, body=None, sleep=time.sleep):
    """One Semantic Scholar call, retried on 429 and 5xx.  Returns the response (a 404 included)."""
    response = None
    for attempt in range(len(BACKOFF_SECONDS) + 1):
        response = requests.request(method, S2 + path, params=params, json=body, headers=headers(), timeout=60)
        if (response.status_code != 429) and (response.status_code < 500):
            return response
        if attempt < len(BACKOFF_SECONDS):
            sleep(BACKOFF_SECONDS[attempt])
    if response.status_code == 429:
        raise RateLimited(path)
    response.raise_for_status()
    return response


def s2_batch(ids, fields, sleep=time.sleep):
    """/paper/batch for any number of ids, in requests of at most BATCH_SIZE; one result (or None) per id."""
    found = []
    for start in range(0, len(ids), BATCH_SIZE):
        chunk = ids[start:start + BATCH_SIZE]
        response = s2_request("POST", "/paper/batch", params={"fields": fields}, body={"ids": chunk}, sleep=sleep)
        response.raise_for_status()
        found += response.json()
    return found


def s2_get(path, params, sleep=time.sleep):
    response = s2_request("GET", path, params=params, sleep=sleep)
    response.raise_for_status()
    return response.json()


def candidate(paper):
    return {"corpus_id": str(paper["corpusId"]), "title": paper.get("title"), "year": paper.get("year")}


def with_corpus_id(found):
    return [candidate(p) for p in found if p and p.get("corpusId") is not None]


# ── sources ──────────────────────────────────────────────────────────────

def load_paperfinder(path, top=None):
    """Paper Finder's results, best first. The asta CLI writes them in no particular order (it reads
    them from a dict of entities), so rank by relevanceScore; unscored papers go last."""
    with open(path) as f:
        result = json.load(f)
    results = result.get("results") or []
    ranked = sorted(results, key=lambda paper: -(paper.get("relevanceScore") or 0.0))    # stable: ties keep file order
    found = with_corpus_id(ranked)
    if not found:
        raise NoResults(result.get("narrative") or "Paper Finder returned no papers.")
    return found[:top] if top else found


def s2_search(query, limit, open_access, sleep=time.sleep):
    found, offset = [], 0
    while len(found) < limit:
        params = {"query": query, "fields": PAPER_FIELDS, "limit": min(100, limit - len(found)), "offset": offset}
        if open_access:
            params["openAccessPdf"] = ""
        page = s2_get("/paper/search", params, sleep=sleep).get("data") or []
        found += with_corpus_id(page)
        offset += len(page)
        if (not page) or (offset >= 1000):
            break
    return found[:limit]


def author_papers(name_or_id, limit, sleep=time.sleep):
    author_id = name_or_id.strip()
    if not author_id.isdigit():
        matches = s2_get("/author/search", {"query": author_id, "fields": "name,affiliations,paperCount,hIndex"},
                         sleep=sleep).get("data") or []
        if not matches:
            raise NoResults("No Semantic Scholar author matches " + repr(name_or_id) + ".")
        if len(matches) > 1:
            raise AmbiguousAuthor(matches)
        author_id = matches[0]["authorId"]
    page = s2_get("/author/" + author_id + "/papers", {"fields": PAPER_FIELDS, "limit": min(1000, limit)}, sleep=sleep)
    return with_corpus_id(page.get("data") or [])[:limit]


def as_paper_id(item):
    """A batch-endpoint id for an item, or None when the item is a title."""
    text = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", item.strip(), flags=re.IGNORECASE)
    if text.upper().startswith(ID_PREFIXES):
        prefix, rest = text.split(":", 1)
        return ("CorpusId" if prefix.upper() == "CORPUSID" else prefix.upper()) + ":" + rest.strip()
    if re.fullmatch(r"10\.\S+/\S+", text):
        return "DOI:" + text
    if re.fullmatch(r"[0-9a-f]{40}", text):
        return text
    return None


def resolve_ids(items, sleep=time.sleep):
    """(candidates, unresolved): ids through the batch endpoint, titles through title match, in input order."""
    ids = [(item, as_paper_id(item)) for item in items]
    by_item = {}
    batch = [(item, pid) for item, pid in ids if pid]
    if batch:
        for (item, _), paper in zip(batch, s2_batch([pid for _, pid in batch], PAPER_FIELDS, sleep=sleep), strict=True):
            by_item[item] = paper
    for item, pid in ids:
        if pid is None:
            response = s2_request("GET", "/paper/search/match", params={"query": item, "fields": PAPER_FIELDS}, sleep=sleep)
            if response.status_code == 404:
                by_item[item] = None
            else:
                response.raise_for_status()
                by_item[item] = (response.json().get("data") or [None])[0]
    found, unresolved = [], []
    for item, _ in ids:
        paper = by_item.get(item)
        if paper and paper.get("corpusId") is not None:
            found.append(candidate(paper))
        else:
            unresolved.append(item)
    return found, unresolved


# ── saving ───────────────────────────────────────────────────────────────

def next_path(folder, stem_prefix, suffix):
    folder.mkdir(parents=True, exist_ok=True)
    taken = [int(m.group(1)) for p in folder.iterdir() if (m := re.match(r"candidates-(\d{3})-", p.name))]
    return folder / ("candidates-%03d-%s%s" % (max(taken, default=0) + 1, stem_prefix, suffix))


def save_candidates(run_dir, source, input, candidates, unresolved=()):
    path = next_path(pathlib.Path(run_dir) / "papers", source, ".json")
    doc = {"source": source, "input": input, "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "candidates": list(candidates), "unresolved": list(unresolved)}
    with open(path, "x") as f:
        json.dump(doc, f, indent=2)
    return path


# ── PDFs, for runs without Mistral OCR ───────────────────────────────────

def download(candidates_path, run_dir, sleep=time.sleep):
    with open(candidates_path) as f:
        ids = [c["corpus_id"] for c in json.load(f)["candidates"]]
    records = s2_batch(["CorpusId:" + i for i in ids], "corpusId,openAccessPdf", sleep=sleep)
    folder = pathlib.Path(run_dir) / "pdfs"
    folder.mkdir(parents=True, exist_ok=True)
    saved, failed = [], []
    for corpus_id, paper in zip(ids, records, strict=True):
        url = ((paper or {}).get("openAccessPdf") or {}).get("url")
        target = folder / (corpus_id + ".pdf")
        if target.exists():
            saved.append(target)
            continue
        if not url:
            failed.append((corpus_id, "no open-access PDF"))
            continue
        try:
            body = requests.get(url, timeout=120, headers={"User-Agent": "asta-theorizer-skill"}).content
        except requests.RequestException as e:
            failed.append((corpus_id, "download failed: " + type(e).__name__))
            continue
        if not body.startswith(b"%PDF"):
            failed.append((corpus_id, "not a PDF (the site likely refused the download): " + url))
            continue
        target.write_bytes(body)
        saved.append(target)
    return saved, failed


def convert(pdf_dir, run_dir):
    import pymupdf4llm
    folder = pathlib.Path(run_dir) / "markdown"
    folder.mkdir(parents=True, exist_ok=True)
    written, kept, failed = [], [], []
    for pdf in sorted(pathlib.Path(pdf_dir).glob("*.pdf")):
        target = folder / (pdf.stem + ".md")
        if target.exists():
            kept.append(target)
            continue
        try:
            text = pymupdf4llm.to_markdown(str(pdf))
        except Exception as e:   # one unreadable PDF must not stop the rest
            failed.append((pdf.name, str(e) or type(e).__name__))
            continue
        target.write_text(text)
        written.append(target)
    return written, kept, failed


# ── command line ─────────────────────────────────────────────────────────

def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("paperfinder")
    s.add_argument("result")
    s.add_argument("--top", type=int)
    s = sub.add_parser("s2-search")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=DEFAULT_CANDIDATES)
    s.add_argument("--open-access", action="store_true")
    s = sub.add_parser("author")
    s.add_argument("name_or_id")
    s.add_argument("--limit", type=int, default=DEFAULT_CANDIDATES)
    s = sub.add_parser("ids")
    s.add_argument("items", nargs="*")
    s.add_argument("--from", dest="from_file")
    s = sub.add_parser("download")
    s.add_argument("candidates")
    s = sub.add_parser("convert")
    s.add_argument("pdf_dir")
    for s in sub.choices.values():
        s.add_argument("--run", required=True, help="the run directory")
    return p


def report_saved(path, candidates, unresolved=()):
    print("Saved " + str(len(candidates)) + " candidate(s): " + str(path))
    for item in unresolved:
        print("  not found: " + item)


def main(argv=None, sleep=time.sleep):
    args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "paperfinder":
            found = load_paperfinder(args.result, args.top)
            report_saved(save_candidates(args.run, "paperfinder", args.result, found), found)
        elif args.command == "s2-search":
            found = s2_search(args.query, args.limit, args.open_access, sleep=sleep)
            if not found:
                print("Semantic Scholar found no papers for " + repr(args.query) + ".")
                return 1
            report_saved(save_candidates(args.run, "s2-search", args.query, found), found)
        elif args.command == "author":
            found = author_papers(args.name_or_id, args.limit, sleep=sleep)
            if not found:
                print("That author has no papers with a corpus id on Semantic Scholar.")
                return 1
            report_saved(save_candidates(args.run, "author", args.name_or_id, found), found)
        elif args.command == "ids":
            items = list(args.items)
            if args.from_file:
                with open(args.from_file) as f:
                    items += [line.strip() for line in f if line.strip()]
            found, unresolved = resolve_ids(items, sleep=sleep)
            if not found:
                print("None of the " + str(len(items)) + " item(s) were found on Semantic Scholar.")
                return 1
            report_saved(save_candidates(args.run, "ids", ", ".join(items), found, unresolved), found, unresolved)
        elif args.command == "download":
            saved, failed = download(args.candidates, args.run, sleep=sleep)
            print("Downloaded " + str(len(saved)) + " PDF(s) to " + str(pathlib.Path(args.run) / "pdfs"))
            for corpus_id, why in failed:
                print("  " + corpus_id + ": " + why)
            return 0 if saved else 1
        elif args.command == "convert":
            try:
                written, kept, failed = convert(args.pdf_dir, args.run)
            except ImportError:
                print("Local conversion needs pymupdf4llm: uv pip install pymupdf4llm (AGPL licence).")
                return 1
            print("Converted " + str(len(written)) + " PDF(s) to " + str(pathlib.Path(args.run) / "markdown")
                  + ("; kept " + str(len(kept)) + " already converted" if kept else ""))
            for name, why in failed:
                print("  could not convert " + name + ": " + why)
            return 0 if (written or kept) else 1
    except AmbiguousAuthor as e:
        print("Several Semantic Scholar authors match; rerun with the author id:")
        for m in e.matches:
            print("  " + str(m.get("authorId")) + "  " + str(m.get("name")) + "  " + ", ".join(m.get("affiliations") or [])
                  + "  papers: " + str(m.get("paperCount")) + "  h-index: " + str(m.get("hIndex")))
        return 2
    except NoResults as e:
        print(str(e))
        return 1
    except RateLimited:
        print("Semantic Scholar rate-limited the request, even after retries. An API key raises the limit: "
              "https://www.semanticscholar.org/product/api#api-key-form")
        return 1
    except requests.RequestException as e:
        print("Semantic Scholar request failed: " + str(e))
        return 1
    return 0


if (__name__ == "__main__"):
    sys.exit(main())

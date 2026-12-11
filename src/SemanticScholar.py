# SemanticScholar.py
# Wrapper functions for Semantic Scholar API

import os
import json
import requests
import time
import random

from datetime import datetime


# Thread lock for saving the cache
from threading import Lock
THREAD_LOCK_CACHE = Lock()


# Relative to the working directory unless set; the library points it into the open project
# (theorizer.Legacy.point_engine_at()).
FILENAME_S2_CACHE = "s2_cache.json"

global_s2cache = None
global_num_cache_writes_since_save = 0


# Every Semantic Scholar request this process makes for papers goes through one gate.
#
# Semantic Scholar allows about one request a second, and without a key that allowance is shared
# with everyone else who has no key.  So requests from every thread take turns, S2_RATE_LIMIT
# seconds apart (1.1 by default; theorizer.Config.get_s2_seconds_between_requests() reads the same
# variable), with or without a key.  A refusal (429) or a server error pauses every request, not
# just the one refused, for the time the response asks (Retry-After) or the next BACKOFF_SECONDS
# step; the request is then tried again, until it has waited for longer than its patience, when it
# raises SemanticScholarUnavailable with the reason and what to do.
#
# Fetching looks a whole queue of papers up in one batch request (find_papers_by_corpusids), so a
# fetch of 100 papers needs one request, not one per paper.

S2_API = "https://api.semanticscholar.org/graph/v1"
KEY_FORM_URL = "https://www.semanticscholar.org/product/api#api-key-form"

# The fields kept for each paper.  Not citations or references: nothing in Theorizer reads them,
# and they made every response large.
PAPER_FIELDS = "paperId,corpusId,externalIds,url,title,abstract,venue,publicationVenue,year,referenceCount,citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,fieldsOfStudy,s2FieldsOfStudy,publicationTypes,publicationDate,journal,authors,tldr"

BATCH_SIZE = 500                            # Semantic Scholar's limit for /paper/batch
DEFAULT_SECONDS_BETWEEN_REQUESTS = 1.1
BACKOFF_SECONDS = (10, 20, 40, 60)          # waits after successive refusals; then 60 s each time
LOOKUP_PATIENCE_SECONDS = 600               # one paper, by id or title
BATCH_PATIENCE_SECONDS = 1800               # one batch, for a whole queue of papers
REQUEST_TIMEOUT_SECONDS = 120


class SemanticScholarUnavailable(Exception):
    # Semantic Scholar kept refusing a request (or failing) for longer than its patience
    pass


# The clock and sleep, as module functions so tests can replace them
def now():
    return time.time()


def sleep(seconds):
    time.sleep(seconds)


def seconds_between_requests():
    value = os.environ.get("S2_RATE_LIMIT")
    try:
        return float(value) if (value is not None) and (len(value.strip()) > 0) else DEFAULT_SECONDS_BETWEEN_REQUESTS
    except ValueError:
        return DEFAULT_SECONDS_BETWEEN_REQUESTS


class Gate:
    def __init__(self):
        self.lock = Lock()
        self.next_slot = 0.0        # the earliest time the next request may go
        self.paused_until = 0.0     # every request waits until then, after a refusal

    def wait_turn(self):
        # Take the next free turn; a pause that starts while waiting is waited out too
        while True:
            with self.lock:
                t = now()
                start = max(t, self.next_slot, self.paused_until)
                if (start <= t):
                    self.next_slot = t + seconds_between_requests()
                    return
            sleep(start - t)

    def pause(self, seconds):
        with self.lock:
            self.paused_until = max(self.paused_until, now() + seconds)


GATE = Gate()


def wait_after(response, attempt):
    # What a refused response asks for (Retry-After), else the next backoff step
    if (response is not None):
        try:
            return max(0.0, float(response.headers.get("Retry-After")))
        except (TypeError, ValueError):
            pass
    return BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]


def s2_request(method, path, api_key, describe, params=None, body=None, patience_seconds=LOOKUP_PATIENCE_SECONDS):
    # One request through the gate.  Returns the response unless it was refused (429), a server
    # error, or never arrived; those are retried, and past the patience they raise.
    headers = {"x-api-key": api_key} if api_key else {}
    started = now()
    attempt = 0
    while True:
        GATE.wait_turn()
        response, reason = None, None
        try:
            response = requests.request(method, S2_API + path, params=params, json=body, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
            if (response.status_code != 429) and (response.status_code < 500):
                return response
            reason = "HTTP " + str(response.status_code)
        except requests.RequestException as e:
            reason = type(e).__name__ + ": " + str(e)[:200]

        wait = wait_after(response, attempt)
        waited = now() - started
        if (waited + wait > patience_seconds):
            message = "Semantic Scholar kept refusing " + describe + " (" + reason + ") for " + str(round(waited)) + " s"
            if (not api_key):
                message += ". Without an API key, requests share one small allowance with everyone else who has no key, and Semantic Scholar refuses them while it is used up. Request a free key at " + KEY_FORM_URL + ", or try again later"
            else:
                message += ". Try again later"
            raise SemanticScholarUnavailable(message + ".")
        print("Semantic Scholar refused " + describe + " (" + reason + "): every request waits " + str(round(wait)) + " s before trying again (try " + str(attempt + 2) + ")", flush=True)
        GATE.pause(wait)
        attempt += 1


class SemanticScholar():
    def __init__(self, api_key=None):
        self.api_key = api_key
        # Try to load the cache file by using a faux query
        self.query_cache("init", "init", 0, None, None)


    # One paper lookup: paced when there is no key, with 429s waited out
    # Look up many papers by corpus id: one request per BATCH_SIZE papers.  Returns {corpus id
    # (str): record, or None for a paper Semantic Scholar does not know}.  Raises
    # SemanticScholarUnavailable when Semantic Scholar keeps refusing.
    def find_papers_by_corpusids(self, corpus_ids, patience_seconds=None):
        if (patience_seconds is None):
            patience_seconds = BATCH_PATIENCE_SECONDS
        ids = [str(c).strip() for c in corpus_ids]
        found = {}
        for start in range(0, len(ids), BATCH_SIZE):
            chunk = ids[start:start + BATCH_SIZE]
            describe = "a lookup of " + str(len(chunk)) + " paper(s)"
            response = s2_request("POST", "/paper/batch", self.api_key, describe, params={"fields": PAPER_FIELDS},
                                  body={"ids": ["CorpusID:" + c for c in chunk]}, patience_seconds=patience_seconds)
            if (response.status_code != 200):
                raise SemanticScholarUnavailable("Semantic Scholar answered " + describe + " with HTTP " + str(response.status_code) + ": " + response.text[:300])
            for corpus_id, paper in zip(chunk, response.json(), strict=True):
                found[corpus_id] = paper
        return found


    def _paper_search(self, query, limit=10, latest_year=None, latest_month=None):
        # Rate limit
        time.sleep(2)
        # Set the fields to return, which are the above, plus the paper title and publication date
        fields = "paperId,corpusId,externalIds,url,title,abstract,venue,publicationVenue,year,referenceCount,citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,fieldsOfStudy,s2FieldsOfStudy,publicationTypes,publicationDate,journal,authors,citations,references,tldr"

        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": limit,
            "fields": fields,
        }
        if (latest_year is not None):
            if (latest_month is not None):
                # Add the year and month to the query (up to latest_year and latest_month)
                params["publicationDateOrYear"] = f":{latest_year}-{latest_month:02d}"
            else:
                # Add the year range to the query (up to latest_year)
                params["publicationDateOrYear"] = f":{latest_year}"
        headers = {}
        if self.api_key:
            # Use the API key string, not the object
            headers["x-api-key"] = self.api_key
        response = requests.get(url, params=params, headers=headers)

        if response.status_code == 200:
            data = response.json()
            return data
        else:
            print("Error:", response.status_code)
            print(response.text)
            return None


    # Bulk paper search, with abstracts
    def _bulk_abstract_search(self, query, limit=10, latest_year=None, latest_month=None):
        # Rate limit
        time.sleep(2)

        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": limit,
            "fields": "title,abstract,corpusId,publicationDate"
        }
        if (latest_year is not None):
            if (latest_month is not None):
                # Add the year and month to the query (up to latest_year and latest_month)
                params["publicationDateOrYear"] = f":{latest_year}-{latest_month:02d}"
            else:
                # Add the year range to the query (up to latest_year)
                params["publicationDateOrYear"] = f":{latest_year}"

        headers = {}
        if self.api_key:
            # Use the API key string, not the object
            headers["x-api-key"] = self.api_key
        response = requests.get(url, params=params, headers=headers)

        if response.status_code == 200:
            data = response.json()
            return data
        else:
            print("Error:", response.status_code)
            print(response.text)
            return None



    # Get a list of papers by an author (by author_id)
    def get_papers_by_author(self, author_id:int):
        # Rate limit
        time.sleep(2.0)

        url = f"https://api.semanticscholar.org/graph/v1/author/{author_id}/papers"
        params = {
            "fields": "paperId,title,abstract,venue,publicationVenue,year,referenceCount,citationCount,influentialCitationCount"
        }

        headers = {}
        if self.api_key:
            # Use the API key string, not the object
            headers["x-api-key"] = self.api_key
        response = requests.get(url, params=params, headers=headers)

        if response.status_code == 200:
            data = response.json()
            return data
        else:
            print("Error:", response.status_code)
            print(response.text)
            return None

    #
    #   Caching
    #
    def query_cache(self, query_type:str, query, limit, date_cutoff_yyyy=None, date_cutoff_mm=None):
        global global_s2cache
        # Check if the cache file exists
        if os.path.exists(FILENAME_S2_CACHE):
            # Make a key for this query
            try:
                query_key = str(query_type) + "-" + str(query) + "-limit" + str(limit) + "-datecutoff" + str(date_cutoff_yyyy) + "-" + str(date_cutoff_mm)

                # Load the cache file, if we haven't already
                if (global_s2cache is None):
                    print("Loading cache file from disk: " + FILENAME_S2_CACHE)
                    with open(FILENAME_S2_CACHE, 'r') as f:
                        # Faster JSON loading
                        import orjson
                        global_s2cache = orjson.loads(f.read())
                        #data = json.load(f)
                # Check if the query is in the cache
                if (query_key in global_s2cache):
                    return global_s2cache[query_key]

            except Exception as e:
                print(f"Error loading cache file {FILENAME_S2_CACHE}: {e}")
                import traceback
                traceback.print_exc()
                return None
        else:
            # No cache file exists -- initialize the cache
            global_s2cache = {}
        return None

    def save_cache(self, query_type:str, query, limit, date_cutoff_yyyy=None, date_cutoff_mm=None, data_to_store=None, force_save=False):
        # Check if the cache file exists
        global global_s2cache
        global global_num_cache_writes_since_save
        with THREAD_LOCK_CACHE:
            data = {}
            query_key = str(query_type) + "-" + str(query) + "-limit" + str(limit) + "-datecutoff" + str(date_cutoff_yyyy) + "-" + str(date_cutoff_mm)
            # Set the key
            global_s2cache[query_key] = data_to_store
            global_num_cache_writes_since_save += 1

            # Save the data to the cache file
            if ((global_num_cache_writes_since_save > 0) and (global_num_cache_writes_since_save % 25 == 0)) or (force_save == True):
                # Save the cache file
                print("Saving cache file " + FILENAME_S2_CACHE)
                with open(FILENAME_S2_CACHE, 'w') as f:
                    json.dump(global_s2cache, f, indent=4)
                global_num_cache_writes_since_save = 0




    #
    #   Regular paper search based on query (with date cutoffs, and with caching)
    #
    def search_papers(self, query, limit=10, date_cutoff_yyyy=None, date_cutoff_mm=None):
        # Check if there's a cache hit -- if so, return it
        cached_data = self.query_cache("paper", query, limit, date_cutoff_yyyy, date_cutoff_mm)
        if (cached_data is not None):
            print("Cache hit for query: " + str(query))
            return cached_data

        # Do the regular paper search
        MAX_RETRIES = 5
        for i in range(MAX_RETRIES):
            data = self._paper_search(query, limit, latest_year=date_cutoff_yyyy, latest_month=date_cutoff_mm)
            if (data is not None):
                break
            else:
                delay_time = 5*(i+1)
                print("Error: No data found for query " + str(query) + ". Retrying... (" + str(i+1) + "/" + str(MAX_RETRIES) + ")")
                time.sleep(delay_time)

        #print("Data: ")
        #print(json.dumps(data, indent=4))
        if data is None:
            return None
        if ("data" in data):
            data = data["data"]
        else:
            return None
        # Pack it
        papers = {
            "query": query,
            "limit": limit,
            "date_cutoff_yyyy": date_cutoff_yyyy,
            "date_cutoff_mm": date_cutoff_mm,
            "papers": data
        }
        # Save the data to the cache file
        self.save_cache("paper", query, limit, date_cutoff_yyyy, date_cutoff_mm, data_to_store=papers)
        return papers


    #
    #   S2 Bulk Paper Abstract Search based on query (with date cutoffs, and with caching)
    #
    def search_bulk_abstracts(self, query, limit=10, date_cutoff_yyyy=None, date_cutoff_mm=None):
        # Check if there's a cache hit -- if so, return it
        cached_data = self.query_cache("bulk_abstract", query, limit, date_cutoff_yyyy, date_cutoff_mm)
        if (cached_data is not None):
            print("Cache hit for query: " + str(query))
            return cached_data

        # Do the regular bulk abstract search
        MAX_RETRIES = 5
        for i in range(MAX_RETRIES):
            data = self._bulk_abstract_search(query, limit, latest_year=date_cutoff_yyyy, latest_month=date_cutoff_mm)
            if (data is not None):
                break
            else:
                delay_time = 5*(i+1)
                print("Error: No data found for query " + str(query) + ". Retrying... (" + str(i+1) + "/" + str(MAX_RETRIES) + ")")
                time.sleep(delay_time)

        #print("Data: ")
        #print(json.dumps(data, indent=4))
        if data is None:
            return None
        if ("data" in data):
            data = data["data"]
        else:
            return None

        # Pack it
        abstracts = {
            "query": query,
            "limit": limit,
            "date_cutoff_yyyy": date_cutoff_yyyy,
            "date_cutoff_mm": date_cutoff_mm,
            "abstracts": data,
        }
        # Save the data to the cache file
        self.save_cache("bulk_abstract", query, limit, date_cutoff_yyyy, date_cutoff_mm, data_to_store=abstracts)
        return abstracts


    # Find a paper by its title
    def find_paper_by_title(self, title:str):
        # Returns Semantic Scholar's {"data": [record]} for the best title match, or None
        response = s2_request("GET", "/paper/search/match", self.api_key, "a title lookup", params={"query": title, "fields": PAPER_FIELDS})
        if (response.status_code == 200):
            return response.json()
        if (response.status_code != 404):
            print("Error: Semantic Scholar answered a title lookup with HTTP " + str(response.status_code) + ": " + response.text[:300])
        return None


    # Find a paper by its Semantic Scholar id (or "CorpusID:<n>").  Returns the record, or None if
    # Semantic Scholar does not know it.  Raises SemanticScholarUnavailable when it keeps refusing.
    def find_paper_by_paperid(self, paper_id:str):
        response = s2_request("GET", "/paper/" + str(paper_id), self.api_key, "a lookup of " + str(paper_id), params={"fields": PAPER_FIELDS})
        if (response.status_code == 200):
            return response.json()
        if (response.status_code != 404):
            print("Error: Semantic Scholar answered a lookup of " + str(paper_id) + " with HTTP " + str(response.status_code) + ": " + response.text[:300])
        return None



    def find_paper_by_corpusid(self, corpus_id:str):
        # Reassmble into a query that uses the paper_id function
        paper_id = "CorpusID:" + str(corpus_id)
        # Use the find_paper_by_paperid function to find the paper
        return self.find_paper_by_paperid(paper_id)


    # Get all papers from a given venue and year (using paper bulk search)
    def get_papers_by_venue_and_year(self, venue_name: str, year: str, fields: str = None):
        # Rate limit a bit between calls
        time.sleep(2)

        url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"

        if fields is None:
            fields = (
                "paperId,title,abstract,url,venue,year,publicationDate,"
                "referenceCount,citationCount,influentialCitationCount,authors"
            )

        headers = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        # NOTE: query is required by the API; we use a very broad wildcard query.
        params = {
            "query": "*",
            "fields": fields,
            "venue": venue_name,
            "year": year,
            # Optional: sort by paperId or publicationDate to have a stable order
            "sort": "paperId:asc",
        }

        all_papers = []
        token = None

        while True:
            if token is not None:
                params["token"] = token
            else:
                params.pop("token", None)

            response = requests.get(url, params=params, headers=headers)

            if response.status_code != 200:
                print("Error:", response.status_code)
                print(response.text)
                break

            data = response.json()

            # Bulk search returns results under 'data'
            batch = data.get("data", [])
            print(f"Fetched {len(batch)} papers in this batch")

            if not batch:
                # Nothing more to fetch (or filters are too strict)
                break

            all_papers.extend(batch)

            # Pagination: 'token' is the continuation token
            token = data.get("token")
            if not token:
                break

            # Be nice to the API
            time.sleep(0.1)

        print(f"Total papers fetched: {len(all_papers)}")
        return all_papers


# Load the S2 API key
# The environment wins (SEMANTIC_SCHOLAR_API_KEY, then S2_API_KEY); the key file in the working
# directory is the fallback.
def load_s2_api_key():
    for env_name in ("SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"):
        env_key = os.environ.get(env_name, None)
        if env_key:
            return env_key
    filename_s2_api_key = "s2_key.donotcommit.txt"
    if os.path.exists(filename_s2_api_key):
        with open(filename_s2_api_key, 'r') as f:
            s2_api_key = f.read().strip()
        if s2_api_key:
            return s2_api_key
    print(f"Warning: Semantic Scholar API key not found in the environment or file.")
    return None


# Debug/Tests
if __name__ == "__main__":
    # Load the S2 API key
    s2_api_key = load_s2_api_key()
    if (s2_api_key is None):
        print("Exiting due to missing Semantic Scholar API key.")
        exit(1)

    # Initialize the SemanticScholar API client
    s2_client = SemanticScholar(api_key=s2_api_key)

    # Try out the author endpoint
    results = s2_client.get_papers_by_author(author_id = 144949918)
    print(json.dumps(results, indent=4))

    # Try out finding a paper by title
    title = "ScienceWorld: Is your Agent Smarter"
    paper_data = s2_client.find_paper_by_title(title)
    print("Find paper by title: " + title)
    print(json.dumps(paper_data, indent=4))

    # Dump to file
    with open("test_find_paper_by_title.json", 'w') as f:
        json.dump(paper_data, f, indent=4)


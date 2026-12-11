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


# Pacing for paper lookups (find_paper_by_paperid, find_paper_by_corpusid, find_paper_by_title).
# fetch_papers() looks papers up from up to ten threads at once.  Without an API key Semantic
# Scholar allows about one request a second, so keyless lookups from every thread share one pace:
# S2_RATE_LIMIT seconds apart (theorizer.Config.get_s2_seconds_between_requests() reads the same
# variable), 1.1 by default.  Lookups with a key are not paced here.
DEFAULT_KEYLESS_SECONDS_BETWEEN_REQUESTS = 1.1

# Seconds to wait after each 429 before trying again, unless the response says (Retry-After).
RATE_LIMIT_BACKOFF_SECONDS = (10, 20, 40, 60, 60)

THREAD_LOCK_KEYLESS_PACE = Lock()

# What a lookup returns when Semantic Scholar was still refusing it (429) after every backoff wait
RATE_LIMITED = object()
keyless_next_slot = 0.0


def keyless_seconds_between_requests():
    value = os.environ.get("S2_RATE_LIMIT")
    try:
        return float(value) if (value is not None) and (len(value.strip()) > 0) else DEFAULT_KEYLESS_SECONDS_BETWEEN_REQUESTS
    except ValueError:
        return DEFAULT_KEYLESS_SECONDS_BETWEEN_REQUESTS


def wait_for_keyless_slot():
    # Reserve the next free slot under the lock, then sleep outside it
    global keyless_next_slot
    with THREAD_LOCK_KEYLESS_PACE:
        now = time.time()
        slot = max(now, keyless_next_slot)
        keyless_next_slot = slot + keyless_seconds_between_requests()
    if (slot > now):
        time.sleep(slot - now)


def retry_after_seconds(response, attempt):
    # How long to wait after a 429: what the response asks for, else the next backoff step
    try:
        return max(0.0, float(response.headers.get("Retry-After")))
    except (TypeError, ValueError):
        return RATE_LIMIT_BACKOFF_SECONDS[min(attempt, len(RATE_LIMIT_BACKOFF_SECONDS) - 1)]


def lookup_with_rate_limit_retries(get, describe):
    # get() makes one paced request and returns the response.  A 429 is waited out, up to
    # len(RATE_LIMIT_BACKOFF_SECONDS) times; any other response is returned as it is.
    response = get()
    for attempt in range(len(RATE_LIMIT_BACKOFF_SECONDS)):
        if (response.status_code != 429):
            return response
        wait = retry_after_seconds(response, attempt)
        print("Semantic Scholar rate limit (429) for " + describe + ": waiting " + str(wait) + "s before trying again (" + str(attempt + 1) + "/" + str(len(RATE_LIMIT_BACKOFF_SECONDS)) + ")")
        time.sleep(wait)
        response = get()
    return response


class SemanticScholar():
    def __init__(self, api_key=None):
        self.api_key = api_key
        # Try to load the cache file by using a faux query
        self.query_cache("init", "init", 0, None, None)


    # One paper lookup: paced when there is no key, with 429s waited out
    def _paced_get(self, url, params, describe):
        headers = {}
        if self.api_key:
            # Use the API key string, not the object
            headers["x-api-key"] = self.api_key

        def get():
            if (not self.api_key):
                wait_for_keyless_slot()
            return requests.get(url, params=params, headers=headers)

        return lookup_with_rate_limit_retries(get, describe)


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
        time.sleep(1)

        def find_paper(title:str):
            url = "https://api.semanticscholar.org/graph/v1/paper/search/match"
            params = {
                "query": title,
                "fields": "paperId,corpusId,externalIds,url,title,abstract,venue,publicationVenue,year,referenceCount,citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,fieldsOfStudy,s2FieldsOfStudy,publicationTypes,publicationDate,journal,authors,citations,references,tldr"
            }
            response = self._paced_get(url, params, "title `" + str(title) + "`")
            if response.status_code == 429:
                return RATE_LIMITED
            #print("Response Code: " + str(response.status_code))
            if response.status_code == 200:
                # Success
                data = response.json()
                return data
            elif response.status_code == 404:
                # No results found
                return {}
            elif response.status_code == 500:
                # Server error: In case the service is temporarily unavailable.
                print("Warning: Semantic Scholar API returned 500 Internal Server Error -- Service is temporarily unavailable.")
                return None
            else:
                print("Error:", response.status_code)
                print(response.text)
                return None


        # Try to find the paper
        MAX_RETRIES = 3
        data = None
        for i in range(MAX_RETRIES):
            data = find_paper(title)
            if (data is RATE_LIMITED):
                # Already waited out every 429 backoff step; trying again would start over
                print("Error: Semantic Scholar kept refusing title " + str(title) + " (429); giving up on it.")
                data = None
                break
            if (data is not None):
                break
            else:
                delay_time = 5*(i+1)
                print("Error: No data found for title " + str(title) + ". Retrying... (" + str(i+1) + "/" + str(MAX_RETRIES) + ")")
                time.sleep(delay_time)

        # Interpret the results
        if (data is None):
            # Error retrieving data
            return None
        elif (data == {}):
            # No results found
            return None
        else:
            # Results found
            return data


    # Find a paper by its title
    def find_paper_by_paperid(self, paper_id:str):
        time.sleep(2)

        def find_paper(paper_id:str):
            url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}"
            params = {
                "fields": "paperId,corpusId,externalIds,url,title,abstract,venue,publicationVenue,year,referenceCount,citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,fieldsOfStudy,s2FieldsOfStudy,publicationTypes,publicationDate,journal,authors,citations,references,tldr"
            }
            response = self._paced_get(url, params, "paper_id `" + str(paper_id) + "`")
            if response.status_code == 429:
                return RATE_LIMITED

            if response.status_code == 200:
                # Success
                data = response.json()
                return data
            elif response.status_code == 404:
                # No results found
                return {}
            else:
                print("Error:", response.status_code)
                print(response.text)
                return None

        # Try to find the paper
        MAX_RETRIES = 5
        data = None
        for i in range(MAX_RETRIES):
            data = find_paper(paper_id)
            if (data is RATE_LIMITED):
                # Already waited out every 429 backoff step; trying again would start over
                print("Error: Semantic Scholar kept refusing paper_id " + str(paper_id) + " (429); giving up on it.")
                data = None
                break
            if (data is not None):
                break
            else:
                delay_time = 5*(i+1)
                print("Error: No data found for paper_id `" + str(paper_id) + "`.  Retrying... (" + str(i+1) + "/" + str(MAX_RETRIES) + ")")
                time.sleep(delay_time)

        # Interpret the results
        if (data is None):
            # Error retrieving data
            return None
        elif (data == {}):
            # No results found
            return None
        else:
            # Results found
            return data


    # Find a paper by its Corpus ID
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


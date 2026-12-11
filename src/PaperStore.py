# PaperStore.py
# A class to handle finding papers, retrieving their full-text, and making it available to threads that ask for it.

from __future__ import annotations

import os
import json
import requests
import time
from dataclasses import dataclass, field
from typing import List, Optional

# Timeout
from func_timeout import func_timeout, FunctionTimedOut

# Threading
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import threading


from SemanticScholar import *
from MistralOCRStore import *

# How long one paper's download and conversion may take.  Its Semantic Scholar lookup happens
# before this clock starts (a whole queue is looked up at once), so waiting on Semantic Scholar
# never uses it up.
ADD_PAPER_TIMEOUT_SECONDS = 300

# arXiv asks for at most one API request every 3 seconds; title searches from every thread take turns
ARXIV_SECONDS_BETWEEN_REQUESTS = 3.0
THREAD_LOCK_ARXIV = threading.Lock()
arxiv_next_slot = 0.0

# Why a paper could not be fetched.  A retryable failure is tried again by the next request for the
# paper in the same store; any other failure is not.
FAILED_TIMEOUT = "timeout"                                  # download and conversion ran out of time
FAILED_S2_UNAVAILABLE = "semantic-scholar-unavailable"      # Semantic Scholar kept refusing the lookup
FAILED_NOT_FOUND = "not-found"                              # Semantic Scholar does not know the paper
FAILED_ERROR = "error"                                      # anything else that went wrong
RETRYABLE_FAILURES = (FAILED_TIMEOUT, FAILED_S2_UNAVAILABLE)

# Make an enumeration for different paper statuses (e.g. full-text, metadata-only, failed, timeout)
from enum import Enum
class PaperStatus(Enum):
    FULL_TEXT = "full-text"               # A status for papers that have full-text available
    METADATA_ONLY = "metadata-only"       # A status for papers that have metadata only (no full-text)"
    FAILED = "failed"                     # A status for papers that failed to be processed (for whatever reason)
    TIMEOUT = "timeout"                   # A status for papers that timed out during processing

# Titles go into log lines truncated, so one long title can't push the
# corpus_id and the outcome off the end of a line. A paper entered by sha or
# by URL may have no title at all.
def log_title(paper_title: Optional[str]) -> str:
    return (paper_title or "")[:60]


# Global thread lock/Rate limiting for Arxiv API
#THREAD_LOCK_ARXIV_API = Lock()
# Time of the last Arxiv API call
#LAST_ARXIV_API_CALL = 0


@dataclass
class FullTextResult:
    fulltext: Optional[str] = None
    # only the legacy path collects these. here instead of under
    # LegacyFullTextResult because we put them in a paper record, where
    # PaperEntry.paper_urls is a list - so the other paths carry [], not None.
    paper_urls: List[str] = field(default_factory=list)

    def paper_restricted(self) -> Optional[bool]:
        return None

    def found_fulltext(self) -> bool:
        return self.fulltext is not None


@dataclass
class LegacyFullTextResult(FullTextResult):
    def paper_restricted(self) -> Optional[bool]:
        # we don't know
        return None


class PaperStore():
    #
    #   Constructor
    #
    def __init__(self, filename_in:str=None, deserialize_from_dict:dict=None, generation_id:str=None):
        # The workflow this store belongs to, tagged onto OCR log lines so a failure is traceable
        # back to a run. None when the store is built outside a workflow (tests, stand-alone use).
        self.generation_id = generation_id

        # Initialize the Mistral OCR store
        # Created on first use (see the property below), so constructing a PaperStore -- which a
        # TheoryStore does -- never needs a Mistral key; only the legacy OCR path does.
        self._ocr_store = None

        # Initialize the Semantic Scholar API
        s2_api_key = load_s2_api_key()
        self.s2_api = SemanticScholar(api_key=s2_api_key)

        # Initialize the paperstore
        self.paperstore = {}        # A dictinonary to store the papers with some metadata.
        self.paperstore_lut = {}    # A look-up table that maps paper identifiers (like corpus_id or s2_sha) to the keys in the paperstore dictionary.

        # Queue for adding papers to the paperstore
        self.queue = []
        self.finished_work = {}
        self.next_request_id = 1

        # Parallel paper retrieval: downloads and conversions.  Semantic Scholar is not called from
        # these threads for a queued paper with a corpus id: the work loop looks the queue up in one
        # batch request first (_look_up_queue).
        self.active_threads = set()
        self.MAX_THREADS = 10

        # Update message: Show the user a heartbeat every 10 seconds
        self.heartbeat_interval = 10
        self.heartbeat_last_time = 0

        # Thread lock
        self.THREAD_LOCK_PAPERSTORE = threading.Lock()
        self.THREAD_ACTIVE = False

        # Logging (for debugging/timing)
        self.FILENAME_LOG_FILE = "paperstore_log.txt"
        self.LOG_ENABLED = False

        # Load the existing paperstore from the file
        if (filename_in is not None):
            success = self.load(filename_in)
            if (not success):
                print("PaperStore.__init__(): WARNING: Failed to load paperstore from file: " + filename_in)
                exit(1)
        elif (deserialize_from_dict is not None):
            success = self.deserialize(deserialize_from_dict)
            if (not success):
                print("PaperStore.__init__(): WARNING: Failed to load paperstore from dict.")
                exit(1)

        # Start a background thread to process the queue
        self.worker_thread = None
        self.start_thread()


    #
    #   Logging
    #
    def add_log_entry(self, message:str):
        if (not self.LOG_ENABLED):
            return

        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        packed = {"timestamp": timestamp_str, "message": message}

        # Append to the log file immediately
        with open(self.FILENAME_LOG_FILE, 'a') as f:
            f.write(json.dumps(packed) + "\n")


    def log_and_print(self, message:str):
        # Say it on stdout as well as in the log file. add_log_entry() is a no-op when
        # LOG_ENABLED is false, so the print is the only line guaranteed to show up when
        # you are watching a running Theorizer decide where a paper's full text came from.
        print(message)
        self.add_log_entry(message)



    #
    #   Size
    #

    def get_num_papers(self):
        with self.THREAD_LOCK_PAPERSTORE:
            return len(self.paperstore)

    def get_queue_size(self):
        with self.THREAD_LOCK_PAPERSTORE:
            return len(self.queue)

    #
    #   Getters/Setters for accessing (or storing) papers
    #

    # Try to retrieve a paper by its key
    def get_paper_by_key(self, key:str):
        # First, look up the key in the paperstore LUT
        paper = self._paper_lookup_by_key(key)
        return paper

    # Retrieve a paper's text by its key
    def get_paper_text_by_key(self, key:str):
        # Get the paper by its key
        paper = self.get_paper_by_key(key)
        if (paper is None):
            #print("PaperStore.get_paper_text_by_key(): No paper found for key: " + str(key))
            return None

        # Return the full-text Markdown of the paper
        paper_markdown = paper.get("paper_markdown", None)
        if (paper_markdown is None):
            #print("PaperStore.get_paper_text_by_key(): No full-text Markdown found for paper with key: " + str(key))
            return None
        return paper_markdown

    # Lookup a paper record.  Handles looking up by alternate keys
    def _paper_lookup_by_key(self, alternate_key:str):
        # First, get the primary key for the paper by looking it up in the LUT
        with self.THREAD_LOCK_PAPERSTORE:
            if (alternate_key in self.paperstore_lut):
                primary_key = self.paperstore_lut[alternate_key]
                #print("PaperStore._paper_lookup_by_key(): Found primary key for alternate key '" + str(alternate_key) + "': " + str(primary_key))
                # Now, get the paper by its primary key
                paper = self.paperstore.get(primary_key, None)
                return paper
            else:
                return None


    # Sanitize paper titles
    def _sanitize_paper_title(self, title:str):
        import re
        # Convert to lowercase, remove non-alphanumeric characters, remove multiple whitespace, and replace spaces with underscores
        sanitized_title = title.lower()
        sanitized_title = ''.join(c for c in sanitized_title if c.isalnum() or c.isspace())
        # Remove multiple whitespace with a regular expression
        sanitized_title = re.sub(r'\s+', ' ', sanitized_title).strip()
        sanitized_title = sanitized_title.replace(' ', '_')
        return sanitized_title

    def _mk_key_corpus_id(self, corpus_id:str):
        if (corpus_id is None):
            return None
        return "paper-" + str(corpus_id)

    def _mk_key_s2_sha(self, s2_sha:str):
        if (s2_sha is None):
            return None
        return "paper-" + str(s2_sha)

    def _mk_key_title(self, title:str):
        if (title is None):
            return None
        return "paper-" + self._sanitize_paper_title(title)

    # Add a paper to the paperstore, by its keys.
    # Returns the primary key
    def _add_paper_by_keys(self, paper:dict, corpus_id:str=None, s2_sha:str=None, title:str=None, alt_title:str=None):
        print("PaperStore._add_paper_by_keys(): Adding paper with keys: corpus_id=" + str(corpus_id) + ", s2_sha=" + str(s2_sha) + ", title=" + str(title))
        # Check: At least one of the parameters must be provided
        if (corpus_id is None) and (s2_sha is None) and (title is None):
            return None

        # Step 1: Make the keys that this paper can be referenced by
        primary_key = None      # The key for the paperstore
        alternate_keys = []     # A list of alternate keys that can also be used to look up this paper
        if (s2_sha is not None):
            primary_key = self._mk_key_s2_sha(s2_sha)
            alternate_keys.append(self._mk_key_s2_sha(s2_sha))
        if (corpus_id is not None):
            if (primary_key is None):
                primary_key = self._mk_key_corpus_id(corpus_id)
            alternate_keys.append(self._mk_key_corpus_id(corpus_id))
        if (title is not None):
            if (primary_key is None):
                primary_key = self._mk_key_title(title)
            alternate_keys.append(self._mk_key_title(title))
        if (alt_title is not None):
            # If an alternate title is provided, use it as well
            alternate_keys.append(self._mk_key_title(alt_title))

        # Step 2: Then, store this paper under each key
        with self.THREAD_LOCK_PAPERSTORE:
            # Add to the paperstore
            self.paperstore[primary_key] = paper
            # Add to the paperstore LUT
            for key in alternate_keys:
                # Note, in rare cases, this will overwrite the existing key in the LUT (i.e. if papers have duplicate titles)
                self.paperstore_lut[key] = primary_key

        # Return the primary key for the paper
        return primary_key


    #
    #   Threading/Queue/Work Processing
    #

    # Add a new paper to the queue to add papers, by one (or more) of: corpus_id, s2_sha, or title.
    # This is the main submission entrypoint to request a paper be added to the paperstore.
    def submit_paper(self, corpus_id:str=None, s2_sha:str=None, title:str=None, s2_metadata:dict=None):
        # Check: At least one of the parameters must be provided
        if (corpus_id is None) and (s2_sha is None) and (title is None):
            return None

        self.add_log_entry("PaperStore.submit_paper(): (waiting for threadlock) Submitting paper with corpus_id=" + str(corpus_id) + ", s2_sha=" + str(s2_sha) + ", title=" + str(title))
        with self.THREAD_LOCK_PAPERSTORE:
            self.add_log_entry("PaperStore.submit_paper(): (threadlock open) Submitting paper with corpus_id=" + str(corpus_id) + ", s2_sha=" + str(s2_sha) + ", title=" + str(title))

            # Generate an ID for the request
            request_id = "paper-add-request-" + str(self.next_request_id)
            self.next_request_id += 1

            # Add the request to the queue
            self.queue.append({
                'id': request_id,
                'corpus_id': corpus_id,
                's2_sha': s2_sha,
                'title': title,
                's2_metadata': s2_metadata,
            })

            return request_id


    # Check to see if a paper has been added to the store, by its request ID.
    # Returns `None` if the paper has not been added yet.
    # Returns the key to access the paper, if it has been added
    def is_paper_request_complete(self, request_id:str):
        with self.THREAD_LOCK_PAPERSTORE:
            # Return a copy of the finished work
            if (request_id in self.finished_work):
                return self.finished_work[request_id]
            else:
                return None

    # Get the number of requests in the queue
    def get_num_requests(self):
        with self.THREAD_LOCK_PAPERSTORE:
            return len(self.queue)

    # Returns true if there is anything in the queue, or anything currently being processed
    # TODO: Depricate this?
    def is_busy(self):
        # Check 1: Are there any requests in the queue?
        if (self.get_num_requests() > 0):
            return True
        # Check 2: Are we actively processing work?
        with self.THREAD_LOCK_PAPERSTORE:
            if len(self.active_threads) > 0:
                return True

        # If we reach here, then we're not busy
        return False


    # Cancel any requests that haven't completed yet — removes them from the queue
    # and marks them as finished so callers aren't left waiting.
    def cancel_incomplete(self, request_ids):
        with self.THREAD_LOCK_PAPERSTORE:
            stale = {rid for rid in request_ids if rid not in self.finished_work}
            if not stale:
                return
            # Only remove matching IDs; other workflows may have requests in the same queue.
            self.queue = [r for r in self.queue if r['id'] not in stale]
            for rid in stale:
                self.finished_work[rid] = None
        print(f"PaperStore.cancel_incomplete(): Cancelled {len(stale)} incomplete requests")


    # Add finished work to the directory of finished work
    # When a paper request is finished, call this to set the nominal key that that paper should be referenced by.
    def _set_paper_as_processed(self, request_id:str, reference_key:str):
        with self.THREAD_LOCK_PAPERSTORE:
            # Set the finished work
            self.finished_work[request_id] = reference_key

    # Stop the worker thread
    def stop_thread(self):
        print("PaperStore.start_thread(): Stopping worker thread...")
        self.THREAD_ACTIVE = False
        if (self.worker_thread is not None):
            self.worker_thread.join()
        self.worker_thread = None

    def start_thread(self):
        if (self.worker_thread is not None) and (self.worker_thread.is_alive()):
            print("PaperStore.start_thread(): WARNING: Worker thread is already running -- not starting a new one.")
            return
        print("PaperStore.start_thread(): Starting worker thread...")

        self.THREAD_ACTIVE = True
        # Start the worker thread
        self.worker_thread = threading.Thread(target=self.process_work_monitor, daemon=True)
        self.worker_thread.start()

        print("PaperStore.start_thread(): Worker thread started.")



    # Worker thread: process a single paper retrieval request.
    def _perform_work(self, request):
        try:
            self.add_log_entry(f"Processing: corpus_id={request.get('corpus_id')}, title={request.get('title')}")
            paper_key = self.add_paper_start(
                corpus_id=request.get('corpus_id', None),
                s2_id=request.get('s2_sha', None),
                paper_title=request.get('title', None),
                s2_metadata=request.get('s2_metadata', None),
                s2_not_found=request.get('s2_not_found', False),
                s2_error=request.get('s2_error', None),
            )
            self._set_paper_as_processed(request['id'], paper_key)
        except Exception as e:
            import traceback
            error_str = f"Error '{request['id']}': {str(e)}\n{traceback.format_exc()}"
            self._set_paper_as_processed(request['id'], {"error": error_str})
            self.add_log_entry("ERROR: " + error_str)

    # Look up every queued paper that has a corpus id and no Semantic Scholar record yet, in one batch
    # request, and attach what was found to its request.  A paper already in the store (and not a
    # retryable failure) is skipped: it needs no lookup.
    def _look_up_queue(self):
        with self.THREAD_LOCK_PAPERSTORE:
            pending = [r for r in self.queue if r.get('corpus_id') and (r.get('s2_metadata') is None) and (not r.get('looked_up'))]
        pending = [r for r in pending if (self._existing_key(r['corpus_id'], None, None) is None)]
        if (len(pending) == 0):
            return
        corpus_ids = list(dict.fromkeys(str(r['corpus_id']).strip() for r in pending))
        print("PaperStore: looking up " + str(len(corpus_ids)) + " paper(s) on Semantic Scholar", flush=True)
        try:
            found = self.s2_api.find_papers_by_corpusids(corpus_ids)
        except SemanticScholarUnavailable as e:
            print("PaperStore: " + str(e), flush=True)
            self.add_log_entry("PaperStore: " + str(e))
            for r in pending:
                r['looked_up'] = True
                r['s2_error'] = str(e)
            return
        for r in pending:
            r['looked_up'] = True
            paper = found.get(str(r['corpus_id']).strip())
            if (paper is None):
                r['s2_not_found'] = True
            else:
                r['s2_metadata'] = paper


    # Main thread: Process the request queue
    def process_work_monitor(self):
        print("PaperStore.process_work_monitor(): Worker thread started.")
        while (self.THREAD_ACTIVE):
            time.sleep(1)

            # Heartbeat
            time_since_last_heartbeat = time.time() - self.heartbeat_last_time
            if (time_since_last_heartbeat >= self.heartbeat_interval):
                print(f"PaperStore.process_work_monitor(): Heartbeat (active: {len(self.active_threads)}, queue: {len(self.queue)})")
                self.add_log_entry(f"PaperStore.process_work_monitor(): Heartbeat (active: {len(self.active_threads)}, queue: {len(self.queue)})")
                self.heartbeat_last_time = time.time()

            # Step A: Remove completed threads from active set
            with self.THREAD_LOCK_PAPERSTORE:
                for request_id in list(self.active_threads):
                    if request_id in self.finished_work:
                        self.active_threads.remove(request_id)

            # Step B: Look up every newly queued paper on Semantic Scholar, in one batch request
            if (len(self.active_threads) < self.MAX_THREADS):
                self._look_up_queue()

            # Step C: Start new threads up to MAX_THREADS
            with self.THREAD_LOCK_PAPERSTORE:
                while (len(self.active_threads) < self.MAX_THREADS) and (len(self.queue) > 0):
                    request = self.queue.pop(0)
                    thread = threading.Thread(target=self._perform_work, args=(request,), daemon=True)
                    thread.start()
                    self.active_threads.add(request['id'])

        print("PaperStore.process_work_monitor(): Worker thread has completed.")



    #
    #   Loading/Saving
    #
    def save(self, filename:str):
        print("PaperStore.save(): Saving paperstore to file: " + filename)
        # Pack the paperstore and paperstore LUT
        print("PaperStore.save(): Waiting for threadlock to be released...")
        with self.THREAD_LOCK_PAPERSTORE:
            print("PaperStore.save(): Threadlock available... continuing to save.")
            # packed = {
            #     "paperstore_lut": self.paperstore_lut,
            #     "paperstore": self.paperstore,
            # }
            packed = self.serialize()

            # Write to a temporary file first, so a crash mid-write leaves the previous store intact
            tmp_filename = filename + ".tmp"
            with open(tmp_filename, 'w') as f:
                json.dump(packed, f, indent=4)
            os.replace(tmp_filename, filename)

            print("PaperStore.save(): Save complete, releasing threadlock.")


    def load(self, filename:str):
        print("PaperStore.load(): Loading paperstore from file: " + filename)
        # Load the paperstore from a file
        if (not os.path.exists(filename)):
            print("PaperStore.load(): File does not exist: " + filename)
            return False

        with open(filename, 'r') as f:
            packed = json.load(f)

        # Unpack the paperstore and paperstore LUT
        self.deserialize(packed)

        print("PaperStore.load(): Loaded " + str(len(self.paperstore)) + " papers from the file.")
        return True

    def serialize(self):
        print("PaperStore.serialize(): Serializing paperstore to dict.")
        # Pack the paperstore and paperstore LUT
        packed = {
            "paperstore_lut": self.paperstore_lut,
            "paperstore": self.paperstore,
        }
        return packed

    def deserialize(self, deserialize_from_dict:dict):
        print("PaperStore.deserialize(): Deserializing paperstore from dict.")
        # Unpack the paperstore and paperstore LUT
        self.paperstore_lut = deserialize_from_dict.get("paperstore_lut", {})
        self.paperstore = deserialize_from_dict.get("paperstore", {})

        print("PaperStore.deserialize(): Deserialized " + str(len(self.paperstore)) + " papers from the dict.")
        return True

    def merge_from_dict(self, data:dict):
        """Merge papers with full text from a wrapped paperstore dict; skip ones without paper_markdown."""
        for key, paper in data.get("paperstore", {}).items():
            if paper.get("paper_markdown"):
                self.paperstore[key] = paper
                self.paperstore_lut[key] = key
                # Register the corpus_id alias so a later request for the same
                # paper dedupes against this seed (it looks papers up by _mk_key_corpus_id)
                # instead of re-OCRing and storing a duplicate full-text copy.
                corpus_id = paper.get("corpus_id")
                if corpus_id is not None:
                    self.paperstore_lut.setdefault(self._mk_key_corpus_id(str(corpus_id)), key)
        self.paperstore_lut.update(data.get("paperstore_lut", {}))


    #
    #   Performing Work: Downloading and Converting Papers
    #

    # Add a paper to the paperstore.  Handles fetching the paper, downloading it, converting it, and adding it to the paperstore.
    # Returns the ID of the paper in the paperstore.
    # If it fails to add the paper for any reason, it will still make a 'failure' record in the paperstore, so that we don't try to spend resources trying to add the paper again.
    # The key of a paper already in the store under any of these ids, or None.  A retryable failure
    # does not count: it is removed, so the paper is fetched again.
    def _existing_key(self, corpus_id, s2_id, paper_title):
        keys = []
        if (corpus_id is not None):
            keys.append(self._mk_key_corpus_id(corpus_id))
        if (s2_id is not None):
            keys.append(self._mk_key_s2_sha(s2_id))
        if (paper_title is not None):
            keys.append(self._mk_key_title(paper_title))
        with self.THREAD_LOCK_PAPERSTORE:
            for key in keys:
                primary_key = self.paperstore_lut.get(key)
                if (primary_key is None):
                    continue
                paper = self.paperstore.get(primary_key) or {}
                if (paper.get("retryable")):
                    self.paperstore.pop(primary_key, None)
                    for alias in [k for k, v in self.paperstore_lut.items() if v == primary_key]:
                        del self.paperstore_lut[alias]
                    return None
                return primary_key
        return None


    def _record_failure(self, reason, corpus_id, s2_id, paper_title, detail=None):
        # A paper that could not be fetched is stored with its status alone, so it is not tried
        # again -- unless the failure is retryable (RETRYABLE_FAILURES).
        print(f"Failed to add paper ({reason}): {paper_title} (corpus id: {corpus_id}, S2 ID: {s2_id}).")
        self.add_log_entry("add_paper_start(): Failed to add paper (" + reason + ").  corpus_id=" + str(corpus_id) + ", s2_id=" + str(s2_id) + ", paper_title=" + str(paper_title))
        paper_record = {"status": PaperStatus.FAILED.value, "reason": reason, "retryable": reason in RETRYABLE_FAILURES}
        if (detail is not None):
            paper_record["detail"] = detail
        return self._add_paper_by_keys(paper_record, corpus_id=corpus_id, s2_sha=s2_id, title=paper_title, alt_title=None)


    # Fetch one paper: its Semantic Scholar record (unless the queue lookup already found it), then
    # its full text.  Returns the paper's key in the store.
    def add_paper_start(self, corpus_id:str=None, s2_id:str=None, paper_title:str=None, s2_metadata:dict=None, s2_not_found:bool=False, s2_error:str=None):
        # Parameter checking: Check that the keys aren't empty
        if (corpus_id is not None) and (len(str(corpus_id).strip()) == 0):
            corpus_id = None
        if (s2_id is not None) and (len(s2_id.strip()) == 0):
            s2_id = None
        if (paper_title is not None) and (len(paper_title.strip()) == 0):
            paper_title = None
        if (corpus_id is None) and (s2_id is None) and (paper_title is None):
            print("WARNING: add_paper_start(): Must provide at least one of corpus_id, s2_id, or paper_title.")
            return None

        # Already in the store (and not a failure worth retrying)
        existing = self._existing_key(corpus_id, s2_id, paper_title)
        if (existing is not None):
            self.add_log_entry("add_paper_start(): Paper already in the paperstore: " + str(existing))
            return existing

        # Step 1: The Semantic Scholar record, outside the timeout below
        if (s2_error is not None):
            return self._record_failure(FAILED_S2_UNAVAILABLE, corpus_id, s2_id, paper_title, detail=s2_error)
        paper_data = s2_metadata
        if (paper_data is None) and (not s2_not_found):
            try:
                if (s2_id is not None):
                    paper_data = self.s2_api.find_paper_by_paperid(s2_id)
                elif (corpus_id is not None):
                    paper_data = self.s2_api.find_paper_by_corpusid(corpus_id)
                else:
                    paper_data = self.s2_api.find_paper_by_title(paper_title)
            except SemanticScholarUnavailable as e:
                return self._record_failure(FAILED_S2_UNAVAILABLE, corpus_id, s2_id, paper_title, detail=str(e))
        # A title lookup answers {"data": [record]}
        if isinstance(paper_data, dict) and isinstance(paper_data.get("data"), list):
            paper_data = paper_data["data"][0] if (len(paper_data["data"]) > 0) else None
        if (paper_data is None):
            return self._record_failure(FAILED_NOT_FOUND, corpus_id, s2_id, paper_title)

        # Step 2: Download and convert, within ADD_PAPER_TIMEOUT_SECONDS
        try:
            primary_key = func_timeout(ADD_PAPER_TIMEOUT_SECONDS, self._add_paper, args=(paper_data, corpus_id, s2_id, paper_title))
            if (primary_key is not None):
                print(f"Successfully added paper: {paper_title} (S2 ID: {s2_id}) with primary key: {primary_key}")
                return primary_key
            return self._record_failure(FAILED_ERROR, corpus_id, s2_id, paper_title)
        except FunctionTimedOut:
            print(f"ERROR: add_paper() timed out after {ADD_PAPER_TIMEOUT_SECONDS} seconds. Paper title: {paper_title}, S2 ID: {s2_id}")
            return self._record_failure(FAILED_TIMEOUT, corpus_id, s2_id, paper_title)
        except Exception as e:
            print(f"ERROR: add_paper() encountered an error: {e}. Paper title: {paper_title}, S2 ID: {s2_id}")
            return self._record_failure(FAILED_ERROR, corpus_id, s2_id, paper_title, detail=str(e)[:500])


    #########################################################################
    #########################################################################

    def get_num_papers_with_full_text(self, paper_keys:list):
        count = 0
        ids = set()
        for key in paper_keys:
            try:
                if (key is not None):
                    status = self.get_paper_by_key(key).get("status", None)
                    if (status == PaperStatus.FULL_TEXT.value):
                        count += 1
                        ids.add(key)
            except Exception as e:
                print(f"Error checking paper with key {key}: {e}")
        return count, list(ids)

    @property
    def ocr_store(self):
        if self._ocr_store is None:
            self._ocr_store = MistralOCRStore(api_key=None, generation_id=self.generation_id)
        return self._ocr_store

    def _get_fulltext_from_legacy_path(self, corpus_id, paper_title, paper_data):
        paper_urls = self.populate_paper_pdf_urls(paper_data)
        print(
            f"add_paper(): legacy path Found paper URLs for paper "
            f"corpus_id={corpus_id} title={log_title(paper_title)}:")
        for url in paper_urls:
            print(f"\t- {url}")

        # Fetched PDFs are converted with Mistral OCR and nothing else.  Without a key the paper
        # stays metadata-only: say so, and move on.
        if (not os.environ.get("MISTRAL_API_KEY")):
            self.log_and_print(
                f"add_paper(): no MISTRAL_API_KEY, so the open-access PDF is not converted (no local conversion) "
                f"corpus_id={corpus_id} title={log_title(paper_title)}")
            return LegacyFullTextResult(paper_urls=paper_urls)

        # Try to download the paper and convert it to text/markdown
        # How many of the paper's URLs to try before giving up. attempt is
        # 0-based, so the bound below compares attempt + 1 against it.
        max_attempts = 4
        for attempt, pdf_url in enumerate(paper_urls):
            # Use the first URL as the PDF URL
            print(f"Using PDF URL: {pdf_url}")
            self.log_and_print(
                f"add_paper(): legacy path Attempting to process PDF from URL: {pdf_url} (attempt {attempt + 1} of {max_attempts}) "
                f"corpus_id={corpus_id} title={log_title(paper_title)}")
            paper_markdown = self.ocr_store.process_pdf(pdf_url, generation_id=self.generation_id)

            # A URL that serves a web page (a publisher's redirect or bot check) comes back as its HTML
            if (paper_markdown is not None) and (paper_markdown.lstrip()[:15].lower().startswith(("<!doctype html", "<html"))):
                self.log_and_print(
                    f"add_paper(): legacy path download is a web page, not a paper corpus_id={corpus_id} url={pdf_url}")
                paper_markdown = None

            if (paper_markdown is not None) and (len(paper_markdown.strip()) > 100):
                self.log_and_print(
                    f"add_paper(): legacy path hit Successfully processed PDF from URL: {pdf_url} "
                    f"corpus_id={corpus_id} title={log_title(paper_title)} (attempt {attempt + 1})")
                return LegacyFullTextResult(fulltext=paper_markdown, paper_urls=paper_urls)

            if (attempt + 1 >= max_attempts):
                self.log_and_print(
                    f"add_paper(): legacy path miss Failed to process PDFs from available URLs after {max_attempts} attempts. "
                    f"corpus_id={corpus_id} title={log_title(paper_title)} Skipping.")
                return LegacyFullTextResult(paper_urls=paper_urls)

        self.log_and_print(
            f"add_paper(): legacy path miss Failed to process PDFs from available URLs "
            f"corpus_id={corpus_id} title={log_title(paper_title)} Skipping.")
        return LegacyFullTextResult(paper_urls=paper_urls)

    # Try to retrieve a paper's S2 record (that may include open access URLs), download the paper, and convert it to full-text Markdown.
    # Full text for a paper whose Semantic Scholar record is in hand.  Returns its key, or None.
    def _add_paper(self, paper_data:dict, corpus_id:str=None, s2_id:str=None, paper_title:str=None):
        original_title = paper_title # Save the original title, in case we need to use it later

        # It may return as a dictionary with a single key, "data", containing the paper information
        if (isinstance(paper_data, dict) and ("data" in paper_data) and (isinstance(paper_data["data"], list))):
            paper_data = paper_data["data"][0]

        # Step 1B: Get the corpus_id, s2_id, and title from the paper data
        failure = False

        # Corpus ID
        corpusId = paper_data.get("corpusId", None)
        if (corpusId is None):
            print("ERROR: Paper data does not contain a valid corpus ID.")
            failure = True

        # S2 Paper ID
        paperId = paper_data.get("paperId", None)
        if (paperId is None):
            print("ERROR: Paper data does not contain a valid S2 ID.")
            failure = True
        s2_id = paperId

        # Title
        paper_title = paper_data.get("title", None)
        if (paper_title is None):
            print("ERROR: Paper data does not contain a valid title.")
            failure = True

        # Failure to retrieve any of these 3 items is considered a failure
        if (failure):
            # Add a record to the failed papers
            return None
        if (corpus_id is None):
            corpus_id = str(corpusId)

        legacy_result = self._get_fulltext_from_legacy_path(
            corpus_id=corpusId,
            paper_title=paper_title,
            paper_data=paper_data,
        )
        if not legacy_result.found_fulltext():
            self.log_and_print(
                f"add_paper(): no hits across the sources we tried for paper "
                f"corpus_id={corpusId} title={log_title(paper_title)}")
        fulltext_result = legacy_result

        # Pick a status
        status = PaperStatus.FULL_TEXT.value        # Default: assume the paper processing worked

        # If we have no paper markdown, then set the status to NO_PDF
        if (not fulltext_result.found_fulltext()):
            status = PaperStatus.METADATA_ONLY.value
        # If the markdown is empty or too short, set the status to NO_PDF
        elif (len(fulltext_result.fulltext.strip()) <= 100):
            status = PaperStatus.METADATA_ONLY.value

        self.log_and_print(
            f"add_paper(): status={status} corpus_id={corpusId} title={log_title(paper_title)}")

        # Additional metadata: Break down the publication date into year and month
        publication_date = paper_data.get("publicationDate", None)
        publication_year = None
        publication_month = None
        if (publication_date is not None):
            fields = publication_date.split("-")
            if (len(fields) >= 3):
                try:
                    publication_year = int(fields[0])
                except ValueError:
                    print(f"Error parsing publication year from date: {publication_date}")

                try:
                    publication_month = int(fields[1])
                except ValueError:
                    print(f"Error parsing publication month from date: {publication_date}")

        # Create a paper record
        packed = {
            "status": status,
            "s2_id": s2_id,
            "corpus_id": corpus_id,
            "title": paper_title,
            "publication_year": publication_year,       # Publication year
            "publication_month": publication_month,     # Publication month
            "s2_metadata": paper_data,
            "paper_urls": fulltext_result.paper_urls,                   # List of URLs for the paper PDF
            "paper_markdown": fulltext_result.fulltext,
        }

        # Add this paper to the paperstore
        self.add_log_entry("add_paper(): Adding paper to paperstore... corpus_id=" + str(corpus_id) + ", s2_id=" + str(s2_id) + ", paper_title=" + str(paper_title))
        primary_key = self._add_paper_by_keys(packed, corpus_id=corpus_id, s2_sha=s2_id, title=paper_title, alt_title=original_title)

        return primary_key


    # Helper function to try to populare URLs for papers from the S2 data
    def populate_paper_pdf_urls(self, s2_data:dict):
        self.add_log_entry("populate_paper_pdf_urls(): Populating paper PDF URLs from S2 data.")

        urls = []
        # Populate best-guess URLs for the paper PDF
        if (s2_data is None):
            return []

        paper_title = s2_data.get("title", "")
        if (paper_title is None) or (len(paper_title.strip()) < 10):
            print("ERROR: Paper data does not contain a valid title.")
            return []

        # Check if the S2 data has a PDF URL
        try:
            if ("openAccessPdf" in s2_data) and ("url" in s2_data["openAccessPdf"]):
                url = s2_data["openAccessPdf"]["url"]
                if (url is not None) and (len(url.strip()) > 0):
                    urls.append(url.strip())
        except Exception as e:
            print(f"Error extracting openAccessPdf URL: {e}")

        # Check for ArXiv ID
        try:
            if ("externalIds" in s2_data) and ("ArXiv" in s2_data["externalIds"]):
                arxiv_id = s2_data["externalIds"]["ArXiv"]
                if (arxiv_id is not None) and (len(arxiv_id.strip()) > 0):
                    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                    urls.append(url.strip())
        except Exception as e:
            print(f"Error extracting ArXiv ID: {e}")

        # Check for ACL ID
        try:
            if ("externalIds" in s2_data) and ("ACL" in s2_data["externalIds"]):
                acl_id = s2_data["externalIds"]["ACL"]
                if (acl_id is not None) and (len(acl_id.strip()) > 0):
                    url = f"https://aclanthology.org/{acl_id}.pdf"
                    #urls.append(url.strip())
                    # This is high quality -- put it on the top of the list
                    urls.insert(0, url.strip())
        except Exception as e:
            print(f"Error extracting ACL ID: {e}")

        # If there are still no PDF links, then try an Arxiv search to see if this paper is on Arxiv
        if (len(urls) == 0):
            self.add_log_entry("populate_paper_pdf_urls(): No PDF URLs found in S2 data. Trying to find paper using Arxiv API by title: `" + paper_title + "`")
            best_match = find_pdf_arxiv(paper_title)
            if (best_match is not None) and ("id" in best_match):
                arxiv_id = best_match["id"].split("/")[-1]
                url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                urls.append(url.strip())
            self.add_log_entry("populate_paper_pdf_urls(): Arxiv API search complete.")

        # Mistral OCR only fetches https URLs: an http one is refused outright (a 422) before any
        # download is tried.  Semantic Scholar gives arXiv's open-access links as http://arxiv.org/...,
        # so every arXiv paper spent its first attempt on a certain failure.  Upgrade them, and drop
        # any duplicate that upgrading makes.
        upgraded = []
        for url in urls:
            if (url.lower().startswith("http://")):
                url = "https://" + url[len("http://"):]
            if (url not in upgraded):
                upgraded.append(url)

        # Return the list of URLs
        return upgraded


# Helper function to query the Arxiv API for a paper (by title)
def find_pdf_arxiv(paper_title:str):
    #global LAST_ARXIV_API_CALL
    #MIN_TIME_BETWEEN_REQUESTS_SEC = 3.5
    # Use the Arxiv API to find a paper by title
    import requests
    import time

#   with THREAD_LOCK_ARXIV_API:

    try:
        # # Step 0: Check how long it's been since the last Arxiv API call
        # current_time = time.time()
        # if (current_time - LAST_ARXIV_API_CALL < MIN_TIME_BETWEEN_REQUESTS_SEC):
        #     # If it's been less than the minimum time, wait for the remaining time
        #     wait_time = MIN_TIME_BETWEEN_REQUESTS_SEC - (current_time - LAST_ARXIV_API_CALL)
        #     print(f"Waiting for {wait_time:.2f} seconds before making the next Arxiv API call...")
        #     time.sleep(wait_time)
        # # Update the last Arxiv API call time
        # LAST_ARXIV_API_CALL = time.time()

        # Take a turn: title searches from every thread are spaced ARXIV_SECONDS_BETWEEN_REQUESTS apart
        global arxiv_next_slot
        with THREAD_LOCK_ARXIV:
            t = time.time()
            slot = max(t, arxiv_next_slot)
            arxiv_next_slot = slot + ARXIV_SECONDS_BETWEEN_REQUESTS
        if (slot > t):
            time.sleep(slot - t)


        # Step 1: Make a request to the Arxiv API
        # Endpoint: http://export.arxiv.org/api/{method_name}?{parameters}
        base_url = "https://export.arxiv.org/api/query?"
        search_query = f"search_query={paper_title.replace(' ', '+')}"
        url = base_url + search_query
        print(f"Searching Arxiv for paper with title: `{paper_title}`")
        response = requests.get(url, timeout=60)

        if (response.status_code != 200):
            print(f"Error: {response.status_code} - {response.text}")
            return None

        # Step 2: Extract the response (not XML/etc, just the raw text content)
        content = response.text

        # Convert all the Atom XML entires to JSON
        import xml.etree.ElementTree as ET
        root = ET.fromstring(content)
        entries = root.findall('{http://www.w3.org/2005/Atom}entry')
        papers = []
        for entry in entries:
            paper = {
                "id": entry.find('{http://www.w3.org/2005/Atom}id').text,
                "updated": entry.find('{http://www.w3.org/2005/Atom}updated').text,
                "published": entry.find('{http://www.w3.org/2005/Atom}published').text,
                "title": entry.find('{http://www.w3.org/2005/Atom}title').text,
                "summary": entry.find('{http://www.w3.org/2005/Atom}summary').text,
                "authors": [author.find('{http://www.w3.org/2005/Atom}name').text for author in entry.findall('{http://www.w3.org/2005/Atom}author')],
                "links": {link.get('rel'): link.get('href') for link in entry.findall('{http://www.w3.org/2005/Atom}link')}
            }
            papers.append(paper)

        # Step 3: Try to find the paper with the best title match
        def normalize_title(s:str):
            import re
            s = s.lower()
            s = re.sub(r"[^a-z0-9\s]", "", s)
            s = re.sub(r"\s+", " ", s).strip()
            return s

        # Returns a float
        def similarity(a:str, b:str):
            from difflib import SequenceMatcher
            return SequenceMatcher(None, a, b).ratio()

        # Find the best match
        best_match = None
        best_score = 0.0
        MIN_THRESH = 0.95
        normalized_query_str = normalize_title(paper_title)
        for paper in papers:
            normalized_paper_title = normalize_title(paper.get("title", ""))
            score = similarity(normalized_query_str, normalized_paper_title)
            print(f"Title: {normalized_paper_title}, Score: {score}")

            if score > best_score:
                best_score = score
                best_match = paper

        if (best_match is None) or (best_score < MIN_THRESH):
            print(f"No good match found for paper title: {paper_title} (best score: {best_score})")
            return None
        print(f"Best match found: {best_match['title']} (score: {best_score})")
        # Step 4: Print the best match and return it
        return best_match

    except Exception as e:
        print(f"Error finding paper on Arxiv: {e}")
        return None



# Stand-alone examples/tests.
if __name__ == "__main__":
    # Make an instance of the class
    paperstore = PaperStore()

    s2_id = "0e41fd22d483047bd8fdb1757d90c7702493567e"
    paper_data = paperstore.s2_api.find_paper_by_paperid(s2_id)
    print(json.dumps(paper_data, indent=4))
    print("\n\n")
    #paper_title = "DiscoveryWorld: a virtual environment for developing and evaluating automated scientific discovery agents"
    #paper_data = paperstore.s2_api.find_paper_by_title(paper_title)
    #print(json.dumps(paper_data, indent=4))

    exit(1)

    # Submit a number of sample requests
    request_ids = []
    # request_ids.append(paperstore.submit_paper(title="DiscoveryWorld: a virtual environment for developing and evaluating automated scientific discovery agents"))
    # request_ids.append(paperstore.submit_paper(corpus_id="12345", title="A Study on Birds"))
    # request_ids.append(paperstore.submit_paper(s2_sha="abcde12345", title="A Study on Turtles"))
    # request_ids.append(paperstore.submit_paper(title="ScienceWorld: Is your Agent Smarter than a 5th Grader?"))
    # request_ids.append(paperstore.submit_paper(title="A Study on Large Language Models"))

    # # Duplicate detection
    # request_ids.append(paperstore.submit_paper(title="DiscoveryWorld: a virtual environment for developing and evaluating automated scientific discovery agents"))
    # request_ids.append(paperstore.submit_paper(corpus_id="12345", title="A Study on Birds"))
    # request_ids.append(paperstore.submit_paper(s2_sha="abcde12345", title="A Study on Turtles"))
    # request_ids.append(paperstore.submit_paper(title="ScienceWorld: Is your Agent Smarter than a 5th Grader?"))
    # request_ids.append(paperstore.submit_paper(title="A Study on Large Language Models"))

    # Test of the (internal) cache
    request_ids.append(paperstore.submit_paper(corpus_id="215416146"))

    # Example of waiting for the requests to complete
    completed_requests = {}
    while (len(completed_requests) < len(request_ids)):
        # Check to see if the work is completed
        for request_id in request_ids:
            # Check to see if their work has already been retrieved
            if (request_id not in completed_requests):
                paper_key = paperstore.is_paper_request_complete(request_id)
                if (paper_key is not None):
                    completed_requests[request_id] = paper_key
                    print("main: Retrieved work for request ID '" + str(request_id) + "': " + str(paper_key))

        # Sleep (so we're not busy waiting)
        time.sleep(1)

    # Show the completed requests
    print("Completed requests:")
    for request_id, paper_key in completed_requests.items():
        print(f"Request ID: {request_id}, Paper Key: {paper_key}")

    # Save the paperstore to a test file
    paperstore.save("paperstore.debug.json")

    # Try to get the paper text of each paper
    print("Getting paper text (by key):")
    for primary_key in completed_requests.values():
        print(f"Retrieving paper text for primary key: {primary_key}")
        # Get the paper text by its key
        paper_text = paperstore.get_paper_text_by_key(primary_key)
        # Show the first 100 characters of the paper text
        if (paper_text is not None):
            print(f"Paper text for {primary_key}: {paper_text[:100]}...")
        else:
            print(f"Paper text for {primary_key} is None.")


    time.sleep(10)

    # Stop the thread
    paperstore.stop_thread()

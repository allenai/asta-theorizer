---
name: asta-theorizer
description: Generate literature-grounded scientific theories or hypotheses with Theorizer, from papers found with Paper Finder or Semantic Scholar, the user's own papers, a list of papers, or an author's work. Use when the user asks to generate theories or hypotheses about a research question, run or continue a Theorizer run, refine theories, score their novelty, discover variables a first pass missed, or check their Theorizer setup.
---

# Theorizer

Theorizer builds theories from papers: it plans a run from a research question, extracts evidence
from each paper with a schema, and generates theories (laws with supporting evidence) from what it
extracted. You run it through its Python library and work with the user on the results.

**AGENTS.md is the library's guide.** Read it before the first run: it has every stage, how they
connect, the rules a run must follow, and the workflows this skill draws on. Where it is:

- installed as a plugin: `${CLAUDE_PLUGIN_ROOT}/AGENTS.md`
- in a clone of the Theorizer repository: `AGENTS.md` at the repository root
- otherwise: in the Theorizer checkout that [setup.md](setup.md) made

Follow its Rule 0 throughout: one run, one new directory, and everything the run produces goes in it.

## Setup

If your environment says Theorizer is set up, skip setup. Otherwise, before the first run, follow
[setup.md](setup.md). It checks what is installed and which keys are present, and says what to do
about anything missing. Some gaps only narrow the choices (no Mistral key, no Asta sign-in) or slow
the run (no Semantic Scholar key); note them, because the plan has to say so.

## The default run

Offer this run unless the user asks for something else. Its steps: plan, show the plan and wait,
find papers, fetch their full text, extract, generate theories, then check in.

### 1. Plan

Open a new run directory, `theorizer-runs/<name>/` under the current directory, with
`th.Config.init(project_dir="theorizer-runs/<name>")`. Make the name from the question: about four
lowercase words joined by hyphens, such as `sleep-loss-working-memory`. If that directory exists,
add `-2`, `-3`, and so on; never reuse one. Later steps call this directory `<run>`. Then run
`th.Pipeline.plan_theory_query()` on the user's question as they wrote it, leaving out instructions meant for the run itself (how many
papers, which models). Add only what they gave you:

- a **theory shape** (an IF ... THEN rule, a threshold equation, a production rule) goes into the
  question: Theorizer finds laws far more readily when it is told their shape;
- a **focus** (a mechanism, a population, a gap to aim at) goes in as `mission_statement=`. Pass the
  same mission statement to every stage that takes it (AGENTS.md, "Theory queries and mission
  statements"); none carries it over from another.

### 2. Show the plan, and wait

Describe the run as its steps, in the order they will happen, quoting the plan where a step uses
it:

1. **Your question**: the question as the user wrote it, and the focus, if they gave one.
2. **Finding papers**: the source and the exact request you will send it. By default that is
   Paper Finder, Asta's search agent, with the request you write for it (see
   [Paper sources](#paper-sources)): Paper Finder reads the request as a description of what to
   find, not as keywords to match, runs several searches over Semantic Scholar, has a model judge
   each paper it finds against the description, and returns them ranked. For another source, say
   what it does with its query (Semantic Scholar keyword search matches the words). Then the
   count: Theorizer takes papers from the top of the ranking, keeps those whose full text it can
   get, and goes down the list until it has 100.
3. **Reading the papers**: what Theorizer will pull out of each one (the plan's `extraction_query`)
   and the fields it records (the names in `extraction_schema`), and the model that does it
   (`th.Config.DEFAULT_MODEL_EXTRACTION` after `init()`).
4. **Writing theories**: the wording Theorizer writes theories from (the plan's
   `theory_request_normalized`), with one line saying it is the user's question put in the form its
   prompts expect, not a change of meaning; and the model (`th.Config.DEFAULT_MODEL_PRIMARY`).
5. **Then**: the results are published if your environment can, and you check in about next steps.

Put any fallback that setup left you with in the step it changes: without Asta sign-in, Paper Finder
is unavailable and the search uses Semantic Scholar or a web search instead (step 2); without a
Mistral key, papers are converted locally with pymupdf4llm, which loses some equations, tables and
figure text (step 3).

Without a Semantic Scholar key, say so here too, and recommend getting one: keyless requests share
one small allowance among everyone using Semantic Scholar without a key, so fetching is slow, and
when that allowance is busy Semantic Scholar refuses requests outright, sometimes for many minutes.
Theorizer paces itself and waits refusals out, but a paper still refused after that is left out of
the run. A key makes refusals rarer and shorter, not impossible. The user can request a free key
at https://www.semanticscholar.org/product/api#api-key-form and set it as setup.md says (never in the
chat), before the run starts; or start without it.

Then offer to change it: a focus, a theory shape, or the papers (another source, their own papers,
papers that must be included, or papers that should be the whole corpus). Leave out what they have
already settled.

**Wait for a go-ahead** before going further. If they change something, plan again if the change
affects the plan (a new focus or shape does), and show it again.

### 3. Papers

Find the papers (see [Paper sources](#paper-sources)), then fetch their full text:

```python
import json
target = 100
cands = json.load(open("<run>/papers/candidates-001-paperfinder.json"))["candidates"]
found, used = {}, 0
while (len(found) < target) and (used < len(cands)):
    batch = cands[used:used + (target - len(found))]
    used += len(batch)
    result = th.Pipeline.fetch_papers(batch)
    if result["num_to_retry"] > 0:
        result = th.Pipeline.fetch_papers(batch)      # tries again only what timed out or was refused
    for paper in result["papers"]:
        found.setdefault(paper["paper_id"], paper)    # a paper already fetched is returned again; keep one
papers = list(found.values())
```

`fetch_papers()` fetches every candidate it is given and returns only those that got full text, so
with paywalled papers it usually returns fewer than it was given: that is why the loop tops up from
further down the list. The list's order is its ranking, so take candidates from the top. Theorizer
extracts from full text only, so a paper without it is left out. If the list runs out before the
target, search again from another angle on the question and run the same loop over the new
candidates, adding to the same `found`. If the target still is not reached, go on with the papers
that have full text, and say how many papers the theories rest on, out of the target. Never pad the
corpus with abstract-only papers. Extract from all of `papers`, not just the last batch.

A paper the run already holds is not fetched again, with two exceptions that `fetch_papers()` retries
by itself when called again in the same run: a paper whose download and conversion timed out, and one
Semantic Scholar kept refusing to look up (it prints why and counts them in `num_to_retry`).

Semantic Scholar refusing requests (HTTP 429, "every request waits ... s") is normal, with a key as
well as without: Theorizer waits each refusal out and tries again, and the fetch carries on. It is a
problem only if papers end up unfetched because of it (`num_to_retry` above 0). If
Semantic Scholar is still refusing after the retry, tell the user what it printed; without a
Semantic Scholar key, a key is the fix. If fetching failed for another reason that is now fixed (a
Mistral key that was refused, say), open a new run directory (the same name with the next number) and
fetch the same candidates there.

### 4. Extract and generate

Extract with the plan's schema, flatten the records, generate theories, and save them to the
theory store: AGENTS.md Workflow 1, with the library's own defaults. Then:

If your environment has a way to publish results, publish the paper list once the papers are fetched, the theories after every generation, and again after a novelty evaluation. Each time, give the user the link to what you published; never open a browser or another app to show it unless they ask.

### 5. Check in

List the theories, one line each, and ask what the user wants next:

- **Evaluate novelty**: `th.Evaluate.novelty(store)`, with `store` loaded from the run's
  `theorystore.json`. It scores the laws the generator rated new or somewhat new, against every
  paper in the run. Report each scored law's verdict.
- **Refine**: generate again from the same records, with the user's direction (a focus, a mechanism,
  a kind of explanation, theories to set aside) in the mission statement and a new `save_as=`,
  then `to_theorystore()` so the new theories join the run's theory store. Nothing is extracted again.
- **Discover variables** the first pass missed: AGENTS.md Workflow 2(a), then extract and generate
  for each new schema, each with its own schema id and `save_as=`, and `to_theorystore()` after
  each generation.
- **Anything else** the library supports (below).

After each, report what it produced and check in again.

## Paper sources

Which source to use, in order: what the user asks for; then the default your environment names, as a
line such as `Theorizer paper source: Paper Finder, 100 papers`; then Paper Finder when the user is
signed in to Asta; otherwise Semantic Scholar. Every source goes through `scripts/papers.py`
(beside this file), which saves the candidates in the run directory, numbered, and prints the path:
pass that file's `candidates` to `fetch_papers()`. Paths to the scripts here are relative to this
skill's directory; run them with the Python Theorizer is installed in (for example
`.venv/bin/python <skill directory>/scripts/papers.py ...`).

- **Paper Finder** (needs Asta sign-in). Paper Finder takes a request in plain language, the way
  a person asks for papers on its website, so write one rather than passing the plan's
  `paper_search_query` (a keyword string written for Semantic Scholar's search). Write it from the
  user's question and focus: one or two sentences beginning "Find papers", saying what the papers
  should report, which is the evidence the theories will rest on (the plan's `extraction_query`
  says what that is). Keep the question's specifics and context (the population, the measures,
  the setting), add nothing the user did not ask about, and use no Boolean operators or keyword
  lists. For example, for "Why does sleep loss impair working memory in healthy adults?":
  `Find papers that measure how sleep deprivation or sleep restriction affects working memory
  performance in healthy adults.` Use the same mode Asta's own Theorizer uses:

  ```bash
  asta literature interactive "<your request>" --mode infer --timeout 600 -o <run>/papers/paperfinder-1.json
  python scripts/papers.py paperfinder <run>/papers/paperfinder-1.json --run <run>
  ```

  If Paper Finder answers with a question or text and no papers, `papers.py paperfinder` prints its
  answer: refine the query, or ask the user.
- **The user's own files**: `th.PaperImport.import_papers(<folder, files or glob>)` instead of
  `fetch_papers()` (AGENTS.md, "The stages"; the repository's `examples/02_BringYourOwnPapers.py` shows it whole). PDFs need Mistral OCR (`ocr="mistral"`);
  without a Mistral key, convert them first and import the markdown:
  `python scripts/papers.py convert <pdf folder> --run <run>`, then import `<run>/markdown/`.
- **A list of papers** (DOIs, arXiv ids, Semantic Scholar ids, corpus ids, titles):
  `python scripts/papers.py ids <item> ... --run <run>` (or `--from <file>`, one per line). It saves
  what it found and lists what it could not: tell the user which ones.
- **An author**, by name or Semantic Scholar author id, to generate theories that author might be
  interested in: `python scripts/papers.py author "<name or id>" --run <run>`. If it exits with
  status 2, several authors match: show the user the list and ask which one, then rerun with the id.
  Use their papers as the corpus, or as the starting point for a wider search on the topics they
  cover, whichever the user wants; ask if it is not clear.
- **Semantic Scholar keyword search**, no sign-in needed:
  `python scripts/papers.py s2-search "<short keyword query>" --run <run>` (`--open-access` keeps
  papers with an open-access PDF; `--limit N`). Its keyword search wants a few words, not the plan's
  full sentence.
- **A web search by you**: find the papers, gather their titles or DOIs, then
  `python scripts/papers.py ids ...`.

**Without a Mistral key**, `fetch_papers()` cannot convert PDFs. Download the open-access PDFs,
convert them locally and import them instead:

```bash
python scripts/papers.py download <run>/papers/candidates-<NNN>-<source>.json --run <run>
python scripts/papers.py convert <run>/pdfs --run <run>
```

then `th.PaperImport.import_papers("<run>/markdown/")`. Publisher sites often refuse downloads;
`download` lists the ones that failed. Apply the same rule as above: top up from further candidates,
then report how many papers the theories rest on.

## Long stages

Fetching, extraction and generation can take a long time on 100 papers. Write each long stage as a
script in the run directory and run it from there, in the background when you can, with its output
going to a log file in the run directory. Tell the user it has started, and the result when it ends.

While it runs, give the user a status update about every 5 minutes; never wait silently for a long
command. Each update says the stage, how far it has got (from the log and from what the stages save,
`th.Project.show()`: for example "fetching: 40 of 100 papers with full text, 62 candidates tried"),
and when it should finish, as a clock time worked out from the rate so far ("at this rate, about
14:40"). Say so when there is not yet enough progress to estimate. Mention anything going wrong that
the log shows, such as failed downloads. Mention Semantic Scholar's rate-limit waits only when they
are holding the fetch up (no progress since the last update), as a delay, not a failure.

A run that stops part-way resumes: AGENTS.md, "Long runs resume after a crash".

## Beyond the default run

You can compose the stages as AGENTS.md documents them, when the user wants something the default run
does not do: symbolic laws (Workflow 3), sweeping generation by output or inference type, improving
the schema before extracting at scale (Workflow 2), picking up an earlier run (Workflow 4), or writing
the records and theories yourself (Workflow 5). Say what you will run before you run it, and report
what you ran. Theorizer runs each stage on its own models; never stand in for a stage yourself unless
the user asks you to.

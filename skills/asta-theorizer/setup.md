# Theorizer setup

Run the check first. It reports everything in one pass, and never prints a key:

```bash
python3 <skill directory>/scripts/check.py
```

(`scripts/check.py` is beside this file.) It exits with status 0 when the required items are present.
It checks Theorizer in the Python that runs it: once Theorizer is installed in a virtual
environment, run the check with that environment's Python (`.venv/bin/python …/check.py`), or it
will report Theorizer as missing.
Then deal with what it reports, in this order. Never ask the user to paste a key into the chat, where
it would stay in the transcript.

## Required

- **Python 3.12 or later, and uv.** If uv is missing, point the user to
  https://docs.astral.sh/uv/getting-started/installation/.
- **Theorizer.** Install it into a virtual environment the user agrees to; a new one in the working
  directory is a good default (`uv venv --python 3.13 .venv`, then `uv pip install` installs into it):
  - installed as a plugin: `uv pip install "${CLAUDE_PLUGIN_ROOT}"`. That is the copy of Theorizer
    this skill came with, so the two match.
  - in a clone of the Theorizer repository: `uv pip install -e .` from the clone.
  - otherwise: install the release this skill was written for, and clone it for its AGENTS.md:

    ```bash
    uv pip install "git+https://github.com/allenai/asta-theorizer@v0.2.1"
    git clone --depth 1 --branch v0.2.1 https://github.com/allenai/asta-theorizer
    ```

  Then run every Theorizer step with that environment's Python.
- **Model access**: an OpenAI key, an Anthropic key, or a LiteLLM proxy. Theorizer reads keys from the
  environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) or from `~/.config/asta/api_keys.donotcommit.json`
  (`{"openai": "..."}` or `{"anthropic": "..."}`). Writing that file is the fix that needs no restart:
  Theorizer reads it on the next call. A proxy needs both `LITELLM_BASE_URL` and `LITELLM_USER_KEY`.
  Theorizer's default models are OpenAI's; with only an Anthropic key, set the models with
  `th.Config.set_models()` (AGENTS.md, "Models").

## Needed for the default run, with a fallback

Say in the plan which fallback is in effect, before the run starts.

- **A Mistral key** (`MISTRAL_API_KEY`, or `"mistral"` in the key file). `fetch_papers()` converts
  each paper's PDF with Mistral OCR. Without it, offer local conversion: `scripts/papers.py download`
  and `convert`, which need `pymupdf4llm` (`uv pip install pymupdf4llm`; AGPL licence). It handles
  most papers reasonably well, but can lose equations, tables and text inside figures; AGENTS.md
  ("PDF → Markdown conversion without Mistral") has the details.
- **Asta sign-in**, for Paper Finder. Every `asta` command needs it. If `asta` is not installed, offer
  to install it, then sign in:

  ```bash
  uv tool install "git+https://github.com/allenai/asta-plugins.git"
  asta auth login
  ```

  `asta auth login` opens a browser sign-in; the user completes it themselves. An `ASTA_TOKEN` in the
  environment also counts. Without sign-in, offer Semantic Scholar (`scripts/papers.py s2-search`,
  `author`, `ids`) or a web search by you.

## Optional

- **A Semantic Scholar key** (`SEMANTIC_SCHOLAR_API_KEY` or `S2_API_KEY`, or
  `s2_key.donotcommit.txt` beside the key file). Without one, fetching and lookups are limited to
  about one request a second, and when Semantic Scholar's shared keyless allowance is busy they are
  refused outright, sometimes for many minutes, which can leave papers out of a run. Recommend one. A
  key makes refusals rarer and shorter, not impossible; Theorizer waits them out either way. The user can request a free key at
  https://www.semanticscholar.org/product/api#api-key-form.
- **git**, only to install Theorizer from GitHub.

Run the check again after a change, to confirm it took.

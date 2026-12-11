#!/usr/bin/env python3
"""Report what a Theorizer run needs, in one pass.

    python check.py           # one line per item, with what a missing item limits
    python check.py --json    # the same, as JSON

Exit status 0 when the required items are present (Python 3.12 or later, and some model access),
1 otherwise.  Keys are looked up where Theorizer's Config.init() looks: the environment, then
api_keys.donotcommit.json / s2_key.donotcommit.txt in the working directory, then ~/.config/asta/.
A key's value is never printed.  Standard library only: this runs before Theorizer is installed.
"""

import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys

# The Theorizer version this skill was written for (kept equal to pyproject.toml by a test).
SKILL_VERSION = "0.2.1"
KEY_FILE = "api_keys.donotcommit.json"
S2_KEY_FILE = "s2_key.donotcommit.txt"


def key_dirs():
    # Config.find_key_file()'s order: the working directory, ~/.config/asta, then the checkout (or
    # installed package) Theorizer runs from, and its engine's src/.
    dirs = [os.getcwd(), os.path.join(os.path.expanduser("~"), ".config", "asta")]
    spec = importlib.util.find_spec("theorizer")
    if spec is not None and spec.origin:
        package_dir = os.path.dirname(os.path.abspath(spec.origin))
        repo_root = os.path.dirname(package_dir)
        engine_src = os.path.join(package_dir, "_engine", "src")
        dirs += [repo_root, engine_src if os.path.isdir(engine_src) else os.path.join(repo_root, "src")]
    return dirs


def file_keys():
    # The first key file found wins, as in Config.init().
    for directory in key_dirs():
        path = os.path.join(directory, KEY_FILE)
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    keys = json.load(f)
            except (OSError, ValueError):
                return {}
            return {name: value for name, value in keys.items() if isinstance(value, str) and value.strip()}
    return {}


def s2_key_in_file():
    for directory in key_dirs():
        path = os.path.join(directory, S2_KEY_FILE)
        if os.path.isfile(path):
            with open(path) as f:
                return bool(f.read().strip())
    return False


def env(name):
    return bool(os.environ.get(name, "").strip())


def key(env_names, file_name, keys):
    if any(env(name) for name in env_names):
        return {"present": True, "source": "environment"}
    if file_name in keys:
        return {"present": True, "source": "file"}
    return {"present": False, "source": None}


def model_access(keys):
    if env("LITELLM_BASE_URL") and env("LITELLM_USER_KEY"):
        return {"kind": "litellm", "source": "environment"}
    for kind, env_name in (("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")):
        found = key([env_name], kind, keys)
        if found["present"]:
            return {"kind": kind, "source": found["source"]}
    return {"kind": None, "source": None}


def asta():
    if not shutil.which("asta"):
        return {"installed": False, "signed_in": False, "via": None}
    if env("ASTA_TOKEN"):
        return {"installed": True, "signed_in": True, "via": "ASTA_TOKEN"}
    try:
        done = subprocess.run(["asta", "auth", "print-token", "--raw", "--refresh"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=30)
        signed_in = done.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        signed_in = False
    return {"installed": True, "signed_in": signed_in, "via": "login" if signed_in else None}


def theorizer():
    if importlib.util.find_spec("theorizer") is None:
        return {"installed": False, "version": None, "expected": SKILL_VERSION, "matches": False}
    try:
        version = importlib.metadata.version("asta-theorizer")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"installed": True, "version": version, "expected": SKILL_VERSION, "matches": version == SKILL_VERSION}


def collect():
    keys = file_keys()
    s2 = key(["SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"], None, {})
    if not s2["present"] and s2_key_in_file():
        s2 = {"present": True, "source": "file"}
    return {
        "python": {"version": "%d.%d.%d" % sys.version_info[:3], "ok": sys.version_info[:2] >= (3, 12)},
        "uv": shutil.which("uv") is not None,
        "git": shutil.which("git") is not None,
        "theorizer": theorizer(),
        "model_access": model_access(keys),
        "mistral": key(["MISTRAL_API_KEY"], "mistral", keys),
        "semantic_scholar_key": s2,
        "asta": asta(),
        "pymupdf4llm": importlib.util.find_spec("pymupdf4llm") is not None,
    }


def required_ok(report):
    return report["python"]["ok"] and report["model_access"]["kind"] is not None


def lines(report):
    def where(item):
        return " (" + item["source"] + ")" if item.get("source") else ""

    py, th, model, asta_ = report["python"], report["theorizer"], report["model_access"], report["asta"]
    out = [
        "Python " + py["version"] + (": ok" if py["ok"] else ": too old (Theorizer needs 3.12 or later)"),
        "uv: " + ("found" if report["uv"] else "missing (needed to install Theorizer)"),
        "Theorizer: " + (("installed, " + str(th["version"])) if th["matches"]
                         else ("installed, " + str(th["version"]) + ", but this skill was written for " + th["expected"]
                               + " (its AGENTS.md may not match; install " + th["expected"] + ")") if th["installed"]
                         else "not installed"),
        "Model access: " + (model["kind"] + where(model) if model["kind"]
                            else "missing (set OPENAI_API_KEY or ANTHROPIC_API_KEY, or LITELLM_BASE_URL and LITELLM_USER_KEY)"),
        "Mistral key: " + ("present" + where(report["mistral"]) if report["mistral"]["present"]
                           else "missing (fetched papers can't be converted with Mistral OCR; local conversion with pymupdf4llm is the fallback)"),
        "Asta: " + ("signed in (" + asta_["via"] + ")" if asta_["signed_in"]
                    else "installed, not signed in (Paper Finder needs `asta auth login`)" if asta_["installed"]
                    else "not installed (no Paper Finder; Semantic Scholar or a web search instead)"),
        "Semantic Scholar key: " + ("present" + where(report["semantic_scholar_key"]) if report["semantic_scholar_key"]["present"]
                                    else "missing (optional; Semantic Scholar requests are limited to about one a second)"),
        "pymupdf4llm: " + ("installed" if report["pymupdf4llm"] else "not installed (only needed for local PDF conversion)"),
        "git: " + ("found" if report["git"] else "missing (only needed to install Theorizer from GitHub)"),
    ]
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    report = collect()
    if "--json" in argv:
        print(json.dumps(report, indent=2))
    else:
        print("\n".join(lines(report)))
    return 0 if required_ok(report) else 1


if (__name__ == "__main__"):
    sys.exit(main())

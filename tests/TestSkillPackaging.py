# TestSkillPackaging.py
# The repository is also a Claude Code plugin, "asta-theorizer", whose root is the repository root, so
# an installed plugin carries the library and AGENTS.md beside the skill.  The plugin's version is the
# library's version: the skill is written against the library at that version.
#
# Runs offline.
#
#     python tests/TestSkillPackaging.py

import json
import os
import sys
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_json(*parts):
    with open(os.path.join(REPO, *parts)) as f:
        return json.load(f)


def plugin_json():
    return load_json(".claude-plugin", "plugin.json")


def marketplace_json():
    return load_json(".claude-plugin", "marketplace.json")


def pyproject():
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)


def test_plugin_version_matches_pyproject():
    assert plugin_json()["version"] == pyproject()["project"]["version"] == "0.2.1"


def test_every_copy_of_the_version_is_in_step():
    # A loose skill install fetches the library at the tag setup.md names, and check.py compares the
    # installed library with the skill's version: every copy must move with pyproject.toml.
    version = pyproject()["project"]["version"]
    assert marketplace_json()["plugins"][0]["version"] == version
    with open(os.path.join(REPO, "skills", "asta-theorizer", "setup.md")) as f:
        setup = f.read()
    assert ("@v" + version + '"') in setup and ("--branch v" + version + " ") in setup, "setup.md names another version"
    sys.path.insert(0, os.path.join(REPO, "skills", "asta-theorizer", "scripts"))
    import check
    assert check.SKILL_VERSION == version, check.SKILL_VERSION


def test_plugin_name():
    assert plugin_json()["name"] == "asta-theorizer"


def test_marketplace_lists_the_plugin_at_the_repo_root():
    plugins = marketplace_json()["plugins"]
    assert len(plugins) == 1, plugins
    assert (plugins[0]["name"] == "asta-theorizer") and (plugins[0]["source"] == "./"), plugins[0]


def test_in_clone_symlink_points_at_the_skill():
    link = os.path.join(REPO, ".claude", "skills", "asta-theorizer")
    skill = os.path.join(REPO, "skills", "asta-theorizer")
    assert os.path.islink(link) and (os.path.realpath(link) == os.path.realpath(skill)), link


def test_no_hooks():
    assert ("hooks" not in plugin_json()) and not os.path.exists(os.path.join(REPO, "hooks"))


def main():
    print("TestSkillPackaging.py")
    tests = [test_plugin_version_matches_pyproject, test_every_copy_of_the_version_is_in_step, test_plugin_name, test_marketplace_lists_the_plugin_at_the_repo_root,
             test_in_clone_symlink_points_at_the_skill, test_no_hooks]
    for test in tests:
        test()
        print("  " + test.__name__ + ": OK")
    print("TestSkillPackaging.py: " + str(len(tests)) + " test(s) passed")
    return 0


if (__name__ == "__main__"):
    sys.exit(main())

# TestSkillCheck.py
# skills/asta-theorizer/scripts/check.py reports, in one pass, what a Theorizer run needs: Python,
# uv, the library, model access, the Mistral and Semantic Scholar keys, and Asta sign-in for Paper
# Finder.  It finds keys where Config.init() does (the environment, then the key files in the working
# directory, then ~/.config/asta/), and never prints a key.
#
# Each test runs check.py in a fresh HOME and working directory, with PATH holding only stub commands.
# Runs offline.
#
#     python tests/TestSkillCheck.py

import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECK = os.path.join(REPO, "skills", "asta-theorizer", "scripts", "check.py")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def stub(bindir, name, exit_code):
    path = os.path.join(bindir, name)
    script = exit_code if isinstance(exit_code, str) else "exit " + str(exit_code) + "\n"
    write(path, "#!/bin/sh\n" + script)
    os.chmod(path, 0o755)


class Sandbox:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.path.join(self.tmp.name, "home")
        self.cwd = os.path.join(self.tmp.name, "work")
        self.bin = os.path.join(self.tmp.name, "bin")
        for d in (self.home, self.cwd, self.bin):
            os.makedirs(d)

    def fake_theorizer(self, version=None):
        # A `theorizer` package (and, with a version, its metadata) ahead of the real one on PYTHONPATH.
        root = os.path.join(self.tmp.name, "fakeroot")
        write(os.path.join(root, "theorizer", "__init__.py"), "")
        if version:
            write(os.path.join(root, "asta_theorizer-" + version + ".dist-info", "METADATA"),
                  "Metadata-Version: 2.1\nName: asta-theorizer\nVersion: " + version + "\n")
        return root

    def run(self, env=None, stubs=None, json_output=True):
        for name, code in (stubs or {}).items():
            stub(self.bin, name, code)
        full_env = {"HOME": self.home, "PATH": self.bin}
        full_env.update(env or {})
        args = [sys.executable, CHECK] + (["--json"] if json_output else [])
        done = subprocess.run(args, cwd=self.cwd, env=full_env, capture_output=True, text=True, timeout=60)
        report = json.loads(done.stdout) if json_output else None
        return report, done.returncode, done.stdout + done.stderr


def test_no_model_access_fails():
    report, code, _ = Sandbox().run()
    assert (report["model_access"]["kind"] is None) and (code == 1), (report, code)


def test_openai_key_in_environment():
    report, code, _ = Sandbox().run(env={"OPENAI_API_KEY": "sk-x"})
    assert (report["model_access"] == {"kind": "openai", "source": "environment"}) and (code == 0), (report, code)


def test_key_only_in_config_file_counts_and_is_not_printed():
    box = Sandbox()
    write(os.path.join(box.home, ".config", "asta", "api_keys.donotcommit.json"), '{"anthropic": "sk-ant-SECRET"}')
    report, code, _ = box.run()
    assert (report["model_access"] == {"kind": "anthropic", "source": "file"}) and (code == 0), (report, code)
    _, _, text = box.run(json_output=False)
    assert "SECRET" not in text, text


def test_litellm_needs_both_variables():
    report, _, _ = Sandbox().run(env={"LITELLM_BASE_URL": "http://proxy"})
    assert report["model_access"]["kind"] is None, report
    report, _, _ = Sandbox().run(env={"LITELLM_BASE_URL": "http://proxy", "LITELLM_USER_KEY": "k", "OPENAI_API_KEY": "sk"})
    assert report["model_access"] == {"kind": "litellm", "source": "environment"}, report


def test_asta_token_counts_as_signed_in():
    report, _, _ = Sandbox().run(env={"ASTA_TOKEN": "t"}, stubs={"asta": 1})
    assert report["asta"] == {"installed": True, "signed_in": True, "via": "ASTA_TOKEN"}, report


def test_asta_login_detected_by_print_token_exit_code():
    report, _, _ = Sandbox().run(stubs={"asta": 0})
    assert report["asta"] == {"installed": True, "signed_in": True, "via": "login"}, report


def test_asta_sign_in_check_refreshes_the_token():
    # A stored but expired token prints fine without --refresh; only a refresh proves Paper Finder will accept it.
    only_with_refresh = 'for a in "$@"; do [ "$a" = "--refresh" ] && exit 1; done\nexit 0\n'
    report, _, _ = Sandbox().run(stubs={"asta": only_with_refresh})
    assert report["asta"] == {"installed": True, "signed_in": False, "via": None}, report


def test_asta_installed_but_not_signed_in():
    report, _, _ = Sandbox().run(stubs={"asta": 1})
    assert report["asta"] == {"installed": True, "signed_in": False, "via": None}, report


def test_asta_missing():
    report, _, _ = Sandbox().run()
    assert report["asta"] == {"installed": False, "signed_in": False, "via": None}, report


def test_s2_key_from_file_in_working_directory():
    box = Sandbox()
    write(os.path.join(box.cwd, "s2_key.donotcommit.txt"), "abc\n")
    report, _, _ = box.run()
    assert report["semantic_scholar_key"] == {"present": True, "source": "file"}, report


def test_reports_a_version_other_than_the_skills():
    box = Sandbox()
    root = box.fake_theorizer(version="0.1.9")
    report, _, _ = box.run(env={"PYTHONPATH": root})
    assert report["theorizer"]["version"] == "0.1.9" and report["theorizer"]["matches"] is False, report
    _, _, text = box.run(env={"PYTHONPATH": root}, json_output=False)
    assert "0.1.9" in text and "written for" in text, text


def test_key_file_in_the_theorizer_checkout_counts():
    # Config.find_key_file() also looks in the checkout Theorizer runs from.
    box = Sandbox()
    root = box.fake_theorizer()
    write(os.path.join(root, "api_keys.donotcommit.json"), '{"openai": "sk-x"}')
    report, _, _ = box.run(env={"PYTHONPATH": root})
    assert report["model_access"] == {"kind": "openai", "source": "file"}, report


def test_mistral_and_tools():
    report, _, _ = Sandbox().run(env={"MISTRAL_API_KEY": "m"}, stubs={"uv": 0, "git": 0})
    assert report["mistral"] == {"present": True, "source": "environment"}, report
    assert (report["uv"] is True) and (report["git"] is True), report
    assert report["python"]["ok"] is True and report["theorizer"]["installed"] is True, report


def main():
    print("TestSkillCheck.py")
    tests = [test_no_model_access_fails, test_openai_key_in_environment, test_key_only_in_config_file_counts_and_is_not_printed,
             test_litellm_needs_both_variables, test_asta_token_counts_as_signed_in, test_asta_login_detected_by_print_token_exit_code,
             test_asta_sign_in_check_refreshes_the_token,
             test_asta_installed_but_not_signed_in, test_asta_missing, test_s2_key_from_file_in_working_directory,
             test_reports_a_version_other_than_the_skills, test_key_file_in_the_theorizer_checkout_counts, test_mistral_and_tools]
    for test in tests:
        test()
        print("  " + test.__name__ + ": OK")
    print("TestSkillCheck.py: " + str(len(tests)) + " test(s) passed")
    return 0


if (__name__ == "__main__"):
    sys.exit(main())

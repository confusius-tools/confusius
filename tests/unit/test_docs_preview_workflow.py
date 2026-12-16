"""Exercise the request gate without contacting GitHub or deploying a site."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/docs-preview.yml"
SHA = "a" * 40

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash") or not shutil.which("jq"),
    reason="The deployment workflow runs in Bash with jq on Ubuntu.",
)


@pytest.fixture
def request_environment(tmp_path: Path) -> dict[str, str]:
    return {
        **os.environ,
        "GH_REPO": "confusius-tools/confusius",
        "PR_NUMBER": "581",
        "BUILD_SHA": SHA,
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "COMMENT_LOG": str(tmp_path / "comments"),
        "MOCK_PR": json.dumps(
            {
                "state": "open",
                "head": {"sha": SHA, "ref": "feature", "repo": {"id": 123}},
                "labels": [{"name": "docs-preview"}],
            }
        ),
        "MOCK_RUNS": json.dumps(
            {
                "workflow_runs": [
                    {
                        "id": 101,
                        "head_sha": SHA,
                        "head_branch": "feature",
                        "head_repository": {"id": 123},
                        "status": "completed",
                        "conclusion": "success",
                        "pull_requests": [{"number": 581}],
                    }
                ]
            }
        ),
        "MOCK_ARTIFACTS": json.dumps(
            {"artifacts": [{"name": f"site-{SHA}", "expired": False}]}
        ),
    }


def run_request(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the actual workflow selection step with a fake GitHub CLI."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    script = workflow["jobs"]["request-preview"]["steps"][0]["run"]
    fake_cli = r"""
    gh() {
      case "$*" in
        *pulls/*) printf '%s' "$MOCK_PR" ;;
        *commits/*) printf '%s' "$MOCK_PRS" ;;
        *workflows/docs.yml/runs*) printf '%s' "$MOCK_RUNS" ;;
        *artifacts*) printf '%s' "$MOCK_ARTIFACTS" ;;
        'pr comment '*) printf '%s\n' "$*" >> "$COMMENT_LOG" ;;
        *) echo "Unexpected gh call: $*" >&2; return 99 ;;
      esac
    }
    """
    return subprocess.run(
        ["bash", "-c", fake_cli + script],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_preview_selects_labeled_pr_build(request_environment: dict[str, str]) -> None:
    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert Path(request_environment["GITHUB_OUTPUT"]).read_text() == (
        f"ready=true\npr_number=581\nhead_sha={SHA}\nrun_id=101\nartifact=site-{SHA}\n"
    )


def test_preview_requires_label(request_environment: dict[str, str]) -> None:
    pr = json.loads(request_environment["MOCK_PR"])
    pr["labels"] = []
    request_environment["MOCK_PR"] = json.dumps(pr)

    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert not Path(request_environment["GITHUB_OUTPUT"]).exists()
    assert not Path(request_environment["COMMENT_LOG"]).exists()


@pytest.mark.parametrize(
    "change",
    ["wrong_sha", "wrong_pr", "wrong_repo", "wrong_branch", "failed", "running"],
)
def test_preview_rejects_wrong_or_unfinished_builds(
    request_environment: dict[str, str], change: str
) -> None:
    runs = json.loads(request_environment["MOCK_RUNS"])
    run = runs["workflow_runs"][0]
    if change == "wrong_sha":
        run["head_sha"] = "b" * 40
    elif change == "wrong_pr":
        run["pull_requests"] = [{"number": 999}]
    elif change == "wrong_repo":
        run["head_repository"] = {"id": 999}
    elif change == "wrong_branch":
        run["head_branch"] = "unrelated"
    elif change == "failed":
        run["conclusion"] = "failure"
    else:
        run["status"] = "in_progress"
    request_environment["MOCK_RUNS"] = json.dumps(runs)

    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert not Path(request_environment["GITHUB_OUTPUT"]).exists()
    assert not Path(request_environment["COMMENT_LOG"]).exists()


@pytest.mark.parametrize("artifacts", [[], [{"name": f"site-{SHA}", "expired": True}]])
def test_preview_silently_waits_for_missing_or_expired_artifacts(
    request_environment: dict[str, str], artifacts: list[dict[str, object]]
) -> None:
    request_environment["MOCK_ARTIFACTS"] = json.dumps({"artifacts": artifacts})

    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert not Path(request_environment["GITHUB_OUTPUT"]).exists()
    assert not Path(request_environment["COMMENT_LOG"]).exists()


def test_preview_finds_fork_pr_without_run_metadata(
    request_environment: dict[str, str],
) -> None:
    request_environment["PR_NUMBER"] = ""
    pr = json.loads(request_environment["MOCK_PR"])
    pr["number"] = 581
    request_environment["MOCK_PRS"] = json.dumps([pr])
    runs = json.loads(request_environment["MOCK_RUNS"])
    runs["workflow_runs"][0]["pull_requests"] = []
    request_environment["MOCK_RUNS"] = json.dumps(runs)

    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert Path(request_environment["GITHUB_OUTPUT"]).read_text() == (
        f"ready=true\npr_number=581\nhead_sha={SHA}\nrun_id=101\nartifact=site-{SHA}\n"
    )


def test_preview_does_not_spam_comments_on_build_completion(
    request_environment: dict[str, str],
) -> None:
    request_environment["MOCK_ARTIFACTS"] = json.dumps({"artifacts": []})

    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert not Path(request_environment["GITHUB_OUTPUT"]).exists()
    assert not Path(request_environment["COMMENT_LOG"]).exists()


@pytest.mark.parametrize("change", ["new_commit", "label_removed", "closed"])
def test_deployment_rechecks_pr_before_using_deploy_credentials(
    request_environment: dict[str, str], change: str
) -> None:
    pr = json.loads(request_environment["MOCK_PR"])
    if change == "new_commit":
        pr["head"]["sha"] = "b" * 40
    elif change == "label_removed":
        pr["labels"] = []
    else:
        pr["state"] = "closed"
    request_environment.update(
        MOCK_PR=json.dumps(pr), EXPECTED_SHA=SHA, DOCS_DEPLOY_TOKEN="test-token"
    )
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    script = workflow["jobs"]["deploy-preview"]["steps"][2]["run"]
    fake_commands = r"""
    gh() { printf '%s' "$MOCK_PR"; }
    git() { echo 'Must not reach git' >> "$COMMENT_LOG"; return 99; }
    """

    result = subprocess.run(
        ["bash", "-c", fake_commands + script],
        env=request_environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert not Path(request_environment["COMMENT_LOG"]).exists()


@pytest.mark.parametrize(
    "filename, job",
    [
        ("docs.yml", "deploy-docs"),
        ("docs-preview.yml", "deploy-preview"),
        ("docs-cleanup-preview.yml", "cleanup"),
    ],
)
def test_all_docs_publishers_queue_without_replacing_pending_jobs(
    filename: str, job: str
) -> None:
    workflow = yaml.safe_load(WORKFLOW.with_name(filename).read_text(encoding="utf-8"))
    assert workflow["jobs"][job]["concurrency"] == {
        "group": "docs-publish",
        "queue": "max",
        "cancel-in-progress": False,
    }


def test_preview_request_step_runs() -> None:
    workflow = yaml.safe_load(
        WORKFLOW.with_name("docs-preview-request.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["request"]
    assert job["if"] == "github.event.label.name == 'docs-preview'"
    script = job["steps"][0]["run"].replace("${{ github.event.number }}", "581")

    result = subprocess.run(
        ["bash", "-e", "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "Docs preview requested for PR #581.\n"


def git_output(remote: Path, *arguments: str) -> str:
    """Run a read-only git command against the fake docs remote."""
    return subprocess.run(
        ["git", "--git-dir", str(remote), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def docs_remote(tmp_path: Path) -> Path:
    """Publish a docs site with an active, an unlabeled and a closed PR preview."""
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    shared = seed / "shared-assets"
    shared.mkdir(parents=True)
    for number in (1, 2, 3):
        preview = seed / "pr-preview" / f"pr-{number}"
        preview.mkdir(parents=True)
        (preview / "index.html").write_text(
            f'<img src="../../shared-assets/pr-{number}.png">'
        )
        (shared / f"pr-{number}.png").write_bytes(f"preview {number}".encode())
    versions = [
        {"version": f"pr-{number}", "title": f"PR #{number} Preview", "aliases": []}
        for number in (1, 2, 3)
    ]
    (seed / "pr-preview" / "versions.json").write_text(json.dumps(versions))
    (shared / "release.png").write_bytes(b"released image")
    (seed / "index.html").write_text('<img src="shared-assets/release.png">')
    for arguments in [
        ["init", "--bare", "-b", "main", str(remote)],
        ["init", "-b", "main", str(seed)],
        ["-C", str(seed), "config", "user.name", "Test"],
        ["-C", str(seed), "config", "user.email", "test@example.com"],
        ["-C", str(seed), "add", "."],
        ["-C", str(seed), "commit", "-m", "Initial site"],
        ["-C", str(seed), "push", str(remote), "main"],
    ]:
        subprocess.run(["git", *arguments], check=True, capture_output=True)
    return remote


PULL_REQUESTS = {
    "1": {"state": "open", "labels": [{"name": "docs-preview"}]},
    "2": {"state": "open", "labels": []},
    "3": {"state": "closed", "labels": [{"name": "docs-preview"}]},
}
COMMENTS = {
    "1": [],
    "2": [
        {
            "id": 21,
            "user": {"login": "github-actions[bot]"},
            "body": "Preview\n<!-- Sticky Pull Request Comment -->",
        },
        {"id": 22, "user": {"login": "github-actions[bot]"}, "body": "Other bot note"},
        {
            "id": 23,
            "user": {"login": "someone"},
            "body": "Quoting <!-- Sticky Pull Request Comment -->",
        },
    ],
    "3": [
        {
            "id": 31,
            "user": {"login": "github-actions[bot]"},
            "body": "Preview\n<!-- Sticky Pull Request Comment -->",
        }
    ],
}


def run_cleanup(
    tmp_path: Path, remote: Path, pull_requests: Mapping[str, object]
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the actual cleanup step with fake GitHub and docs-repo access."""
    sandbox = Path(tempfile.mkdtemp(dir=tmp_path))
    (sandbox / "tools").mkdir()
    shutil.copyfile(
        WORKFLOW.parents[2] / "tools" / "deduplicate_docs_assets.py",
        sandbox / "tools" / "deduplicate_docs_assets.py",
    )
    workflow = yaml.safe_load(
        WORKFLOW.with_name("docs-cleanup-preview.yml").read_text(encoding="utf-8")
    )
    script = workflow["jobs"]["cleanup"]["steps"][1]["run"]
    # `gh api --paginate URL --jq FILTER` lists comments; `gh api --method DELETE URL`
    # deletes one; any other call looks up a PR, failing for unknown numbers.
    fake_commands = r"""
    gh() {
      if [ "$2" = --method ]; then
        printf '%s\n' "$4" >> "$GH_LOG"
      elif [ "$2" = --paginate ]; then
        NUMBER=${3#*/issues/}
        jq --arg n "${NUMBER%%/*}" '.[$n]' <<< "$MOCK_COMMENTS" | jq -r "${@: -1}"
      else
        jq -e --arg n "${2##*/}" '.[$n]' <<< "$MOCK_PRS"
      fi
    }
    git() {
      if [ "$1" = clone ]; then
        command git clone "$MOCK_REMOTE" docs-repo
      else
        command git "$@"
      fi
    }
    """
    gh_log = sandbox / "gh.log"
    result = subprocess.run(
        ["bash", "-c", fake_commands + script],
        cwd=sandbox,
        env={
            **os.environ,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "GH_REPO": "confusius-tools/confusius",
            "DOCS_DEPLOY_TOKEN": "test-token",
            "GH_LOG": str(gh_log),
            "MOCK_REMOTE": str(remote),
            "MOCK_PRS": json.dumps(pull_requests),
            "MOCK_COMMENTS": json.dumps(COMMENTS),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    deleted = gh_log.read_text().splitlines() if gh_log.exists() else []
    return result, deleted


def test_cleanup_removes_only_unwanted_previews_and_unused_assets(
    tmp_path: Path, docs_remote: Path
) -> None:
    result, deleted = run_cleanup(tmp_path, docs_remote, PULL_REQUESTS)

    assert result.returncode == 0, result.stderr
    paths = git_output(docs_remote, "ls-tree", "-r", "--name-only", "main").split()
    assert sorted(paths) == [
        "index.html",
        "pr-preview/pr-1/index.html",
        "pr-preview/versions.json",
        "shared-assets/pr-1.png",
        "shared-assets/release.png",
    ]
    versions = json.loads(
        git_output(docs_remote, "show", "main:pr-preview/versions.json")
    )
    assert [version["version"] for version in versions] == ["pr-1"]
    assert git_output(docs_remote, "log", "-1", "--format=%s", "main") == (
        "docs: remove stale previews for PR #2 #3\n"
    )
    assert deleted == [
        "repos/confusius-tools/confusius/issues/comments/21",
        "repos/confusius-tools/confusius/issues/comments/31",
    ]


def test_cleanup_second_run_changes_nothing(tmp_path: Path, docs_remote: Path) -> None:
    run_cleanup(tmp_path, docs_remote, PULL_REQUESTS)
    head = git_output(docs_remote, "rev-parse", "main")

    result, deleted = run_cleanup(tmp_path, docs_remote, PULL_REQUESTS)

    assert result.returncode == 0, result.stderr
    assert git_output(docs_remote, "rev-parse", "main") == head
    assert deleted == []


def test_cleanup_publishes_nothing_when_a_lookup_fails(
    tmp_path: Path, docs_remote: Path
) -> None:
    head = git_output(docs_remote, "rev-parse", "main")
    pull_requests = {key: value for key, value in PULL_REQUESTS.items() if key != "1"}

    result, deleted = run_cleanup(tmp_path, docs_remote, pull_requests)

    assert result.returncode != 0
    assert git_output(docs_remote, "rev-parse", "main") == head
    assert deleted == []


def test_preview_rejects_closed_pr(request_environment: dict[str, str]) -> None:
    request_environment["MOCK_PR"] = json.dumps(
        {"state": "closed", "head": {"sha": SHA}}
    )

    result = run_request(request_environment)

    assert result.returncode == 0, result.stderr
    assert not Path(request_environment["GITHUB_OUTPUT"]).exists()
    assert not Path(request_environment["COMMENT_LOG"]).exists()

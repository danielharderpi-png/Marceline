# collectors.py
"""Deterministic morning-telemetry collectors. No LLM calls, no token cost.

Each collector returns a plain dict and never raises: failures are reported as
{"status": "error", "error": "..."} so one dead source can't sink the briefing.

Configuration (all optional) lives in ./collectors_config.json (see
collectors_config.example.json). Secrets come from the environment:
    GITHUB_TOKEN    - PAT with repo/actions:read (needed for private repos)
"""

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "collectors_config.json")
HTTP_TIMEOUT = 8

DEFAULT_CONFIG: Dict[str, Any] = {
    "github": {
        "owner": "",
        "repos": [],
    },
    "news_feeds": {
        "Hugging Face": "https://huggingface.co/blog/feed.xml",
        "Simon Willison": "https://simonwillison.net/atom/everything/",
    },
}


def load_config() -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        for key, val in user_cfg.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg


def _err(e: Exception) -> Dict[str, Any]:
    return {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


# --------------------------------------------------------------------------- #
# System vitals
# --------------------------------------------------------------------------- #
def collect_system_vitals() -> Dict[str, Any]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        disk = shutil.disk_usage("C:\\" if os.name == "nt" else "/")
        gb = 1024 ** 3
        out: Dict[str, Any] = {
            "status": "ok",
            "ram_total_gb": round(vm.total / gb, 1),
            "ram_available_gb": round(vm.available / gb, 1),
            "ram_used_percent": vm.percent,
            "c_drive_free_gb": round(disk.free / gb, 1),
            "c_drive_total_gb": round(disk.total / gb, 1),
        }
    except Exception as e:
        return _err(e)

    try:
        from llm_backend import get_gpu_vram_info

        gpu_info = get_gpu_vram_info()
        out["gpu"] = gpu_info if gpu_info else {"status": "gpu_unavailable"}
    except Exception as e:
        out["gpu"] = _err(e)
    return out


# --------------------------------------------------------------------------- #
# GitHub Actions
# --------------------------------------------------------------------------- #
def _gh_get(url: str, token: str) -> Any:
    import requests

    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _collect_repo_ci(owner: str, repo: str, token: str) -> Dict[str, Any]:
    base = f"https://api.github.com/repos/{owner}/{repo}"
    try:
        runs = _gh_get(f"{base}/actions/runs?per_page=1", token).get("workflow_runs", [])
        if not runs:
            return {"repo": repo, "status": "no_runs"}
        run = runs[0]
        info: Dict[str, Any] = {
            "repo": repo,
            "status": "ok",
            "workflow": run.get("name"),
            "branch": run.get("head_branch"),
            "run_state": run.get("status"),
            "conclusion": run.get("conclusion"),
            "commit_message": (run.get("head_commit") or {}).get("message", "").split("\n")[0][:120],
            "updated_at": run.get("updated_at"),
            "url": run.get("html_url"),
        }
        if run.get("conclusion") in ("failure", "timed_out", "startup_failure"):
            jobs = _gh_get(f"{base}/actions/runs/{run['id']}/jobs", token).get("jobs", [])
            failed: List[Dict[str, Any]] = []
            for job in jobs:
                if job.get("conclusion") == "failure":
                    failed.append({
                        "job": job.get("name"),
                        "failed_steps": [
                            s.get("name") for s in job.get("steps", []) if s.get("conclusion") == "failure"
                        ],
                    })
            info["failed_jobs"] = failed
        return info
    except Exception as e:
        return {"repo": repo, **_err(e)}


def collect_github_actions(cfg: Dict[str, Any]) -> Dict[str, Any]:
    gh = cfg.get("github", {})
    token = os.environ.get("GITHUB_TOKEN", "")
    repos = [_collect_repo_ci(gh["owner"], r, token) for r in gh.get("repos", [])]
    return {"status": "ok", "authenticated": bool(token), "repos": repos}


# --------------------------------------------------------------------------- #
# Frontier tech news
# --------------------------------------------------------------------------- #
def collect_news(cfg: Dict[str, Any], per_feed: int = 3) -> Dict[str, Any]:
    try:
        import feedparser
    except Exception as e:
        return _err(e)

    out: Dict[str, Any] = {"status": "ok", "feeds": {}}
    for name, url in cfg.get("news_feeds", {}).items():
        try:
            parsed = feedparser.parse(url, agent="Marceline/1.0")
            entries = []
            for ent in parsed.entries[:per_feed]:
                summary = ent.get("summary", "")
                # strip crude HTML and keep the payload small for the LLM context
                import re
                summary = re.sub(r"<[^>]+>", " ", summary)
                summary = re.sub(r"\s+", " ", summary).strip()[:220]
                entries.append({
                    "title": ent.get("title", "")[:160],
                    "link": ent.get("link"),
                    "published": ent.get("published") or ent.get("updated"),
                    "summary": summary,
                })
            out["feeds"][name] = entries if entries else {"status": "no_entries"}
        except Exception as e:
            out["feeds"][name] = _err(e)
    return out


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def collect_all() -> Dict[str, Any]:
    """Run every collector concurrently (network-bound) and return one dict."""
    started = time.time()
    cfg = load_config()
    jobs = {
        "system_vitals": collect_system_vitals,
        "github_actions": lambda: collect_github_actions(cfg),
        "frontier_news": lambda: collect_news(cfg),
    }
    results: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        for name, fut in futures.items():
            try:
                results[name] = fut.result(timeout=30)
            except Exception as e:
                results[name] = _err(e)
    results["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    results["collection_seconds"] = round(time.time() - started, 2)
    return results


if __name__ == "__main__":
    print(json.dumps(collect_all(), indent=2, default=str))

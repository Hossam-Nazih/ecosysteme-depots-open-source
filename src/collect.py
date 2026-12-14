"""
Step 1 - Collect the ecosystem's repositories from the GitHub API.

Two phases (each can be stopped with Ctrl+C and resumed; nothing is lost):

  Phase A  `python src/collect.py search`
      Search API -> list of repositories + metadata (stars, topics, dates...).
      The Search API returns at most 1,000 results per query, so each query is
      split into star ranges (recursive bisection) until every slice has
      <= 1,000 results.

  Phase B  `python src/collect.py details`
      GraphQL API -> for each repository: languages (bytes), the files at the
      root of the repo, the CI workflows, and the text of the dependency files
      (requirements.txt, pyproject.toml, setup.py, setup.cfg, environment.yml).
      20 repositories are packed into ONE GraphQL query using aliases, which is
      ~60x cheaper than doing it with REST (1 call per file per repo).

  `python src/collect.py status`   -> progress + remaining quota
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time

from dotenv import load_dotenv
from tqdm import tqdm

import config
from github_client import RateLimitedClient

# ===================================================================== DB
SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
    full_name      TEXT PRIMARY KEY,
    owner          TEXT, name TEXT, description TEXT, html_url TEXT,
    language       TEXT,
    topics         TEXT,          -- JSON list
    stars          INTEGER, forks INTEGER, watchers INTEGER, open_issues INTEGER,
    size_kb        INTEGER,
    license        TEXT,
    created_at     TEXT, updated_at TEXT, pushed_at TEXT,
    default_branch TEXT,
    found_by_topic TEXT,          -- which search topic(s) found it (JSON list)
    collected_at   TEXT
);
CREATE TABLE IF NOT EXISTS repo_details (
    full_name       TEXT PRIMARY KEY,
    status          TEXT,         -- ok | not_found | error
    languages       TEXT,         -- JSON {language: bytes}
    root_files      TEXT,         -- JSON [[name, type], ...]
    workflows       TEXT,         -- JSON [file names in .github/workflows]
    requirements_txt TEXT, pyproject_toml TEXT, setup_py TEXT, setup_cfg TEXT, environment_yml TEXT,
    fetched_at      TEXT
);
CREATE TABLE IF NOT EXISTS search_slices (   -- remembers finished slices => resumable
    query TEXT PRIMARY KEY, total INTEGER, done INTEGER, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS api_log (
    ts TEXT, api TEXT, resource TEXT, endpoint TEXT, status INTEGER,
    remaining INTEGER, reset_at INTEGER, cost INTEGER, token_idx INTEGER
);
"""


def connect() -> sqlite3.Connection:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.executescript(SCHEMA)
    return con


def make_logger(con):
    def log(row: dict):
        con.execute("INSERT INTO api_log VALUES (:ts,:api,:resource,:endpoint,:status,"
                    ":remaining,:reset_at,:cost,:token_idx)", row)
        con.commit()
    return log


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ============================================================ PHASE A: search
def build_query(topic: str, lo: int, hi: int | None) -> str:
    stars = f"stars:{lo}..{hi}" if hi is not None else f"stars:>={lo}"
    return f"topic:{topic} language:{config.LANGUAGE} {stars} {config.EXTRA_QUALIFIERS}".strip()


def count(client, q: str) -> int:
    res = client.rest_get("/search/repositories", {"q": q, "per_page": 1}, resource="search")
    return res["total_count"]


def save_repo(con, item: dict, topic: str):
    row = con.execute("SELECT found_by_topic FROM repos WHERE full_name=?", (item["full_name"],)).fetchone()
    topics_found = set(json.loads(row[0])) if row else set()
    topics_found.add(topic)
    con.execute("""INSERT OR REPLACE INTO repos VALUES
        (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
        item["full_name"], item["owner"]["login"], item["name"], item.get("description"),
        item["html_url"], item.get("language"), json.dumps(item.get("topics", [])),
        item["stargazers_count"], item["forks_count"], item["watchers_count"],
        item["open_issues_count"], item["size"],
        (item.get("license") or {}).get("spdx_id"),
        item["created_at"], item["updated_at"], item["pushed_at"], item["default_branch"],
        json.dumps(sorted(topics_found)), now()))


def fetch_slice(client, con, q: str, total: int, limit_left: int | None) -> int:
    """Download every page of one slice (<= 1,000 results)."""
    n = 0
    reachable = min(total, config.SEARCH_MAX_RESULTS)
    pages = -(-reachable // config.SEARCH_PER_PAGE)          # ceil: page 11 would be a 422 error
    topic = q.split()[0].split(":", 1)[1]
    for page in range(1, pages + 1):
        res = client.rest_get("/search/repositories",
                              {"q": q, "per_page": config.SEARCH_PER_PAGE, "page": page,
                               "sort": "stars", "order": "desc"}, resource="search")
        items = res.get("items", [])
        for it in items:
            save_repo(con, it, topic)
        con.commit()
        n += len(items)
        if not items or len(items) < config.SEARCH_PER_PAGE:
            break
        if limit_left is not None and n >= limit_left:
            break
    return n


def search_topic(client, con, topic: str, limit: int | None) -> int:
    """Split the star axis until each slice has <= 1,000 results, then fetch it."""
    collected = 0
    stack = [(config.MIN_STARS, None)]                       # (lo, hi); hi=None means "and above"
    while stack:
        if limit is not None and collected >= limit:
            break
        lo, hi = stack.pop()
        q = build_query(topic, lo, hi)
        done = con.execute("SELECT done FROM search_slices WHERE query=?", (q,)).fetchone()
        if done and done[0]:
            print(f"  skip (already done) {q}")
            continue
        total = count(client, q)
        if total > config.SEARCH_MAX_RESULTS and (hi is None or hi > lo):
            # split [lo, hi] in two. Star counts are long-tailed, so for the open-ended
            # top slice we split at 4*lo (geometric), otherwise at the midpoint.
            mid = lo * 4 if hi is None else (lo + hi) // 2
            print(f"  {total:>6} results > 1000 -> split {q}")
            stack.append((mid + 1, hi))
            stack.append((lo, mid))
            continue
        if total > config.SEARCH_MAX_RESULTS:
            print(f"  WARNING: {total} results for a single star value, only 1000 reachable: {q}")
        print(f"  fetch {total:>5} | {q}")
        got = fetch_slice(client, con, q, total, None if limit is None else limit - collected)
        collected += got
        finished = limit is None or got >= total or got >= min(total, config.SEARCH_MAX_RESULTS)
        con.execute("INSERT OR REPLACE INTO search_slices VALUES (?,?,?,?)", (q, total, int(finished), now()))
        con.commit()
    return collected


def phase_search(client, con, limit: int | None):
    for topic in config.TOPICS:
        print(f"\n=== topic:{topic} ===")
        got = search_topic(client, con, topic, limit)
        print(f"  -> {got} rows fetched for topic:{topic}")
    n = con.execute("SELECT COUNT(*) FROM repos").fetchone()[0]
    print(f"\nPhase A done: {n} unique repositories in {config.DB_PATH}")


# =========================================================== PHASE B: details
def gql_str(s: str) -> str:
    return json.dumps(s)          # a JSON string literal is a valid GraphQL string literal


def build_details_query(full_names: list[str]) -> str:
    blobs = "\n".join(
        f'    {alias}: object(expression: "HEAD:{path}") {{ ... on Blob {{ text byteSize }} }}'
        for alias, path in config.DEP_FILES.items())
    parts = []
    for i, fn in enumerate(full_names):
        owner, name = fn.split("/", 1)
        parts.append(f"""  r{i}: repository(owner: {gql_str(owner)}, name: {gql_str(name)}) {{
    nameWithOwner
    languages(first: 20, orderBy: {{field: SIZE, direction: DESC}}) {{ edges {{ size node {{ name }} }} }}
    root: object(expression: "HEAD:") {{ ... on Tree {{ entries {{ name type }} }} }}
    wf: object(expression: "HEAD:.github/workflows") {{ ... on Tree {{ entries {{ name }} }} }}
{blobs}
  }}""")
    return "query {\n  rateLimit { cost remaining resetAt }\n" + "\n".join(parts) + "\n}"


def clip(blob) -> str | None:
    if not blob or blob.get("text") is None:
        return None
    return blob["text"][: config.MAX_TEXT_BYTES]


def save_details(con, fn: str, node: dict | None):
    if node is None:
        con.execute("INSERT OR REPLACE INTO repo_details (full_name, status, fetched_at) VALUES (?,?,?)",
                    (fn, "not_found", now()))
        return
    langs = {e["node"]["name"]: e["size"] for e in node["languages"]["edges"]}
    root = [[e["name"], e["type"]] for e in (node.get("root") or {}).get("entries", [])]
    wf = [e["name"] for e in (node.get("wf") or {}).get("entries", [])]
    con.execute("""INSERT OR REPLACE INTO repo_details VALUES (?,?,?,?,?,?,?,?,?,?,?)""", (
        fn, "ok", json.dumps(langs), json.dumps(root), json.dumps(wf),
        *(clip(node.get(alias)) for alias in config.DEP_FILES), now()))


def phase_details(client, con, limit: int | None):
    todo = [r[0] for r in con.execute(
        """SELECT full_name FROM repos WHERE full_name NOT IN
           (SELECT full_name FROM repo_details WHERE status IN ('ok','not_found'))
           ORDER BY stars DESC""")]
    if limit:
        todo = todo[:limit]
    print(f"Phase B: {len(todo)} repositories to enrich, {config.GRAPHQL_BATCH} per GraphQL query")
    batch = config.GRAPHQL_BATCH
    bar = tqdm(total=len(todo), unit="repo")
    i = 0
    while i < len(todo):
        chunk = todo[i:i + batch]
        try:
            body = client.graphql(build_details_query(chunk))
        except TimeoutError:
            if batch > 1:
                batch = max(1, batch // 2)
                print(f"  heavy query timed out -> batch size now {batch}")
                continue
            save_details(con, chunk[0], None); con.commit()   # a single repo keeps failing: skip it
            i += 1; bar.update(1)
            continue
        data = body.get("data") or {}
        for k, fn in enumerate(chunk):
            save_details(con, fn, data.get(f"r{k}"))
        con.commit()
        i += len(chunk); bar.update(len(chunk))
        if batch < config.GRAPHQL_BATCH:
            batch = min(config.GRAPHQL_BATCH, batch * 2)       # recover after a timeout
    bar.close()
    ok = con.execute("SELECT COUNT(*) FROM repo_details WHERE status='ok'").fetchone()[0]
    print(f"Phase B done: {ok} repositories enriched")


# ================================================================== status
def phase_status(client, con):
    n_repos = con.execute("SELECT COUNT(*) FROM repos").fetchone()[0]
    n_det = con.execute("SELECT status, COUNT(*) FROM repo_details GROUP BY status").fetchall()
    calls = con.execute("SELECT api, resource, COUNT(*), SUM(cost) FROM api_log GROUP BY api, resource").fetchall()
    print(f"repos collected       : {n_repos}")
    print(f"details               : {dict(n_det)}")
    print(f"API calls made so far : {calls}")
    rl = client.rate_limit_status()["resources"]
    for k in ("core", "search", "graphql"):
        if k in rl:
            r = rl[k]
            print(f"quota {k:<8}: {r['remaining']:>5}/{r['limit']:<5} reset {time.strftime('%H:%M:%S', time.localtime(r['reset']))}")
    print(f"authenticated         : {client.authenticated}")


# ==================================================================== main
def main():
    load_dotenv(config.ROOT / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["search", "details", "status"])
    ap.add_argument("--limit", type=int, default=None, help="stop after N repos (for testing)")
    args = ap.parse_args()

    con = connect()
    client = RateLimitedClient.from_env(logger=make_logger(con))
    if not client.authenticated and args.phase != "status":
        print("WARNING: no GITHUB_TOKEN in .env -> anonymous mode (search: 10 req/min, no GraphQL)\n")
    try:
        {"search": lambda: phase_search(client, con, args.limit),
         "details": lambda: phase_details(client, con, args.limit),
         "status": lambda: phase_status(client, con)}[args.phase]()
    except KeyboardInterrupt:
        print("\nInterrupted - progress is saved, just rerun the same command to resume.")
        sys.exit(1)
    finally:
        con.close()


if __name__ == "__main__":
    main()

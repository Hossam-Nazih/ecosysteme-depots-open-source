"""
Project configuration: WHICH ecosystem we collect and WHERE things are stored.

Ecosystem chosen: Python data science / machine learning repositories.
Why: Python projects declare their dependencies in plain-text files
(requirements.txt, pyproject.toml, setup.py, environment.yml), so the
"technologies used together" can be read directly from each repository.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DB_PATH = DATA_RAW / "github.db"          # SQLite database with everything collected
FIGURES = ROOT / "reports" / "figures"

# ------------------------------------------------------- ecosystem scope
# A repository belongs to the ecosystem if it has one of these topics
# AND its main language is Python. We run one search per topic and deduplicate.
TOPICS = ["machine-learning", "deep-learning", "data-science"]
LANGUAGE = "Python"

# Minimum popularity: filters out toy / homework / empty repos.
MIN_STARS = 100

# Search API: forks are excluded by default; we also drop archived repos.
EXTRA_QUALIFIERS = "archived:false"

# ---------------------------------------------------------- API settings
REST_URL = "https://api.github.com"
GRAPHQL_URL = "https://api.github.com/graphql"

SEARCH_MAX_RESULTS = 1000   # hard cap imposed by GitHub per search query
SEARCH_PER_PAGE = 100       # max page size of the Search API
SEARCH_MIN_INTERVAL = 2.1   # seconds between search calls (30 req/min authenticated)

GRAPHQL_BATCH = 20          # repositories fetched per GraphQL query (aliases)

# Dependency / tooling files read from the root of each repository.
DEP_FILES = {
    "requirements_txt": "requirements.txt",
    "pyproject_toml": "pyproject.toml",
    "setup_py": "setup.py",
    "setup_cfg": "setup.cfg",
    "environment_yml": "environment.yml",
}
MAX_TEXT_BYTES = 100_000    # truncate huge files before storing

"""
Step 2 - Clean the raw data and build one "technology basket" per repository.

Input : data/raw/github.db  (tables repos + repo_details, from Step 1)
Output: data/processed/
          repos.csv          one row per repo: metadata + cleaning flags + n_techs
          repo_tech.csv      long table (full_name, tech, kind, source)  <- the transactions
          tech_counts.csv    how many repos use each technology (to review aliases)
          cleaning_report.json  how many repos were removed at each filter

A "technology" comes from three sources (column `kind`):
  package  : a Python library declared in a dependency file (requirements.txt,
             pyproject.toml, setup.py, setup.cfg, environment.yml)
  tooling  : a tool detected from files at the repo root (Dockerfile -> docker,
             .github/workflows -> github-actions, poetry.lock -> poetry, ...)
  language : a secondary language that is >= 5% of the code (C++, CUDA, Jupyter...)

Run:  .venv\\Scripts\\python src\\clean.py
"""
from __future__ import annotations

import configparser
import json
import re
import sqlite3
import tomllib
from collections import Counter

import pandas as pd

import config

# ------------------------------------------------------------------ names
# PEP 503 normalisation: "Scikit_Learn" == "scikit-learn" == "scikit.learn"
def pep503(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower().strip().strip("-")   # "_libgcc_mutex" -> "libgcc-mutex"

# Different distribution names for the SAME technology -> one canonical name.
ALIASES = {
    "sklearn": "scikit-learn",
    "pytorch": "torch", "torch-cpu": "torch", "torch-gpu": "torch",
    "tensorflow-gpu": "tensorflow", "tensorflow-cpu": "tensorflow", "tf-nightly": "tensorflow",
    "tensorflow-macos": "tensorflow", "tensorflow-intel": "tensorflow", "intel-tensorflow": "tensorflow",
    "opencv-python": "opencv", "opencv-python-headless": "opencv", "opencv-contrib-python": "opencv",
    "opencv-contrib-python-headless": "opencv", "cv2": "opencv", "py-opencv": "opencv", "libopencv": "opencv",
    "pil": "pillow", "yaml": "pyyaml", "bs4": "beautifulsoup4",
    "jaxlib": "jax", "faiss-cpu": "faiss", "faiss-gpu": "faiss",
    "onnxruntime-gpu": "onnxruntime", "paddlepaddle-gpu": "paddlepaddle",
    "mxnet-cu112": "mxnet", "mxnet-mkl": "mxnet",
    "psycopg2-binary": "psycopg2", "psycopg-binary": "psycopg", "mysqlclient": "mysql",
    "pymysql": "mysql", "mysql-connector-python": "mysql",
    "dgl-cu113": "dgl", "dgl-cu118": "dgl",
    "pytorch-lightning": "lightning", "lightning": "lightning",
    "wandb-core": "wandb", "pyspark": "spark", "findspark": "spark",
    "langchain-core": "langchain", "langchain-community": "langchain",
    "google-generativeai": "google-genai",
    "pytorch-cuda": "torch",
}
# Things that are not technologies (interpreter, packaging plumbing, CUDA runtime libs).
DROP = {"python", "pip", "setuptools", "wheel", "", "conda", "nvidia-cudnn", "cudatoolkit",
        "cudnn", "cuda", "pytorch-mutex", "blas", "libblas", "mkl", "_libgcc-mutex", "ca-certificates",
        "openssl", "certifi", "ld-impl-linux-64", "libgcc-ng", "libstdcxx-ng", "libffi", "ncurses",
        "readline", "sqlite", "tk", "xz", "zlib", "bzip2", "libuuid", "tzdata", "packaging",
        "typing-extensions", "six", "setuptools-scm", "cython-build"}

# Transitive dependencies: installed automatically by another package, almost never chosen
# by the developer. They appear when requirements.txt is a `pip freeze` dump and would only
# produce trivial rules such as {matplotlib} -> {cycler}.
TRANSITIVE = {
    "urllib3", "idna", "charset-normalizer", "chardet",                    # <- requests
    "cycler", "kiwisolver", "pyparsing", "fonttools", "contourpy",         # <- matplotlib
    "python-dateutil", "pytz",                                             # <- pandas
    "markupsafe", "itsdangerous", "blinker",                               # <- jinja2 / flask
    "filelock", "fsspec", "sympy", "mpmath", "triton",                     # <- torch
    "absl-py", "astunparse", "gast", "google-pasta", "opt-einsum", "flatbuffers",
    "termcolor", "wrapt", "libclang", "ml-dtypes", "tensorflow-estimator",
    "tensorflow-io-gcs-filesystem", "keras-preprocessing", "tensorboard-data-server",
    "tensorboard-plugin-wit",                                              # <- tensorflow / tensorboard
    "threadpoolctl",                                                       # <- scikit-learn
    "decorator", "attrs", "zipp", "importlib-metadata", "importlib-resources",
    "pyasn1", "pyasn1-modules", "rsa", "cachetools", "oauthlib", "requests-oauthlib",
    "google-auth", "google-auth-oauthlib",
    "anyio", "sniffio", "h11", "httpcore", "exceptiongroup", "annotated-types", "pydantic-core",
    "multidict", "yarl", "frozenlist", "aiosignal", "async-timeout", "aiohappyeyeballs",
    "safetensors", "xxhash", "multiprocess",                              # <- transformers / datasets
    "tomli", "colorama", "platformdirs",
    "smmap", "gitdb", "pygments", "mdurl", "markdown-it-py",
    "cffi", "pycparser", "greenlet", "soupsieve", "webencodings",
    "jsonschema", "jsonschema-specifications", "referencing", "rpds-py",
    "traitlets", "tornado", "pyzmq", "jupyter-core", "jupyter-client", "debugpy",
    "prompt-toolkit", "wcwidth", "parso", "jedi", "pexpect", "ptyprocess", "matplotlib-inline",
    "executing", "asttokens", "pure-eval", "stack-data", "comm", "nest-asyncio",
    "tzlocal", "pillow-heif", "lazy-loader", "tifffile", "imageio-ffmpeg",
}
# Conda system libraries: appear in exported conda environments (`conda env export`),
# they are C libraries / build internals, never a developer's choice.
CONDA_SYSTEM = {
    "libgcc-mutex", "openmp-mutex", "expat", "freetype", "icu", "intel-openmp", "jpeg", "libedit",
    "libgfortran-ng", "libgfortran5", "libgomp", "libpng", "libtiff", "libxcb", "libwebp", "libdeflate",
    "lz4-c", "zstd", "mkl-fft", "mkl-random", "mkl-service", "numpy-base", "lerc", "giflib", "pcre",
    "fontconfig", "dbus", "glib", "gst-plugins-base", "gstreamer", "qt", "sip", "pyqt", "krb5",
    "libcurl", "libssh2", "c-ares", "libiconv", "libxml2", "libxslt", "lame", "x264", "openh264",
    "gmp", "gnutls", "nettle", "libtasn1", "libunistring", "libidn2", "jbig", "libsodium", "yaml",
    "libprotobuf", "brotli", "brotlipy", "libbrotlicommon", "pysocks", "olefile", "llvm-openmp",
}
# Internal pieces of Jupyter / old tooling, pulled in automatically.
TRANSITIVE |= {
    "backcall", "entrypoints", "ipython-genutils", "pickleshare", "pyrsistent", "terminado",
    "send2trash", "pandocfilters", "mistune", "defusedxml", "bleach", "nbclient", "nbconvert",
    "nbformat", "widgetsnbextension", "jupyterlab-widgets", "jupyterlab-pygments", "tinycss2",
    "py", "pluggy", "iniconfig", "appdirs", "argon2-cffi", "argon2-cffi-bindings", "notebook-shim",
    "json5", "fastjsonschema", "jupyter-server", "jupyter-events", "overrides", "fqdn",
    "isoduration", "uri-template", "webcolors", "rfc3339-validator", "rfc3986-validator",
}
STDLIB_BACKPORTS = {"argparse", "dataclasses", "typing", "enum34", "futures", "pathlib", "asyncio", "future"}
DROP |= TRANSITIVE | CONDA_SYSTEM | STDLIB_BACKPORTS


def canonical(name: str) -> str | None:
    n = pep503(name)
    if n.startswith(("nvidia-", "cuda-")) and n not in ALIASES:
        return None
    if re.fullmatch(r"cupy-cuda\w+", n):
        n = "cupy"
    if re.fullmatch(r"mxnet-cu\w+", n):
        n = "mxnet"
    n = ALIASES.get(n, n)
    return None if n in DROP else n


# ---------------------------------------------------------------- parsers
# A requirement starts with a distribution name: letters/digits/._-
REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def name_from_requirement(line: str) -> str | None:
    line = line.split("#", 1)[0].strip() if not line.lstrip().startswith(("-e", "git+", "http")) else line.strip()
    if not line or line.startswith(("-r", "-c", "--", "-f", "-i")):
        return None
    egg = re.search(r"#egg=([A-Za-z0-9._-]+)", line)          # -e git+https://...#egg=name
    if egg:
        return egg.group(1)
    if line.startswith(("-e", "git+", "http", ".", "/")):
        return None
    m = REQ_NAME.match(line)                                    # "torch>=2.0", "pkg[extra]==1", "pkg @ url"
    return m.group(1) if m else None


def parse_requirements(text: str) -> list[str]:
    return [n for n in (name_from_requirement(l) for l in text.splitlines()) if n]


def parse_pyproject(text: str) -> list[str]:
    try:
        d = tomllib.loads(text)
    except (tomllib.TOMLDecodeError, ValueError, TypeError):   # malformed or truncated file
        return []
    names: list[str] = []
    proj = d.get("project", {})
    reqs = list(proj.get("dependencies", []) or [])
    for group in (proj.get("optional-dependencies") or {}).values():
        reqs += group
    for group in (d.get("dependency-groups") or {}).values():          # PEP 735
        reqs += [g for g in group if isinstance(g, str)]
    names += [n for n in (name_from_requirement(r) for r in reqs if isinstance(r, str)) if n]
    poetry = d.get("tool", {}).get("poetry", {})                         # Poetry style: tables of name = version
    tables = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
    tables += [g.get("dependencies", {}) for g in (poetry.get("group") or {}).values()]
    for t in tables:
        names += list(t.keys())
    return names


STR_LIT = re.compile(r"""["']([A-Za-z0-9][A-Za-z0-9._\-\[\],<>=!~ ;:"'@/+]*?)["']""")


def parse_setup_py(text: str) -> list[str]:
    """setup.py is code, not data: we only read literal lists in install_requires / extras_require."""
    names = []
    for key in ("install_requires", "extras_require", "tests_require"):
        for m in re.finditer(key + r"\s*=\s*([\[{])", text):
            open_, close = m.group(1), "]" if m.group(1) == "[" else "}"
            depth, i = 0, m.end() - 1
            while i < len(text):                      # find the matching bracket
                depth += text[i] == open_
                depth -= text[i] == close
                if depth == 0:
                    break
                i += 1
            body = text[m.end():i]
            # strings followed by ':' are dict keys (extras names like "dev"), not packages
            for m2 in re.finditer(r"""(["'])([^"'\n]+)\1""", body):   # whole string literals, in order
                if re.match(r"\s*:", body[m2.end():]):
                    continue
                n = name_from_requirement(m2.group(2))
                if n:
                    names.append(n)
    return names


def parse_setup_cfg(text: str) -> list[str]:
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        cp.read_string(text)
    except configparser.Error:
        return []
    names = []
    if cp.has_option("options", "install_requires"):
        names += parse_requirements(cp.get("options", "install_requires"))
    if cp.has_section("options.extras_require"):
        for _, v in cp.items("options.extras_require"):
            names += parse_requirements(v)
    return names


def parse_environment_yml(text: str) -> list[str]:
    """Conda env file: '- numpy=1.24', '- conda-forge::pandas', and a '- pip:' sub-list."""
    names, in_deps = [], False
    for line in text.splitlines():
        if re.match(r"^\S[^:]*:", line):                 # a top-level key: channels:, dependencies:, ...
            in_deps = line.startswith("dependencies:")
            continue
        if not in_deps:                                  # skip channels (e.g. "- pytorch"), name, prefix
            continue
        m = re.match(r"^\s*-\s+([^\s#]+)", line)
        if not m or m.group(1).endswith(":"):
            continue
        spec = m.group(1).split("::")[-1]
        n = re.split(r"[=<>!~\[]", spec, maxsplit=1)[0]
        if n:
            names.append(n)
    return names


PARSERS = {
    "requirements_txt": parse_requirements,
    "pyproject_toml": parse_pyproject,
    "setup_py": parse_setup_py,
    "setup_cfg": parse_setup_cfg,
    "environment_yml": parse_environment_yml,
}

# ------------------------------------------------------- tooling detection
# root file/dir name (lowercase) -> technology
TOOLING_FILES = {
    "dockerfile": "docker", "docker-compose.yml": "docker-compose", "docker-compose.yaml": "docker-compose",
    "compose.yml": "docker-compose", "compose.yaml": "docker-compose", ".dockerignore": "docker",
    "makefile": "make", ".pre-commit-config.yaml": "pre-commit", "tox.ini": "tox", "noxfile.py": "nox",
    "poetry.lock": "poetry", "pipfile": "pipenv", "uv.lock": "uv", "pdm.lock": "pdm",
    "environment.yml": "conda", "environment.yaml": "conda",
    "mkdocs.yml": "mkdocs", ".readthedocs.yml": "readthedocs", ".readthedocs.yaml": "readthedocs",
    ".gitlab-ci.yml": "gitlab-ci", "jenkinsfile": "jenkins", ".travis.yml": "travis-ci",
    "azure-pipelines.yml": "azure-pipelines", ".circleci": "circleci",
    "dvc.yaml": "dvc", ".dvc": "dvc", "mlproject": "mlflow-project",
    "procfile": "heroku", "app.yaml": "gcp-app-engine", "vercel.json": "vercel",
    "helm": "helm", "k8s": "kubernetes", "kubernetes": "kubernetes", "terraform": "terraform",
    ".devcontainer": "devcontainer", "codecov.yml": "codecov", ".codecov.yml": "codecov",
    "setup.py": "setuptools", "cmakelists.txt": "cmake", "snakefile": "snakemake",
    "cog.yaml": "cog", "hubconf.py": "torch-hub", "citation.cff": "citation-cff",
}
MIN_LANG_SHARE = 0.05


def tooling_from(root_files: list, workflows: list) -> set[str]:
    techs = {TOOLING_FILES[n.lower()] for n, _ in root_files if n.lower() in TOOLING_FILES}
    if any(n.lower().endswith(".tf") for n, _ in root_files):
        techs.add("terraform")
    if workflows:
        techs.add("github-actions")
    return techs


def languages_from(langs: dict) -> set[str]:
    total = sum(langs.values()) or 1
    return {f"lang:{l}" for l, b in langs.items() if l != "Python" and b / total >= MIN_LANG_SHARE}


# --------------------------------------------------------- noise filtering
# Repos that are lists / courses / books, not software projects.
RESOURCE_RE = re.compile(
    r"\b(awesome|tutorials?|courses?|cheat.?sheets?|roadmap|interview|internships?|books?|"
    r"lecture|notes|curated|reading.?list|papers?.?list|100.?days|30.?days|exercises|homework|syllabus)\b",
    re.I)


def is_resource(name: str, description: str | None) -> bool:
    return bool(RESOURCE_RE.search(name.replace("-", " ").replace("_", " ")) or
                RESOURCE_RE.search(description if isinstance(description, str) else ""))


# ===================================================================== main
def main():
    con = sqlite3.connect(config.DB_PATH)
    repos = pd.read_sql("SELECT * FROM repos", con)
    det = pd.read_sql("SELECT * FROM repo_details", con)
    con.close()
    df = repos.merge(det, on="full_name", how="left")
    report = {"repos_collected": len(df)}

    rows = []          # (full_name, tech, kind, source)
    for r in df.itertuples(index=False):
        if r.status != "ok":
            continue
        for col, parse in PARSERS.items():
            text = getattr(r, col)
            if isinstance(text, str) and text.strip():   # missing file = NaN in pandas
                for raw in parse(text):
                    t = canonical(raw)
                    if t:
                        rows.append((r.full_name, t, "package", col))
        for t in tooling_from(json.loads(r.root_files or "[]"), json.loads(r.workflows or "[]")):
            rows.append((r.full_name, t, "tooling", "root_files"))
        for t in languages_from(json.loads(r.languages or "{}")):
            rows.append((r.full_name, t, "language", "languages"))

    tech = (pd.DataFrame(rows, columns=["full_name", "tech", "kind", "source"])
              .drop_duplicates(["full_name", "tech"]))          # a basket is a SET

    n_pkg = tech[tech.kind == "package"].groupby("full_name").size()
    n_all = tech.groupby("full_name").size()
    df["n_packages"] = df.full_name.map(n_pkg).fillna(0).astype(int)
    df["n_techs"] = df.full_name.map(n_all).fillna(0).astype(int)
    df["has_dep_file"] = df[list(config.DEP_FILES)].notna().any(axis=1)
    df["is_resource"] = [is_resource(n, d) for n, d in zip(df.name, df.description)]

    # ---- successive filters (each count goes in the report)
    keep = df.status == "ok"
    report["removed_not_found_or_error"] = int((~keep).sum())
    f = keep & df.is_resource
    report["removed_resource_list_tutorial"] = int(f.sum()); keep &= ~df.is_resource
    f = keep & ~df.has_dep_file
    report["removed_no_dependency_file"] = int(f.sum()); keep &= df.has_dep_file
    f = keep & (df.n_packages < 2)
    report["removed_less_than_2_packages"] = int(f.sum()); keep &= df.n_packages >= 2
    df["kept"] = keep
    report["repos_kept"] = int(keep.sum())

    tech = tech[tech.full_name.isin(df.loc[keep, "full_name"])]
    counts = (tech.groupby(["tech", "kind"]).full_name.nunique()
                  .rename("n_repos").reset_index().sort_values("n_repos", ascending=False))
    counts["share"] = (counts.n_repos / report["repos_kept"]).round(4)
    report["distinct_technologies"] = int(counts.tech.nunique())
    report["median_techs_per_repo"] = float(df.loc[keep, "n_techs"].median())

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    meta_cols = ["full_name", "owner", "name", "description", "html_url", "topics", "found_by_topic",
                 "stars", "forks", "watchers", "open_issues", "size_kb", "license",
                 "created_at", "pushed_at", "languages", "n_packages", "n_techs",
                 "has_dep_file", "is_resource", "kept"]
    df[meta_cols].to_csv(config.DATA_PROCESSED / "repos.csv", index=False)
    tech.to_csv(config.DATA_PROCESSED / "repo_tech.csv", index=False)
    counts.to_csv(config.DATA_PROCESSED / "tech_counts.csv", index=False)
    (config.DATA_PROCESSED / "cleaning_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print("\nTop 30 technologies:")
    print(counts.head(30).to_string(index=False))


if __name__ == "__main__":
    main()

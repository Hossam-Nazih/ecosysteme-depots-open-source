"""Unit tests for the parsing and normalisation rules of src/clean.py.

These are the bugs we actually hit during the project, turned into tests so they
cannot come back (see docs/PROCESS.md, section 2.2 and 2.9).
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clean import (canonical, is_resource, languages_from, parse_environment_yml,  # noqa: E402
                   parse_pyproject, parse_requirements, parse_setup_cfg, parse_setup_py, tooling_from)


class TestRequirementsTxt(unittest.TestCase):

    def test_versions_comments_and_options(self):
        text = """# a comment
torch>=2.0  # deep learning
scikit_learn==1.3
-r dev.txt
--extra-index-url https://example.org
numpy ; python_version > "3.8"
"""
        self.assertEqual(parse_requirements(text), ["torch", "scikit_learn", "numpy"])

    def test_extras_urls_and_egg(self):
        text = "transformers[torch] @ https://x/y.whl\n-e git+https://github.com/a/b.git#egg=mylib\n"
        self.assertEqual(parse_requirements(text), ["transformers", "mylib"])


class TestOtherFormats(unittest.TestCase):

    def test_pyproject_pep621_and_poetry(self):
        text = """
[project]
dependencies = ["fastapi>=0.1", "pydantic"]
[project.optional-dependencies]
dev = ["pytest"]
[tool.poetry.dependencies]
python = "^3.10"
pandas = "*"
"""
        self.assertEqual(parse_pyproject(text), ["fastapi", "pydantic", "pytest", "python", "pandas"])

    def test_pyproject_malformed_does_not_crash(self):
        self.assertEqual(parse_pyproject("[project\ndependencies = ["), [])

    def test_setup_py_skips_extras_keys(self):
        # bug found during the project: the extras name "dev" was read as a package
        text = """setup(install_requires=["numpy>=1.2", 'scipy'], extras_require={"dev": ["black"], 'docs': ['sphinx']})"""
        self.assertEqual(parse_setup_py(text), ["numpy", "scipy", "black", "sphinx"])

    def test_setup_cfg(self):
        text = "[options]\ninstall_requires =\n    requests\n    tqdm>=4\n"
        self.assertEqual(parse_setup_cfg(text), ["requests", "tqdm"])

    def test_environment_yml_ignores_channels(self):
        # bug found during the project: the channel "pytorch" was read as a dependency
        text = """name: env
channels:
  - pytorch
  - conda-forge
dependencies:
  - python=3.10
  - pytorch::pytorch=2.0
  - pip:
    - wandb==0.15
prefix: /opt/env
"""
        self.assertEqual(parse_environment_yml(text), ["python", "pytorch", "wandb"])


class TestNormalisation(unittest.TestCase):

    def test_pep503_and_aliases(self):
        self.assertEqual(canonical("Scikit_Learn"), "scikit-learn")
        self.assertEqual(canonical("sklearn"), "scikit-learn")
        self.assertEqual(canonical("pytorch"), "torch")
        self.assertEqual(canonical("tensorflow-gpu"), "tensorflow")
        self.assertEqual(canonical("opencv-python-headless"), "opencv")
        self.assertEqual(canonical("cupy-cuda12x"), "cupy")
        self.assertEqual(canonical("PyYAML"), "pyyaml")

    def test_dropped_items(self):
        for name in ["python", "pip", "nvidia-cublas-cu12", "cycler", "urllib3",   # plumbing / sub-dependencies
                     "_libgcc_mutex", "libpng", "mkl-service",                     # conda system libraries
                     "nbformat", "argparse"]:                                      # jupyter internals / backports
            self.assertIsNone(canonical(name), name)

    def test_real_libraries_starting_with_lib_are_kept(self):
        # bug found during the project: a "lib*" prefix rule removed librosa
        self.assertEqual(canonical("librosa"), "librosa")

    def test_chosen_libraries_are_kept(self):
        for name in ["networkx", "jinja2", "joblib", "protobuf"]:
            self.assertEqual(canonical(name), name)


class TestToolingLanguagesResources(unittest.TestCase):

    def test_tooling_from_root_files(self):
        root = [["Dockerfile", "blob"], ["poetry.lock", "blob"], ["main.tf", "blob"], ["README.md", "blob"]]
        self.assertEqual(tooling_from(root, ["ci.yml"]), {"docker", "poetry", "terraform", "github-actions"})

    def test_languages_need_5_percent(self):
        langs = {"Python": 9000, "C++": 800, "Shell": 100, "Makefile": 50}
        self.assertEqual(languages_from(langs), {"lang:C++"})   # Python excluded, Shell/Makefile < 5%

    def test_resource_detection(self):
        self.assertTrue(is_resource("awesome-machine-learning", None))
        self.assertTrue(is_resource("30-Days-Of-Python", "learn python"))
        self.assertTrue(is_resource("ml-stuff", "A curated list of papers"))
        self.assertFalse(is_resource("transformers", "State-of-the-art machine learning"))
        self.assertFalse(is_resource("pandas", float("nan")))   # NaN description must not crash


if __name__ == "__main__":
    unittest.main()

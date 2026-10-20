from pathlib import Path

from setuptools.config.pyprojecttoml import read_configuration


PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_pyproject_is_valid_and_packages_only_rag_verifier():

    # expand=True validates the schema and resolves dynamic
    # fields, without building or installing anything.
    config = read_configuration(PYPROJECT, expand=True)

    assert config["project"]["name"] == "rag-verifier"
    assert config["tool"]["setuptools"]["packages"] == ["rag_verifier"]


def test_version_is_read_from_package():

    import rag_verifier

    config = read_configuration(PYPROJECT, expand=True)

    assert "version" in config["project"]["dynamic"]
    assert config["project"]["version"] == rag_verifier.__version__


def test_model_backends_are_an_optional_extra():

    config = read_configuration(PYPROJECT, expand=True)
    project = config["project"]

    assert project["dependencies"] == []

    models = " ".join(project["optional-dependencies"]["models"])

    for package in ("torch", "transformers", "sentence-transformers"):
        assert package in models

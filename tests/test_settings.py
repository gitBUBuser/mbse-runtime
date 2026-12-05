# SPDX-License-Identifier: Apache-2.0
"""mbse.toml: precedence, overrides, tables, the logging setup and the shipped templates."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pytest

from mbse_runtime import logs
from mbse_runtime.context import runtime as current
from mbse_runtime.settings import tomllib

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in ("MBSE_CONFIG", "MBSE_TEST_MODEL", "MBSE_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    current().settings.reload()
    yield
    current().settings.reload()


def write(tmp_path: Path, text: str, name: str = "mbse.toml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_no_file_means_the_models_values(tmp_path):
    assert current().settings.setting("models.default", model="m") == "m"
    assert current().settings.table("mcp.servers") == {}
    assert current().settings.overrides() == []
    assert current().settings.loaded_path() is None


def test_precedence_env_then_file_then_model(tmp_path, monkeypatch):
    write(tmp_path, '[models]\ndefault = "from-file"\n[budgets]\nllm_calls_per_run = 5\n')
    current().settings.reload()  # ./mbse.toml
    assert Path(current().settings.loaded_path()) == tmp_path / "mbse.toml"
    assert current().settings.setting("models.default", env="MBSE_TEST_MODEL", model="from-model") == "from-file"
    monkeypatch.setenv("MBSE_TEST_MODEL", "from-env")
    assert current().settings.setting("models.default", env="MBSE_TEST_MODEL", model="from-model") == "from-env"
    monkeypatch.setenv("MBSE_TEST_MODEL", "")  # empty counts as unset
    assert current().settings.setting("models.default", env="MBSE_TEST_MODEL", model="from-model") == "from-file"
    assert current().settings.setting("budgets.llm_calls_per_run", model=None) == 5
    assert current().settings.setting("budgets.tokens_per_run", model=100) == 100  # not in the file


def test_overrides_are_recorded_once_and_only_when_they_differ(tmp_path, monkeypatch):
    write(tmp_path, '[models]\ndefault = "same"\n[approvals.webhook]\nsecret_env = "X"\n')
    current().settings.reload()
    assert current().settings.setting("models.default", model="same") == "same"
    assert current().settings.overrides() == []
    current().settings.setting("approvals.webhook.secret_env")
    current().settings.setting("approvals.webhook.secret_env")
    monkeypatch.setenv("MBSE_TEST_MODEL", "e")
    current().settings.setting("models.default", env="MBSE_TEST_MODEL", model="same")
    assert current().settings.overrides() == [
        "approvals.webhook.secret_env = <hidden> from mbse.toml",  # names that look like secrets are masked
        "models.default = 'e' from MBSE_TEST_MODEL",
    ]
    current().settings.reload()
    assert current().settings.overrides() == []


def test_mbse_config_and_reload_path(tmp_path, monkeypatch):
    write(tmp_path, '[log]\nlevel = "DEBUG"\n')
    other = write(tmp_path, '[log]\nlevel = "ERROR"\n', "other.toml")
    current().settings.reload()
    assert current().settings.setting("log.level", model="x") == "DEBUG"  # ./mbse.toml follows the working directory
    monkeypatch.setenv("MBSE_CONFIG", str(other))
    assert current().settings.setting("log.level", model="x") == "ERROR"  # and MBSE_CONFIG wins without a reload
    monkeypatch.delenv("MBSE_CONFIG")
    current().settings.reload(str(other))
    assert current().settings.setting("log.level", model="x") == "ERROR"
    current().settings.reload()
    assert current().settings.setting("log.level", model="x") == "DEBUG"


def test_tables_dotted_keys_and_string_parsing(tmp_path):
    write(
        tmp_path,
        '[models.agents]\n"Main agent" = "openai/gpt-5"\n"v1.5 agent" = "x/y"\n'
        '[mcp.servers.files]\ncommand = "python"\nargs = ["a.py"]\n'
        '[limits]\nllm_concurrency = "4"\n',
    )
    current().settings.reload()
    assert current().settings.setting("models.agents.Main agent") == "openai/gpt-5"
    assert current().settings.setting("models.agents.v1.5 agent") == "x/y"
    assert current().settings.table("mcp.servers") == {"files": {"command": "python", "args": ["a.py"]}}
    assert current().settings.table("mcp.servers.files")["command"] == "python"
    assert current().settings.table("models.default") == {}
    copy = current().settings.table("mcp.servers")
    copy["files"]["command"] = "changed"
    assert current().settings.table("mcp.servers")["files"]["command"] == "python"  # a copy
    assert current().settings.setting("limits.llm_concurrency", parse=int) == 4
    assert current().settings.setting("models.agents.Main agent", parse=int, model=7) == 7  # unparsable: ignored


def test_an_invalid_file_raises_with_its_name(tmp_path):
    path = write(tmp_path, "[models\n", "broken.toml")
    with pytest.raises(ValueError, match=r"broken\.toml"):
        current().settings.reload(str(path))
    assert current().settings.setting("models.default", model="m") == "m"  # the broken file did not stay in force


def test_log_setup_is_idempotent_and_reads_the_level(monkeypatch, tmp_path, capsys):
    logger = logging.getLogger("mbse_runtime")
    saved = (logger.level, list(logger.handlers), logger.propagate)
    try:
        settings = current().settings
        logs.setup(settings)
        logs.setup(settings)
        assert logger.level == logging.WARNING
        assert len([h for h in logger.handlers if getattr(h, "_mbse_runtime_handler", False)]) == 1
        monkeypatch.setenv("MBSE_LOG_LEVEL", "debug")
        logs.setup(settings)
        assert logger.level == logging.DEBUG
        monkeypatch.setenv("MBSE_LOG_LEVEL", "nonsense")
        logs.setup(settings)
        assert logger.level == logging.WARNING
        monkeypatch.delenv("MBSE_LOG_LEVEL")
        write(tmp_path, '[log]\nlevel = "ERROR"\n')
        current().settings.reload()
        assert logs.setup(settings).level == logging.ERROR
        assert logs.setup(settings, "INFO").level == logging.INFO
        logging.getLogger("mbse_runtime.test").info("visible")
        assert "INFO mbse_runtime.test: visible" in capsys.readouterr().err
    finally:
        logger.setLevel(saved[0])
        logger.handlers[:] = saved[1]
        logger.propagate = saved[2]


def test_the_shipped_mbse_toml_template_changes_nothing(tmp_path, monkeypatch):
    text = (TEMPLATES / "mbse.toml").read_text(encoding="utf-8")
    assert text.startswith("# Created by the export - yours to edit; a re-export never overwrites this file")
    parsed = tomllib.loads(text)
    assert all(value == {} or all(v == {} for v in value.values()) for value in parsed.values())  # every value commented out
    path = write(tmp_path, text)
    monkeypatch.setenv("MBSE_CONFIG", str(path))
    current().settings.reload()
    assert current().settings.setting("models.default", model="m") == "m"
    assert current().settings.overrides() == []


def test_the_shipped_hooks_template_is_importable_and_does_nothing():
    text = (TEMPLATES / "hooks.py").read_text(encoding="utf-8")
    assert text.startswith('"""Created by the export - yours to edit; a re-export never overwrites this file')
    spec = importlib.util.spec_from_file_location("template_hooks", TEMPLATES / "hooks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.APPROVAL_CHANNELS == {}
    assert module.before_tool({}) is None and module.before_llm({}) is None
    for name in ("on_run_start", "on_run_end", "on_node_start", "on_node_end", "after_llm", "on_event"):
        assert callable(getattr(module, name))


def test_record_adds_an_override_without_an_env_var():
    current().settings.record("mcp.servers.files", {"command": "x"}, "mbse.toml")
    current().settings.record("api_key", "abc", "MBSE_X")
    assert current().settings.overrides() == ["mcp.servers.files = {'command': 'x'} from mbse.toml", "api_key = <hidden> from MBSE_X"]

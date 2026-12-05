"""Tests for foodkg.llm: cache key, cache files, JSON parsing and retry. No torch, no model."""

import json

import pytest

from foodkg import config, llm


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """Every test gets its own cache folder and no fake left over from another test."""
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(tmp_path))
    llm.set_fake(None)
    yield
    llm.set_fake(None)


@pytest.fixture
def backend(monkeypatch):
    """Replace the real model with a counter; loading the model would fail the test."""
    calls: list[list[str]] = []

    def run(prompts, *, system, max_new_tokens, cfg):
        calls.append(list(prompts))
        return [f"out:{p}" for p in prompts]

    def no_load(cfg):
        raise AssertionError("the model must not load")

    monkeypatch.setattr(llm, "_run_backend", run)
    monkeypatch.setattr(llm, "_load", no_load)
    return calls


CFG = config.load_config("llm")


def test_cache_key_is_stable_and_sensitive():
    k = llm.cache_key("p", system="s", max_new_tokens=200, cfg=CFG)
    assert k == llm.cache_key("p", system="s", max_new_tokens=200, cfg=dict(CFG))
    assert len(k) == 64
    assert k != llm.cache_key("q", system="s", max_new_tokens=200, cfg=CFG)
    assert k != llm.cache_key("p", system=None, max_new_tokens=200, cfg=CFG)
    assert k != llm.cache_key("p", system="s", max_new_tokens=50, cfg=CFG)
    assert k != llm.cache_key("p", system="s", max_new_tokens=200, cfg={**CFG, "model": "x"})


def test_cache_file_has_no_prompt_and_a_hit_skips_the_model(backend, tmp_path):
    prompt = "Does invented dish zzqx contain sesame?"
    assert llm.generate([prompt], system="sys") == [f"out:{prompt}"]
    files = list((tmp_path / "llm_cache").rglob("*.json"))
    assert len(files) == 1
    stored = json.loads(files[0].read_text(encoding="utf-8"))
    assert set(stored) == {"output", "model"}
    assert prompt not in files[0].read_text(encoding="utf-8").replace(stored["output"], "")
    key = llm.cache_key(prompt, system="sys", max_new_tokens=CFG["max_new_tokens"], cfg=CFG)
    assert files[0] == llm.cache_file(key)

    assert llm.generate([prompt], system="sys") == [f"out:{prompt}"]
    assert len(backend) == 1  # second call came from the cache


def test_generate_keeps_order_batches_and_dedupes(backend):
    prompts = [f"p{i}" for i in range(CFG["batch_size"] + 3)] + ["p0"]
    out = llm.generate(prompts)
    assert out == [f"out:{p}" for p in prompts]
    assert [len(b) for b in backend] == [CFG["batch_size"], 3]
    assert llm.generate([]) == []


def test_parse_json_finds_the_first_object():
    assert llm.parse_json('Sure! {"verdict": "yes", "n": 1} done') == {"verdict": "yes", "n": 1}
    assert llm.parse_json('{broken {"a": 1}') == {"a": 1}
    assert llm.parse_json("no json here") is None
    assert llm.parse_json('{"a": 1}', required_keys=("b",)) is None


def test_generate_json_retries_once_with_the_suffix():
    seen: list[str] = []

    def fake(prompt):
        seen.append(prompt)
        if prompt.endswith(llm.JSON_RETRY_SUFFIX):
            return 'Here: {"verdict": "no", "reason": "r"}'
        return "I think the answer is no."

    llm.set_fake(fake)
    assert llm.generate_json(["q"], required_keys=("verdict", "reason")) == [
        {"verdict": "no", "reason": "r"}
    ]
    assert seen == ["q", "q" + llm.JSON_RETRY_SUFFIX]


def test_generate_json_gives_none_after_the_retry_and_skips_good_answers():
    seen: list[str] = []

    def fake(prompt):
        seen.append(prompt)
        return '{"verdict": "yes"}' if prompt.startswith("good") else "not json"

    llm.set_fake(fake)
    assert llm.generate_json(["good", "bad"], required_keys=("verdict",)) == [
        {"verdict": "yes"},
        None,
    ]
    assert seen == ["good", "bad", "bad" + llm.JSON_RETRY_SUFFIX]


def test_unload_without_a_model_is_harmless():
    llm.unload()

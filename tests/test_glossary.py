import time

import pytest

from guoxia_ai.glossary.loader import GlossaryLoader, get_glossary, parse_glossary


def test_normalize_layout_synonym():
    glossary = get_glossary()
    hits = glossary.normalize("帮我看看二区一巷二栋有没有两室一厅的房子")
    assert {"kind": "layout", "value": "两室"} in hits


def test_normalize_self_open_synonym():
    glossary = get_glossary()
    hits = glossary.normalize("有没有支持自助看房的楼栋")
    assert {"kind": "self_open", "value": 1} in hits


def test_normalize_matches_multiple_conditions():
    glossary = get_glossary()
    hits = glossary.normalize("两室一厅，要自助看房")
    assert {"kind": "layout", "value": "两室"} in hits
    assert {"kind": "self_open", "value": 1} in hits


def test_no_hit_returns_empty():
    glossary = get_glossary()
    assert glossary.normalize("今天天气怎么样") == []


def test_faq_synonyms_normalize():
    glossary = get_glossary()
    hits = glossary.normalize("有宽带吗")
    assert {"kind": "faq", "value": "宽带"} in hits


def _write_yaml(path, aliases):
    path.write_text(
        f"version: 1\nsynonyms:\n  - aliases: {aliases}\n    kind: layout\n    value: '两室'\n",
        encoding="utf-8",
    )


def test_hot_reload_after_file_change(tmp_path):
    path = tmp_path / "glossary.yaml"
    _write_yaml(path, ["两室一厅"])
    loader = GlossaryLoader(path)
    assert loader.get().normalize("两室一厅") == [{"kind": "layout", "value": "两室"}]
    assert loader.get().normalize("大两房") == []

    _write_yaml(path, ["两室一厅", "大两房"])
    assert loader.get().normalize("大两房") == [{"kind": "layout", "value": "两室"}]


def test_missing_file_keeps_last_good_glossary(tmp_path):
    path = tmp_path / "glossary.yaml"
    _write_yaml(path, ["两室一厅"])
    loader = GlossaryLoader(path)
    path.unlink()
    glossary = loader.get()
    assert glossary.normalize("两室一厅") == [{"kind": "layout", "value": "两室"}]

"""The dashboard card reads its numbers from the evaluation files; it must degrade to "nothing"
(not to a flattering number) when they are missing or malformed."""
import json

import app as dashboard


def test_grouped_cv_is_read_from_the_json(tmp_path):
    f = tmp_path / "cv.json"
    f.write_text(json.dumps({"protocol": {"fits_per_config": 25},
                             "results": [{"role": "info", "summary": {"recall": {"mean": 0.9, "std": 0.0}}},
                                         {"role": "current", "summary": {"recall": {"mean": 0.38, "std": 0.15}}}]}))
    assert dashboard._read_grouped_cv(str(f)) == {"recall_mean": 0.38, "recall_std": 0.15, "splits": 25}


def test_grouped_cv_missing_or_malformed_gives_none(tmp_path):
    assert dashboard._read_grouped_cv(str(tmp_path / "nope.json")) is None
    bad = tmp_path / "bad.json"; bad.write_text("{not json")
    assert dashboard._read_grouped_cv(str(bad)) is None
    odd = tmp_path / "odd.json"; odd.write_text(json.dumps({"protocol": {}, "results": []}))
    assert dashboard._read_grouped_cv(str(odd)) is None


def test_holdout_eval_missing_gives_empty_list(tmp_path):
    assert dashboard._read_holdout_eval(str(tmp_path / "nope.json")) == []


def test_real_files_give_three_labelled_splits_and_the_cv_numbers():
    rows = dashboard._read_holdout_eval()
    assert [r["label"] for r in rows] == ["In-distribution", "Unseen versions", "Unseen packages"]
    cv = dashboard._read_grouped_cv()
    assert cv and 0 < cv["recall_mean"] < 1 and cv["splits"] == 25

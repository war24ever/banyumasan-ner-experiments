from pathlib import Path

from ner_io import LABEL_LIST, read_conll, strict_metrics


def test_read_conll_sample():
    path = Path(__file__).parents[1] / "sample_data" / "sample.conll"
    rows = read_conll(path)
    assert len(rows) == 2
    assert rows[0]["tokens"][0] == "Sari"
    assert rows[0]["tags"][-2] == "B-LOC"


def test_strict_metrics_perfect_prediction():
    gold = [["B-PER", "O", "B-LOC"], ["B-ORG", "I-ORG", "O"]]
    metrics = strict_metrics(gold, gold)
    assert metrics["entity_micro"]["f1"] == 1.0
    assert metrics["token_accuracy"] == 1.0


def test_label_inventory():
    assert set(LABEL_LIST) == {
        "O", "B-PER", "I-PER", "B-LOC", "I-LOC",
        "B-ORG", "I-ORG", "B-MISC", "I-MISC",
    }


from src.eval.metrics import aggregate, score_note
from src.eval.run_eval import percentile

GOLD = {"medications": [{"name": "losartan", "dose": 50, "unit": "mg", "route": "PO", "frequency": "QD",
                         "status": "current"}],
        "conditions": [{"name": "hypertension", "active_or_history": "active"}],
        "allergies": [], "vitals": [{"type": "heart_rate", "value": 88, "unit": "/min"}], "no_known_allergies": True}


def test_perfect_prediction():
    agg = aggregate([score_note(GOLD, GOLD)])
    assert agg["micro_entity"]["f1"] == 1.0
    assert all(v["f1"] == 1.0 for v in agg["fields"].values() if v["tp"] + v["fp"] + v["fn"])


def test_field_errors_and_spurious_items():
    pred = {**GOLD, "medications": [{**GOLD["medications"][0], "frequency": "BID"},
                                    {"name": "aspirin", "dose": 81, "unit": "mg"}],
            "conditions": [], "no_known_allergies": False}
    agg = aggregate([score_note(pred, GOLD)])
    med = agg["entity"]["medication"]
    assert (med["tp"], med["fp"], med["fn"]) == (1, 1, 0)
    freq = agg["fields"]["medication.frequency"]
    assert (freq["tp"], freq["fp"], freq["fn"]) == (0, 1, 1)
    assert agg["entity"]["condition"]["recall"] == 0.0
    assert agg["no_known_allergies"]["fn"] == 1


def test_name_matching_is_normalised():
    pred = {**GOLD, "medications": [{**GOLD["medications"][0], "name": "Losartan "}]}
    assert aggregate([score_note(pred, GOLD)])["entity"]["medication"]["tp"] == 1


def test_percentiles():
    vals = list(range(1, 101))
    assert percentile(vals, 0.5) == 50.5
    assert round(percentile(vals, 0.95), 2) == 95.05

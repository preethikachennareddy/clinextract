from src.eval.error_analysis import analyse, categorise


def _rec(pred, gold, **kw):
    base = {"medications": [], "conditions": [], "allergies": [], "vitals": [], "no_known_allergies": False}
    return {"id": "n1", "text": kw.pop("text", ""), "pred": {**base, **pred}, "gold": {**base, **gold},
            "ungrounded": kw.pop("ungrounded", []), **kw}


def test_categories():
    rec = _rec(
        pred={"conditions": [{"name": "chest pain", "active_or_history": "active"}],
              "medications": [{"name": "lisinopril", "dose": 10, "unit": "mg", "route": None, "frequency": "BID",
                               "status": "current"}],
              "vitals": [{"type": "systolic_bp", "value": 148, "unit": "mmHg"}]},
        gold={"medications": [{"name": "lisinopril", "dose": 10, "unit": "mg", "route": None, "frequency": "QD",
                               "status": "past"}],
              "vitals": [{"type": "systolic_bp", "value": 148, "unit": "mmHg"},
                         {"type": "diastolic_bp", "value": 92, "unit": "mmHg"}]},
        text="Denies chest pain. Was on lisinopril 10 mg qd. BP 148/92", repaired_json=True, attempts=2)
    cats = {e["category"] for e in categorise(rec)}
    assert {"negation", "med_status", "abbreviation", "vitals_units", "json_repair"} <= cats


def test_hallucination_category_and_summary():
    rec = _rec(pred={"medications": [{"name": "warfarin", "dose": None, "unit": None, "route": None,
                                      "frequency": None, "status": "current"}]}, gold={},
               ungrounded=[{"entity": "medication", "index": 0, "field": "name"}])
    a = analyse({"extractor": "x", "n_notes": 1, "predictions": [rec]})
    assert a["by_category"] == {"hallucination": 1}

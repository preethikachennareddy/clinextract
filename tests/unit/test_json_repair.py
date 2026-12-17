import pytest

from src.extraction.json_repair import JSONRepairError, parse_json_lenient


def test_valid_json_untouched():
    obj, repaired = parse_json_lenient('{"a": 1}')
    assert obj == {"a": 1} and repaired is False


@pytest.mark.parametrize("raw", [
    '```json\n{"medications": []}\n```',
    'Here is the result:\n{"medications": [],}\nThanks!',
    "{'medications': [], 'no_known_allergies': True}",
    '{"medications": [{"name": "aspirin", "dose": 81}], "no_known_allergies": None}',
    '{medications: [], vitals: []}',
    '\u201c{\u201dx\u201d: 1}'.replace('\u201c{', '{'),
])
def test_common_breakages_are_repaired(raw):
    obj, repaired = parse_json_lenient(raw)
    assert isinstance(obj, dict) and repaired is True


def test_truncated_output_is_closed():
    obj, repaired = parse_json_lenient('{"medications": [{"name": "aspirin", "dose": 81}, {"name": "metfor')
    assert repaired and obj["medications"][0]["name"] == "aspirin"


def test_truncated_after_colon():
    obj, _ = parse_json_lenient('{"medications": [], "no_known_allergies":')
    assert obj["no_known_allergies"] is None


def test_unrepairable_raises():
    with pytest.raises(JSONRepairError):
        parse_json_lenient("I cannot help with that.")

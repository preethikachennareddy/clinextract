"""Smoke test the Streamlit demo headlessly."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_app_runs_rules_extraction_on_sample():
    at = AppTest.from_file("../../app.py", default_timeout=30).run()
    assert not at.exception
    at.selectbox[0].select_index(1).run()
    at.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Medications" in labels and "Ungrounded items" in labels
    assert any("Validated with fhir.resources" in s.value for s in at.success)

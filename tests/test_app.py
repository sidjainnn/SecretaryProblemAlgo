"""Smoke tests for the web app: every tab renders and every Run button completes without an
exception. Skipped when streamlit is not installed."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_renders():
    at = _app()
    assert len(at.tabs) == 6
    assert any("eps" in m.label for m in at.metric)


def test_one_instance_every_algorithm_and_custom_instance():
    at = _app()
    for label in list(at.selectbox(key="one_alg").options):
        at.selectbox(key="one_alg").set_value(label).run()
        assert not at.exception, (label, at.exception)
    at.radio(key="one_src").set_value("Type my own").run()
    assert not at.exception
    at.text_input(key="one_pred").set_value("1, 2, 2").run()          # duplicate predictions: friendly error
    assert at.error and not at.exception


def test_run_buttons():
    at = _app()
    at.slider(key="many_n").set_value(4)
    at.button(key="many_run").click().run()
    assert not at.exception, at.exception
    at.slider(key="sw_n").set_value(10)
    at.slider(key="sw_inst").set_value(2)
    at.slider(key="sw_runs").set_value(5)
    at.button(key="sw_run").click().run()
    assert not at.exception, at.exception
    assert any("Switch report" in m.value for m in at.markdown)
    at.slider(key="pr_n").set_value(5)
    at.button(key="pr_run").click().run()
    assert not at.exception, at.exception
    assert any("Distribution source" in c.value for c in at.caption)


def test_shrinking_n_after_stepping():
    at = _app()
    n_slider = [s for s in at.slider if s.label.startswith("Number of candidates")][0]
    n_slider.set_value(12).run()
    step = [s for s in at.slider if s.label.startswith("Step through")][0]
    step.set_value(12).run()
    n_slider = [s for s in at.slider if s.label.startswith("Number of candidates")][0]
    n_slider.set_value(3).run()
    assert not at.exception, at.exception

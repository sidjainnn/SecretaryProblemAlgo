"""The gate runner (secretary/check.py) on known plug-ins."""
from secretary.algorithms import Dynkin, Karisani
from secretary.check import load, run_all


def test_load_specs():
    assert load("karisani_rosp").name == "karisani_rosp"
    assert load("secretary.algorithms:Dynkin", {"tau": 0.3}).tau == 0.3
    assert load("secretary.algorithms:Karisani.cosp").beta == 0.64


def test_gates_pass_on_published_plugins():
    r = run_all(Dynkin(0.33), gates=["G1", "G2", "G3", "G4"], verbose=False)
    assert r["G1"][0] == "PASS" and r["G2"][0] == "PASS" and r["G3"][0] == "PASS" and r["G4"][0] == "SKIP"
    r = run_all(Karisani.rosp(), gates=["G2", "G4"], verbose=False)
    assert r["G2"][0] == "PASS" and r["G4"][0] == "PASS"


def test_forced_secretary_ablation():
    a = Karisani(0.63, 0.33, 0.34, 0.66, force_secretary=True)
    assert a.name == "karisani_rosp_forced_secretary" and not a.consistent
    r = run_all(a, gates=["G2", "G3", "G4"], verbose=False)
    assert r["G2"][0] == "PASS" and r["G3"][0] == "SKIP" and r["G4"][0] == "SKIP"

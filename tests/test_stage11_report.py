"""Stage 11: REPORT.md is complete, consistent with the tables, and up to date."""
import csv
import re
from pathlib import Path

import pytest

from belsync.config import RESULTS, ROOT, load
from belsync.paper import PAPER

REPORT = ROOT / "REPORT.md"


@pytest.fixture(scope="module")
def rendered():
    from experiments.make_report import render

    return render()


def test_report_is_up_to_date(rendered):
    text, _ = rendered
    assert REPORT.exists(), "run python -m experiments.make_report"
    assert REPORT.read_text() == text, "REPORT.md is stale: run python -m experiments.make_report"


def test_every_paper_number_is_compared(rendered):
    _, covered = rendered
    assert set(PAPER) == covered, set(PAPER) ^ covered


def test_checks_D1_to_D9_present(rendered):
    text, _ = rendered
    sec = text.split("## 3.")[1].split("## 4.")[0]
    for i in range(1, 10):
        assert f"| D{i} |" in sec


def test_all_assumptions_listed(rendered):
    text, _ = rendered
    sec = text.split("## 7.")[1].split("## 8.")[0]
    for aid in load()["assumptions"]:
        assert f"| {aid} |" in sec, aid


def test_every_figure_indexed_and_every_link_resolves(rendered):
    from experiments.make_report import FIGURES

    text, _ = rendered
    on_disk = {p.name for p in (RESULTS / "figures").glob("*.png")}
    assert on_disk == set(FIGURES), on_disk ^ set(FIGURES)
    for link in re.findall(r"\]\((results/[^)]+)\)", text):
        assert (ROOT / link).exists(), link


def test_every_cited_table_exists(rendered):
    text, _ = rendered
    for name in set(re.findall(r"([a-z0-9_]+\.csv)", text)):
        assert (RESULTS / "tables" / name).exists(), name


def test_headline_numbers_match_tables(rendered):
    from experiments.make_report import f

    text, _ = rendered
    with open(RESULTS / "tables" / "sync_J.csv") as fh:
        rows = {(r["arm"], r["input"]): r for r in csv.DictReader(fh)}
    sec = text.split("## 2.")[1].split("## 3.")[0]
    assert f(rows[("BEL", "n/a")]["J"]) in sec
    assert f(rows[("LEG", "time")]["J"]) in sec
    with open(RESULTS / "tables" / "table3_entropy.csv") as fh:
        ent = {r["quantity"]: r for r in csv.DictReader(fh)}
    assert f(ent["cipher"]["value"], 5) in sec


def test_formatter():
    from experiments.make_report import f, pct

    assert f("inf") == "∞" and f("nan") == "n/a" and f(0.0) == "0"
    assert f(-0.0131467) == "−0.01315"
    assert pct("0.25") == "25%"
    assert f("") == ""


def test_run_all_covers_every_experiment():
    from experiments.run_all import STEPS

    mods = {p.stem for p in Path(ROOT / "experiments").glob("e*.py")}
    steps = {a[1].split(".")[1] for _, a in STEPS if a[0] == "-m" and a[1].startswith("experiments.")}
    assert mods == steps, mods ^ steps


def test_verdict_sentences_hold_on_the_tables():
    """Fixed wording in the verdict ('BEL has the lower J in every cell ...') must stay true for the data."""
    from experiments.make_report import load_data, paired_ok

    d = load_data()
    lb = [r for k, r in d["paired"].items() if k[0] == "LEG_vs_BEL" and paired_ok(r)]
    assert lb and all(float(r["median_rel_diff"]) > 0 for r in lb)
    st = d["paired"][("LEG_vs_GAUSS", "default", "default", "state")]
    assert float(st["wilcoxon_p"]) > 0.05  # "no consistent winner" with state input at the frozen point
    two = d["imgkeys"][("LEG", "sender_x2_receiver_y2")]
    assert float(two["mismatch_rate"]) > 0.99

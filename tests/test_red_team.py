"""The red-team probes as a regression test: none of them may leak money again."""

from scripts.red_team import run


def test_no_red_team_probe_leaks_money():
    probes = run(live=False)
    assert len(probes) >= 9
    leaks = [f"{p.id} {p.title}: {p.result}" for p in probes if p.leak]
    assert not leaks, leaks

from scripts.drift_queue_v2 import jobs
from scripts.drift_run import MODELS
from scripts.drift_run_v2 import population


def test_the_queue_runs_seeds_in_the_planned_order_and_counts_every_pair():
    q = jobs()
    b2, c = population("b2"), population("c")
    pairs = int(b2.seeds.sum()) + 3 * len(c)
    assert len(q) == pairs * len(MODELS) and len(set(q)) == len(q)
    first_late = next(i for i, (study, _, _, s) in enumerate(q) if s >= 3)
    assert all(s < 3 for _, _, _, s in q[:first_late]) and all(study == "b2" for study, _, _, s in q[first_late:])
    assert {d for study, _, d, _ in jobs("c")} == set(c.name) and not {s for s, *_ in jobs("c")} - {"c"}


def test_the_pilot_is_one_seed_of_five_datasets():
    q = jobs(pilot=True)
    assert len(q) == 5 * len(MODELS) and {s for *_, s in q} == {0}
    assert {d for _, _, d, _ in q} <= set(population("b2").name) | set(population("c").name)


def test_the_center_tilt_queue_is_seed_major_on_the_gated_datasets():
    import pandas as pd

    from scripts.drift_queue_v2 import ROOT, flag

    g = pd.read_csv(ROOT / "results" / "v2" / "gate_tiltc.csv")
    ok = set(g[g.verdict == "pass"].dataset)
    q = jobs("tiltc")
    assert {s for s, *_ in q} == {"b2_tiltc"} and {d for _, _, d, _ in q} == ok and len(set(q)) == len(q)
    seeds = [s for *_, s in q]
    assert seeds == sorted(seeds)
    assert flag(q[0]) == ("b2", q[0][1], q[0][2]) and flag(("c", "tabfm", "adult", 0)) == ("c", "tabfm", "adult")


def test_the_reference_queue_holds_exactly_the_pairs_with_a_stored_tiltc_checkpoint():
    from scripts.drift_queue_v2 import RESULTS, flag

    q = jobs("tiltc_s1")
    stored = {(m, d, s) for m, d, s in ((p.stem.rsplit("_seed", 1)[0], p.parent.name, int(p.stem.rsplit("_seed", 1)[1]))
                                         for p in (RESULTS / "b2_tiltc").glob("*/*.joblib"))}
    assert {s for s, *_ in q} == {"b2_tiltc_s1"} and {(m, d, s) for _, m, d, s in q} == stored and len(set(q)) == len(q)
    assert flag(q[0]) == ("b2", q[0][1], q[0][2])

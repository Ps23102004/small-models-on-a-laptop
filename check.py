"""Recomputes the paper's main numbers from results/ and checks every grid in grids/. Needs numpy: python3 check.py"""
import collections, csv, gzip, itertools, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
Q = collections.defaultdict(lambda: collections.defaultdict(list))  # (model, arm, set) -> question -> [right]
T = collections.defaultdict(lambda: collections.defaultdict(list))  # same keys -> [tokens]
extra = collections.defaultdict(list)
with gzip.open(HERE / "results/answers.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        k = r["model"], r["arm"], r["set"]
        Q[k][r["question"]].append(int(r["right"]))
        T[k][r["question"]].append(int(r["tokens"]))
        extra[k].append((int(r["cut_off"]), int(r["tokens"])))
wrong = 0


def expect(name, got, paper, slack=0.11):
    """slack: one unit in the last printed digit, because the ranges come from random resampling"""
    global wrong
    ok = all(abs(g - p) <= slack for g, p in zip(got, paper, strict=True))
    wrong += not ok
    print(f"{'ok ' if ok else 'BAD'} {name:62}", " ".join(f"{g:+.1f}" for g in got), "" if ok else f"  paper: {paper}")


def share(model, arm, which):
    return 100 * np.mean([np.mean(v) for v in Q[model, arm, which].values()])


def stopped(k, limit):
    """The same answers if generation had been stopped at `limit` tokens: a longer answer counts as wrong."""
    return {q: [r and t <= limit for r, t in zip(v, T[k][q], strict=True)] for q, v in Q[k].items()}


def change(model, new, old, sets, conf=0.95, n=20000, model_old=None, limit=1 << 20):
    """Points gained and range: answers averaged within a question, whole questions resampled within each set."""
    rng, parts = np.random.default_rng(0), []
    for s in sets:
        a, b = stopped((model, new, s), limit), stopped((model_old or model, old, s), limit)
        assert a.keys() == b.keys() and a, (model, new, old, s)
        parts.append(np.array([np.mean(a[i]) - np.mean(b[i]) for i in sorted(a)]))
    size = sum(map(len, parts))
    draws = sum(d[rng.integers(0, len(d), (n, len(d)))].sum(1) for d in parts) / size
    return 100 * sum(d.sum() for d in parts) / size, *(100 * np.quantile(draws, [(1 - conf) / 2, (1 + conf) / 2]))


M, NEW, HARD, SCI, EXAM = "unseen maths", "brand-new", "harder", "science", "final exam"
B = "2B at 16,384 tokens"
for arm, paper in {"untrained": (32.6, 44.0, 17.6), "8,580 reference solutions": (29.8, 30.9, 12.9), "19,785 reference solutions": (31.6, 30.8, 13.6),
                   "round one": (39.4, 53.9, 22.9), "round two": (42.1, 53.9, 24.1)}.items():
    expect(f"0.8B {arm}: unseen, brand-new, science", [share("0.8B", arm, s) for s in (M, NEW, SCI)], paper)
for arm, papers in {"round one": ((6.8, 4.3, 9.2), (10.0, 5.9, 14.2), (5.3, 3.2, 7.5)), "8,580 reference solutions": ((-2.8, -5.6, 0.0), (-13.1, -18.0, -8.3), (-4.6, -7.0, -2.2)),
                    "19,785 reference solutions": ((-1.1, -3.8, 1.6), (-13.2, -17.7, -8.7), (-4.0, -6.6, -1.4))}.items():
    for s, paper in zip((M, NEW, SCI), papers):
        expect(f"0.8B {arm}, {s}", change("0.8B", arm, "untrained", [s]), paper)
expect("0.8B round two minus round one, unseen maths", change("0.8B", "round two", "round one", [M]), (2.7, 0.2, 5.1))
expect("0.8B round two minus round one, unseen + brand-new", change("0.8B", "round two", "round one", [M, NEW]), (1.8, -0.2, 3.8))
for s, paper in {SCI: (14.8, 11.9, 17.7), M: (11.9, 9.4, 14.4)}.items():
    expect(f"2B untrained, answer limit 4,096 to 16,384, {s}", change(B, "untrained", "untrained", [s], model_old="2B at 4,096 tokens"), paper)
for arm, paper in {"untrained": (57.2, 58.2, 77.5, 87.7), "P2 pairs": (63.3, 62.0, 80.1, 90.6), "M2 right half only": (54.9, 59.1, 76.6, 86.9),
                   "S2 own right answers": (57.0, 59.6, 77.3, 87.6)}.items():
    expect(f"2B {arm}: harder, science, unseen, brand-new", [share(B, arm, s) for s in (HARD, SCI, M, NEW)], paper)
for arm, science, maths in (("P2 pairs", (4.4, 1.5, 7.3), (2.7, 0.6, 4.9)), ("M2 right half only", (0.1, -2.8, 3.0), (-0.9, -2.9, 1.2)),
                            ("S2 own right answers", (1.0, -1.8, 3.8), (-0.2, -2.4, 2.0))):
    expect(f"2B {arm}, harder + science, 98.3% range", change(B, arm, "untrained", [HARD, SCI], 1 - .05 / 3), science)
    expect(f"2B {arm}, unseen + brand-new, 98.3% range", change(B, arm, "untrained", [M, NEW], 1 - .05 / 3), maths)
expect("2B P2 minus M2, harder + science", change(B, "P2 pairs", "M2 right half only", [HARD, SCI]), (4.3, 1.9, 6.8))
expect("2B final exam: untrained, P2", [share(B, a, EXAM) for a in ("untrained", "P2 pairs")], (79.3, 81.7))
expect("2B final exam, P2 minus untrained", change(B, "P2 pairs", "untrained", [EXAM]), (2.5, 0.5, 4.4))
for s, paper in {HARD: (6.1, 1.9, 10.3), SCI: (3.8, 1.0, 6.7), M: (2.6, 0.4, 4.8), NEW: (3.0, 0.1, 5.8)}.items():
    expect(f"2B P2 minus untrained, {s}", change(B, "P2 pairs", "untrained", [s]), paper, 0.16)  # small sets: the ends move a little more between resamplings
for sets, papers in {(HARD, SCI): {4096: (-13.4, -15.7, -11.1), 8192: (-13.3, -15.7, -10.9)}, (M, NEW): {4096: (-2.6, -4.3, -0.9)}, (EXAM,): {4096: (-1.2, -3.2, 0.8)}}.items():
    for limit, paper in papers.items():
        expect(f"2B P2 minus untrained, stopped at {limit:,}, {' + '.join(sets)}", change(B, "P2 pairs", "untrained", sets, limit=limit), paper)
for s, paper in {SCI: 43.3, M: 65.6}.items():
    expect(f"2B untrained, stopped at 4,096, {s}", [100 * np.mean([np.mean(v) for v in stopped((B, "untrained", s), 4096).values()])], (paper,))
for s, paper in {HARD: (2.6, 24.9), SCI: (3.4, 21.8), M: (3.1, 12.0), NEW: (0.5, 3.7), EXAM: (1.3, 7.8)}.items():
    expect(f"2B cut off (%), untrained and P2, {s}", [100 * np.mean([c for c, _ in extra[B, a, s]]) for a in ("untrained", "P2 pairs")], paper)
for s, paper in {HARD: (5000, 9795), SCI: (4443, 8407), M: (2983, 4402), NEW: (1083, 2274), EXAM: (1797, 2989)}.items():
    expect(f"2B tokens per answer, untrained and P2, {s}", [np.mean([t for _, t in extra[B, a, s]]) for a in ("untrained", "P2 pairs")], paper, 1)
for s, paper in {HARD: (9.0, 2.6, 15.5), NEW: (1.5, -3.9, 6.9), M: (-0.25, -4.5, 4.0), SCI: (-0.8, -4.7, 3.1)}.items():
    expect(f"Nanbeige 3B, {s}", change("Nanbeige 3B", "trained", "untrained", [s]), paper)
expect("Nanbeige 3B, all 1,454", change("Nanbeige 3B", "trained", "untrained", [HARD, NEW, M, SCI]), (1.2, -1.1, 3.6))
expect("SmolSwarm 9B untrained: harder, brand-new, unseen, science", [share("SmolSwarm 9B", "untrained", s) for s in (HARD, NEW, M, SCI)], (94.0, 98.5, 97.0, 86.7))

for s, paper in {SCI: (36.9, 3.4), M: (21.0, 3.1)}.items():
    expect(f"2B untrained cut off (%), limit 4,096 and 16,384, {s}", [100 * np.mean([c for c, _ in extra[m, "untrained", s]]) for m in ("2B at 4,096 tokens", B)], paper)

J = collections.defaultdict(list)
for r in csv.DictReader(open(HERE / "results/judge.csv")):
    J[r["set"]].append([float(r[c]) for c in ("plain_vote", "untrained_judge", "trained_judge")])
rng, D = np.random.default_rng(0), [np.array(J[s])[:, 2] - np.array(J[s])[:, 0] for s in (HARD, SCI)]
draws = sum(d[rng.integers(0, len(d), (20000, len(d)))].sum(1) for d in D) / sum(map(len, D))
one = [np.mean(v) for v in Q[B, "P2 pairs", SCI].values()]  # questions are in the same order in both files
for name, col, paper in (("plain", 0, (-2.8, -5.7, 0.2)), ("judged", 2, (4.4, 1.1, 7.7))):  # two untrained answers cost about as many tokens as one P2 answer
    d = np.array(J[SCI])[:, col] - one
    expect(f"2B two untrained answers, {name} vote, minus one P2 answer, science", (100 * d.mean(), *(100 * np.quantile(d[rng.integers(0, len(d), (20000, len(d)))].mean(1), [.025, .975]))), paper, 0.16)
expect("2B trained judge minus plain vote, harder + science", (100 * sum(d.sum() for d in D) / sum(map(len, D)), *(100 * np.quantile(draws, [.025, .975]))), (6.3, 4.7, 7.9))


def four_together(points):
    """Four points on one line or circle, or None. Exact: whole numbers only."""
    seen = {}
    for p, q, r in itertools.combinations(points, 3):
        (x1, y1), (x2, y2), (x3, y3) = p, q, r
        a = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
        if a == 0:
            A, B_ = y1 - y2, x2 - x1
            key = "line", A, B_, A * x1 + B_ * y1
        else:
            s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
            a = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
            ux = s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)
            uy = s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)
            key = "circle", a, ux, uy, a * s1 - 2 * ux * x1 - 2 * uy * y1
        lead = next(v for v in key[1:] if v)
        g = int(np.gcd.reduce([abs(v) for v in key[1:]])) * (1 if lead > 0 else -1)
        key = key[0], *(v // g for v in key[1:])
        group = seen.setdefault(key, set())
        group.update((p, q, r))
        if len(group) > 3:
            return sorted(group)
    return None


assert four_together([(0, 0), (0, 1), (1, 0), (1, 1)]) and four_together([(0, 0), (1, 1), (2, 2), (3, 3)]) and not four_together([(0, 0), (1, 0), (0, 1), (2, 3)])
OURS = dict(zip(range(31, 51), (58, 60, 63, 63, 65, 66, 69, 70, 72, 74, 76, 76, 78, 81, 82, 84, 85, 87, 89, 90)))
for n, k in OURS.items():
    rows = (HERE / f"grids/n{n}.txt").read_text().split()
    points = [(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c == "1"]
    good = len(rows) == n and all(len(r) == n for r in rows) and len(points) == k and four_together(points) is None
    wrong += not good
    print(f"{'ok ' if good else 'BAD'} grid {n}: {len(points)} points")
print("ALL MATCH" if not wrong else f"{wrong} DO NOT MATCH")
sys.exit(bool(wrong))

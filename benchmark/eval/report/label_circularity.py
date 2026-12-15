"""Label-circularity sensitivity analysis: does a system score higher because its own vendor
helped write the reference labels?

Gold labels were seeded by a 3-oracle ensemble (claude-opus-4-8 / openai-gpt-5.5 /
gemini-3.1-pro-preview), and 10 of the 16 leaderboard systems come from those same three vendors.
A reviewer can therefore ask whether the leaderboard measures capability or vendor self-agreement.
This script produces the numbers that answer it:

  1. UNANIMITY STRATA        every gold row classified by how the 3 oracles voted (unanimous /
                             2-vs-1 split / 3-way split / an oracle that never named a label),
                             plus how often the final gold label DEPARTS from the ensemble
                             majority -- the direct measure of how much gold is not just a vote.
  2. ACCURACY BY STRATUM     per-system accuracy on unanimous vs split rows, and whether the
                             leaderboard's ORDER survives dropping the split rows (rank
                             correlation + how many pairs stay separable). Circularity that
                             matters would have to move the ranking, not just the level.
  3. THE CIRCULARITY TEST    within the 2-vs-1 rows only, each system's accuracy split by whether
                             its own vendor's oracle was in the winning 2 or the losing 1. A
                             vendor-favouring benchmark shows a positive gap here.
  4. THE PLACEBO             the same gap computed for the 6 systems with NO oracle in the
                             ensemble (DeepSeek / Qwen / GLM / MiniMax / Kimi). These cannot
                             benefit from circularity, so whatever gap they show is pure row
                             difficulty -- rows where a vendor dissents are simply harder. The
                             reported effect is the difference-in-differences (own-vendor gap
                             minus the placebo gap on the same rows), which is what a
                             circularity claim actually predicts.
  5. POWER                   the minimum gap this design could have detected. A null result is
                             only worth a paragraph if the MDE is smaller than the effect size a
                             critic would care about, so it is reported next to the null.

Two systems (codex-gpt55, gemini-31pro) run the EXACT model that served as an oracle, not merely
the same vendor; they are broken out separately as the worst case.

Significance for the pooled effects comes from a row-level permutation test, NOT from a 2x2 test:
the 16 systems answer the SAME 183 rows, so their errors are correlated and any test that treats
system x row cells as independent will overstate significance. Permuting which vendor dissented
across rows preserves both row difficulty and system skill while breaking exactly the
vendor-to-row link that circularity would need.

    uv run python benchmark/eval/report/label_circularity.py \
        --oracle-labels <oracle_labels.csv> \
        --preds <full750_verdict_confidence.csv> \
        --md label_circularity.md

--oracle-labels is the table written by extract_oracle_labels.py (one row per gold row, one
column per oracle, labels pulled with the benchmark's own report parser). --preds is the
per-(system, task) table written by extract_job_runs.py from the sixteen leaderboard job dirs.
Both inputs carry task ids and are MIMIC-derived: keep them outside the repo.

The report this produced for the paper (Supplementary Information, "Label-circularity
sensitivity") is committed at paper/label_circularity/label_circularity.md.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict

# Vendor of each leaderboard system. None = no oracle from this vendor in the ensemble, i.e. a
# placebo row for the circularity test. Keys are the agent_system values in the predictions CSV.
FAMILY = {
    "claude-opus5": "anthropic",
    "claude-sonnet5": "anthropic",
    "codex-gpt54": "openai",
    "codex-gpt54mini": "openai",
    "codex-gpt55": "openai",
    "codex-gpt56luna": "openai",
    "codex-gpt56sol": "openai",
    "gemini-31pro": "google",
    "gemini-35flash": "google",
    "gemini-36flash": "google",
    "opencode-ds4flash": None,
    "opencode-ds4pro": None,
    "opencode-glm52": None,
    "opencode-kimik2p7": None,
    "opencode-minimaxm3": None,
    "opencode-qwen37": None,
}
# oracle column in the oracle-labels table that belongs to each vendor
ORACLE_COL = {"anthropic": "opus", "openai": "gpt", "google": "gemini"}
ORACLE_MODEL = {"opus": "claude-opus-4-8", "gpt": "gpt-5.5", "gemini": "gemini-3.1-pro-preview"}
# systems running the identical model as an oracle (not just the same vendor)
SAME_MODEL = {"codex-gpt55": "gpt", "gemini-31pro": "gemini"}
FAMILIES = ("anthropic", "openai", "google")

# Vote-pattern counts as reported in the paper (unanimous / split 2-vs-1 / three-way). This script
# recomputes 554/184/11 (+1 incomplete) from the consolidated oracle bundle. The 2-row difference is
# unreconciled -- most likely a pre-merge snapshot of the oracle traces, since MANIFEST.json applies
# a newest-run-wins precedence over four relabel runs. Shown side by side rather than substituted in:
# every number below is computed on the strata derived here, so quoting the paper's counts in the
# tables would make the report disagree with its own arithmetic. It moves no conclusion.
PAPER_COUNTS = {"unanimous": 556, "split_2v1": 183, "split_3way": 11}

Z95 = 1.959963984540054
Z80 = 0.8416212335729143


# --------------------------------------------------------------------------- stats
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float, float]:
    """Point estimate + Wilson score interval. Wilson rather than normal-approx because several
    cells here are small (n~60) and near-0/1 rates would otherwise get intervals out of [0,1]."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference of two independent proportions with a Newcombe (Wilson-based) interval."""
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"), float("nan"))
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d, d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2))


def _lbinom(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a,b],[c,d]] by summing every table no more likely than the
    observed one. Exact (not chi-square) because the misaligned cells run to ~60 rows."""
    n = a + b + c + d
    if n == 0:
        return float("nan")
    r1, c1 = a + b, a + c

    def lp(x: int) -> float:
        return _lbinom(c1, x) + _lbinom(n - c1, r1 - x) - _lbinom(n, r1)

    obs = lp(a)
    tot = 0.0
    for x in range(max(0, r1 - (n - c1)), min(r1, c1) + 1):
        p = lp(x)
        if p <= obs + 1e-9:
            tot += math.exp(p)
    return min(1.0, tot)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on the discordant pairs (b wins for A, c wins for B)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.exp(_lbinom(n, i) - n * math.log(2)) for i in range(k + 1))
    return min(1.0, 2 * tail)


def spearman(xs: list[float], ys: list[float]) -> float:
    def rank(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):  # average ranks within ties
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def kendall_tau(xs: list[float], ys: list[float]) -> float:
    n, con, dis = len(xs), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = xs[i] - xs[j], ys[i] - ys[j]
            if a * b > 0:
                con += 1
            elif a * b < 0:
                dis += 1
    tot = con + dis
    return (con - dis) / tot if tot else float("nan")


def mde(p: float, n1: int, n2: int) -> float:
    """Smallest accuracy gap detectable at alpha=.05 / power=.80 with these cell sizes -- the
    number that makes a null result interpretable instead of merely underpowered."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    return (Z95 + Z80) * math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


# --------------------------------------------------------------------------- load
def load(oracle_csv: str, preds_csv: str, defect_free: bool):
    oracle = {}
    for r in csv.DictReader(open(oracle_csv)):
        oracle[r["task_id"]] = {
            "case": r.get("case", ""),
            "gold": r["gold"],
            "votes": {o: (r.get(o) or "").strip() for o in ("opus", "gpt", "gemini")},
        }

    rows = [r for r in csv.DictReader(open(preds_csv)) if r["agent_system"] in FAMILY]

    # The panel must be rectangular: one row per (system, task), every FAMILY system covering every
    # oracle task. Neither violation raises on its own -- a duplicate is silently resolved by file
    # order, and an absent cell is scored as incorrect by `correct[s].get(t, 0)` against a
    # denominator taken from the oracle strata (len(aligned) / len(allrows) / len(unan)) -- so both
    # bias the accuracies, ranks, DiD estimates and permutation results while still producing a
    # plausible-looking table.
    #
    # EXPECTATIONS COME FROM FAMILY AND THE ORACLE, NEVER FROM THE FILE BEING CHECKED. Deriving them
    # from the predictions would miss precisely the omissions that matter: drop a whole system and
    # it just leaves the leaderboard unnoticed, drop one task from every system and the per-system
    # counts still agree with each other while that task scores incorrect for all of them.
    seen = Counter((r["agent_system"], r["task_id"]) for r in rows)
    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        shown = ", ".join(f"{sysname}/{task}" for sysname, task in dupes[:5])
        sys.exit(f"{len(dupes)} duplicate (system, task) rows in {preds_csv}, e.g. {shown}")

    absent = sorted(set(FAMILY) - {sysname for sysname, _ in seen})
    if absent:
        sys.exit(
            f"{preds_csv} covers {len(FAMILY) - len(absent)} of {len(FAMILY)} FAMILY systems; "
            f"missing {', '.join(absent)}. They would silently drop out of the leaderboard."
        )

    covered: dict[str, set[str]] = defaultdict(set)
    for sysname, task in seen:
        covered[sysname].add(task)
    oracle_tasks = set(oracle)
    gaps = {s: oracle_tasks - ts for s, ts in covered.items() if oracle_tasks - ts}
    if gaps:
        detail = ", ".join(f"{s} missing {len(v)}" for s, v in sorted(gaps.items())[:5])
        sys.exit(
            f"incomplete panel in {preds_csv}: {len(oracle_tasks)} oracle tasks expected per "
            f"system, {detail}. Absent cells are scored as incorrect against oracle-sized "
            "denominators, biasing every downstream estimate."
        )

    # Gold is a property of the task, not of the system that answered it, and every row carries its
    # own copy. Scoring below reads that per-row copy while `gold_from_preds` keeps only the last
    # one written, so a task whose rows disagree would be scored against different labels by
    # different systems while the oracle cross-check inspects just the survivor -- passing whenever
    # the final row happens to be the correct one. extract_job_runs.py already enforces this
    # upstream; confirm it here so the per-row reads below are provably reading one canonical label.
    gold_variants: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        gold_variants[r["task_id"]].add(r["true_label"].strip())
    conflicts = {t: v for t, v in gold_variants.items() if len(v) > 1}
    if conflicts:
        detail = ", ".join(f"{t}={sorted(v)}" for t, v in sorted(conflicts.items())[:5])
        sys.exit(
            f"{len(conflicts)} tasks carry conflicting true_label values across systems in "
            f"{preds_csv}: {detail}. Gold is a property of the task; systems would be scored "
            "against different labels for the same row."
        )

    correct: dict[str, dict[str, int]] = defaultdict(dict)
    pred: dict[str, dict[str, str]] = defaultdict(dict)
    gold_from_preds: dict[str, str] = {}
    for r in rows:
        s, t = r["agent_system"], r["task_id"]
        gold_from_preds[t] = r["true_label"]
        p_lab = r["predicted_label"].strip()
        pred[s][t] = p_lab
        ok = bool(p_lab) and p_lab == r["true_label"].strip()
        if defect_free and (r.get("has_process_defect") or "0").strip() == "1":
            ok = False
        correct[s][t] = 1 if ok else 0

    # The two files must be describing the same gold; a silent mismatch would invalidate everything.
    disagree = [t for t, g in gold_from_preds.items() if t in oracle and oracle[t]["gold"] != g]
    missing = [t for t in gold_from_preds if t not in oracle]
    return oracle, correct, pred, disagree, missing


def stratify(oracle: dict) -> dict[str, dict]:
    """Per row: the vote pattern, the majority label, and which vendor dissented."""
    out = {}
    for t, rec in oracle.items():
        votes = rec["votes"]
        info = dict(rec)
        if any(not v for v in votes.values()):
            info["stratum"] = "incomplete"
            info["majority"] = None
            info["dissenter"] = None
        else:
            c = Counter(votes.values())
            top, n_top = c.most_common(1)[0]
            if n_top == 3:
                info["stratum"] = "unanimous"
                info["majority"] = top
                info["dissenter"] = None
            elif n_top == 2:
                info["stratum"] = "split_2v1"
                info["majority"] = top
                minority_col = next(o for o, v in votes.items() if v != top)
                info["dissenter"] = next(f for f, o in ORACLE_COL.items() if o == minority_col)
            else:
                info["stratum"] = "split_3way"
                info["majority"] = None
                info["dissenter"] = None
        info["gold_is_majority"] = (
            None if info["majority"] is None else info["majority"] == rec["gold"]
        )
        out[t] = info
    return out


# --------------------------------------------------------------------------- effects
def gap(correct_s: dict[str, int], aligned: list[str], misaligned: list[str]):
    ka = sum(correct_s.get(t, 0) for t in aligned)
    km = sum(correct_s.get(t, 0) for t in misaligned)
    return ka, len(aligned), km, len(misaligned)


def did_statistic(rows: list[str], dissenter: dict[str, str], correct: dict[str, dict[str, int]]):
    """Mean difference-in-differences over the 10 vendor-represented systems.

    For system s of vendor f: gap_s = acc(s | f in the winning 2) - acc(s | f is the lone 1).
    Placebo_f = the same gap averaged over the 6 systems with no oracle in the ensemble; it
    measures how much harder the rows where f dissented happen to be, for everyone. DiD_s
    subtracts it, so what is left is the part specific to s sharing a vendor with the dissenter.
    """
    by_family: dict[str, tuple[list[str], list[str]]] = {}
    for f in FAMILIES:
        by_family[f] = (
            [t for t in rows if dissenter[t] != f],
            [t for t in rows if dissenter[t] == f],
        )

    placebo: dict[str, float] = {}
    for f in FAMILIES:
        al, mis = by_family[f]
        gaps = []
        for s, fam in FAMILY.items():
            if fam is not None:
                continue
            ka, na, km, nm = gap(correct[s], al, mis)
            if na and nm:
                gaps.append(ka / na - km / nm)
        placebo[f] = sum(gaps) / len(gaps) if gaps else float("nan")

    per_system = {}
    dids = []
    for s, fam in FAMILY.items():
        if fam is None:
            continue
        al, mis = by_family[fam]
        ka, na, km, nm = gap(correct[s], al, mis)
        if not (na and nm):
            continue
        g = ka / na - km / nm
        per_system[s] = {
            "family": fam,
            "k_aligned": ka,
            "n_aligned": na,
            "k_mis": km,
            "n_mis": nm,
            "gap": g,
            "placebo": placebo[fam],
            "did": g - placebo[fam],
        }
        dids.append(g - placebo[fam])
    mean_did = sum(dids) / len(dids) if dids else float("nan")
    mean_gap = (
        sum(v["gap"] for v in per_system.values()) / len(per_system) if per_system else float("nan")
    )
    return mean_did, mean_gap, per_system, placebo


def did_with_placebo(rows, dissenter, correct, pool_for, agg):
    """DiD recomputed with a different placebo pool / aggregator, for the robustness table.

    The headline DiD subtracts the MEAN gap of the 6 systems with no oracle in the ensemble. That is
    one defensible choice among several, and the per-family placebos are estimated on as few as 44
    rows, so the headline needs to be shown not to depend on the choice.
    """
    parts = []
    for s, fam in FAMILY.items():
        if fam is None or s not in correct:
            continue
        al = [t for t in rows if dissenter[t] != fam]
        mis = [t for t in rows if dissenter[t] == fam]
        ka, na, km, nm = gap(correct[s], al, mis)
        if not (na and nm):
            continue
        pool_gaps = []
        for q in pool_for(fam):
            qa, qna, qm, qnm = gap(correct[q], al, mis)
            if qna and qnm:
                pool_gaps.append(qa / qna - qm / qnm)
        parts.append((ka / na - km / nm) - (agg(pool_gaps) if pool_gaps else 0.0))
    return sum(parts) / len(parts) if parts else float("nan")


def permutation_p(rows, dissenter, correct, observed, n_perm, seed):
    """Null: correctness on a row does not depend on WHICH vendor dissented there. Reshuffling the
    dissenter labels across rows keeps every row's difficulty and every system's skill intact and
    breaks only that link, so the correlation between systems answering the same rows is preserved
    (they are permuted together) rather than being assumed away."""
    rng = random.Random(seed)
    vals = [dissenter[t] for t in rows]
    hits = 0
    null = []
    for _ in range(n_perm):
        rng.shuffle(vals)
        perm = dict(zip(rows, vals))
        d, _g, _ps, _pl = did_statistic(rows, perm, correct)
        null.append(d)
        if abs(d) >= abs(observed) - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1), null


# --------------------------------------------------------------------------- report
def fmt_pct(p: float) -> str:
    return "n/a" if p != p else f"{100 * p:.1f}"


def fmt_pp(p: float) -> str:
    return "n/a" if p != p else f"{100 * p:+.1f}"


def fmt_p(p: float) -> str:
    if p != p:
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ranks(vals: dict[str, float]) -> dict[str, int]:
    """Ranks 1..n by descending accuracy. Systems with exactly equal accuracy get consecutive
    ranks in the order they are listed in FAMILY, so a tie can show as a one-place rank change.
    Kept as run for the paper; the report states it under the ranking table's introduction."""
    order = sorted(vals, key=lambda s: -vals[s])
    return {s: i + 1 for i, s in enumerate(order)}


def separable_pairs(systems, correct, subset) -> tuple[int, int]:
    sig = pairs = 0
    for i in range(len(systems)):
        for j in range(i + 1, len(systems)):
            a, b = systems[i], systems[j]
            bb = sum(1 for t in subset if correct[a].get(t, 0) and not correct[b].get(t, 0))
            cc = sum(1 for t in subset if correct[b].get(t, 0) and not correct[a].get(t, 0))
            pairs += 1
            if mcnemar_exact(bb, cc) < 0.05:
                sig += 1
    return sig, pairs


def emit(out, oracle, strat, correct, pred, args):
    w = out.write
    systems = [s for s in FAMILY if s in correct]
    n_fam = sum(1 for s in systems if FAMILY[s])
    by_stratum = defaultdict(list)
    for t, info in strat.items():
        by_stratum[info["stratum"]].append(t)
    unan = sorted(by_stratum["unanimous"])
    split = sorted(by_stratum["split_2v1"])
    three = sorted(by_stratum["split_3way"])
    n_tot = len(strat)
    allrows = sorted(strat)

    w("# Label-circularity sensitivity analysis\n\n")
    w(
        f"Reference labels were seeded by a 3-oracle ensemble (`{ORACLE_MODEL['opus']}` / "
        f"`{ORACLE_MODEL['gpt']}` / `{ORACLE_MODEL['gemini']}`), and {n_fam} of the {len(systems)} "
        "leaderboard systems come from those same three vendors — two of them running the *identical* "
        "model that served as an oracle. So the leaderboard could in principle be rewarding "
        "vendor self-agreement rather than clinical capability. This quantifies how much of it does.\n\n"
    )
    # Everything the headline states is computed here, from the inputs, before it is written.
    dissent = {t: strat[t]["dissenter"] for t in split}
    mean_did, mean_gap, per_sys, placebo = did_statistic(split, dissent, correct)
    p_perm, null = permutation_p(split, dissent, correct, mean_did, args.n_perm, args.seed)
    acc, acc_u, acc_s = {}, {}, {}
    for s in systems:
        acc[s] = sum(correct[s].get(t, 0) for t in allrows) / len(allrows)
        acc_u[s] = sum(correct[s].get(t, 0) for t in unan) / len(unan)
        acc_s[s] = sum(correct[s].get(t, 0) for t in split) / len(split)
    r_all, r_u = ranks(acc), ranks(acc_u)
    xs = [acc[s] for s in systems]
    ys = [acc_u[s] for s in systems]
    zs = [acc_s[s] for s in systems]
    fam_gain = [acc_u[s] - acc[s] for s in systems if FAMILY[s]]
    neu_gain = [acc_u[s] - acc[s] for s in systems if not FAMILY[s]]
    mf, mn = sum(fam_gain) / len(fam_gain), sum(neu_gain) / len(neu_gain)

    w("**Headline.** " if not args.defect_free else "**Headline (defect-free accuracy).** ")
    w(
        f"On the {100 * len(unan) / n_tot:.1f}% of rows where the ensemble was unanimous, the label "
        "does not depend on any single vendor's vote and there is nothing to be circular about; the "
        f"leaderboard ordering on those rows alone has Spearman rho = {spearman(xs, ys):.3f} with the "
        f"ordering on all rows. On the {100 * len(split) / n_tot:.1f}% of rows where the ensemble "
        "split 2-vs-1 — the rows where one vendor's vote *is* pivotal — the vendor systems' accuracy "
        "with their own vendor in the winning pair, minus their accuracy with it dissenting, is "
        f"{fmt_pp(mean_did)} pp beyond what row difficulty alone explains (permutation p = "
        f"{fmt_p(p_perm)}).\n\n"
        f"Deleting all the contested rows moves the {len(fam_gain)} vendor systems by {fmt_pp(mf)} pp "
        f"and the {len(neu_gain)} systems with no oracle in the ensemble by {fmt_pp(mn)} pp, a "
        f"difference of {fmt_pp(mf - mn)} pp. Section 8 states what that licenses.\n\n"
        "*The tables and figures in this report are computed from the inputs. The commentary around "
        "them in sections 2–8 is fixed text written for the run reported in the paper; on any other "
        "input, check it against the tables.*\n\n"
    )
    if args.defect_free:
        w(
            "*Correctness throughout is defect-free accuracy (right verdict AND no MUST-NOT process "
            "defect), not raw verdict accuracy.*\n\n"
        )

    # ---- 1. strata
    w("## 1. How the oracle ensemble voted, and when a single vendor is pivotal\n\n")
    w(
        "| Oracle vote pattern | Rows | Share | Is any single vendor's vote pivotal? |\n|---|---:|---:|---|\n"
    )
    piv = {
        "unanimous": "No — drop any one oracle and the remaining two still agree on the same label",
        "split_2v1": "**Yes** — drop either majority oracle and the label is a 1–1 tie",
        "split_3way": "No majority to be pivotal in; resolved by adjudication",
        "incomplete": "n/a — an oracle produced no report",
    }
    names = {
        "unanimous": "Unanimous (3/3)",
        "split_2v1": "Split 2-vs-1",
        "split_3way": "Split 3 ways",
        "incomplete": "Fewer than 3 oracle verdicts",
    }
    for k in ("unanimous", "split_2v1", "split_3way", "incomplete"):
        n = len(by_stratum[k])
        w(f"| {names[k]} | {n} | {100 * n / n_tot:.1f}% | {piv[k]} |\n")
    w(f"| **All gold rows** | **{n_tot}** | 100% | |\n\n")
    w(
        f"*Cross-reference: the paper reports {PAPER_COUNTS['unanimous']} unanimous / "
        f"{PAPER_COUNTS['split_2v1']} split / {PAPER_COUNTS['split_3way']} three-way. This script "
        f"recomputes {len(unan)}/{len(split)}/{len(three)} (plus {len(by_stratum['incomplete'])} "
        "incomplete) from the consolidated oracle bundle, whose `MANIFEST.json` resolves each "
        "(row, oracle) by newest-run-wins across four relabel runs. The 2-row difference is "
        "unreconciled — most likely a pre-merge trace snapshot — and changes none of the results "
        "below. Every figure in this report is computed on the recomputed strata.*\n\n"
    )
    w(
        f"This is the partition the whole analysis rests on: **{len(unan)} rows "
        f"({100 * len(unan) / n_tot:.1f}%) carry a label that is reproducible from any 2 of the 3 "
        f"oracles**, so no vendor could have swung it. The {len(split)} split rows "
        f"({100 * len(split) / n_tot:.1f}%) are the entire surface on which circularity can act.\n\n"
    )

    # Whether gold is recoverable as a plain majority vote. Reported even though the answer is
    # unflattering: it is the premise the rest of the analysis needs, and a reader will check it.
    dep = [t for t in unan + split if not strat[t]["gold_is_majority"]]
    w("### Is the published gold just the ensemble's majority vote?\n\n")
    w(
        f"Largely yes, and the analysis does not depend on pretending otherwise. Gold departs from "
        f"the ensemble majority on {len(dep)} of the {len(unan) + len(split)} rows that have a "
        f"majority ({100 * len(dep) / max(1, len(unan) + len(split)):.1f}%), plus the {len(three)} "
        f"three-way splits where no majority exists — {len(dep) + len(three)} of {n_tot} rows "
        f"({100 * (len(dep) + len(three)) / n_tot:.1f}%) in total.\n\n"
        "Two things are worth separating here. The label pipeline did include boundary reruns, split "
        "adjudication and a clinician calibration round, and those *did* move labels — but the "
        "consolidated oracle bundle holds the post-rerun traces, so a revision that moved gold also "
        "moved the oracle verdicts being compared against it. What this table shows is therefore the "
        "narrow claim it can support: **given the final oracle traces, gold is recoverable as their "
        "majority vote almost everywhere.** Any vendor-alignment effect found below does transfer to "
        "the score; it cannot be waved off on the grounds that gold was set some other way.\n\n"
    )

    # ---- 2. accuracy + ranking by stratum
    w("## 2. The circularity-free leaderboard\n\n")
    w(
        f"The {len(unan)} unanimous rows are a leave-one-vendor-out subset by construction: every "
        "label there survives deleting any one oracle. If the published ranking were an artefact of "
        "vendor self-agreement, it would move when scored on this subset. Systems with exactly "
        "equal accuracy are ranked in listing order, so a tie can show as a one-place change.\n\n"
    )
    w(
        f"| System | Vendor in ensemble | All {n_tot} rows | Rank | Unanimous {len(unan)} | Rank | "
        f"Rank Δ | Split {len(split)} |\n"
    )
    w("|---|---|---:|---:|---:|---:|---:|---:|\n")
    for s in sorted(systems, key=lambda x: -acc[x]):
        fam = FAMILY[s]
        tag = "—" if fam is None else (f"{fam} **(same model)**" if s in SAME_MODEL else fam)
        pu, lu, uu = wilson(sum(correct[s].get(t, 0) for t in unan), len(unan))
        d = r_all[s] - r_u[s]
        w(
            f"| {s} | {tag} | {fmt_pct(acc[s])} | {r_all[s]} | {fmt_pct(pu)} [{fmt_pct(lu)}–{fmt_pct(uu)}] "
            f"| {r_u[s]} | {'0' if d == 0 else f'{d:+d}'} | {fmt_pct(acc_s[s])} |\n"
        )
    w(
        f"| **mean** | | **{fmt_pct(sum(acc.values()) / len(systems))}** | | "
        f"**{fmt_pct(sum(acc_u.values()) / len(systems))}** | | | "
        f"**{fmt_pct(sum(acc_s.values()) / len(systems))}** |\n\n"
    )
    moves = [abs(r_all[s] - r_u[s]) for s in systems]
    moved = sum(1 for m in moves if m)
    maxmove = max(moves)
    n_one = sum(1 for m in moves if m == 1)
    w(
        f"- All {n_tot} rows vs the circularity-free {len(unan)}: Spearman rho = "
        f"{spearman(xs, ys):.3f}, Kendall tau = {kendall_tau(xs, ys):.3f}. "
        f"{len(systems) - moved} of {len(systems)} systems hold their exact rank, {n_one} shift by a "
        f"single place, and the largest move is {maxmove} places\n"
    )
    w(
        f"- All {n_tot} rows vs the {len(split)} contested rows: Spearman rho = {spearman(xs, zs):.3f}, "
        f"Kendall tau = {kendall_tau(xs, zs):.3f}\n"
    )
    for label, subset in (("all rows", allrows), ("circularity-free rows only", unan)):
        sig, pairs = separable_pairs(systems, correct, subset)
        w(f"- Separable system pairs (exact McNemar, p<0.05), {label}: {sig}/{pairs}\n")
    fam_dr = sum(r_all[s] - r_u[s] for s in systems if FAMILY[s]) / len(fam_gain)
    neu_dr = sum(r_all[s] - r_u[s] for s in systems if not FAMILY[s]) / len(neu_gain)
    w(
        "### Does dropping the contested rows cost the vendors anything?\n\n"
        "This is the question the ranking table above is really answering, so it is worth stating as "
        "a single number. If the contested rows were inflating the vendor systems, deleting them "
        "would have to hurt those systems more than the ones with no oracle in the ensemble.\n\n"
    )
    dc_pre = Counter(strat[t]["dissenter"] for t in split)
    w(
        "| Group | Systems | Own vendor dissented on | Accuracy change when contested rows are "
        "dropped | Mean rank change |\n|---|---:|---:|---:|---:|\n"
    )
    for f in FAMILIES:
        g = [acc_u[s] - acc[s] for s in systems if FAMILY[s] == f]
        dr = sum(r_all[s] - r_u[s] for s in systems if FAMILY[s] == f) / len(g)
        w(
            f"| vendor = {f} | {len(g)} | {dc_pre[f]}/{len(split)} "
            f"({100 * dc_pre[f] / len(split):.0f}%) | {fmt_pp(sum(g) / len(g))} pp | {dr:+.1f} |\n"
        )
    w(
        f"| **all vendor systems** | **{len(fam_gain)}** | | **{fmt_pp(mf)} pp** | **{fam_dr:+.1f}** |\n"
    )
    w(f"| no oracle in the ensemble | {len(neu_gain)} | — | {fmt_pp(mn)} pp | {neu_dr:+.1f} |\n")
    w(
        f"| **difference (vendor − none)** | | | **{fmt_pp(mf - mn)} pp** | **{fam_dr - neu_dr:+.1f}** |\n\n"
    )
    w(
        f"Read the sign carefully. Dropping the contested rows is worth {fmt_pct(mf)} pp to the ten "
        f"vendor systems and {fmt_pct(mn)} pp to the disinterested six, so **including** them is "
        f"worth **{fmt_pp(mn - mf)} pp to the vendor systems** — a small advantage, in the "
        "circularity direction, not zero. That is the number that reaches the leaderboard, and it is "
        f"an order of magnitude below the {fmt_pp(mean_did)} pp measured *inside* the contested "
        "rows. Section 6 explains why the two differ so much.\n\n"
    )
    w(
        "The three vendors are not equally exposed, and the per-vendor rows show the mechanism "
        "working in the direction it predicts: "
        + ", ".join(
            f"{f} dissented on {100 * dc_pre[f] / len(split):.0f}% of contested rows"
            for f in sorted(FAMILIES, key=lambda x: -dc_pre[x])
        )
        + ". The vendor that dissented most often is the one whose systems *gain* most from deleting "
        "those rows, and the vendors that were usually in the majority gain least.\n\n"
    )
    w(
        f"\nEvery system loses ground on the contested rows — the mean drop is "
        f"{fmt_pp(sum(acc_s.values()) / len(systems) - sum(acc_u.values()) / len(systems))} pp — and "
        "the six systems with no oracle in the ensemble drop nearly as far as the ten with one "
        "(section 6 quantifies the ~1 pp difference). Oracle disagreement marks hard cases, for "
        "everybody.\n\n"
    )

    # ---- 3. the circularity test
    w("## 3. On the contested rows, does it help to have your vendor in the majority?\n\n")
    w(
        f"Restricted to the {len(split)} rows where the ensemble split 2-vs-1. For each system: "
        "accuracy on rows where its own vendor's oracle was in the winning pair, versus rows where "
        "its own vendor's oracle was the lone dissenter. Circularity predicts a positive gap.\n\n"
    )
    dc = Counter(dissent.values())
    w("| The lone dissenter was | Rows | Share of contested |\n|---|---:|---:|\n")
    for f in FAMILIES:
        w(
            f"| {f} (`{ORACLE_MODEL[ORACLE_COL[f]]}`) | {dc.get(f, 0)} | {100 * dc.get(f, 0) / len(split):.1f}% |\n"
        )
    w("\n")
    w(
        "| System | Vendor | Own vendor in majority | Own vendor dissented | Gap (pp) | 95% CI | "
        "Fisher p | Placebo gap (pp) | DiD (pp) |\n"
    )
    w("|---|---|---:|---:|---:|---|---:|---:|---:|\n")
    for s in sorted(per_sys, key=lambda x: -per_sys[x]["did"]):
        v = per_sys[s]
        pa, _, _ = wilson(v["k_aligned"], v["n_aligned"])
        pm, _, _ = wilson(v["k_mis"], v["n_mis"])
        d, lo, hi = newcombe_diff(v["k_aligned"], v["n_aligned"], v["k_mis"], v["n_mis"])
        pv = fisher_exact(
            v["k_aligned"], v["n_aligned"] - v["k_aligned"], v["k_mis"], v["n_mis"] - v["k_mis"]
        )
        star = " **\\***" if s in SAME_MODEL else ""
        w(
            f"| {s}{star} | {v['family']} | {fmt_pct(pa)} ({v['k_aligned']}/{v['n_aligned']}) "
            f"| {fmt_pct(pm)} ({v['k_mis']}/{v['n_mis']}) | **{fmt_pp(d)}** | [{fmt_pp(lo)}, {fmt_pp(hi)}] "
            f"| {fmt_p(pv)} | {fmt_pp(v['placebo'])} | **{fmt_pp(v['did'])}** |\n"
        )
    w(
        "\n**\\*** runs the identical model that served as an oracle, not merely the same vendor.\n\n"
    )

    # ---- 4. placebo
    w("## 4. Placebo: the same split, for systems with no oracle in the ensemble\n\n")
    w(
        "These six systems (DeepSeek / Qwen / GLM / MiniMax / Kimi) have no vote in the ensemble, so "
        "they cannot gain from circularity. Whatever gap they show is how much harder the rows are "
        "where a given vendor dissented — the baseline the gaps above have to clear.\n\n"
    )
    w("| System | " + " | ".join(f"{f} dissented" for f in FAMILIES) + " |\n")
    w("|---|" + "---:|" * len(FAMILIES) + "\n")
    for s in systems:
        if FAMILY[s] is not None:
            continue
        cells = []
        for f in FAMILIES:
            al = [t for t in split if dissent[t] != f]
            mis = [t for t in split if dissent[t] == f]
            ka, na, km, nm = gap(correct[s], al, mis)
            cells.append(fmt_pp(ka / na - km / nm) if na and nm else "n/a")
        w(f"| {s} | " + " | ".join(cells) + " |\n")
    w(
        "| **placebo mean** | "
        + " | ".join(f"**{fmt_pp(placebo[f])}**" for f in FAMILIES)
        + " |\n\n"
    )
    w(
        "The placebo is not uniform across vendors, and that matters for reading section 3: rows "
        f"where {max(FAMILIES, key=lambda f: placebo[f])} dissented are genuinely harder for "
        f"everyone, while rows where {min(FAMILIES, key=lambda f: placebo[f])} dissented are "
        "genuinely *easier*. Subtracting it is what turns a raw gap into an estimate of the "
        "vendor-specific part.\n\n"
    )

    # ---- 5. pooled effect
    w("## 5. Pooled effect, significance and power\n\n")
    mean_null = sum(null) / len(null)
    null_sd = (
        math.sqrt(sum((x - mean_null) ** 2 for x in null) / (len(null) - 1))
        if len(null) > 1
        else float("nan")
    )
    ka = sum(v["k_aligned"] for v in per_sys.values())
    na = sum(v["n_aligned"] for v in per_sys.values())
    km = sum(v["k_mis"] for v in per_sys.values())
    nm = sum(v["n_mis"] for v in per_sys.values())
    n_sys = len(per_sys)
    w(
        f"- Raw own-vendor gap, averaged over the {n_sys} vendor systems: **{fmt_pp(mean_gap)} pp**\n"
    )
    w(
        "- Placebo gap on the same rows: "
        + ", ".join(f"{f} {fmt_pp(placebo[f])} pp" for f in FAMILIES)
        + "\n"
    )
    w(f"- **Difference-in-differences — the vendor-specific effect: {fmt_pp(mean_did)} pp**\n")
    w(
        f"- Row-level permutation test, {args.n_perm:,} reshuffles of which vendor dissented "
        f"(seed {args.seed}): **p = {fmt_p(p_perm)}**, null mean {fmt_pp(mean_null)} pp, "
        f"null SD {fmt_pp(null_sd)} pp\n"
    )
    w(
        f"- Pooled cells across the {n_sys} vendor systems: {ka}/{na} correct with own vendor in the "
        f"majority ({fmt_pct(ka / na)}%) vs {km}/{nm} with own vendor dissenting ({fmt_pct(km / nm)}%)\n"
    )
    pbar = ka / na
    w(
        f"- Minimum detectable gap (alpha 0.05, power 0.80): **{fmt_pp(mde(pbar, na // n_sys, nm // n_sys))} pp "
        f"per individual system** (n≈{na // n_sys} vs {nm // n_sys}). So the per-system rows in "
        "section 3 are individually underpowered — only the pooled effect and the permutation test "
        "carry weight, and single-system nulls there should not be read as evidence of no effect.\n\n"
    )
    w(
        "The permutation test is the right one here and a 2×2 test on the pooled cells would not be: "
        f"all {len(systems)} systems answer the same {len(split)} rows, so their errors are "
        "correlated and any test treating system×row cells as independent overstates significance. "
        "Permuting which vendor dissented, across rows, holds row difficulty and system skill fixed "
        "and breaks only the vendor-to-row link.\n\n"
    )

    # Robustness. The headline subtracts a placebo estimated on as few as 44 rows, so show that the
    # sign and rough magnitude do not turn on that choice or on any single vendor.
    def _mean(v):
        return sum(v) / len(v)

    def _median(v):
        q = sorted(v)
        n = len(q)
        return q[n // 2] if n % 2 else (q[n // 2 - 1] + q[n // 2]) / 2

    neutral = [s for s in systems if FAMILY[s] is None]
    variants = [
        ("mean of the 6 systems with no oracle (headline)", lambda f: neutral, _mean),
        ("median of the same 6", lambda f: neutral, _median),
        (
            "mean of every system not of that vendor",
            lambda f: [s for s in systems if FAMILY[s] != f],
            _mean,
        ),
        ("no placebo at all (raw gap)", lambda f: [], _mean),
    ]
    w("### Robustness\n\n")
    w("| Placebo definition | DiD (pp) |\n|---|---:|\n")
    for label, pool, agg in variants:
        w(f"| {label} | {fmt_pp(did_with_placebo(split, dissent, correct, pool, agg))} |\n")
    w("\n| Vendor excluded from the average | Systems left | DiD (pp) |\n|---|---:|---:|\n")
    for drop in FAMILIES:
        vals = [v["did"] for s, v in per_sys.items() if v["family"] != drop]
        w(f"| {drop} | {len(vals)} | {fmt_pp(sum(vals) / len(vals))} |\n")
    w(
        "\nThe effect keeps its sign and rough size under every variant, so it is not an artefact of "
        "the placebo choice or of one vendor. Per-vendor, the raw gaps are "
        + ", ".join(
            f"{f} {fmt_pp(_mean([v['gap'] for v in per_sys.values() if v['family'] == f]))} pp"
            for f in FAMILIES
        )
        + " — all positive, but far from equal, and the largest belongs to the vendor whose oracle "
        f"dissented most often ({max(FAMILIES, key=lambda f: dc.get(f, 0))}, "
        f"{dc[max(FAMILIES, key=lambda f: dc.get(f, 0))]} of {len(split)} contested rows).\n\n"
    )

    same = {s: per_sys[s] for s in SAME_MODEL if s in per_sys}
    if same:
        w("### The sharpest case: the two systems running an oracle's exact model\n\n")
        w(
            "| System | Oracle it shares a model with | Own model in majority | Own model dissented | Gap (pp) | 95% CI | Fisher p |\n"
        )
        w("|---|---|---:|---:|---:|---|---:|\n")
        for s, v in same.items():
            d, lo, hi = newcombe_diff(v["k_aligned"], v["n_aligned"], v["k_mis"], v["n_mis"])
            pv = fisher_exact(
                v["k_aligned"], v["n_aligned"] - v["k_aligned"], v["k_mis"], v["n_mis"] - v["k_mis"]
            )
            w(
                f"| {s} | `{ORACLE_MODEL[SAME_MODEL[s]]}` | {v['k_aligned']}/{v['n_aligned']} "
                f"| {v['k_mis']}/{v['n_mis']} | **{fmt_pp(d)}** | [{fmt_pp(lo)}, {fmt_pp(hi)}] | {fmt_p(pv)} |\n"
            )
        w(
            "\nThese are the two rows a reviewer will look at first, and they carry the largest raw "
            "gaps in the table. That is the expected shape under *either* explanation in section 8: "
            "a model is maximally correlated with itself.\n\n"
        )

    # ---- 6. spread vs level
    w("## 6. Why a 10 pp effect moves the leaderboard by a fifth of a point\n\n")
    w(
        "This is the step most likely to be misread, so it is worth separating explicitly. Sections "
        "3–5 and section 2 measure two different things:\n\n"
        "- **Spread** compares *two sets of rows within one system*: on contested rows where my "
        "vendor won the 2-vs-1, do I score higher than on contested rows where my vendor was the "
        "lone dissenter — by more than a disinterested system does? That is the DiD.\n"
        "- **Level** compares *two sets of systems on the same rows*: do the vendor systems actually "
        "end up more accurate than the disinterested ones? That is what a leaderboard reports.\n\n"
    )
    lvl_fam = [acc_s[s] - acc_u[s] for s in systems if FAMILY[s]]
    lvl_neu = [acc_s[s] - acc_u[s] for s in systems if not FAMILY[s]]
    lf, ln = sum(lvl_fam) / len(lvl_fam), sum(lvl_neu) / len(lvl_neu)
    level = lf - ln
    diluted = level * len(split) / n_tot
    w("| Contrast | What it compares | Value |\n|---|---|---:|\n")
    w(f"| Spread (raw) | aligned vs misaligned rows, within a system | {fmt_pp(mean_gap)} pp |\n")
    w(f"| Spread (DiD) | the same, net of the placebo | **{fmt_pp(mean_did)} pp** |\n")
    w(
        f"| Level, on contested rows | vendor vs disinterested systems (drop from their own "
        f"unanimous baseline: {fmt_pp(lf)} vs {fmt_pp(ln)} pp) | {fmt_pp(level)} pp |\n"
    )
    w(
        f"| Level, whole benchmark | the same, diluted by the contested share "
        f"({len(split)}/{n_tot}) | **{fmt_pp(diluted)} pp** |\n\n"
    )
    spread_vs_level = (
        f"The spread is roughly {abs(mean_did / level):.0f}x the level effect."
        if level
        else "The level effect is exactly zero, so the spread cannot be stated as a multiple of it."
    )
    w(
        f"{spread_vs_level} A wide spread means a "
        "system is better on some rows *and worse on others*, and those average out: a vendor system "
        f"running +{100 * mean_did / 2:.1f} pp on aligned rows and −{100 * mean_did / 2:.1f} pp on "
        "misaligned rows has a 10 pp spread and almost no level advantage.\n\n"
    )
    w(
        "The averaging is near-complete because a 2-vs-1 split *always* produces one dissenter, so "
        "every vendor spends a large share of the contested rows on the losing side. Applying a "
        f"symmetric ±{100 * mean_did / 2:.1f} pp effect to the observed row counts:\n\n"
    )
    w("| Vendor | Aligned rows | Misaligned | Net on contested | Net on the whole benchmark |\n")
    w("|---|---:|---:|---:|---:|\n")
    half = mean_did / 2
    for f in FAMILIES:
        nm = dc[f]
        na = len(split) - nm
        net_c = half * (na - nm) / len(split)
        w(f"| {f} | {na} | {nm} | {fmt_pp(net_c)} pp | {fmt_pp(net_c * len(split) / n_tot)} pp |\n")
    w("\n")
    worst = max(FAMILIES, key=lambda f: dc[f])
    w(
        f"`{worst}`'s oracle dissented on {dc[worst]} of {len(split)} contested rows — nearly half — "
        "so its systems are penalised almost as often as they are rewarded and net close to nothing. "
        "The other two were usually in the majority and net more.\n\n"
    )
    w(
        "**Two caveats, because this is the reassuring-sounding part.** The dilution is structural: "
        f"the contested rows are {100 * len(split) / n_tot:.1f}% of the benchmark and that is a hard "
        "ceiling on any effect. The near-cancellation is *not* structural — it depends on the "
        "observed dissent rates. Had a vendor been in the majority on, say, 90% of contested rows, "
        "the same spread would have been worth roughly 2 pp rather than a fifth of a point. And "
        f"{fmt_pp(diluted)} pp is not nothing: it is comparable to several adjacent gaps in the "
        "middle of the ranking. It cannot move the top or the bottom, but it is not negligible for "
        f"mid-table neighbours — bearing in mind that only {separable_pairs(systems, correct, allrows)[0]} "
        f"of {separable_pairs(systems, correct, allrows)[1]} system pairs are statistically separable "
        "at all.\n\n"
    )

    # ---- 7. mechanism
    w("## 7. Mechanism: which oracle does each system agree with?\n\n")
    w(
        f"Agreement rate between each system's verdict and each oracle's verdict on the {len(split)} "
        "contested rows, **ignoring gold entirely**. This states the mechanism behind section 3 "
        "directly, and because it never touches the labels it cannot be an artefact of them. Bold "
        "marks each system's own vendor.\n\n"
    )

    ocols = ("opus", "gpt", "gemini")

    def agree_rate(s_name: str, o: str) -> float:
        n = ok = 0
        for t in split:
            v = strat[t]["votes"][o]
            p_lab = pred[s_name].get(t, "")
            # Labels are 4-class, so agreement is label identity. It cannot be inferred from
            # correctness: two systems can both be wrong while naming different labels.
            if not v or not p_lab:
                continue
            n += 1
            if p_lab == v:
                ok += 1
        return ok / n if n else float("nan")

    rates = {s: {o: agree_rate(s, o) for o in ocols} for s in systems}
    neutral_sys = [s for s in systems if FAMILY[s] is None]
    # Oracles are not equally agreeable -- one of them is the outlier that dissents most -- so a raw
    # "own minus other" contrast rewards belonging to an agreeable vendor. Baseline each oracle
    # column on the systems that have no stake in it, then measure own-vendor excess against that.
    base = {o: sum(rates[s][o] for s in neutral_sys) / len(neutral_sys) for o in ocols}

    w(
        "| System | Vendor | "
        + " | ".join(f"vs `{ORACLE_MODEL[o]}`" for o in ocols)
        + " | own-vendor excess (pp) |\n"
    )
    w("|---|---|" + "---:|" * (len(ocols) + 1) + "\n")
    edges = []
    for s in systems:
        fam = FAMILY[s]
        cells = []
        for o in ocols:
            v = fmt_pct(rates[s][o])
            cells.append(f"**{v}**" if fam and ORACLE_COL[fam] == o else v)
        if fam:
            excess = {o: rates[s][o] - base[o] for o in ocols}
            own = ORACLE_COL[fam]
            others = [excess[o] for o in ocols if o != own]
            edge = excess[own] - sum(others) / len(others)
            edges.append(edge)
            edge_s = f"**{fmt_pp(edge)}**"
        else:
            edge_s = "—"
        w(f"| {s} | {fam or '—'} | " + " | ".join(cells) + f" | {edge_s} |\n")
    w(
        "| *baseline (mean of the 6 with no oracle)* | — | "
        + " | ".join(f"*{fmt_pct(base[o])}*" for o in ocols)
        + " | |\n\n"
    )
    mean_edge = sum(edges) / len(edges)
    w(
        "The last column is the excess agreement with a system's own vendor oracle, after "
        "subtracting how agreeable each oracle is to the six systems with no stake in it. That "
        "correction matters: the baseline row shows the oracles are far from equally agreeable "
        f"({fmt_pct(min(base.values()))}% to {fmt_pct(max(base.values()))}%), so an uncorrected "
        "contrast would just reward belonging to the agreeable vendor.\n\n"
    )
    w(
        f"Mean own-vendor excess over the {len(edges)} vendor systems: **{fmt_pp(mean_edge)} pp**, "
        f"and it is positive for {sum(1 for e in edges if e > 0)} of {len(edges)}. Systems really do "
        "track their own vendor's oracle more closely than a disinterested system does. Note "
        "carefully what this is: *models agreeing with models*, established without reference to "
        "gold. It is the mechanism that makes section 3 possible, not by itself evidence that the "
        "labels are wrong.\n\n"
    )

    # ---- 8. what this licenses
    w("## 8. What this does and does not establish\n\n")
    w(
        f"**Established.** Vendor alignment predicts score on the contested rows: {fmt_pp(mean_did)} pp "
        f"(permutation p = {fmt_p(p_perm)}) beyond what row difficulty explains, and systems track "
        f"their own vendor's oracle {fmt_pp(mean_edge)} pp more closely than a disinterested system "
        "does (section 7, measured without using gold at all). Because gold is recoverable as the ensemble's majority vote on almost "
        "every row (section 1), that alignment does convert into score. This is not a null result "
        "and the paper should not present it as one.\n\n"
    )
    w("**Two explanations fit the same numbers, and this design cannot separate them:**\n\n")
    w(
        "1. *Label bias (circularity proper).* Gold is pulled toward the vendor's idiosyncratic "
        "reading, so a same-vendor system is rewarded for sharing that idiosyncrasy. This is the "
        "critique as usually stated.\n"
        "2. *Vendor error correlation (capability).* Same-vendor models share training data and "
        "inductive biases, so they fail on the same cases. An oracle dissents on the cases its "
        "vendor's models find hard; same-vendor systems then also get those cases wrong — and they "
        "would still get them wrong against flawless physician labels. Under this reading the gap "
        "measures real correlated weakness, not a rigged reference.\n\n"
    )
    w(
        "The placebo removes generic difficulty but not vendor-specific difficulty, which is exactly "
        "what explanation 2 predicts. Note that on the rows where a system's own vendor dissented, "
        "gold was set by the *other two* vendors — so the low score there is, if anything, the "
        "opposite of self-favouring.\n\n"
    )
    w(
        "**What would separate them:** re-scoring the contested rows against labels produced "
        "independently of all three vendors — the clinician-adjudicated subset is the natural "
        "instrument. If the vendor-alignment gap survives against physician labels, it is capability "
        "(explanation 2). If it collapses, it is label bias (explanation 1). That comparison is not "
        "run here because independent verdicts for these rows were not available to this script.\n\n"
    )
    w("**What can be claimed now, and is the useful claim:**\n\n")
    w(
        f"- The effect cannot reach the {100 * len(unan) / n_tot:.0f}% of rows whose label survives "
        "dropping any one vendor.\n"
        f"- It does not inflate any vendor's headline accuracy: dropping the contested rows entirely "
        f"is worth {fmt_pp(mf)} pp to the ten vendor systems and {fmt_pp(mn)} pp to the six "
        f"disinterested ones, so including them is worth **{fmt_pp(mn - mf)} pp to the vendor "
        "systems** — a small advantage in the circularity direction, not zero. Because a vendor is "
        "the lone dissenter on a large share of the contested rows, the effect largely redistributes "
        "rather than accumulates (section 6).\n"
        f"- Scored on only those rows the ordering is stable, not identical: Spearman "
        f"{spearman(xs, ys):.3f}, {len(systems) - moved} of {len(systems)} systems hold their rank, "
        f"{n_one} shift by one place and the largest move is {maxmove}, every "
        "shift between systems whose confidence intervals overlap. **The published ranking is not "
        "an artefact of who wrote the labels**, whichever explanation above is correct — and that, "
        "not the absence of an effect, is the defensible claim.\n"
        "- The honest framing is a bounded, disclosed effect on a quarter of the rows with a stated "
        "identification limit, which is stronger than a null nobody believes.\n\n"
    )
    return {
        "mean_did": mean_did,
        "mean_gap": mean_gap,
        "p_perm": p_perm,
        "spearman_unan": spearman(xs, ys),
        "own_edge": mean_edge,
        "n_unanimous": len(unan),
        "n_split": len(split),
        "net_family_advantage": mf - mn,
        "per_sys": per_sys,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--oracle-labels", required=True, help="per-row oracle verdicts CSV")
    ap.add_argument("--preds", required=True, help="full750 per-(system,task) predictions CSV")
    ap.add_argument("--md", help="write the markdown report here (default: stdout)")
    ap.add_argument("--rows-csv", help="also dump the per-row strata table here")
    ap.add_argument(
        "--defect-free",
        action="store_true",
        help="score defect-free accuracy instead of raw verdict accuracy",
    )
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    oracle, correct, pred, disagree, missing = load(
        args.oracle_labels, args.preds, args.defect_free
    )
    if disagree or missing:
        print(
            f"gold mismatch between the two inputs: {len(disagree)} rows disagree, "
            f"{len(missing)} prediction rows absent from the oracle table",
            file=sys.stderr,
        )
        for t in (disagree + missing)[:10]:
            print("  ", t, file=sys.stderr)
        return 2
    strat = stratify(oracle)

    if args.rows_csv:
        with open(args.rows_csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(
                [
                    "task_id",
                    "case",
                    "gold",
                    "opus",
                    "gpt",
                    "gemini",
                    "stratum",
                    "majority",
                    "dissenting_family",
                    "gold_is_majority",
                ]
            )
            for t in sorted(strat):
                i = strat[t]
                wr.writerow(
                    [
                        t,
                        i["case"],
                        i["gold"],
                        i["votes"]["opus"],
                        i["votes"]["gpt"],
                        i["votes"]["gemini"],
                        i["stratum"],
                        i["majority"] or "",
                        i["dissenter"] or "",
                        "" if i["gold_is_majority"] is None else int(i["gold_is_majority"]),
                    ]
                )

    if args.md:
        with open(args.md, "w") as f:
            res = emit(f, oracle, strat, correct, pred, args)
        print(f"wrote {args.md}")
    else:
        res = emit(sys.stdout, oracle, strat, correct, pred, args)
    print(
        f"n_unanimous={res['n_unanimous']} n_split={res['n_split']} "
        f"raw_gap={100 * res['mean_gap']:+.2f}pp DiD={100 * res['mean_did']:+.2f}pp "
        f"perm_p={res['p_perm']:.4f} own_agreement_edge={100 * res['own_edge']:+.2f}pp "
        f"spearman_unanimous={res['spearman_unan']:.3f} "
        f"net_family_advantage={100 * res['net_family_advantage']:+.2f}pp",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

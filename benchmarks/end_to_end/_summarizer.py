"""Summarize the concordance, proportionality and decision regret of the proxy score (and its parts and baselines) against the real costs of
compiled circuits on circuit pairs, per (config, compiler, decoder).

Real costs of a compiled circuit (two axes, both lower is better):
- robustness: failure probability from the monte carlo simulation of the compiled noisy circuit with the decoder
- efficiency: compiled schedule length (compiler timesteps)

Combinations of both axes:
- combined (alpha): robustness * efficiency^alpha, sensitivity over alpha
- pareto: only pairs in which one circuit is at least as good on both axes and better on one (order independent of alpha)

Concordance C: right order of the costs
Proportionality P: larger predictor gap = larger cost difference

Paired by comparable task or matched workload
"""

import csv
import warnings
from typing import Any
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from src.evaluation.evaluator import ALPHA

# combined real costs robustness * efficiency^alpha
ALPHAS = [0.5, 1, 2]
# targets in plot order, grouped by axis
TARGETS = {
    "robustness": "robustness axis",
    **{f"combined_{a}": f"combined, alpha = {a}" for a in ALPHAS},
    "pareto": "pareto-dominated pairs",
    "efficiency": "efficiency axis",
}

# predictors: whether lower (1) or higher (-1) values predict a better circuit
PREDICTORS = {
    "Proxy": {
        "score": 1,
        "robustness_cost": 1,
        "structure_cost": 1,
    },
    "Baselines": {
        "N_2q": 1,
        "critical_path_depth": 1,
        "num_qubits": 1,
    },
}
# proxy score robustness_cost + alpha * structure_cost (= log10(p * t^alpha)) with the alphas of the combined real costs (two-axis comparison)
SCORE_ALPHAS = {f"score_{a}": 1 for a in ALPHAS}


def summarize(results_dir: Path) -> None:
    """Per config / compiler / decoder and per platform / compiler / decoder (configs with equal weight): C, P, decisiveness and regret of every
    predictor on every target, read from the raw results."""
    warnings.simplefilter("ignore", RuntimeWarning)  # empty bootstrap replicates are expected
    setups: defaultdict[tuple, dict] = defaultdict(
        dict
    )  # setup (platform, hardware config, compiler, decoder) -> circuit -> {group, family, predictors, real costs}
    for file in sorted((results_dir / "raw").glob("*/*/*.csv")):
        with file.open(newline="") as f:
            rows = list(csv.DictReader(f))
        meta = rows[0]
        values: dict[tuple[str, str], Any] = {(row["source"], row["metric"]): None if row["value"] == "" else float(row["value"]) for row in rows}
        def mc(metric: str) -> Any:
            return values.get(("mc", metric))


        # real costs (skip circuits without a defined failure probability, e.g. StatePrep without accepted shots)
        if mc("logical_error_rate") is None:
            continue
        ler, ler_lo, ler_hi = (
            mc("logical_error_rate"),
            mc("logical_error_rate_ci_lower"),
            mc("logical_error_rate_ci_upper"),
        )
        if meta["gadget"] == "Syndrome":
            ser, ser_lo, ser_hi = (
                mc("syndrome_error_rate"),
                mc("syndrome_error_rate_ci_lower"),
                mc("syndrome_error_rate_ci_upper"),
            )
            p, p_lo, p_hi = 1 - (1 - ler) * (1 - ser), 1 - (1 - ler_lo) * (1 - ser_lo), 1 - (1 - ler_hi) * (1 - ser_hi)
        else:
            p, p_lo, p_hi = ler, ler_lo, ler_hi
        acceptance = 1 - mc("rejection_rate") if meta["gadget"] == "StatePrep" else 1
        t = values[("compiled", "schedule_length")] / acceptance

        circuit: dict[str, Any] = {
            "group": meta["group"],
            "family": meta["group"].split("/")[0],
            "num_qubits": int(meta["num_qubits"]),
            "N_2q": int(meta["N_2q"]),
            **{
                name: values.get(("abstract", name))
                for hypotheses in PREDICTORS.values()
                for name in hypotheses
                if name not in ("N_2q", "num_qubits")
            },  # from the metadata
            "robustness": p,
            "robustness_lo": p_lo,
            "robustness_hi": p_hi,
            "efficiency": t,
            "efficiency_lo": t,
            "efficiency_hi": t,
        }
        if (
            circuit["robustness_cost"] is not None and circuit["structure_cost"] is not None
        ):  # score with the current ALPHA (no rerun needed after changing it)
            circuit["score"] = circuit["robustness_cost"] + ALPHA * circuit["structure_cost"]
        for a in ALPHAS:
            has_costs = circuit["robustness_cost"] is not None and circuit["structure_cost"] is not None
            circuit[f"score_{a}"] = circuit["robustness_cost"] + a * circuit["structure_cost"] if has_costs else None
            circuit.update(
                {f"combined_{a}": p * t**a, f"combined_{a}_lo": p_lo * t**a, f"combined_{a}_hi": p_hi * t**a}
            )
        setups[(meta["platform"], meta["config"], meta["compiler"], meta["decoder"])][meta["circuit"]] = circuit

    families = sorted({c["family"] for circuits in setups.values() for c in circuits.values()})
    rng = np.random.default_rng(0)
    multiplicity = dict(
        zip(families, rng.multinomial(len(families), np.full(len(families), 1 / len(families)), size=1000).T)
    )

    summary = []
    for (platform, config, compiler, decoder), circuits in sorted(setups.items()):
        for predictors in [*PREDICTORS.values(), SCORE_ALPHAS]:
            for predictor, direction in predictors.items():
                for target in TARGETS:
                    base = {
                        "scope": "config",
                        "platform": platform,
                        "config": config,
                        "compiler": compiler,
                        "decoder": decoder,
                        "predictor": predictor,
                        "direction": direction,
                        "target": target,
                    }
                    for design in ("comparable_task", "matched_workload"):
                        summary.append(
                            {
                                **base,
                                "design": design,
                                **concordance(circuits, predictor, direction, target, design, multiplicity),
                            }
                        )
        print(
            f"[{platform}] Analyzed {config} / {compiler} / {decoder}: {len(circuits)} compiled and simulated circuits"
        )

    # platform / compiler / decoder summaries: configs with equal weight (mean of their estimates and of their bootstrap replicates)
    grouped = defaultdict(list)
    for row in summary:
        grouped[
            (row["platform"], row["compiler"], row["decoder"], row["predictor"], row["target"], row["design"])
        ].append(row)
    for rows in grouped.values():
        defined = [
            r for r in rows if r["status"] in ("defined", "ties")
        ]  # configs on which the predictor ties on all pairs count with C = 0.5
        platform_row = {
            k: rows[0].get(k) for k in ("platform", "compiler", "decoder", "predictor", "direction", "target", "design")
        }
        if not any(r["status"] == "defined" for r in defined):
            summary.append({**platform_row, "scope": "platform", "config": "ALL", "status": rows[0]["status"]})
            continue
        replicates = {k: np.nanmean([r[f"_{k}"] for r in defined if f"_{k}" in r], axis=0) for k in ("C", "P")}
        n_families = max(r["n_families"] for r in defined)
        summary.append(
            {
                **platform_row,
                "scope": "platform",
                "config": "ALL",
                "status": "defined",
                **{
                    k: np.nanmean([r.get(k, np.nan) for r in defined])
                    for k in (
                        "C",
                        "P",
                        "decisiveness",
                        "target_tie_share",
                        "regret_rel",
                        "regret_rel_N_2q",
                        "regret_rel_random",
                    )
                },
                **{f"{k}_lo": np.nanpercentile(v, 2.5) for k, v in replicates.items()},
                **{f"{k}_hi": np.nanpercentile(v, 97.5) for k, v in replicates.items()},
                "n_pairs": sum(r["n_pairs"] for r in defined),
                "n_families": n_families,
                "sparse": n_families < 3,
                "n_configs": len(defined),
            }
        )
    for row in summary:
        row.pop("_C", None)
        row.pop("_P", None)
    with (results_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in summary for k in row)))
        writer.writeheader()
        writer.writerows(summary)


def concordance(circuits: dict, predictor: str, direction: int, target: str, design: str, multiplicity: dict) -> dict:
    """Concordance C, proportionality P (both with family-bootstrap CI), decisiveness and relative regret of one predictor on one pair set."""
    cost = (
        "combined_1" if target == "pareto" else target
    )  # pareto: order by dominance, magnitudes (P, regret) by the combined cost
    names = [n for n, c in circuits.items() if c[predictor] is not None]
    group = np.array([circuits[n]["group"] for n in names])
    family = np.array([circuits[n]["family"] for n in names])
    s = direction * np.array([circuits[n][predictor] for n in names], dtype=float)  # oriented: larger predicts worse
    y, y_lo, y_hi = (
        np.array([circuits[n][f"{cost}{suffix}"] for n in names], dtype=float) for suffix in ("", "_lo", "_hi")
    )
    left, right = np.triu_indices(len(names), 1)
    if design == "comparable_task":
        keep = group[left] == group[right]
    else:
        q, n2q = np.array([circuits[n]["num_qubits"] for n in names]), np.array([circuits[n]["N_2q"] for n in names])
        keep = (q[left] == q[right]) & (
            np.maximum(n2q[left], n2q[right]) <= 1.25 * np.minimum(n2q[left], n2q[right])
        )  # equal qubits, 2q gates within 1.25x

    # actual order: +1 left is worse, -1 right is worse, 0 tied (CIs overlap)
    actual = np.where(y_lo[left] > y_hi[right], 1, np.where(y_lo[right] > y_hi[left], -1, 0))
    if target == "pareto":  # at least as good on both axes (robustness within CI), better on at least one
        r_lo, r_hi = (np.array([circuits[n][f"robustness{suffix}"] for n in names]) for suffix in ("_lo", "_hi"))
        t = np.array([circuits[n]["efficiency"] for n in names])
        robust = np.where(r_lo[left] > r_hi[right], 1, np.where(r_lo[right] > r_hi[left], -1, 0))
        timing = np.sign(t[left] - t[right]).astype(int)
        actual = np.where(
            (robust >= 0) & (timing >= 0) & (robust + timing > 0),
            1,
            np.where((robust <= 0) & (timing <= 0) & (robust + timing < 0), -1, 0),
        )
        keep &= actual != 0
    left, right, actual = left[keep], right[keep], actual[keep]
    if len(left) == 0:
        return {"status": "no pairs"}

    # weights: comparable task 1 / (groups * pairs in group); matched workload a_i + a_j with a_i = 1 / (families * circuits in family * partners)
    if design == "comparable_task":
        _, inverse, counts = np.unique(group[left], return_inverse=True, return_counts=True)
        w = 1 / (len(counts) * counts[inverse])
    else:
        partners = np.bincount(np.concatenate([left, right]), minlength=len(names))
        anchored = partners > 0
        per_family = {f: np.sum(anchored & (family == f)) for f in set(family[anchored])}
        a = np.array([1 / (len(per_family) * per_family[f] * k) if k else 0 for f, k in zip(family, partners)])
        w = a[left] + a[right]
    # bootstrap: a pair counts once per copy of its family (same family) or per combination of copies (different families)
    m_i, m_j = np.array([multiplicity[f] for f in family[left]]).T, np.array([multiplicity[f] for f in family[right]]).T
    W = np.vstack([w, w * np.where(family[left] == family[right], m_i, m_i * m_j)])

    untied = ~np.isclose(s[left], s[right])
    predicted = np.where(s[left] > s[right], 1, -1)  # +1 predicts left is worse
    y_worse, y_better = np.where(s[left] > s[right], y[left], y[right]), np.where(s[left] > s[right], y[right], y[left])
    target_tied = actual == 0
    score = np.where(untied, np.where(target_tied, 0.5, predicted == actual), 0.5)  # predictor ties: random guess
    C = (W @ score) / W.sum(axis=1)
    families_untied = len(set(family[left[untied]]) | set(family[right[untied]]))
    # relative regret of choosing the circuit with the smaller (oriented) predictor (expected cost of a random choice on ties)
    low, high = np.minimum(y[left], y[right]), np.maximum(y[left], y[right])
    regret = lambda p: np.divide(
        np.where(
            np.isclose(p[left], p[right]), (y[left] + y[right]) / 2, np.where(p[left] < p[right], y[left], y[right])
        )
        - low,
        high,
        out=np.zeros(len(left)),
        where=high > 0,
    )
    row = {
        "status": "defined" if untied.any() else "ties",
        "C": C[0],
        "C_lo": np.nanpercentile(C[1:], 2.5),
        "C_hi": np.nanpercentile(C[1:], 97.5),
        "decisiveness": w @ untied / w.sum(),
        "target_tie_share": w @ (untied & target_tied) / (w @ untied) if untied.any() else np.nan,
        "regret_rel": np.average(regret(s), weights=w),
        "regret_rel_N_2q": np.average(regret(np.array([circuits[n]["N_2q"] for n in names], dtype=float)), weights=w),
        "regret_rel_random": np.average(
            np.divide((high - low) / 2, high, out=np.zeros(len(left)), where=high > 0), weights=w
        ),
        "n_circuits": len(set(left) | set(right)),
        "n_pairs": len(left),
        "n_untied_pairs": int(untied.sum()),
        "n_families": families_untied,
        "sparse": families_untied < 3,
        "_C": C[1:],
    }
    if not untied.any():
        return row

    # proportionality P: weighted Spearman correlation between the predictor gap (percentile distance of the two circuits) and the signed
    # relative cost difference d_y of the untied pairs (same weights and bootstrap replicates as C)
    percentile = rankdata(s) / len(s)
    g = rankdata(np.abs(percentile[left] - percentile[right])[untied])
    d = rankdata(
        np.divide(y_worse - y_better, y_worse + y_better, out=np.zeros(len(left)), where=y_worse + y_better > 0)[untied]
    )
    V = W[:, untied] / W[:, untied].sum(axis=1, keepdims=True)
    covariance = V @ (g * d) - (V @ g) * (V @ d)
    P = covariance / np.sqrt((V @ g**2 - (V @ g) ** 2) * (V @ d**2 - (V @ d) ** 2))
    row.update({"P": P[0], "P_lo": np.nanpercentile(P[1:], 2.5), "P_hi": np.nanpercentile(P[1:], 97.5), "_P": P[1:]})
    return row

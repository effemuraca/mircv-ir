def evaluate_run_with_ir_measures(qrels_path: str, run_path: str, k: int = 10):
    """Compute effectiveness metrics for a run using ir_measures.

    Requires a qrels file in TREC format and ir_measures installed.
    Returns a one-row DataFrame indexed by Run name.
    """
    if ir_measures is None:
        raise RuntimeError(
            "ir_measures not available. Install it with: pip install ir_measures"
        )

    qrels_path = Path(qrels_path)
    run_path = Path(run_path)
    if not qrels_path.exists():
        raise FileNotFoundError(f"Qrels not found: {qrels_path}")
    if not run_path.exists():
        raise FileNotFoundError(f"Run not found: {run_path}")

    qrels = ir_measures.read_trec_qrels(str(qrels_path))
    run = ir_measures.read_trec_run(str(run_path))

    metrics = [AP @ 1000, nDCG @ 10, P @ k, R @ k, RR @ 10, BPref()]
    agg = ir_measures.calc_aggregate(metrics, qrels, run)
    df = pd.DataFrame([agg])
    df.columns = df.columns.map(str)
    df = df.rename(columns={"AP@1000": "MAP"})

    # Per-query P/R for a true mean F1@k; fallback to aggregate P/R if iter_calc returns nothing
    perq_pr: Dict[str, Dict[str, float]] = {}
    for m in ir_measures.iter_calc([P @ k, R @ k], qrels, run):
        perq_pr.setdefault(m.query_id, {})[str(m.measure)] = m.value

    f1_vals = []
    p_key = str(P @ k)
    r_key = str(R @ k)
    for vals in perq_pr.values():
        p_val = vals.get(p_key, 0.0)
        r_val = vals.get(r_key, 0.0)
        f1_vals.append(
            0.0 if (p_val + r_val) == 0 else 2 * p_val * r_val / (p_val + r_val)
        )

    if f1_vals:
        f1_mean = float(np.mean(f1_vals))
    else:
        p_val = float(agg.get(P @ k, 0.0))
        r_val = float(agg.get(R @ k, 0.0))
        f1_mean = 0.0 if (p_val + r_val) == 0 else 2 * p_val * r_val / (p_val + r_val)

    df[f"F1@{k}"] = f1_mean

    run_name = run_path.stem
    df["Run"] = run_name
    return df.set_index("Run")


def evaluate_runs_batch(qrels_path: str, run_files: Dict[str, str], k: int = 10):
    """Evaluate multiple runs and also return per-query AP scores for significance testing."""
    if ir_measures is None:
        raise RuntimeError(
            "ir_measures not available. Install it with: pip install ir_measures"
        )

    qrels = ir_measures.read_trec_qrels(str(qrels_path))
    all_qids = set(qrels.qrels.keys()) if hasattr(qrels, "qrels") else set()
    rows = []
    per_query_ap = {}
    for run_name, run_path in run_files.items():
        run = ir_measures.read_trec_run(str(run_path))
        # aggregate table row
        rows.append(evaluate_run_with_ir_measures(qrels_path, run_path, k=k))
        # per-query AP@1000 for significance, ensuring every qid has a score (0 when missing)
        scores = {
            m.query_id: m.value for m in ir_measures.iter_calc([AP @ 1000], qrels, run)
        }
        for qid in all_qids:
            scores.setdefault(str(qid), 0.0)
        per_query_ap[run_name] = scores
    table = pd.concat(rows) if rows else pd.DataFrame()
    return table, per_query_ap


def paired_ttest_per_query_scores(
    scores_a: Dict[str, float], scores_b: Dict[str, float]
):
    """Paired t-test on aligned per-query scores (e.g., AP values)."""
    if ttest_rel is None:
        raise RuntimeError("scipy not available. Install it with: pip install scipy")

    # Align on the union of query ids and fill missing with 0 to avoid dropping topics
    all_qids = sorted(set(scores_a.keys()) | set(scores_b.keys()))
    a_vals = [scores_a.get(q, 0.0) for q in all_qids]
    b_vals = [scores_b.get(q, 0.0) for q in all_qids]
    if len(all_qids) == 0:
        return {"n": 0, "t": float("nan"), "p": float("nan")}

    diffs = np.array(a_vals) - np.array(b_vals)
    if np.allclose(diffs, 0.0):
        return {"n": len(all_qids), "t": 0.0, "p": 1.0}

    t_stat, p_val = ttest_rel(a_vals, b_vals)
    return {"n": len(all_qids), "t": float(t_stat), "p": float(p_val)}


def significance_table(per_query_ap: Dict[str, Dict[str, float]], baseline: str):
    """Build a p-value table comparing each run vs baseline using AP@1000 per query."""
    rows = []
    if baseline not in per_query_ap:
        raise KeyError(f"Baseline '{baseline}' not found in per_query_ap")
    for run_name, scores in per_query_ap.items():
        if run_name == baseline:
            continue
        res = paired_ttest_per_query_scores(scores, per_query_ap[baseline])
        rows.append(
            {
                "Comparison": f"{run_name} vs {baseline}",
                "n": res["n"],
                "t": res["t"],
                "p-value": res["p"],
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("Comparison")


def plot_precision_recall_curve(
    qrels_path: str,
    run_path: str,
    run_name: str = "Run",
    k_max: int = 100,
    figsize=(7, 5),
):
    """Plot an aggregate Precision–Recall curve using P@k and R@k for k=1..k_max."""
    if ir_measures is None:
        raise RuntimeError(
            "ir_measures not available. Install it with: pip install ir_measures"
        )
    if plt is None:
        raise RuntimeError(
            "matplotlib not available. Install it with: pip install matplotlib"
        )

    qrels = ir_measures.read_trec_qrels(str(qrels_path))
    run = ir_measures.read_trec_run(str(run_path))
    ks = list(range(1, int(k_max) + 1))
    metrics = [P @ k for k in ks] + [R @ k for k in ks]
    agg = ir_measures.calc_aggregate(metrics, qrels, run)
    df = pd.DataFrame([agg])
    df.columns = df.columns.map(str)
    p_vals = [df.get(f"P@{k}", pd.Series([0.0])).iloc[0] for k in ks]
    r_vals = [df.get(f"R@{k}", pd.Series([0.0])).iloc[0] for k in ks]

    plt.figure(figsize=figsize)
    plt.plot(r_vals, p_vals, marker="o", linestyle="-")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall curve ({run_name})")
    plt.grid(True)
    plt.show()

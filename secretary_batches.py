"""
ERSP Meeting 4: run secretary algorithms on batches of (predicted, actual) values from real data.

Two experiments, each written to its own Excel result sheet:

  1. LLM requests (Azure LLM Inference Trace 2024, one week of real production requests)
     - Batch = one hour of requests. In each hour we assign ONE premium GPU slot.
     - Actual value    = tokens the request really generated (known only after it runs).
     - Predicted value = LightGBM prediction of generated tokens from prompt length and time,
                         trained on the first 2 days, tested on the remaining 5.
     - Arrival times   = real arrival times within the hour, scaled to [0, 1].

  2. Prediction markets (real Manifold markets, popularity framing)
     - Raw outcomes are 0/1 and resolve weeks later, so they cannot be the secretary "value".
       Instead the value is how popular a new market becomes (0 to 100 score built from volume,
       unique traders and liquidity). Use case: a platform or market maker picks ONE new market
       per batch to feature / provide liquidity to.
     - Actual value    = realized popularity score.
     - Predicted value = model prediction made from the question text at creation time.
     - Data source     = github.com/cherry8177/manifold_prediction (third-party research repo;
                         predictions are theirs, made on a later-period test set).
     - Batch = 100 markets from the same creation quarter, in random arrival order
               (exact creation times are not in the public file).

Algorithms run on every batch:
  - Dynkin (classical): ignore arrivals before t = 1/e, then hire the first that beats all seen.
  - Prophet: threshold = median of the batch maximum in earlier "history" batches; hire first >= it.
  - Blind trust: hire the candidate with the highest prediction.
  - Musco et al. Algorithm 1 (Karisani, Daneshvaramoli, Beyhaghi, Hajiesmaili, Musco, ITCS 2026),
    random-order parameters theta=0.63, tau=0.33, gamma=0.34, delta=0.66. Its coin flips are
    handled exactly (expected value), so results are deterministic.

Run:  python secretary_batches.py      (needs pandas, numpy, lightgbm, openpyxl)
"""
import io, os, zipfile, urllib.request
import numpy as np
import pandas as pd

DATA_DIR = "data"
AZURE_URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/"
             "dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv")
MANIFOLD_ZIP = "https://codeload.github.com/cherry8177/manifold_prediction/zip/refs/heads/main"
MANIFOLD_FILE = "manifold_prediction-main/artifacts/manifold-popularity-regression/test_predictions.csv"

LLM_SAMPLE_FRAC = 0.01      # keep 1% of the 27M requests while reading (memory)
LLM_PER_HOUR = 500          # requests per hourly batch
LLM_TRAIN_DAYS = 2          # first days used to train the predictor and set the prophet threshold
PM_BATCH_SIZE = 100
PM_HISTORY_COHORTS = ["2025-Q2", "2025-Q3"]   # prophet threshold from these; test on later ones

THETA, TAU, GAMMA, DELTA = 0.63, 0.33, 0.34, 0.66
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- data
def download(url, path):
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(path):
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    return path


def load_llm():
    path = download(AZURE_URL, os.path.join(DATA_DIR, "azure_conv_1week.csv"))
    parts = []
    for chunk in pd.read_csv(path, chunksize=2_000_000):
        chunk.columns = [c.strip() for c in chunk.columns]
        parts.append(chunk.sample(frac=LLM_SAMPLE_FRAC, random_state=int(rng.integers(1e9))))
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = pd.to_datetime(df["TIMESTAMP"], utc=True, format="mixed")
    df = df.sort_values("ts").reset_index(drop=True)
    df["hour"] = df.ts.dt.floor("h")
    start = df.ts.min().floor("D")
    df["is_train"] = df.ts < start + pd.Timedelta(days=LLM_TRAIN_DAYS)

    import lightgbm as lgb
    X = pd.DataFrame({"log_context": np.log1p(df.ContextTokens),
                      "hour_of_day": df.ts.dt.hour, "day_of_week": df.ts.dt.dayofweek})
    y = np.log1p(df.GeneratedTokens)
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)
    model.fit(X[df.is_train], y[df.is_train])
    df["predicted"] = np.expm1(model.predict(X)).clip(min=1)
    df["actual"] = df.GeneratedTokens.astype(float)

    # one batch per hour, LLM_PER_HOUR requests sampled within the hour, kept in time order
    out = []
    for h, g in df.groupby("hour"):
        if len(g) < LLM_PER_HOUR:
            continue
        g = g.sample(LLM_PER_HOUR, random_state=int(rng.integers(1e9))).sort_values("ts")
        g = g.assign(batch=h.strftime("%Y-%m-%d %H:00"),
                     t=(g.ts - h).dt.total_seconds() / 3600.0)
        out.append(g)
    b = pd.concat(out)
    b["item"] = "ctx=" + b.ContextTokens.astype(str)
    return b[["batch", "is_train", "t", "item", "predicted", "actual"]]


def load_pm():
    raw = urllib.request.urlopen(MANIFOLD_ZIP).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(MANIFOLD_FILE))
    df = df.rename(columns={"actual_popularity_score_0_100": "actual",
                            "predicted_popularity_score_0_100": "predicted"})
    out = []
    for cohort, g in df.groupby("creation_cohort"):
        g = g.sample(frac=1, random_state=int(rng.integers(1e9)))      # random arrival order
        for k in range(len(g) // PM_BATCH_SIZE):
            c = g.iloc[k * PM_BATCH_SIZE:(k + 1) * PM_BATCH_SIZE].copy()
            c["batch"] = f"{cohort}-{k + 1:03d}"
            c["t"] = np.sort(rng.random(len(c)))
            c["is_train"] = cohort in PM_HISTORY_COHORTS
            out.append(c)
    b = pd.concat(out)
    b["item"] = b.source_url
    return b[["batch", "is_train", "t", "item", "predicted", "actual"]]


# ---------------------------------------------------------------- algorithms
def dynkin(v, t):
    seen = -np.inf
    for i in np.argsort(t):
        if t[i] > 1 / np.e and v[i] > seen:
            return i
        seen = max(seen, v[i])
    return -1


def prophet(v, t, T):
    for i in np.argsort(t):
        if v[i] >= T:
            return i
    return -1


def musco_alg1(v, vh, t):
    """Exact expected outcome of Algorithm 1 (ROSP parameters) for fixed arrival times.
    Returns (expected value, P[hire true best], switch_triggered)."""
    ih, ibest = int(np.argmax(vh)), int(np.argmax(v))
    mode, tM, seen = "pred", None, -np.inf
    alive, ev, pbest, switched = 1.0, 0.0, 0.0, False
    for i in np.argsort(t):
        if mode == "pred" and abs(1 - vh[i] / v[i]) > THETA:
            mode, tM, switched = "sec", t[i], True
        if mode == "pred" and i == ih:
            p = 1.0
        elif mode == "sec" and t[i] > TAU and v[i] > seen:
            p = (GAMMA if t[i] == tM else DELTA) if i == ih else 1.0
        else:
            p = 0.0
        ev += alive * p * v[i]
        pbest += alive * p * (i == ibest)
        alive *= 1 - p
        if alive == 0:
            break
        seen = max(seen, v[i])
    return ev, pbest, switched


def run(df):
    # tiny jitter breaks ties (as in the paper), keeps "strictly better" meaningful
    df = df.copy()
    df["actual"] += rng.random(len(df)) * 1e-6
    df["predicted"] += rng.random(len(df)) * 1e-6
    T = df[df.is_train].groupby("batch").actual.max().median()
    rows = []
    for b, g in df[~df.is_train].groupby("batch", sort=True):
        v, vh, t = g.actual.values, g.predicted.values, g.t.values
        best = v.max()
        d, p, bt = dynkin(v, t), prophet(v, t, T), int(np.argmax(vh))
        m_ev, m_pbest, m_sw = musco_alg1(v, vh, t)
        val = lambda i: 0.0 if i < 0 else float(v[i])
        rows.append(dict(batch=b, n=len(g), best_actual=best,
                         dynkin=val(d), prophet=val(p), blind=val(bt), musco=m_ev,
                         dynkin_best=int(d >= 0 and v[d] == best), prophet_best=int(p >= 0 and v[p] == best),
                         blind_best=int(v[bt] == best), musco_pbest=m_pbest, musco_switched=int(m_sw)))
    return pd.DataFrame(rows), T, df


# ---------------------------------------------------------------- workbook
def write_workbook(path, title, method_lines, data, res, T, value_label):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    F, B = Font(name="Arial"), Font(name="Arial", bold=True)
    H = PatternFill("solid", fgColor="DDE4EE")
    wb = Workbook()

    ws = wb.active; ws.title = "Summary"
    ws["A1"] = title; ws["A1"].font = Font(name="Arial", bold=True, size=13)
    ws["A2"] = f"Test batches: {len(res)}.  Prophet threshold (from history batches): {T:,.2f} {value_label}."
    hdr = ["Algorithm", "Competitive ratio (sum picked / sum best)", "Mean per-batch ratio", "Picked the true best (% of batches)"]
    for j, h in enumerate(hdr, 1):
        c = ws.cell(4, j, h); c.font = B; c.fill = H; c.alignment = Alignment(wrap_text=True)
    n = len(res); last = n + 1
    algos = [("Dynkin (classical, no predictions)", "D", "H"), ("Prophet threshold", "E", "I"),
             ("Blind trust (highest prediction)", "F", "J"), ("Musco et al. Algorithm 1", "G", "K")]
    ratio_cols = {"D": "L", "E": "M", "F": "N", "G": "O"}
    for r, (name, vc, bc) in enumerate(algos, 5):
        ws.cell(r, 1, name).font = F
        ws.cell(r, 2, f"=SUM(Batches!{vc}2:{vc}{last})/SUM(Batches!C2:C{last})").number_format = "0.000"
        ws.cell(r, 3, f"=AVERAGE(Batches!{ratio_cols[vc]}2:{ratio_cols[vc]}{last})").number_format = "0.000"
        ws.cell(r, 4, f"=AVERAGE(Batches!{bc}2:{bc}{last})").number_format = "0.0%"
    ws["A10"] = "Musco switched to secretary mode in"; ws["A10"].font = F
    ws["B10"] = f"=AVERAGE(Batches!P2:P{last})"; ws["B10"].number_format = "0.0%"
    ws["C10"] = "of batches (a prediction was off by more than 63% somewhere in the batch)"
    ws["A12"] = "Method"; ws["A12"].font = B
    for k, line in enumerate(method_lines, 13):
        ws.cell(k, 1, line).font = F
    ws.column_dimensions["A"].width = 38
    for col in "BCD":
        ws.column_dimensions[col].width = 22

    wb2 = wb.create_sheet("Batches")
    cols = ["Batch", "n", f"Best actual ({value_label})", "Dynkin picked", "Prophet picked",
            "Blind trust picked", "Musco expected", "Dynkin got best", "Prophet got best",
            "Blind got best", "Musco P(best)", "Dynkin ratio", "Prophet ratio", "Blind ratio",
            "Musco ratio", "Musco switched"]
    for j, h in enumerate(cols, 1):
        c = wb2.cell(1, j, h); c.font = B; c.fill = H; c.alignment = Alignment(wrap_text=True)
    for i, r in enumerate(res.itertuples(), 2):
        vals = [r.batch, r.n, r.best_actual, r.dynkin, r.prophet, r.blind, r.musco,
                r.dynkin_best, r.prophet_best, r.blind_best, r.musco_pbest]
        for j, x in enumerate(vals, 1):
            wb2.cell(i, j, x).font = F
        for j, src in zip(range(12, 16), "DEFG"):
            wb2.cell(i, j, f"=IF(C{i}=0,0,{src}{i}/C{i})").number_format = "0.000"
        wb2.cell(i, 16, r.musco_switched)
        for j in (3, 4, 5, 6, 7):
            wb2.cell(i, j).number_format = "#,##0.00"
        wb2.cell(i, 11).number_format = "0.000"
    for j in range(1, 17):
        wb2.column_dimensions[get_column_letter(j)].width = 14
    wb2.column_dimensions["A"].width = 18
    wb2.freeze_panes = "B2"

    ws3 = wb.create_sheet("Data")
    dcols = ["Batch", "Period", "Arrival time in batch (0-1)", "Item", f"Predicted ({value_label})",
             f"Actual ({value_label})"]
    for j, h in enumerate(dcols, 1):
        c = ws3.cell(1, j, h); c.font = B; c.fill = H
    for i, r in enumerate(data.itertuples(), 2):
        ws3.cell(i, 1, r.batch); ws3.cell(i, 2, "history" if r.is_train else "test")
        ws3.cell(i, 3, round(float(r.t), 5)); ws3.cell(i, 4, str(r.item)[:120])
        ws3.cell(i, 5, round(float(r.predicted), 3)); ws3.cell(i, 6, round(float(r.actual), 3))
    for j, w in zip(range(1, 7), [18, 10, 14, 50, 16, 16]):
        ws3.column_dimensions[get_column_letter(j)].width = w
    ws3.freeze_panes = "A2"
    wb.save(path)
    print("wrote", path)


if __name__ == "__main__":
    pm = load_pm()
    res, T, pm_j = run(pm)
    write_workbook("prediction_market_secretary_results.xlsx",
                   "Secretary algorithms on real Manifold markets (popularity framing)",
                   ["Data: 10,000 real Manifold markets with predicted and realized popularity (github.com/cherry8177/manifold_prediction).",
                    "Value = popularity score 0-100 (40% volume, 50% unique traders, 10% liquidity percentiles within quarter and market type).",
                    "Prediction = model output from question text, type and timing known at creation (repo author's model).",
                    "Why not 0/1 outcomes: they resolve weeks later (not visible at decision time), tie constantly, and make the",
                    "multiplicative error |1 - predicted/actual| infinite whenever actual = 0. See the Meeting 4 notes.",
                    f"Batches: {PM_BATCH_SIZE} markets from one creation quarter, random arrival order. History (prophet threshold): {', '.join(PM_HISTORY_COHORTS)}.",
                    "Musco et al. Algorithm 1: ITCS 2026, arXiv 2601.07482, ROSP parameters theta=0.63, tau=0.33, gamma=0.34, delta=0.66.",
                    "Ties broken with a 1e-6 random jitter. Competitive ratio here = average-case on real data, not worst case."],
                   pm_j, res, T, "popularity 0-100")

    llm = load_llm()
    res, T, llm_j = run(llm)
    write_workbook("llm_requests_secretary_results.xlsx",
                   "Secretary algorithms on real LLM requests (Azure, one week, hourly batches)",
                   ["Data: Azure LLM Inference Trace 2024 (conversation service, May 2024), github.com/Azure/AzurePublicDataset.",
                    "Task: once per hour, give ONE premium GPU slot to an arriving request. Value = tokens it actually generates.",
                    f"Sampling: 1% of requests kept while reading, then {LLM_PER_HOUR} per hour, kept in real arrival order.",
                    f"Predictor: LightGBM on log prompt length, hour of day, day of week; trained on the first {LLM_TRAIN_DAYS} days only.",
                    f"Test batches: every hour after day {LLM_TRAIN_DAYS}. Prophet threshold = median hourly max over the training days.",
                    "Arrival times are the real times within the hour scaled to 0-1 (not random order).",
                    "Musco et al. Algorithm 1: ITCS 2026, arXiv 2601.07482, ROSP parameters theta=0.63, tau=0.33, gamma=0.34, delta=0.66.",
                    "Ties broken with a 1e-6 random jitter. Competitive ratio here = average-case on real data, not worst case."],
                   llm_j, res, T, "generated tokens")

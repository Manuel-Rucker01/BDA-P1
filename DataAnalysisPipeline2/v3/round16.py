"""Round 16 (pre-registered in ``results/round16_preregistration.md``, data
rules in ``results/round16_addendum_data.md``, constants ``gate.R16_*``):
repaired baseline. Two trials on the Round-13 ``lev125`` machinery, each also
reported at 1.0x (the Round-11 ``earn_blackout`` sleeve):

    fix_book  stored sn30_altall_hd predictions; the optimizer universe without
              (a) products that are not common stock and (b) duplicate share
              classes
    fix_all   (a)-(e) applied to the weekly dataset, walk-forward retrained
              (same folds, features, models, hyper-parameters, seed), same book

Every correction is an opt-in path of this module: no existing function changes
its default behaviour and no stored file is overwritten (new files carry the
prefix ``r16_``).

    python -m DataAnalysisPipeline2.v3.round16 ids splits check fix_book \
        frame_check frame wf_check wf fix_all summarize gate

Run the book steps with OMP_NUM_THREADS=1 (parallel book processes).
"""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import os
import re
import time

import numpy as np
import pandas as pd

from DataAnalysisPipeline2.features import core
from . import altdata as ad
from . import dataset as ds
from . import evaluation as ev
from . import experiment as ex
from . import gate
from . import round5 as r5
from . import round6 as r6
from . import round8 as r8
from . import round11 as r11
from . import round13 as r13
from . import round15 as r15
from . import stress as st
from . import train as tr
from . import universe as un
from ._alpaca import data_dir

PPY = 252
LEV_TRIAL = {"lev": "lev125", "unlev": "earn_blackout"}          # Round-13 runner trial per leverage
STORED = {"lev": "r13_lev125", "unlev": "r13_earn_blackout"}     # stored books ("as stored")
CORRECTIONS = ("a", "b", "c", "d", "e")
_G: dict = {}


def _p(name: str) -> str:
    return os.path.join(ds.v3_dir(), name)


def ids_path() -> str:
    return _p("r16_removed_ids.parquet")


def splits_path() -> str:
    return _p("r16_split_events.parquet")


def frame_path() -> str:
    return _p(f"{gate.R16_DATASET}.parquet")


def _stage_a_files() -> list:
    return sorted(glob.glob(os.path.join(ds.v3_dir(ds.EDGAR_DATASET), "stage_a", "*.parquet")))


# --------------------------------------------------------------------------- #
# (a) Not common stock
# --------------------------------------------------------------------------- #
A_NAME_RX = re.compile(gate.R16_A_NAME_REGEX, re.I)


def unrelated(symbols) -> bool:
    """False when the symbols are share classes of one another: all equal on
    their first min(len) - 1 characters."""
    s = sorted(set(symbols))
    k = max(min(len(x) for x in s) - 1, 1)
    return len({x[:k] for x in s}) > 1


def named_removals(cls: pd.DataFrame) -> pd.DataFrame:
    """Clauses a1-a3 on the classification table -> [symbol, clause, detail]."""
    u = cls[cls["in_universe"]].drop_duplicates("fetch_symbol")
    rows = [{"symbol": s, "clause": "a1", "detail": "pre-registered"} for s in gate.R16_A_SYMBOLS]
    nv = u[u["name_verified"].astype(bool) & (u["name"].fillna("").str.strip() != "")]
    for name, g in nv[nv["status"] == "unknown"].groupby("name"):
        allsym = sorted(nv.loc[nv["name"] == name, "fetch_symbol"])
        if len(allsym) >= gate.R16_A_SHARED_MIN and unrelated(allsym):
            rows += [{"symbol": s, "clause": "a2", "detail": name} for s in g["fetch_symbol"]]
    hit = nv[[bool(A_NAME_RX.search(n)) for n in nv["name"]]]
    rows += [{"symbol": s, "clause": "a3", "detail": n} for s, n in zip(hit["fetch_symbol"], hit["name"])]
    return pd.DataFrame(rows).drop_duplicates("symbol", keep="first").reset_index(drop=True)


def finra_names(raw_dir: str | None = None) -> pd.DataFrame:
    """[symbol, issueName, sd] from the stored FINRA short-interest files
    (exchange market classes, symbols normalised like the price store)."""
    fr = []
    for f in sorted(glob.glob(os.path.join(raw_dir or data_dir("finra_si", "raw"), "shrt*.csv"))):
        d = pd.read_csv(f, sep="|", dtype=str, on_bad_lines="skip",
                        usecols=lambda c: c in ("symbolCode", "issueName", "marketClassCode", "settlementDate"))
        fr.append(d[d["marketClassCode"].isin(ad.EXCHANGE_CLASSES) & d["issueName"].notna()])
    d = pd.concat(fr, ignore_index=True)
    sym = (d["symbolCode"].str.strip().str.upper().str.replace("/", ".", regex=False)
           .str.replace("-", ".", regex=False))
    return pd.DataFrame({"symbol": sym, "issueName": d["issueName"].str.strip(),
                         "sd": pd.to_datetime(d["settlementDate"], errors="coerce").dt.strftime("%Y-%m-%d")}).dropna()


def finra_removals(cls: pd.DataFrame, spans: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Clause a4. ``spans``: index ticker id, columns first, last (bar dates);
    ``names``: [symbol, issueName, sd]. Only ids whose classification row is
    unnamed; modal FINRA name inside [first bar, last bar + grace] classified
    with ``universe.classify_name``."""
    u = cls[cls["in_universe"]].drop_duplicates("fetch_symbol").set_index("fetch_symbol")
    sp = spans.copy()
    sp["base"] = sp.index.str.split("~").str[0]
    sp = sp[sp["base"].map(u["name_verified"]).eq(False)]
    m = sp.rename_axis("ticker").reset_index().merge(names, left_on="base", right_on="symbol")
    hi = (pd.to_datetime(m["last"]) + pd.Timedelta(days=gate.R16_A_FINRA_GRACE_DAYS)).dt.strftime("%Y-%m-%d")
    m = m[(m["sd"] >= m["first"]) & (m["sd"] <= hi)]
    g = (m.groupby(["ticker", "issueName"]).size().rename("k").reset_index()
          .sort_values(["ticker", "k", "issueName"], ascending=[True, False, True]).drop_duplicates("ticker"))
    if not len(g):
        return pd.DataFrame(columns=["ticker", "clause", "detail"])
    g["fcls"] = [un.classify_name(t.split("~")[0], n, None)[0] for t, n in zip(g["ticker"], g["issueName"])]
    g = g[g["fcls"].isin(gate.R16_A_FINRA_CLASSES)]
    return pd.DataFrame({"ticker": g["ticker"].to_numpy(), "clause": "a4",
                         "detail": (g["fcls"] + ": " + g["issueName"]).to_numpy()})


def removed_table(cls: pd.DataFrame, spans: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """All removed ticker ids [ticker, clause, detail]; a1-a3 take every id of
    the symbol, a4 is per id."""
    nr = named_removals(cls)
    sp = spans.assign(base=spans.index.str.split("~").str[0]).rename_axis("ticker").reset_index()
    a = sp.merge(nr, left_on="base", right_on="symbol")[["ticker", "clause", "detail"]]
    out = pd.concat([a, finra_removals(cls, spans, names)], ignore_index=True).drop_duplicates("ticker", keep="first")
    return out.sort_values("ticker").reset_index(drop=True)


def ids_sha(ids) -> str:
    return hashlib.sha256(",".join(sorted(ids)).encode()).hexdigest()[:16]


def bar_spans() -> pd.DataFrame:
    parts = [pd.read_parquet(f, columns=["ticker", "Date"]).groupby("ticker")["Date"].agg(["min", "max"])
             for f in _stage_a_files()]
    s = pd.concat(parts)
    s = s.groupby(level=0).agg({"min": "min", "max": "max"})
    return s.rename(columns={"min": "first", "max": "last"})


def build_ids(log=print) -> pd.DataFrame:
    """The removed-id list from the store; must be the list frozen in the addendum."""
    cls = pd.read_parquet(os.path.join(data_dir("universe"), "classification.parquet"))
    rm = removed_table(cls, bar_spans(), finra_names())
    n, sha = len(rm), ids_sha(rm["ticker"])
    assert (n, sha) == (gate.R16_A_N_IDS, gate.R16_A_SHA16), f"removed-id list differs from the addendum: {n} {sha}"
    rm.to_parquet(ids_path(), index=False)
    log(f"[r16] (a) removed ids: {n} (sha {sha}); by clause {rm['clause'].value_counts().to_dict()}")
    return rm


def load_removed() -> frozenset:
    rm = pd.read_parquet(ids_path())
    assert (len(rm), ids_sha(rm["ticker"])) == (gate.R16_A_N_IDS, gate.R16_A_SHA16)
    return frozenset(rm["ticker"])


# --------------------------------------------------------------------------- #
# (b) Duplicate share classes
# --------------------------------------------------------------------------- #
def duplicate_drop(tickers, cik, adv, candidates=None) -> np.ndarray:
    """The live rule (``optimized.duplicate_share_classes``) on one date: among
    the candidates, tickers with the same CIK are one issuer; the highest-ADV
    class is kept (ties: ticker ascending), the others dropped. ``cik``: NaN /
    negative = none. Returns the boolean drop mask."""
    tickers = np.asarray(tickers).astype(str)
    c = pd.to_numeric(pd.Series(np.asarray(cik, dtype=object)), errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(c) & (c >= 0)
    if candidates is not None:
        ok &= np.asarray(candidates, dtype=bool)
    a = np.where(np.isfinite(np.asarray(adv, dtype=float)), np.asarray(adv, dtype=float), -np.inf)
    d = pd.DataFrame({"i": np.arange(len(tickers)), "t": tickers, "c": c, "a": a})[ok]
    d = d.sort_values(["c", "a", "t"], ascending=[True, False, True])
    drop = np.zeros(len(tickers), dtype=bool)
    drop[d.loc[d.duplicated("c"), "i"].to_numpy()] = True
    return drop


def duplicate_rows(df: pd.DataFrame, adv_col: str = "adv_usd") -> np.ndarray:
    """Dataset version: drop mask over rows [ticker, Date, cik, adv] (per date)."""
    d = pd.DataFrame({"i": np.arange(len(df)), "Date": df["Date"].to_numpy(), "t": df["ticker"].to_numpy().astype(str),
                      "c": pd.to_numeric(df["cik"], errors="coerce").to_numpy(dtype=float),
                      "a": df[adv_col].to_numpy(dtype=float)})
    d = d[np.isfinite(d["c"])]
    d["a"] = d["a"].where(np.isfinite(d["a"]), -np.inf)
    d = d.sort_values(["Date", "c", "a", "t"], ascending=[True, True, False, True])
    drop = np.zeros(len(df), dtype=bool)
    drop[d.loc[d.duplicated(["Date", "c"]), "i"].to_numpy()] = True
    return drop


# --------------------------------------------------------------------------- #
# (c) / (e) Foreign filers
# --------------------------------------------------------------------------- #
def foreign_ciks(fund_asof: pd.DataFrame) -> frozenset:
    """CIKs with at least one 20-F / 40-F (amendments included): the definition
    of ``risk.foreign_filers``."""
    m = fund_asof["last_form"].astype(str).str.match(gate.R16_FOREIGN_FORMS)
    return frozenset(fund_asof.loc[m, "cik"].astype("int64"))


def is_foreign(cik, foreign) -> np.ndarray:
    c = pd.to_numeric(pd.Series(np.asarray(cik, dtype=object)), errors="coerce")
    return c.isin([float(x) for x in foreign]).to_numpy()


# --------------------------------------------------------------------------- #
# (d) Splits
# --------------------------------------------------------------------------- #
def is_split(k) -> np.ndarray:
    """Price-implied ratio k (2 = 2-for-1) -> split ex-date? Reverse: k <=
    1 / R16_SPLIT_MIN_RATIO. Forward: k >= R16_SPLIT_MIN_RATIO and within
    R16_SPLIT_FWD_TOL of a standard ratio."""
    k = np.asarray(k, dtype=float)
    q = np.asarray(gate.R16_SPLIT_FWD_RATIOS, dtype=float)
    with np.errstate(invalid="ignore"):
        near = (np.abs(k[:, None] / q[None, :] - 1.0) <= gate.R16_SPLIT_FWD_TOL).any(axis=1)
        return np.isfinite(k) & (k > 0) & ((k <= 1.0 / gate.R16_SPLIT_MIN_RATIO)
                                           | ((k >= gate.R16_SPLIT_MIN_RATIO) & near))


def split_events_from_prices(px: pd.DataFrame) -> pd.DataFrame:
    """``px``: ticker, Date, close_raw, company_close (adjusted). k on bar t =
    (raw[t-1] / raw[t]) / (adj[t-1] / adj[t]) over consecutive bars of a ticker
    id. Returns the split ex-dates [ticker, Date, k]."""
    p = px.sort_values(["ticker", "Date"], kind="mergesort")
    raw, adj = p["close_raw"].to_numpy(dtype=float), p["company_close"].to_numpy(dtype=float)
    same = np.r_[False, p["ticker"].to_numpy()[1:] == p["ticker"].to_numpy()[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.r_[np.nan, (raw[:-1] / raw[1:]) / (adj[:-1] / adj[1:])]
    k = np.where(same, k, np.nan)
    m = is_split(k)
    return pd.DataFrame({"ticker": p["ticker"].to_numpy()[m].astype(str), "Date": p["Date"].to_numpy()[m].astype(str),
                         "k": k[m]})


def build_splits(log=print) -> pd.DataFrame:
    ev_ = pd.concat([split_events_from_prices(pd.read_parquet(f, columns=["ticker", "Date", "close_raw",
                                                                         "company_close"]))
                     for f in _stage_a_files()], ignore_index=True)
    ev_.to_parquet(splits_path(), index=False)
    log(f"[r16] (d) split events: {len(ev_):,} on {ev_['ticker'].nunique():,} ticker ids "
        f"({int((ev_['k'] > 1).sum())} forward, {int((ev_['k'] < 1).sum())} reverse)")
    return ev_


def split_factor(rows: pd.DataFrame, fund_asof: pd.DataFrame, events: pd.DataFrame) -> np.ndarray:
    """K per row of ``rows`` [ticker (id), Date, cik]: the product of k over the
    ticker id's split ex-dates E with last_filed < E <= Date, last_filed being
    the filing date of the ``fundamentals_asof`` row in force at Date
    (asof_date <= Date). 1 without an EDGAR record or without such a split."""
    K = np.ones(len(rows))
    if events is None or not len(events):
        return K
    r = pd.DataFrame({"_row": np.arange(len(rows)), "ticker": rows["ticker"].to_numpy().astype(str),
                      "Date": pd.to_datetime(rows["Date"]).astype("datetime64[ns]").to_numpy(),
                      "cik": pd.to_numeric(rows["cik"], errors="coerce").to_numpy(dtype=float)})
    r = r[r["ticker"].isin(set(events["ticker"])) & r["cik"].notna()]
    if not len(r):
        return K
    r = r.astype({"cik": "int64"}).sort_values("Date")
    f = fund_asof[["cik", "asof_date", "last_filed"]].copy()
    f["asof_date"] = pd.to_datetime(f["asof_date"]).astype("datetime64[ns]")
    f["last_filed"] = pd.to_datetime(f["last_filed"]).astype("datetime64[ns]")
    f["cik"] = f["cik"].astype("int64")
    j = pd.merge_asof(r, f.sort_values("asof_date"), left_on="Date", right_on="asof_date", by="cik",
                      direction="backward", allow_exact_matches=True)
    j = j[j["last_filed"].notna()]
    e = pd.DataFrame({"ticker": events["ticker"].astype(str).to_numpy(),
                      "E": pd.to_datetime(events["Date"]).astype("datetime64[ns]").to_numpy(),
                      "k": events["k"].to_numpy(dtype=float)})
    m = j.merge(e, on="ticker")
    m = m[(m["E"] > m["last_filed"]) & (m["E"] <= m["Date"])]
    if len(m):
        g = m.groupby("_row")["k"].prod()
        K[g.index.to_numpy()] = g.to_numpy()
    return K


# --------------------------------------------------------------------------- #
# Fundamentals with (c) and (d): an opt-in subclass, the hot-deck is the parent's
# --------------------------------------------------------------------------- #
class R16Fundamentals(ds.FundamentalsBlock):
    """``dataset.FundamentalsBlock`` with the Round-16 corrections:

    * (d) ``events``: shares multiplied by the split factor K through
      ``fundamental_features``' own ``split_factor_col`` (market cap = close x
      K x shares, so ep / bp / sp / cfp are divided by K and log_mcap gains ln K);
    * (c) ``foreign``: R16_MCAP_COLS set to missing for foreign-filer rows
      (after (d): (c) wins). They keep ``fund_staleness_days``, so they are not
      hot-deck recipients and remain donors.

    With neither, ``raw`` is the parent's. ``last_cik`` / ``last_K`` /
    ``last_foreign`` hold the last call's per-row values."""

    def __init__(self, fund_asof, cik_map, events: pd.DataFrame | None = None, foreign=None, **kw):
        super().__init__(fund_asof, cik_map, None, **kw)
        self.events, self.foreign = events, foreign

    def raw(self, df: pd.DataFrame) -> pd.DataFrame:
        f = super().raw(df)
        self.last_cik = f["cik"].copy()
        self.last_K = np.ones(len(df))
        self.last_foreign = np.zeros(len(df), dtype=bool)
        if self.events is not None:
            K = split_factor(pd.DataFrame({"ticker": df["ticker"].to_numpy(), "Date": df["Date"].to_numpy(),
                                           "cik": f["cik"].to_numpy()}), self.fund_asof, self.events)
            if (K != 1.0).any():
                px = pd.DataFrame({"ticker": df["ticker"].map(ds._base_symbol).to_numpy(), "Date": df["Date"].to_numpy(),
                                   "_close": df["close_raw"].fillna(df["company_close"]).to_numpy(), "_k": K},
                                  index=df.index)
                f = self.fu.fundamental_features(px, self.fund_asof, self.cik_map, None, close_col="_close",
                                                 split_factor_col="_k")
            self.last_K = K
        if self.foreign is not None:
            fo = is_foreign(f["cik"], self.foreign)
            f.loc[fo, list(gate.R16_MCAP_COLS) + ["mcap"]] = np.nan
            self.last_foreign = fo
        return f


# --------------------------------------------------------------------------- #
# Book: corrections (a) and (b) on the optimizer universe
# --------------------------------------------------------------------------- #
def book_prep(prep: dict, removed=frozenset(), cik_by_date: dict | None = None) -> dict:
    """A copy of ``prep`` whose predictions are missing for (a) the removed ids
    and (b), when ``cik_by_date`` is given, the duplicate share classes among
    the remaining optimizer universe (``round5.universe_mask(x, 'all')``), so
    the unchanged Round-13 runner leaves them out of the universe and of the SPY
    proxy and sells what it holds of them. With neither, predictions are the
    input's."""
    out = copy.copy(prep)
    by, rm = {}, np.array(sorted(removed), dtype=str)
    for d, x in prep["by_date"].items():
        y = dict(x)
        tick = np.asarray(x["model"].tickers).astype(str)
        pred = np.array(x["pred"], dtype=float)
        if len(rm):
            pred[np.isin(tick, rm)] = np.nan
        if cik_by_date is not None:
            y["pred"] = pred
            ck = cik_by_date.get(d, {})
            cik = np.array([ck.get(t, np.nan) for t in tick], dtype=float)
            pred[duplicate_drop(tick, cik, x["adv"], r5.universe_mask(y, "all"))] = np.nan
        y["pred"] = pred
        by[d] = y
    out["by_date"] = by
    return out


def _worker(job):
    name, which, lev = job
    t0 = time.time()
    res = r13.run_book(LEV_TRIAL[lev], _G[which], rates=_G["rates"], bl=_G["bl"])
    res["daily"].assign(ret=res["ret"]).to_parquet(ex.eval_dir(f"r16_{name}_{lev}_daily.parquet"))
    res["log"].to_parquet(ex.eval_dir(f"r16_{name}_{lev}_log.parquet"))
    print(f"  [r16] {name}/{lev} done ({time.time() - t0:.0f}s, unsolved "
          f"{int((res['log']['status'] != 'solved').sum())})", flush=True)
    return name, lev


def _run(jobs, log=print) -> None:
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("fork").Pool(len(jobs)) as pool:
        for b in pool.imap_unordered(_worker, jobs):
            log(f"[r16] {b} saved ({time.time() - t0:.0f}s)")


def _inputs(log=print) -> dict:
    if "base" not in _G:
        _G["base"] = r5.load_prep()
        _G["stored"] = r8.prep_with(ex.load_preds(gate.R11_BASE), _G["base"])
        _G["rates"] = r11.load_rates(_G["stored"]["dates"])
        _G["bl"] = r11.blackout_inputs(log)
    return _G


def check_path() -> str:
    return ex.eval_dir("r16_check_base.json")


def run_check(log=print) -> dict:
    """Engineering check: the Round-16 runner with no correction against the
    stored books. Required: lev125 daily series to R16_CHECK_TOL."""
    g = _inputs(log)
    g["check"] = book_prep(g["stored"])
    _run([("check", "check", "lev"), ("check", "check", "unlev")], log)
    out = {}
    for lev in ("lev", "unlev"):
        a = pd.read_parquet(ex.eval_dir(f"r16_check_{lev}_daily.parquet"))
        b = pd.read_parquet(ex.eval_dir(f"{STORED[lev]}_daily.parquet"))
        la = pd.read_parquet(ex.eval_dir(f"r16_check_{lev}_log.parquet"))
        lb = pd.read_parquet(ex.eval_dir(f"{STORED[lev]}_log.parquet"))
        same = bool(a.index.astype(str).equals(b.index.astype(str)))
        out[lev] = {"stored": STORED[lev], "n": int(len(a)), "n_stored": int(len(b)), "same_index": same,
                    "max_abs_diff": {c: float(np.abs(a[c].to_numpy() - b[c].to_numpy()).max())
                                     for c in ("ret", "stock", "financing")} if same else None,
                    "max_abs_diff_cost": float(np.abs(la["cost"].to_numpy() - lb["cost"].to_numpy()).max())
                    if len(la) == len(lb) else None}
    d = out["lev"]
    out["tol"] = gate.R16_CHECK_TOL
    out["passed"] = bool(d["same_index"] and d["max_abs_diff"]["ret"] <= gate.R16_CHECK_TOL)
    json.dump(out, open(check_path(), "w"), indent=1)
    log(f"[r16 check] {out}")
    if not out["passed"]:
        raise SystemExit("[r16] engineering check FAILED: no trial may be run")
    return out


def _require_check() -> None:
    assert os.path.exists(check_path()) and json.load(open(check_path()))["passed"], \
        "engineering check not passed: no trial may be run"


def run_fix_book(log=print) -> None:
    """Trial 1: stored predictions, corrections (a) + (b) in the book."""
    _require_check()
    g = _inputs(log)
    g["fix_book"] = book_prep(g["stored"], load_removed(), g["bl"]["cik"])
    _run([("fix_book", "fix_book", "lev"), ("fix_book", "fix_book", "unlev")], log)


def run_fix_all(log=print) -> None:
    """Trial 2's book: the retrained predictions, same book corrections."""
    _require_check()
    g = _inputs(log)
    p = r8.prep_with(ex.load_preds(gate.R16_SIGNAL), g["base"])
    g["fix_all"] = book_prep(p, load_removed(), g["bl"]["cik"])
    _run([("fix_all", "fix_all", "lev"), ("fix_all", "fix_all", "unlev")], log)


# --------------------------------------------------------------------------- #
# Dataset: corrections (a)-(e) on the weekly frame
# --------------------------------------------------------------------------- #
RAW_TS = [c for c in core.TS_COLUMNS]
CORE_FEATS = list(ds.FEATURE_COLUMNS)


def load_weekly_raw(log=print) -> pd.DataFrame:
    """Eligible rows of ``dataset_edgar/daily`` on the stored weekly decision
    dates, raw (not z-scored) per-ticker features, sector, labels."""
    out_dir = ds.v3_dir(ds.EDGAR_DATASET)
    dates = sorted(pd.read_parquet(r6.mh_path(), columns=["Date"])["Date"].unique())
    cols = list(dict.fromkeys(["ticker", "Date", "Sector", "sector_source", "company_close", "close_raw",
                               "return_volatility_20d", "adv_usd", "eligible", "fwd_ret_21", "fwd_ret_30"] + RAW_TS))
    frames = []
    for y in sorted({d[:4] for d in dates}):
        df = ds.load_daily(years=[y], dates=[d for d in dates if d[:4] == y], out_dir=out_dir, columns=cols)
        frames.append(df[df["eligible"]])
    w = pd.concat(frames, ignore_index=True).sort_values(["Date", "ticker"], kind="mergesort").reset_index(drop=True)
    log(f"[r16] weekly raw rows: {len(w):,} on {w['Date'].nunique()} dates")
    return w


def _f32(df: pd.DataFrame, cols) -> None:
    for c in cols:
        df[c] = df[c].astype("float32")


def build_frame_from(w: pd.DataFrame, alt: pd.DataFrame, fund_asof: pd.DataFrame, cik_map: pd.DataFrame,
                     corrections=CORRECTIONS, removed=frozenset(), events: pd.DataFrame | None = None,
                     log=print) -> tuple[pd.DataFrame, dict]:
    """The Round-8 evaluation frame (z-scored core + fundamentals + hot-decked
    insider + short-interest features, ``target_sn_30``) rebuilt from eligible
    weekly raw rows ``w`` with the chosen corrections. With none it reproduces
    the stored pipeline (stage B -> weekly z-scores -> ``round8.build_frame``)."""
    on = set(corrections)
    info = {"corrections": sorted(on), "rows_in": int(len(w))}
    w = w.merge(alt[["ticker", "Date", "cik"] + r8.ALT_COLS], on=["ticker", "Date"], how="left")
    if "a" in on:
        m = w["ticker"].isin(set(removed)).to_numpy()
        info["a_rows"], info["a_ids"] = int(m.sum()), int(w.loc[m, "ticker"].nunique())
        w = w[~m].reset_index(drop=True)
    if "b" in on:
        m = duplicate_rows(w)
        info["b_rows"], info["b_tickers"] = int(m.sum()), int(w.loc[m, "ticker"].nunique())
        w = w[~m].reset_index(drop=True)
    w["eligible"] = True
    core.add_cross_sectional_features(w, "eligible")
    foreign = foreign_ciks(fund_asof)
    blk = R16Fundamentals(fund_asof, cik_map, events=events if "d" in on else None,
                          foreign=foreign if "c" in on else None)
    feats, _ = blk(w)
    for c in feats.columns:
        w[c] = feats[c].to_numpy(dtype=bool) if feats[c].dtype == bool else feats[c].to_numpy(dtype=float)
    fcik = pd.to_numeric(blk.last_cik, errors="coerce").to_numpy(dtype=float)
    acik = pd.to_numeric(w["cik"], errors="coerce").to_numpy(dtype=float)
    info["cik_mismatch_rows"] = int((~((fcik == acik) | (np.isnan(fcik) & np.isnan(acik)))).sum())
    fo = is_foreign(w["cik"], foreign)
    info["foreign_rows"] = int(fo.sum())
    K = blk.last_K
    if "d" in on:
        adj = (K != 1.0) & ~(fo if "c" in on else False)
        info["d_rows_K"], info["d_rows_adjusted"] = int((K != 1.0).sum()), int(adj.sum())
        info["d_tickers_adjusted"] = int(w.loc[adj, "ticker"].nunique())
        for c in gate.R16_SHARES_ALT_COLS:
            w[c] = w[c].to_numpy(dtype=float) / K
    if "c" in on:
        info["c_rows"] = int(blk.last_foreign.sum())
        w.loc[fo, list(gate.R16_SHARES_ALT_COLS)] = np.nan
    ds.add_targets(w)
    base = CORE_FEATS + tr.fund_columns()
    _f32(w, base + [f"target_{k}_{h}" for k in ("raw", "sn") for h in ds.HORIZONS])
    Z = ds.zscore(w, base)
    keep = [c for c in tr.KEEP_RAW if c in w.columns] + ["fund_imputed", "cik"] + r8.ALT_COLS
    w = pd.concat([w[keep], Z], axis=1)
    hd_in = w.assign(cik=w["cik"].where(~fo)) if "e" in on else w
    if "e" in on:
        info["e_rows"] = int(fo.sum())
    w[r8.HD_COLS] = r8.insider_hotdeck(hd_in)
    w[r8.ALT_COLS + r8.HD_COLS] = core.cross_sectional_zscore(w, r8.ALT_COLS + r8.HD_COLS)
    info["rows_out"], info["dates"] = int(len(w)), int(w["Date"].nunique())
    log(f"[r16] frame: {info}")
    return w, info


def _store_inputs():
    fd = data_dir("fundamentals")
    alt = pd.read_parquet(_p("alt_weekly.parquet"), columns=["ticker", "Date", "cik"] + r8.ALT_COLS)
    return alt, pd.read_parquet(os.path.join(fd, "fundamentals_asof.parquet")), \
        pd.read_parquet(os.path.join(fd, "cik_map.parquet"))


def frame_check(log=print) -> dict:
    """Engineering check (not a trial): the builder with every correction off
    against the stored Round-8 frame."""
    alt, fa, cm = _store_inputs()
    w, info = build_frame_from(load_weekly_raw(log), alt, fa, cm, corrections=(), log=log)
    feats = r8.feats_for(gate.R11_BASE)
    s = pd.read_parquet(r8.frame_path(), columns=["ticker", "Date", "target_sn_30"] + feats)
    m = w[["ticker", "Date", "target_sn_30"] + feats].merge(s, on=["ticker", "Date"], how="outer",
                                                             suffixes=("", "_s"), indicator=True)
    both = m[m["_merge"] == "both"]
    d = np.abs(both[feats].to_numpy(dtype=float) - both[[f"{c}_s" for c in feats]].to_numpy(dtype=float))
    t = np.abs(both["target_sn_30"].to_numpy(dtype=float) - both["target_sn_30_s"].to_numpy(dtype=float))
    col_max = pd.Series(d.max(axis=0), index=feats)
    out = {"rows_new": int(len(w)), "rows_stored": int(len(s)), "rows_both": int(len(both)),
           "max_abs_diff_features": float(d.max()), "share_cells_gt_1e-4": float((d > 1e-4).mean()),
           "share_cells_gt_1e-2": float((d > 1e-2).mean()),
           "worst_columns": col_max.sort_values(ascending=False).head(8).round(6).to_dict(),
           "max_abs_diff_target": float(np.nanmax(t)), "target_nan_mismatch": int((np.isnan(t)
                                                                                 != (both["target_sn_30"].isna()
                                                                                     & both["target_sn_30_s"].isna()
                                                                                     ).to_numpy()).sum()),
           "info": info}
    json.dump(out, open(ex.eval_dir("r16_check_frame.json"), "w"), indent=1, default=float)
    log(f"[r16 frame check] {out}")
    return out


def build_frame(log=print) -> pd.DataFrame:
    alt, fa, cm = _store_inputs()
    w, info = build_frame_from(load_weekly_raw(log), alt, fa, cm, corrections=CORRECTIONS, removed=load_removed(),
                               events=pd.read_parquet(splits_path()), log=log)
    w.to_parquet(frame_path(), index=False)
    json.dump(info, open(ex.eval_dir("r16_frame_info.json"), "w"), indent=1, default=float)
    return w


def _wf(frame: pd.DataFrame, name: str, log=print) -> pd.DataFrame:
    feats = r8.feats_for(gate.R11_BASE)
    t0 = time.time()
    preds, folds = tr.walk_forward(frame, feats, "target_sn_30", ds.calendar_from_dataset(), log=log)
    preds.to_parquet(os.path.join(ds.v3_dir("wf"), f"{name}.parquet"), index=False)
    json.dump({"variant": name, "features": feats, "folds": folds, "seconds": round(time.time() - t0)},
              open(os.path.join(ds.v3_dir("wf"), f"{name}.json"), "w"), indent=1, default=str)
    log(f"[r16] {name} done in {time.time() - t0:.0f}s")
    return preds


def wf_check(log=print) -> dict:
    """Engineering check (not a trial): the walk-forward on the STORED Round-8
    frame against the stored predictions (training reproducibility here)."""
    name = "r16_wfcheck_sn30_altall_hd"
    p = _wf(pd.read_parquet(r8.frame_path()), name, log)
    s = ex.load_preds(gate.R11_BASE)
    m = p.merge(s, on=["ticker", "Date"], suffixes=("", "_s"))
    rho = m.groupby("Date").apply(lambda g: g["pred"].corr(g["pred_s"], method="spearman"), include_groups=False)
    out = {"rows": int(len(p)), "rows_stored": int(len(s)), "rows_both": int(len(m)),
           "max_abs_diff": float((m["pred"] - m["pred_s"]).abs().max()),
           "mean_rank_corr": float(rho.mean()), "min_rank_corr": float(rho.min())}
    json.dump(out, open(ex.eval_dir("r16_check_wf.json"), "w"), indent=1)
    log(f"[r16 wf check] {out}")
    return out


def run_wf(log=print) -> None:
    """Trial 2's walk-forward: same folds, features, models, hyper-parameters, seed."""
    _require_check()
    _wf(pd.read_parquet(frame_path()), gate.R16_SIGNAL, log)


# --------------------------------------------------------------------------- #
# Metrics, gate, decisions
# --------------------------------------------------------------------------- #
def excess(r: pd.Series, rates) -> pd.Series:
    """Daily return minus rate / 252 (``rates``: annual rate per session of ``r``)."""
    return r - np.nan_to_num(np.asarray(rates, dtype=float), nan=0.0) / PPY


def _book(name: str):
    d = pd.read_parquet(ex.eval_dir(f"{name}_daily.parquet"))
    d.index = d.index.astype(str)
    return d, pd.read_parquet(ex.eval_dir(f"{name}_log.parquet"))


def book_names(done=gate.R16_TRIALS) -> dict:
    out = {f"stored_{lev}": STORED[lev] for lev in gate.R16_LEVS}
    for t in done:
        for lev in gate.R16_LEVS:
            out[f"{t}_{lev}"] = f"r16_{t}_{lev}"
    return out


def trials_done() -> tuple:
    return tuple(t for t in gate.R16_TRIALS
                 if all(os.path.exists(ex.eval_dir(f"r16_{t}_{lev}_daily.parquet")) for lev in gate.R16_LEVS))


def summarize(log=print) -> dict:
    spy = ex.spy_returns()
    spy.index = spy.index.astype(str)
    ew = pd.read_parquet(ex.eval_dir("ew_universe_daily.parquet"))["ret"]
    ew.index = ew.index.astype(str)
    cw = r5._load_run("cw_all_100m")[0]
    cw.index = cw.index.astype(str)
    done = trials_done()
    res = {"configs": {}, "trials": {}, "done": list(done), "check": json.load(open(check_path()))}
    idx = None
    for key, name in book_names(done).items():
        d, lg = _book(name)
        r = d["ret"]
        idx = r.index if idx is None else idx
        assert r.index.equals(idx), key
        rf = r11.load_rates(r.index)
        rx = excess(r, rf)
        m = r5.metrics(r, lg.assign(ex_ante_te=np.nan), spy, ew, cw)
        a = m["all"]
        n_years = len(r) / PPY
        a["sharpe_excess"] = ev.sharpe(rx)
        a["mean_rf_ann"] = float(np.nan_to_num(rf).mean())
        a["financing_drag_ann"] = float(-d["financing"].sum() / n_years)
        a["beta_spy"] = r11.realized_beta(r, spy)
        a["covid_dd"] = st.window_stats(r, spy, *gate.R13_COVID)["max_dd"]
        a["avg_gross"] = float(lg["gross"].mean())
        a["holdout_window"] = r11._window(r, spy, gate.C_START, gate.C_END)
        res["configs"][key] = m
        log(f"  {key}: CAGR {a['cagr']:.2%} Sharpe {a['sharpe']:.3f} (excess {a['sharpe_excess']:.3f}) "
            f"DD {a['max_dd']:.2%} IR_spy {a['ir_spy']:.3f} turnover {a['turnover_m']:.1%} names {a['avg_names']:.0f}")
    for t in done:
        r = _book(f"r16_{t}_lev")[0]["ret"]
        res["trials"][f"r16:{t}"] = float(r.mean() / r.std(ddof=1))
    sp = spy.reindex(idx).fillna(0.0)
    sm = r5.metrics(sp, pd.DataFrame(), spy, ew, cw)
    sm["all"]["sharpe_excess"] = ev.sharpe(excess(sp, r11.load_rates(idx)))
    sm["all"]["covid_dd"] = st.window_stats(sp, spy, *gate.R13_COVID)["max_dd"]
    res["spy"] = sm
    res["window"] = [str(idx[0]), str(idx[-1]), int(len(idx))]
    json.dump(res, open(ex.eval_dir("results_r16.json"), "w"), indent=1, default=float)
    return res


def holdout_ics(lab: pd.DataFrame) -> dict:
    """Holdout IC proxy (2026 fold, gate-c window): fix_all and the stored
    signal on their own rows, and the stored signal on fix_all's rows."""
    win = lambda p: p[(p["Date"] >= gate.C_START) & (p["Date"] <= gate.C_END)]
    new, old = win(ex.load_preds(gate.R16_SIGNAL)), win(ex.load_preds(gate.R11_BASE))
    common = old.merge(new[["ticker", "Date"]], on=["ticker", "Date"])
    ic = lambda p: float(r6.per_date_ic(p, lab, "fwd_ret_30").mean())
    return {"fix_all": ic(new), "stored": ic(old), "stored_on_fix_all_rows": ic(common),
            "rows": {"fix_all": int(len(new)), "stored": int(len(old)), "common": int(len(common))}}


def apply_gate(log=print) -> dict:
    res = json.load(open(ex.eval_dir("results_r16.json")))
    done = tuple(res["done"])
    trials = r15._prior_trials()
    trials.update(json.load(open(ex.eval_dir("results_r15.json")))["trials"])
    n_prior = (gate.N_TRIALS_R8 + len(gate.R11_TRIALS) + len(gate.R12_TRIALS) + len(gate.R13_TRIALS)
               + len(gate.R14_TRIALS) + len(gate.R15_TRIALS))
    assert len(trials) == n_prior, f"expected {n_prior} booked prior trials, got {len(trials)}"
    trials.update(res["trials"])
    perf = {k: v["all"] for k, v in res["configs"].items()}
    lab = pd.read_parquet(r6.mh_path(), columns=["ticker", "Date", "fwd_ret_30", "Sector"])
    sigs = {"stored": r11.signal_stats(gate.R11_BASE, lab)}
    if "fix_all" in done:
        sigs["fix_all"] = r11.signal_stats(gate.R16_SIGNAL, lab)
    ew_sh = json.load(open(ex.eval_dir("results_r2.json")))["benchmarks"]["ew_universe"]["all"]["sharpe"]
    spy_all = ex.spy_returns()
    spy_all.index = spy_all.index.astype(str)
    out = {"n_trials": gate.N_TRIALS_R16, "n_sharpes_for_dispersion": len(trials), "per_book": {},
           "signals": {k: {"mean_ic": v["summary"]["all"]["mean_ic"], "nw_t": v["summary"]["all"]["nw_t"],
                           "holdout_proxy": v["holdout_proxy"], "top1000": v["top1000"],
                           "by_year": {y: v["summary"][y]["mean_ic"] for y in v["summary"] if y != "all"}}
                       for k, v in sigs.items()}}
    for key, name in book_names(done).items():
        r = _book(name)[0]["ret"]
        rx = excess(r, r11.load_rates(r.index))
        spy = spy_all.reindex(r.index).fillna(0.0)
        dsr = ev.deflated_sharpe(r.to_numpy(), list(trials.values()), n_trials=gate.N_TRIALS_R16)
        dsr_x = ev.deflated_sharpe(rx.to_numpy(), list(trials.values()), n_trials=gate.N_TRIALS_R16)
        boot = {"ir_spy": ev.bootstrap_ci({"r": r, "s": spy}, lambda a, c: ev.info_ratio(a, c))}
        sig = sigs["fix_all" if key.startswith("fix_all") else "stored"]
        sm = sig["summary"]
        rows = gate.evaluate_gate({"mean_ic": sm["all"]["mean_ic"], "nw_t": sm["all"]["nw_t"]},
                                  {y: sm[y]["mean_ic"] for y in gate.A_YEARS if y in sm}, perf[key], ew_sh,
                                  dsr["dsr"], sig["holdout_proxy"])
        rows[5]["criterion"] = f"Deflated Sharpe prob (N={gate.N_TRIALS_R16})"
        rows[6]["criterion"] = "holdout IC proxy (2026 fold, gate-c window)"
        rows.append({"id": "r5", "criterion": f"IR vs SPY (95% CI {boot['ir_spy']['lo']:.2f} .. "
                                              f"{boot['ir_spy']['hi']:.2f})",
                     "value": perf[key]["ir_spy"], "threshold": f"> {gate.R5_MIN_IR_SPY}",
                     "pass": bool(perf[key]["ir_spy"] > gate.R5_MIN_IR_SPY)})
        out["per_book"][key] = {"gate": rows, "passed": all(x["pass"] for x in rows), "dsr": dsr, "dsr_excess": dsr_x,
                                "boot": boot, "failed": [x["id"] for x in rows if not x["pass"]]}
        log(f"  {key}: DSR {dsr['dsr']:.3f} (excess {dsr_x['dsr']:.3f}) IR_spy {perf[key]['ir_spy']:.3f} "
            f"[{boot['ir_spy']['lo']:.2f}, {boot['ir_spy']['hi']:.2f}] failed={out['per_book'][key]['failed']}")
    fa = "fix_all" in done
    hic = holdout_ics(lab) if fa else {}
    out["holdout_ic"] = hic
    out["decisions"] = gate.decide_r16(
        bool(res["check"]["passed"]), fa,
        {t: {lev: perf[f"{t}_{lev}"]["max_dd"] for lev in gate.R16_LEVS} for t in done},
        hic, {t: perf[f"{t}_lev"]["sharpe_excess"] for t in done})
    json.dump(out, open(ex.eval_dir("gate_r16.json"), "w"), indent=1, default=float)
    log(f"[r16 gate] decisions={out['decisions']} holdout_ic={hic}")
    return out


if __name__ == "__main__":
    import sys
    steps = {"ids": build_ids, "splits": build_splits, "check": run_check, "fix_book": run_fix_book,
             "frame_check": frame_check, "frame": build_frame, "wf_check": wf_check, "wf": run_wf,
             "fix_all": run_fix_all, "summarize": summarize, "gate": apply_gate}
    for a_ in sys.argv[1:]:
        steps[a_]()

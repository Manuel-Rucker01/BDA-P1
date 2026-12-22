"""Round 16 (repaired baseline) correction rules on toy inputs (no data store)."""
import numpy as np
import pandas as pd
import pytest

from DataAnalysisPipeline2.v3 import altdata as ad
from DataAnalysisPipeline2.v3 import dataset as ds
from DataAnalysisPipeline2.v3 import fundamentals as fu
from DataAnalysisPipeline2.v3 import gate
from DataAnalysisPipeline2.v3 import round5 as r5
from DataAnalysisPipeline2.v3 import round8 as r8
from DataAnalysisPipeline2.v3 import round13 as r13
from DataAnalysisPipeline2.v3 import round16 as r16
from DataAnalysisPipeline2.v3.tests.test_round5 import CAL, _toy_prep
from DataAnalysisPipeline2.v3.tests.test_round13 import _bl


# --------------------------------------------------------------------------- #
# (a) not common stock
# --------------------------------------------------------------------------- #
def _cls(rows):
    d = pd.DataFrame(rows, columns=["fetch_symbol", "name", "name_verified", "status", "in_universe"])
    return d


def test_named_removals_clauses():
    cls = _cls([
        ("TVIX", "Credit Suisse AG", True, "unknown", True),
        ("VIIX", "Credit Suisse AG", True, "unknown", True),
        ("ZIV", "Credit Suisse AG", True, "unknown", True),
        ("LSXMA", "Liberty Media Corp", True, "unknown", True),       # share classes of one issuer: kept
        ("LSXMB", "Liberty Media Corp", True, "unknown", True),
        ("LSXMK", "Liberty Media Corp", True, "unknown", True),
        ("PRD1", "Some Bank", True, "unknown", True),                 # unrelated symbols, one name: a2
        ("XQ", "Some Bank", True, "unknown", True),
        ("ZZT", "Some Bank", True, "active", True),                   # counts for the name, itself not 'unknown'
        ("TWO1", "Two Only Inc", True, "unknown", True),              # only two symbols: kept
        ("TWO2X", "Two Only Inc", True, "unknown", True),
        ("BHK", "BLACKROCK CORE BD TR", True, "active", True),        # a3
        ("ASG", "LIBERTY ALL-STAR GROWTH FD", True, "active", True),  # a3
        ("GHI", "Greystone Housing Impact Investors LP Beneficial Unit Certificates", True, "active", True),
        ("WETF", "WisdomTree Investments, Inc.", True, "active", True),
        ("FDX", "FedEx Corporation", True, "active", True),           # 'FD' only as a word
        ("OUT", "Credit Suisse AG", True, "unknown", False),          # not in universe: ignored
        ("NONAME", "", False, "unknown", True),
    ])
    nr = r16.named_removals(cls).set_index("symbol")["clause"].to_dict()
    assert {s for s, c in nr.items() if c == "a1"} == set(gate.R16_A_SYMBOLS)
    assert {s for s, c in nr.items() if c == "a2"} == {"PRD1", "XQ"}
    assert {s for s, c in nr.items() if c == "a3"} == {"BHK", "ASG"}
    for kept in ("LSXMA", "TWO1", "GHI", "WETF", "FDX", "ZZT", "OUT", "NONAME"):
        assert kept not in nr


def test_unrelated_share_class_roots():
    assert not r16.unrelated(["LSXMA", "LSXMB", "LSXMK"])
    assert not r16.unrelated(["BRK.A", "BRK.B"])
    assert r16.unrelated(["TVIX", "VIIX", "ZIV"])


def test_finra_removals_unnamed_only_span_and_modal_name():
    cls = _cls([
        ("IBTE", None, False, "unknown", True),      # unnamed, FINRA calls it an ETF: removed
        ("NEWCO", None, False, "unknown", True),     # unnamed, FINRA names a company: kept
        ("WETF", "WisdomTree Investments, Inc.", True, "active", True),   # named: never re-classified
        ("REUSE", None, False, "unknown", True),     # two segments; only the later one is an ETF
        ("LATE", None, False, "unknown", True),      # FINRA name only long after the last bar: kept
    ])
    spans = pd.DataFrame({"first": ["2020-01-02", "2019-01-02", "2016-01-04", "2021-01-04", "2016-01-04", "2016-01-04"],
                          "last": ["2024-12-16", "2026-11-04", "2026-11-04", "2026-11-04", "2018-12-31", "2018-06-01"]},
                         index=["IBTE", "NEWCO", "WETF", "REUSE", "REUSE~1", "LATE"])
    names = pd.DataFrame([
        ("IBTE", "iShares iBonds Dec 2024 Term Treasury ETF", "2021-01-15"),
        ("IBTE", "iShares iBonds Dec 2024 Term Treasury ETF", "2021-01-29"),
        ("IBTE", "Ibte Holdings Inc", "2021-02-12"),                       # minority name
        ("NEWCO", "Newco Holdings Inc. Common Stock", "2020-01-15"),
        ("WETF", "WisdomTree Investments, Inc. C", "2020-01-15"),
        ("REUSE", "Reuse Industries Inc", "2018-06-15"),
        ("REUSE", "Global X Reuse ETF", "2022-06-15"),
        ("LATE", "ProShares Late ETF", "2019-06-14"),                     # > last bar + 31 days
    ], columns=["symbol", "issueName", "sd"])
    out = r16.finra_removals(cls, spans, names)
    assert sorted(out["ticker"]) == ["IBTE", "REUSE"]
    assert out.set_index("ticker").loc["IBTE", "detail"].startswith("etf: iShares")
    rm = r16.removed_table(cls.assign(name=cls["name"]), spans, names)
    assert sorted(rm["ticker"]) == ["IBTE", "REUSE"]                      # a1 symbols have no bars here


def test_removed_table_takes_every_segment_of_a_named_symbol():
    cls = _cls([("TVIX", "Credit Suisse AG", True, "unknown", True)])
    spans = pd.DataFrame({"first": ["2017-03-16", "2012-01-03"], "last": ["2020-07-02", "2016-12-30"]},
                         index=["TVIX", "TVIX~1"])
    rm = r16.removed_table(cls, spans, pd.DataFrame(columns=["symbol", "issueName", "sd"]))
    assert sorted(rm["ticker"]) == ["TVIX", "TVIX~1"] and set(rm["clause"]) == {"a1"}
    assert r16.ids_sha(["B", "A"]) == r16.ids_sha(["A", "B"])


# --------------------------------------------------------------------------- #
# (b) duplicate share classes
# --------------------------------------------------------------------------- #
def test_duplicate_drop_keeps_highest_adv_ties_by_ticker():
    tick = ["GOOG", "GOOGL", "BRK.A", "BRK.B", "AAA", "NOCIK1", "NOCIK2", "ZA", "ZB"]
    cik = [1, 1, 2, 2, 3, np.nan, np.nan, 4, 4]
    adv = [5e8, 9e8, 1e8, 7e8, 1e6, 1e6, 2e6, 3e6, 3e6]
    drop = r16.duplicate_drop(tick, cik, adv)
    assert drop.tolist() == [True, False, True, False, False, False, False, False, True]
    # a class that is not a candidate neither wins nor is dropped
    cand = np.array([True, False, True, True, True, True, True, True, True])
    drop = r16.duplicate_drop(tick, cik, adv, cand)
    assert not drop[0] and not drop[1] and drop[2]


def test_duplicate_rows_is_per_date():
    df = pd.DataFrame({"ticker": ["A", "B", "A", "B", "C"], "Date": ["d1", "d1", "d2", "d2", "d2"],
                       "cik": [7, 7, 7, 7, np.nan], "adv_usd": [2.0, 1.0, 1.0, 3.0, 9.0]})
    assert r16.duplicate_rows(df).tolist() == [False, True, True, False, False]


def test_book_prep_masks_removed_and_duplicates_only():
    prep = _toy_prep()
    bl = _bl(prep)
    same = r16.book_prep(prep)
    for d, x in prep["by_date"].items():
        assert np.array_equal(same["by_date"][d]["pred"], np.asarray(x["pred"], float))
        assert same["by_date"][d]["model"] is x["model"]
    cik = {d: {**bl["cik"][d], "T05": 3} for d in prep["by_date"]}        # T05 shares T03's CIK
    d0 = sorted(prep["by_date"])[0]
    prep["by_date"][d0]["adv"] = prep["by_date"][d0]["adv"].copy()
    prep["by_date"][d0]["adv"][5] = 9e7                                    # on d0 T05 is the liquid class
    fx = r16.book_prep(prep, frozenset({"T07"}), cik)
    for d, x in fx["by_date"].items():
        um = r5.universe_mask(x, "all")
        assert not um[7]
        assert um[5] == (d == d0) and um[3] == (d != d0)                  # ties (equal ADV) -> T03 kept
        assert um.sum() == len(um) - 2
        assert np.isfinite(prep["by_date"][d]["pred"]).all()              # the input is not modified


def test_runner_without_corrections_equals_round13_and_masked_book_never_buys():
    prep = _toy_prep()
    bl = _bl(prep)
    rates = np.full(len(CAL), 0.03)
    a = r13.run_book("lev125", prep, rates=rates, bl=bl)
    b = r13.run_book("lev125", r16.book_prep(prep), rates=rates, bl=bl)
    assert np.array_equal(a["ret"].to_numpy(), b["ret"].to_numpy())
    # removed names are never held: the book fits in what is left of the universe
    c = r13.run_book("lev125", r16.book_prep(prep, frozenset(prep["tickers"][1:11])), rates=rates, bl=bl)
    assert (c["log"]["n_names"] <= 50).all() and not np.array_equal(a["ret"].to_numpy(), c["ret"].to_numpy())


# --------------------------------------------------------------------------- #
# (d) splits
# --------------------------------------------------------------------------- #
def test_is_split_rule():
    k = np.array([2.0, 1.5, 4.0, 20.0, 1.02, 1.25, 1.3, 1.7, 2.2, 3.03, 3.06, 0.1, 0.5, 1 / 1.45, 0.75, np.nan, 0.0])
    exp = [True, True, True, True, False, False, False, False, False, True, False, True, True, True, False, False,
           False]
    assert r16.is_split(k).tolist() == exp


def _px(ticker, raw, adj, start="2020-01-01"):
    d = pd.bdate_range(start, periods=len(raw)).strftime("%Y-%m-%d")
    return pd.DataFrame({"ticker": ticker, "Date": d, "close_raw": raw, "company_close": adj})


def test_split_events_from_prices():
    a = _px("FWD", [400.0, 404.0, 101.0, 102.0], [100.0, 101.0, 101.0, 102.0])            # 4-for-1 on bar 2
    b = _px("REV", [1.0, 1.1, 11.0, 10.0], [10.0, 11.0, 11.0, 10.0])                      # 1-for-10 on bar 2
    c = _px("DIV", [100.0, 75.0, 76.0], [74.0, 75.0, 76.0])                               # 26% special dividend
    d = _px("ODD", [170.0, 100.0, 101.0], [100.0, 100.0, 101.0])                          # 1.7: not a standard ratio
    e = _px("AAA", [50.0, 51.0], [50.0, 51.0])
    ev_ = r16.split_events_from_prices(pd.concat([e, d, c, b, a], ignore_index=True))
    got = {(t, dt): k for t, dt, k in zip(ev_["ticker"], ev_["Date"], ev_["k"])}
    assert set(got) == {("FWD", a["Date"][2]), ("REV", b["Date"][2])}
    assert got[("FWD", a["Date"][2])] == pytest.approx(4.0) and got[("REV", b["Date"][2])] == pytest.approx(0.1)
    # the first bar of a ticker never compares with the previous ticker's last bar
    f = pd.concat([_px("A1", [100.0, 100.0], [100.0, 100.0]), _px("A2", [25.0, 25.0], [100.0, 100.0])])
    assert len(r16.split_events_from_prices(f)) == 0


def _asof(rows):
    cols = ["cik", "asof_date", "last_filed", "last_form", "shares", "net_income_ttm", "equity", "revenue_ttm",
            "cfo_ttm", "assets"]
    f = pd.DataFrame(rows, columns=cols)
    for c in ("revenue_ttm_prev", "net_income_ttm_prev", "gross_profit_ttm", "liabilities", "wdil_yoy"):
        f[c] = np.nan
    return f


FA = _asof([
    (1, "2020-02-03", "2020-01-31", "10-K", 100.0, 50.0, 400.0, 900.0, 60.0, 1000.0),
    (1, "2020-05-04", "2020-05-01", "10-Q", 400.0, 50.0, 400.0, 900.0, 60.0, 1000.0),    # filed after the split
    (2, "2020-02-03", "2020-01-31", "20-F", 800.0, 80.0, 500.0, 700.0, 90.0, 2000.0),    # foreign filer
    (3, "2020-02-03", "2020-01-31", "10-K", 50.0, 10.0, 100.0, 300.0, 20.0, 500.0),
    (4, "2020-02-03", "2020-01-31", "40-F/A", 10.0, 1.0, 10.0, 30.0, 2.0, 50.0),
])
CM = pd.DataFrame({"ticker": ["DOM", "ADR", "OTH"], "cik": [1, 2, 3], "valid_from": pd.NaT, "valid_to": pd.NaT})
EV = pd.DataFrame({"ticker": ["DOM", "DOM", "ADR", "DOM~1"],
                   "Date": ["2020-03-16", "2020-06-15", "2020-03-16", "2020-03-02"], "k": [4.0, 0.5, 2.0, 7.0]})


def test_split_factor_window_is_last_filing_to_date():
    rows = pd.DataFrame({"ticker": ["DOM"] * 7 + ["OTH", "NOCIK"],
                         "Date": ["2020-01-10", "2020-03-13", "2020-03-16", "2020-05-01", "2020-05-04", "2020-06-15",
                                  "2020-06-16", "2020-03-20", "2020-03-20"],
                         "cik": [1] * 7 + [3, np.nan]})
    K = r16.split_factor(rows, FA, EV)
    #   before any filing -> 1; before the ex-date -> 1; ex-date -> 4; 05-01: the 10-Q is filed but not yet in
    #   force (asof 05-04) -> still 4; from 05-04 the new filing covers the split -> 1; second split -> 0.5
    assert K.tolist() == [1.0, 1.0, 4.0, 4.0, 1.0, 0.5, 0.5, 1.0, 1.0]
    # segment ids keep their own events (DOM~1's 7-for-1 is not DOM's)
    assert r16.split_factor(pd.DataFrame({"ticker": ["DOM~1"], "Date": ["2020-03-16"], "cik": [1]}), FA, EV)[0] == 7.0
    assert r16.split_factor(rows, FA, EV.iloc[:0]).tolist() == [1.0] * 9


def test_split_factor_compounds_two_splits_between_filings():
    ev2 = pd.DataFrame({"ticker": ["DOM", "DOM"], "Date": ["2020-03-16", "2020-04-01"], "k": [4.0, 3.0]})
    rows = pd.DataFrame({"ticker": ["DOM"], "Date": ["2020-04-10"], "cik": [1]})
    assert r16.split_factor(rows, FA, ev2)[0] == pytest.approx(12.0)


# --------------------------------------------------------------------------- #
# (c) + (d) in the fundamentals block
# --------------------------------------------------------------------------- #
def _rows():
    d = pd.DataFrame({"ticker": ["DOM", "ADR", "OTH", "NEW"], "Date": "2020-03-20",
                      "close_raw": [10.0, 20.0, 30.0, 12.0], "company_close": [10.0, 20.0, 30.0, 12.0],
                      "eligible": True, "log_dollar_volume_20d": [1.0, 2.0, 3.0, 1.1],
                      "ret_vol_20d": [0.2, 0.3, 0.4, 0.21], "return_50d": [0.0, 0.1, 0.2, 0.01],
                      "return_20d": [0.0, 0.1, 0.2, 0.01]})
    return d


def test_foreign_ciks_definition():
    assert r16.foreign_ciks(FA) == frozenset({2, 4})
    assert r16.is_foreign([1, 2, np.nan, 4.0, None], {2, 4}).tolist() == [False, True, False, True, False]


def test_fundamentals_block_without_corrections_is_the_parent():
    df = _rows()
    a, _ = ds.FundamentalsBlock(FA, CM)(df)
    b, _ = r16.R16Fundamentals(FA, CM)(df)
    pd.testing.assert_frame_equal(a, b)


def test_fundamentals_block_split_and_foreign():
    df = _rows()
    base, _ = ds.FundamentalsBlock(FA, CM, impute=False)(df)
    blk = r16.R16Fundamentals(FA, CM, events=EV, foreign=r16.foreign_ciks(FA), impute=False)
    f, _ = blk(df)
    # (d) DOM: 4-for-1 on 03-16, last filing 01-31 -> shares x 4
    assert blk.last_K.tolist() == [4.0, 2.0, 1.0, 1.0]
    assert f.loc[0, "log_mcap"] == pytest.approx(base.loc[0, "log_mcap"] + np.log(4.0))
    assert f.loc[0, "log_mcap"] == pytest.approx(np.log(10.0 * 400.0))
    for c in ("ep", "bp", "sp", "cfp"):
        assert f.loc[0, c] == pytest.approx(base.loc[0, c] / 4.0)
    for c in ("roa", "roe", "accruals", "leverage", "fund_staleness_days"):
        assert f.loc[0, c] == pytest.approx(base.loc[0, c], nan_ok=True)
    # (c) ADR: market-cap fields missing whatever its K; the rest and the EDGAR-record flag stay
    assert f.loc[1, list(gate.R16_MCAP_COLS)].isna().all() and blk.last_foreign.tolist() == [False, True, False, False]
    assert f.loc[1, "roa"] == pytest.approx(base.loc[1, "roa"]) and f.loc[1, "fund_staleness_days"] > 0
    # untouched rows
    pd.testing.assert_series_equal(f.loc[2], base.loc[2])
    assert np.isnan(f.loc[3, "fund_staleness_days"])


def test_foreign_filer_is_no_recipient_and_donates_missing_mcap():
    df = _rows().iloc[[1, 3]].reset_index(drop=True)          # only donor available to NEW: the foreign filer
    f, _ = r16.R16Fundamentals(FA, CM, foreign=r16.foreign_ciks(FA))(df)
    assert f["fund_imputed"].tolist() == [False, True]
    assert f.loc[1, list(gate.R16_MCAP_COLS)].isna().all()    # not the donor's contaminated market cap
    assert f.loc[1, "roa"] == pytest.approx(f.loc[0, "roa"])


# --------------------------------------------------------------------------- #
# (e) insider hot-deck, frame, decisions, metrics
# --------------------------------------------------------------------------- #
def _weekly(n=40, seed=0):
    rng = np.random.default_rng(seed)
    w = pd.DataFrame({"ticker": [f"T{i:02d}" for i in range(n)], "Date": "2024-03-01"})
    for c in r8.HD_MATCH:
        w[c] = rng.normal(size=n)
    for c in ad.INSIDER_COLUMNS:
        w[c] = rng.integers(1, 9, n).astype(float)
    w["cik"] = np.arange(n, dtype=float)
    return w


def test_foreign_filers_are_recipients_not_donors_in_the_insider_hotdeck():
    w = _weekly()
    fo = np.zeros(len(w), dtype=bool)
    fo[:10] = True
    w.loc[fo, ad.INSIDER_COLUMNS] = 0.0                       # "no activity" = non-coverage
    base = r8.insider_hotdeck(w)
    assert (base[fo].to_numpy() == 0).all()                   # as stored: their own zeros
    hd = r8.insider_hotdeck(w.assign(cik=w["cik"].where(~fo)))
    assert (hd[fo].to_numpy() >= 1).all()                     # a domestic donor's vector
    assert np.array_equal(hd[~fo].to_numpy(), w.loc[~fo, ad.INSIDER_COLUMNS].to_numpy())
    dom = {tuple(v) for v in w.loc[~fo, ad.INSIDER_COLUMNS].to_numpy()}
    assert all(tuple(v) in dom for v in hd[fo].to_numpy())


def _frame_inputs(seed=1):
    rng = np.random.default_rng(seed)
    dates = ["2020-03-13", "2020-03-20"]
    tick = ["DOM", "ADR", "OTH", "DUP", "ETN"] + [f"N{i:02d}" for i in range(45)]
    rows = []
    for d in dates:
        for t in tick:
            row = {"ticker": t, "Date": d, "Sector": "a" if hash(t) % 2 else "b", "sector_source": "meta",
                   "company_close": 20.0, "close_raw": 20.0, "return_volatility_20d": 0.3,
                   "adv_usd": float(rng.uniform(3e6, 9e7)), "eligible": True,
                   "fwd_ret_21": float(rng.normal(0, 0.1)), "fwd_ret_30": float(rng.normal(0, 0.1))}
            row.update({c: float(rng.normal()) for c in r16.RAW_TS})
            rows.append(row)
    w = pd.DataFrame(rows)
    w.loc[w["ticker"] == "DUP", "adv_usd"] = 1.0              # the illiquid second class of OTH's issuer
    ciks = {"DOM": 1.0, "ADR": 2.0, "OTH": 3.0, "DUP": 3.0}
    alt = w[["ticker", "Date"]].assign(cik=w["ticker"].map(ciks))
    for c in ad.INSIDER_COLUMNS:
        alt[c] = np.where(alt["cik"].notna(), rng.integers(0, 5, len(alt)), 0).astype(float)
    for c in ad.SI_COLUMNS:
        alt[c] = rng.uniform(0.01, 0.2, len(alt))
    cm = pd.DataFrame({"ticker": ["DOM", "ADR", "OTH", "DUP"], "cik": [1, 2, 3, 3], "valid_from": pd.NaT,
                       "valid_to": pd.NaT})
    return w, alt, cm


def test_build_frame_applies_each_correction():
    w, alt, cm = _frame_inputs()
    feats = r8.feats_for("sn30_altall_hd")
    f0, i0 = r16.build_frame_from(w.copy(), alt, FA, cm, corrections=(), log=lambda *_: None)
    assert len(f0) == len(w) and set(feats) <= set(f0.columns) and i0["cik_mismatch_rows"] == 0
    f1, i1 = r16.build_frame_from(w.copy(), alt, FA, cm, removed=frozenset({"ETN"}), events=EV, log=lambda *_: None)
    assert i1["a_rows"] == 2 and i1["b_rows"] == 2 and i1["c_rows"] == 2 and i1["e_rows"] == 2
    assert i1["d_rows_K"] == 2 and i1["d_rows_adjusted"] == 1        # DOM and ADR on 03-20; ADR is foreign
    assert not f1["ticker"].isin(["ETN", "DUP"]).any() and len(f1) == len(w) - 4
    adr = f1[f1["ticker"] == "ADR"]
    assert (adr[list(gate.R16_MCAP_COLS) + ["si_ratio"]].to_numpy() == 0).all()     # missing -> date mean
    # the raw si_ratio of the split row was divided by K before the z-score
    r0 = r16.build_frame_from(w.copy(), alt, FA, cm, corrections=("d",), events=EV, log=lambda *_: None)[0]
    assert len(r0) == len(w)
    # targets are ranks over the rows that remain
    g = f1[f1["Date"] == "2020-03-20"]
    assert g["target_sn_30"].max() == pytest.approx(1.0) and g["target_sn_30"].min() == pytest.approx(1 / len(g))
    assert f1[feats].notna().all().all()


def test_decide_r16():
    dd = {"fix_book": {"lev": -0.36, "unlev": -0.30}, "fix_all": {"lev": -0.33, "unlev": -0.27}}
    ic = {"fix_all": 0.020, "stored": 0.024}
    sh = {"fix_all": 0.80, "fix_book": 0.82}
    d = gate.decide_r16(True, True, dd, ic, sh)
    assert d["reference"] == "fix_all" and not d["leverage"]["recommend_return_to_1x"]
    assert d["live_artefact"]["eligible_for_later_step"]
    d = gate.decide_r16(False, True, dd, ic, sh)              # check failed -> fix_book is the reference
    assert d["reference"] == "fix_book" and d["leverage"]["recommend_return_to_1x"]
    d = gate.decide_r16(True, False, dd, {}, {})
    assert d["reference"] == "fix_book" and not d["live_artefact"]["eligible_for_later_step"]
    d = gate.decide_r16(True, True, dd, {"fix_all": 0.018, "stored": 0.024}, sh)
    assert not d["live_artefact"]["holdout_ic_ok"] and not d["live_artefact"]["eligible_for_later_step"]
    d = gate.decide_r16(True, True, dd, ic, {"fix_all": 0.78, "fix_book": 0.82})
    assert not d["live_artefact"]["sharpe_excess_ok"]
    both = {"fix_all": {"lev": -0.40, "unlev": -0.36}}
    assert not gate.decide_r16(True, True, both, ic, sh)["leverage"]["recommend_return_to_1x"]
    assert gate.N_TRIALS_R16 == gate.N_TRIALS_R15 + 2 == 117


def test_excess_returns():
    r = pd.Series([0.01, 0.0, -0.01], index=["a", "b", "c"])
    x = r16.excess(r, [0.0504, np.nan, 0.0252])
    assert x.tolist() == pytest.approx([0.01 - 0.0002, 0.0, -0.01 - 0.0001])

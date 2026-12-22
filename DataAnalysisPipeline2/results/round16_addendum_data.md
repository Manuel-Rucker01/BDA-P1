# Round 16 addendum: data rules for corrections (a)-(e), fixed before any trial

Written on 2026-12-22 after the data audit and **before** any Round-16 book, walk-forward or
prediction was computed. It completes `round16_preregistration.md` and changes nothing in it.
Constants: `v3/gate.py`, `R16_*`, `N_TRIALS_R16 = 117`. Code to be written after this commit:
`v3/round16.py`, tests `v3/tests/test_round16.py`.

**What the audit looked at.** `universe/classification.parquet`, `segments.parquet`,
`corporate_actions_*.parquet`, the raw FINRA short-interest files (symbol, issue name, market class,
settlement date only), `fundamentals/{cik_map, fundamentals_asof}.parquet`, the insider event table,
the ticker / date / CIK / ADV / market-cap / price columns of the stored weekly frames and of
`dataset_edgar` (stage A and daily). **Not opened:** any file under `eval/`, any prediction file
under `wf/` (only the parquet schema and the fold log `sn30_altall_hd.json` were read), any book
return, IC or backtest output, and `r5/prep.pkl`.

**Deviation from the pre-registration text.** The pre-registration says this addendum is "committed
and pushed" before the trials. It is committed on the worktree branch before either trial; it is not
pushed, because the engineer running the round was told not to push. The commit order is in the git
history.

"Eligible weekly rows" below = rows of `weekly_mh.parquet` (v3-eligible names on the 514 weekly
decision dates 2017-01-06 .. 2026-11-04; 1,553,696 rows, 8,012 base symbols).

## Reviewer claims: what was confirmed

| claim | result of the audit |
|---|---|
| TVIX, VIIX, ZIV, DSLV, DGLD are `common` / `in_universe` | **Confirmed.** The mechanism is not the one described: the five are *named* rows (source `nasdaq_2018`, name "Credit Suisse AG", reason `name:default_common`), so the ETF-likeness test of `universe.py` (lines 392-400, applied to unnamed rows only) never ran on them. Run on them now, it would not have flagged them either (max abs corr with a named ETF 0.89-0.95, below the 0.95 threshold, vol above 20%). `universe.py` is not changed. |
| the book held TVIX / VIIX in March 2020 | Not checked in the audit (needs book output). The five were eligible on 725 weekly rows, 2017-2020. |
| `dataset.py` 334-335: ADR price times ordinary share count | **Confirmed.** Stored market caps on 2024-06-28: BABA $1.40T (1 ADS = 8 shares), TSM $4.51T (5), TM $2.76T (10), PDD $0.73T (4). Foreign filers that list ordinary shares directly are right (ASML $402B, CHKP $18.6B, SHOP $86B). |
| `risk.py` 124: the risk model already masks those names | **Confirmed** (`panel_from_long(foreign=...)`, set built by `risk.foreign_filers`: any 20-F / 40-F in `fundamentals_asof`). The risk model and `r5/prep.pkl` are therefore left as they are. |
| shares outstanding stale between a split and the next filing | **Confirmed.** 6,253 eligible weekly rows (0.40%, 756 ticker ids) have a split between the last filing and the date; e.g. AAPL 2020-09-04 .. 10-30 (9 weeks at 1/4 of its market cap), TSLA, NVDA, GOOGL, AMZN. |
| insider features of foreign filers change regime in 2026 | **Not confirmed in the research store.** The stored insider table ends 2026-03-31 and the frame's insider features are missing after it; in January-March 2026 5.2-8.1% of foreign-filer rows show 180-day insider activity against 1.4-5.8% in 2018-2025. What is confirmed is the premise of (e): foreign filers are almost absent from Form 4 (at most 5.8% of their rows per year have any activity, against 74-84% for domestic filers), so their "no activity" vector is non-coverage, not information. (e) is applied as pre-registered. |
| the research book can hold two share classes; live removes them | **Confirmed in code**: `round5.universe_mask` has no issuer rule. The live rule is `duplicate_share_classes` in `trading_agent/optimized.py` (not `bot.py`). 26 issuers have two or more eligible classes on the same weekly date (7,096 rows). Whether the book held both: not checked (book output). |
| Sharpe and DSR are on raw returns | **Confirmed** (`evaluation.sharpe`, `deflated_sharpe`: no risk-free rate). |

Found during the audit and **not** fixed (outside (a)-(e)): `altdata.weekly_features` computes the
share count behind `si_ratio` from the daily `log_mcap`, which for names without an EDGAR record is
the hot-deck donor's market cap. Those rows keep their stored `si_ratio`.

## (a) Not common stock

A ticker id (a symbol, or a segment `SYM~k` of a reused symbol) is removed from the research
universe at every date if one of four clauses holds. All use the rows of
`classification.parquet` with `in_universe == True`, one per `fetch_symbol`.

* **a1.** The five pre-registered symbols: TVIX, VIIX, ZIV, DSLV, DGLD.
* **a2. Shared issuer name.** `status == "unknown"`, a verified non-empty `name`, and that exact
  name carried by at least 3 in-universe symbols that are not share classes of one another (share
  classes = all symbols equal on their first `min(len) - 1` characters, e.g. LSXMA / LSXMB / LSXMK).
* **a3. Product name.** A verified `name` that matches (case-insensitive)
  `NextShares|ETMF|STRATS|CorTS|PPLUS|PreferredPlus|\bTr(ust)? Cert|Trust Certificates|\bFD\b|\bBD TR\b|Income Term Trust|Strategic Municipals|Capital Securities|Subunits`
  (exchange-traded managed funds, trust certificates on corporate debt, closed-end funds written
  with the abbreviations `FD` / `BD TR`, capital securities, SPAC sub-units).
* **a4. Unnamed symbols named by FINRA.** For rows with `name_verified == False` (Alpaca gives no
  name): take the issue names of the base symbol in the stored FINRA short-interest files (exchange
  market classes only) whose settlement date lies between the ticker id's first bar and its last
  bar + 31 days; classify the most frequent name (ties: alphabetical) with the pipeline's own
  `universe.classify_name(symbol, name, None)`; remove the id if the class is `etf`, `fund`, `note`
  or `preferred`. Named rows are not re-classified this way (the truncated FINRA name
  "WisdomTree Investments, Inc. C" would wrongly remove the asset manager WETF).

a1-a3 remove every ticker id of the symbol; a4 is per ticker id (its own bar span), so a reused
symbol's earlier company is not removed with a later ETF.

| clause | ticker ids | ever eligible | eligible weekly rows |
|---|---|---|---|
| a1 | 5 | 5 | 725 |
| a2 | 6 (Ivy NextShares: IVENC, IVFGC, IVFVC segments) | 0 | 0 |
| a3 | 20 | 4 (BHK 98, ASG 8, LEO 3, DDT 3) | 112 |
| a4 | 413 | 51 | 1,928 |
| **all** | **444** | **60** | **2,765 (0.18%)** |

Largest a4 names by eligible weeks: JPS 356 (Nuveen preferred fund), FM 327 (iShares frontier ETF),
NHF 141, IBTE 141, IBHE 126, NTG 100, IBTD 88, CTBB 73 (Qwest notes), TBC 59 (AT&T notes), CLIX 55,
IBML 50. Removed rows per year: 2017 365, 2018 448, 2019 437, 2020 352, 2021 230, 2022 266,
2023 273, 2024 173, 2025 119, 2026 102.

Known limits, accepted: 1,272 unnamed ticker ids have no FINRA name inside their bar span (mostly
delisted before June 2018) and stay; closed-end funds and BDCs whose name carries none of the a3
terms stay (BDCs on purpose: they are operating lenders with common stock); royalty trusts stay
(the live filter keeps them too); FINRA names that classify as `trust`, `unit`, `other` stay (BPT,
UNT "UNIT Corporation", DKT).

The full list (444 ids; sha256 of the sorted comma-joined list starts `9e1cac2534ad9783`):

```
ABNG ABNY ACKIT ADDS AED AEH AEMS AFRU AFT AFTY AGF AGRH AIF AIRL AKP ALBG ALUM AMDS AMDU AOTS APB 
APED APXH ARMR ARMU ASG ASUP AUGR AURU AXPG AXUP BAD BCHI BEDZ BHK BIGB BJZ BKNU BLH BLLD BLSG BLSX 
BMAX BNE BOED BOON BPK BRGL~1 BRKD BSMO BTFL BTR BTRN BULU BULX BWEB BYTE CBH CCA CCIA CCRV CELT 
CETF CHB CHIE CHIH CHII CHIK CHIM CHIR CHIS CHIU CHIX CHN CLIA CLIX CLNR CLSZ CMGG CNCG CORX CPI 
CPNX CRMU CTBB CTDD CTU CTX CUBS CVNX CWAI CWII CYB DAG DASX DAT DBS DDEZ DDJP DDP DDT DGLD DIME 
DINE DIP DISO DKNX DKRB DKUP DMF DNI DNNG DOGD DRNL DSLV DTOX DVIN DVRE DVUT DVXB DVXC DVXE DVXF 
DVXK DVXP DVXV DVXY DYFN DYNI DYY EATZ ECCA ECCF ECCW ECCX EDBI EDUT EGPT EICA EICB EICC EIO EIP 
EIV ELIS EMCC EMFM EMI EMTL ENAV ENBA ENPX ENX EOPS EQUL ERNZ ERSX~1 ETHI ETRL EVAV EVXX EWGS FAIL 
FCXG FDHT FDTB FEAT FEDX FEN FINE FINS FIRI FIRS FIVY FLFR FLHK FLIY FM FNGA FNTC FPL FRDD FRDU GCE 
GCIG GDFN GDG GEMG GIGE GJH GJO GJP GJR GJS GJT GLCN GLGG GNRX GRNR GRZZ GSX HART HELS HEUV HEWC 
HEWU HIE HIMY HLXX HOII HONG HOOI HOOZ HTY HWAY HYGI HYLD IBCE IBET IBHE IBIA IBIB IBIC IBML IBTB 
IBTD IBTE IDIV IGEM IHIT IHTA IMLP INSI IPB IPPP IRHG IRL IRVH IVEG IVENC~1 IVENC~2 IVFGC IVFGC~1 
IVFVC~1 IVFVC~3 IVRA IVRS IWFH IWIN IWTR IXSE JAMF~1 JBK JFWD JHA JHAA JMPB JMPD JMPE JPI JPS JPT 
JPX KBDU KCNY KEJI KNGS KNGS~1 KSM KTH KTN LACG LAYS LCDL LCIZ LDRR LEO LGHT LLII LLYZ LMBO LMTS LQ 
LQPE LUX LUXX LYFX LZRD MAKX MAV MCSE MDBX MDLQ MDLX MDVA MFV MHI MIO MNTL MOON MORE MPAY MPL MRND 
MULT NBD NEMG NETX NGE NHF NIWM NNEX NOPE NSPY NTG NUG NVDO NVW NWMX NXPX OCEN OCFS OKLS OKTX OLEM 
OND OPEG ORLG OSCG OYLD PAAU PAK PBRG PBUG PGAL PHT PIY PLOO PONX POTX PRVT~1 PSYK PTEC PULT PXIU 
PYT QCLR QDCC QGBR QQD QQQC QSX QVCC QVCD QWST QYLE RATE RAYS REKT RKTL RNEW ROCI RODI RODI~4 RORO 
RRH RSXJ RUFF SAEF SANE SATG SBTU SBU SBUG SCLS SHPD SJIM SMDY SMZ SOFL SOLX SOVB SPCY SPUN SPXM 
SQY SRPU SSLY STLV SUBS SUPL SVVC TBC TCRW TCRZ TELZ TEUP TFSA THCX TINT TOKE TRES TSEU TSLV TSW 
TUNE TVIX TWEB TYNE UDBI UECG ULTR UPSG USFI VALG VALT VBB VCIF VERS VICE VIIX VIXI VOYX WBAT WGRO 
WMW WNDY WSKY XAIL XBNB XDNA XOMZ XPM XRPK XVUG XWEB XXXX XYLE YBMN YUMY ZETX ZIPP ZIV ZYN
```

**Book** (both trials): at each decision date these ids are taken out of the optimizer universe
(`round5.universe_mask(x, "all")` and not removed). They also leave the SPY-proxy weights, which are
built on that universe. **Dataset** (`fix_all`): their rows are dropped from the eligible weekly
population before cross-sectional features, targets and z-scores are computed.

## (b) Duplicate share classes

The live rule (`optimized.duplicate_share_classes`): among the candidates, tickers with the same
EDGAR CIK are one issuer; the class with the highest 20-session dollar ADV is kept (ties: ticker
ascending), the others are dropped. The research version differs in one point only: the CIK is the
point-in-time one the research already uses (`fundamentals.resolve_cik` on the base symbol and the
date, stored as `cik` in `alt_weekly` / `alt10_weekly`), because the live function reads the
current symbol list (`valid_to` missing). On the last stored date (2026-11-04) the two give the same
21 dropped tickers.

* **Book:** candidates = the optimizer universe after (a); ADV = the book's own `adv` for that date.
* **Dataset** (`fix_all`): candidates = eligible weekly rows after (a); ADV = `adv_usd`.

Affected before (a): 14,187 eligible weekly rows in 7,091 (date, issuer) groups, 26 issuers, 53
tickers; **7,096 rows dropped** (526 in 2017 rising to 931 in 2026). Most dropped weeks: ZG, PBR.A,
NWS 514 each, UA 513, FWONA 511, HEI.A 509, GOOG 492, LEN.B 440, BRK.A 429, FOX 422, CENT 405,
LBTYA 384, BF.A 331. (DDT, 3 rows, leaves through a3 first.)

## (c) Foreign filers / ADRs

* **Foreign filer** = a CIK with at least one row of `fundamentals_asof` whose `last_form` starts
  with `20-F` or `40-F` (amendments included): 1,905 CIKs (1,706 with a 20-F, 251 with a 40-F).
  This is `risk.foreign_filers`' definition. 6-K is not used: it is not among the forms the
  fundamentals builder reads, so it cannot be seen in the store; 6-K is the interim form of the same
  filers that file a 20-F or 40-F annually. A row is foreign when its point-in-time CIK is in that set, at every date (194 of
  the CIKs also filed 10-K / 10-Q at some time; they are treated as foreign throughout).
* **ADR ratio: not available in the stored data.** There is no ratio table. 114 asset names carry a
  free-text phrase ("each representing eight ordinary shares"), the current ratio only, for about
  an eighth of the 953 foreign tickers, and a missing phrase does not tell a 1:1 listing from an
  unknown ratio. So the "set to missing" branch applies to **all** foreign-filer rows, including
  the ones whose stored value happens to be right (40-F filers, direct listings).
* **Set to missing** (before the hot-deck and the z-score): `log_mcap`, `ep`, `bp`, `sp`, `cfp`, and
  `si_ratio` (short interest over the same share count). The other fundamentals and `si_dtc`,
  `si_chg`, `si_age` do not use the share count and are kept.
* **Imputation, unchanged pipeline:** a missing field of a name that has an EDGAR record stays
  missing and becomes 0 (the date's mean) at `core.cross_sectional_zscore`. Foreign filers still
  count as "has an EDGAR record", so they are not hot-deck recipients, and they remain hot-deck
  donors: a name without EDGAR record that draws a foreign donor receives missing values in those
  five fields instead of the donor's contaminated ones.

Affected: **158,943 eligible weekly rows (10.2%)**, 953 tickers, 946 CIKs (7.3% of rows in 2017,
14.3% in 2026); 145,474 of them carry an own (not hot-decked) stored `log_mcap`; 136,500 a stored
`si_ratio`.

## (d) Splits

* **Split ratio from prices.** For consecutive bars of a ticker id in `dataset_edgar/stage_a`,
  `k = (close_raw[t-1] / close_raw[t]) / (company_close[t-1] / company_close[t])` (2 for a 2-for-1
  split, 0.1 for a 1-for-10 reverse split). The stored adjusted close is also dividend-adjusted, so
  every cash dividend gives a `k` slightly above 1 and special dividends and spin-offs give larger
  ones. A bar is a split ex-date when
  * `k <= 1/1.45` (reverse split; a dividend cannot produce `k < 1`), or
  * `k >= 1.45` and `k` is within 1.5% of one of 3/2, 2, 5/2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25,
    30, 40, 50, 100.

  Smaller forward events (5-for-4, 10% stock dividends) are not corrected: they cannot be told from
  special cash dividends in the prices, and the error they leave is at most 0.37 in `log_mcap`.
  Cross-check against the stored Alpaca corporate actions (used for validation only): 2,860 price
  events match a listed split within 5 days and 99.4% of those agree on the ratio within 2%. In
  2020-2026 a forward jump matches a listed split in 12 of 128 cases for `k` in [1.2, 1.45) and in
  5 of 49 for `k` in [1.55, 1.95), against 37 of 65 around 1.5 and 59 of 68 around 2; 140 forward
  jumps of 1.45 or more are not near a standard ratio and are not treated as splits.
* **Events:** 3,383 on 2,166 ticker ids (325 forward, 3,058 reverse), 2016-2026.
* **Adjustment.** For a row (ticker, date) with an EDGAR record, shares outstanding are multiplied
  by `K` = the product of `k` over the ticker id's split ex-dates `E` with
  `last_filed < E <= date`, where `last_filed` is the filing date of the `fundamentals_asof` row in
  force at that date ("next filing" = the next row of that CIK). So `log_mcap += ln K`;
  `ep`, `bp`, `sp`, `cfp` and `si_ratio` are divided by `K`. `net_issuance_12m` is not touched (the
  pre-registration names shares outstanding; the issuance feature is built from a restated
  weighted-average count where one exists).
* Order: (c) wins. A foreign-filer row is missing whatever its `K`.

Affected: 6,253 eligible weekly rows (756 ticker ids) have `K != 1`; **3,246 of them (514 ticker
ids) are not foreign filers and are adjusted** (1,184 forward, 2,062 reverse). Validation on share
counts only: for 2,020 events with a filing before and after, the next filing's share count is
within 30% of `k` times the previous one in 83% of forward and 40% of reverse splits (reverse
splits of micro-caps come with large issuance), and within 30% of the *unadjusted* previous count
in 12%.

## (e) Foreign-filer insider block

For the Round-8 insider hot-deck (`round8.insider_hotdeck`) a foreign-filer row (definition of (c))
has no CIK at every date: it receives the insider vector of a same-date donor with a CIK that is
not a foreign filer, and it is not a donor. Nothing else in the hot-deck changes (k = 5, match
columns, hash). Affected: the same **158,943 eligible weekly rows**.

## How `fix_all`'s frame is built

Only the weekly decision dates are rebuilt; nothing in the data store is overwritten (new files
carry the prefix `r16_`).

1. Eligible rows on weekly dates from `dataset_edgar/daily` (raw per-ticker features, sector,
   labels, ADV, prices). Sectors and proxy-sector assignments are the stored ones.
2. (a), then (b): rows dropped.
3. `core.add_cross_sectional_features` over the remaining rows (sector means and ranks).
4. Fundamentals from `fundamentals_asof` through the pipeline's own
   `fundamentals.fundamental_features` with the split factor `K` of (d), then (c), then the
   pipeline's hot-deck (`dataset.FundamentalsBlock`, same K = 5, match columns and hash).
5. Targets with `dataset.add_targets` over the remaining rows; multi-horizon labels are the stored
   ones. The model target is `target_sn_30`, as before.
6. `si_ratio`: the stored raw value, set to missing by (c) or divided by `K` by (d); `si_dtc`,
   `si_chg`, `si_age` and the raw insider counts are the stored ones (`alt_weekly.parquet`).
7. (e), the Round-8 insider hot-deck, then per-date z-scores of all 65 features
   (`core.cross_sectional_zscore`), exactly as `round8.build_frame`.
8. `train.walk_forward` with `round8.feats_for("sn30_altall_hd")` (the same 65 columns), target
   `target_sn_30`, the stored calendar, test years 2019-2026, embargo 40 sessions, 52-week
   validation tail, LightGBM + XGBoost + CatBoost with `train.MODEL_PARAMS`, seed 42, 8 threads.

Engineering checks on this path (not trials, no new result is looked at): with every correction
off the builder must give back the stored `weekly_dataset_r8.parquet` features (float32 inputs, so
to a tolerance, reported), and the walk-forward on the stored frame is compared with the stored
`sn30_altall_hd` predictions to measure how reproducible the training is on this machine. Neither
blocks the trials; both are reported.

## Books, metrics and decisions (implementation choices)

* **Levered (1.25x):** `round13.run_book("lev125")` arithmetic. **Unlevered (1.0x):**
  `round13.run_book("earn_blackout")` arithmetic (the sleeve as the paper bot trades it with
  `BDA_LEVERAGE=1`). "As stored" = `r13_lev125_daily` and `r13_earn_blackout_daily`. The risk
  model, cost inputs, blackout inputs and DTB3 file are the stored ones for every book; `fix_all`
  changes the predictions (and the trailing IC computed from them) only.
* **Engineering check:** the Round-16 runner with no correction against `r13_lev125_daily`
  (required, 1e-9, on `ret`) and against `r13_earn_blackout_daily` (reported).
* **Excess-return basis:** daily return minus `DTB3 / 252`, DTB3 = `round11.load_rates` (the
  latest observation dated before the session). SPY the same.
* **DSR at N = 117:** dispersion from the 109 booked Sharpe ratios of Rounds 1-15 plus the two
  1.25x trial books (111 values, raw basis, for both bases). The 1.0x books are reported variants
  of the same two trials, not further trials.
* **Turnover:** mean one-way turnover per monthly rebalance (`turnover_m`, as in earlier rounds).
* **Holdout IC:** the "holdout IC proxy" of Rounds 8-15: mean weekly Spearman IC of the 2026-fold
  walk-forward predictions against the stored 30-session forward return over the gate-c window,
  for `fix_all` on its own rows and for the stored `sn30_altall_hd` on its own rows (the decision
  rule's comparison); the stored signal restricted to `fix_all`'s rows is reported as well.
* **Gate:** `gate.evaluate_gate` + the IR-vs-SPY row, thresholds unchanged, raw basis, per book.
* **Decisions:** computed by `gate.decide_r16` from the pre-registration's three rules and written
  to `gate_r16.json`. Reported only; nothing is changed in the live bot, in `ops/` or in any
  workflow.
* No rule, threshold or hyper-parameter in this file is changed after this commit. One run per
  trial; a re-run after an engineering crash is reported as such.

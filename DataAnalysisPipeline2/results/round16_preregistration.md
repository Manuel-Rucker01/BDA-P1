# Round 16 pre-registration: repaired baseline (data and universe corrections)

Written and committed **before** any Round-16 book or walk-forward was run.
Two trials, no parameter sweep. Cumulative trial count becomes **N = 117**
(115 through Round 15 + 2). Constants to be added to `v3/gate.py` as `R16_*`.
Code (to be written after this commit): `v3/round16.py`, tests
`v3/tests/test_round16.py`.

## Motivation

An independent review on 2026-12-22 (read-only, a different model from the one
that built the pipeline) reported defects that bias the reported history of the
paper book (`lev125`: Round-13 constant 1.25x on the Round-11 `earn_blackout`
sleeve, signal `sn30_altall_hd`). Two were re-checked by hand before this
document was written:

* `universe/classification.parquet` holds TVIX, VIIX, ZIV, DSLV and DGLD
  (exchange-traded notes, name "Credit Suisse AG", status `unknown`) as
  `cls == common`, `in_universe == True`.
* the live executor floors orders to whole shares (fixed in bb47062; live only).

Reported but not yet re-checked by the author of this document:

1. the book held TVIX / VIIX in March 2020; zeroing their P&L without
   re-optimising moves `lev125` from Sharpe 0.977 / max DD -33.97% to about
   0.942 / -36.2%;
2. foreign filers (ADRs): `dataset.py` multiplies the ADR price by the ordinary
   share count, so `log_mcap` and the price ratios built on it (`ep`, `bp`,
   `sp`, `cfp`), and `si_ratio`, are wrong for those names;
3. shares outstanding are stale between a split and the next filing;
4. insider features of foreign filers change regime in 2026 (Form 4 coverage);
5. the research book could hold two share classes of one issuer; live removes them;
6. Sharpe and DSR are computed on raw returns, not in excess of the T-bill rate.

Round 16 does not test an idea. It replaces a contaminated reference with a
corrected one, so that every later comparison is made against the right numbers.

## Data definitions are fixed in an addendum BEFORE any trial

The exact rules for (a)-(e) below need an audit of the stored tables
(classification names, share-count series, filer type). That audit may look at
symbol names, issuer names, filing forms, share counts, prices and volumes. It
must NOT look at any book return, prediction, IC or backtest output. Its result
is written to `results/round16_addendum_data.md` (rules + the list of affected
symbols / row counts) and committed and pushed before either trial is run. The
rules may not be changed after that commit.

(a) **Not common stock.** Remove from the research universe every symbol that
    is an exchange-traded note or other product rather than an operating
    company's equity, starting from the five symbols above and extending by a
    rule on the classification table (for example: `status == unknown` symbols
    whose `name` is a bank or note issuer shared by several unrelated symbols).
(b) **Duplicate share classes.** One line per issuer on each decision date,
    with the same rule the live bot applies.
(c) **Foreign filers / ADRs.** Market capitalisation and every feature derived
    from it are set to missing (then imputed exactly as the pipeline already
    imputes a missing fundamental), unless an ADR ratio is available in the
    stored data, in which case the corrected value is used. The addendum states
    which, and how a foreign filer is identified (filing forms 20-F / 40-F / 6-K).
(d) **Splits.** Shares outstanding between a split's ex-date and the next
    filing are adjusted by the split ratio implied by the stored raw and
    adjusted prices.
(e) **Foreign-filer insider block.** Treated as "no CIK" at every date (so the
    Round-8 hot-deck applies), because these filers were outside Form 4 for
    almost all of the training period.

## Trials

Both use the Round-13 `lev125` machinery unchanged (spec `R5_COMMON +
mv_abs_all`, earnings blackout, stock costs, financing at DTB3 + 1%/yr on the
borrowed amount, constant 1.25x), evaluation period 2019-02 .. 2026-11, and are
also reported unlevered (1.0x).

1. **`fix_book`** — stored `sn30_altall_hd` predictions, no retraining. Only the
   book-level corrections (a) and (b): removed symbols cannot be held.
2. **`fix_all`** — corrections (a)-(e) applied to the dataset, the walk-forward
   retrained with the same folds, features, models, hyper-parameters and seed as
   `sn30_altall_hd`, then the same book as `fix_book`.

Engineering check (not a trial): the Round-16 runner with no correction must
reproduce the stored `lev125` daily series to 1e-9.

## Reporting

For `lev125` as stored, `fix_book` and `fix_all`, levered and unlevered: CAGR,
Sharpe, max drawdown, IR vs SPY, turnover, DSR at N = 117, and holdout IC for
`fix_all`. Every Sharpe and DSR is reported on **both** bases: raw returns (as
in Rounds 1-15) and returns in excess of DTB3 (previous session). The gate
thresholds are not changed in this round; from Round 17 on the excess-return
basis is the one that counts. SPY is reported on both bases as well.

## Decisions fixed in advance

* **Reference.** If `fix_all` completes and the engineering check passes, it
  becomes the incumbent for every later round, whether its numbers are better or
  worse than the stored ones. If it cannot be completed, `fix_book` is.
* **Leverage on paper.** Round 13 adopted 1.25x on the condition max DD >= -35%.
  If the new reference at 1.25x has max DD < -35% while at 1.0x it is >= -35%,
  the recommendation to the account owner is to return the paper bot to 1.0x.
  The change itself is the owner's decision and is not made by this round.
* **Live artefact.** The retrained `fix_all` model replaces the live artefact
  only in a later, separate step, and only if its holdout IC is >= the stored
  model's holdout IC - 0.005 and the `fix_all` book's excess-return Sharpe is
  >= `fix_book`'s - 0.03; the live feature path must first be shown to match the
  corrected research features on a common date. Round 16 itself changes nothing
  in the live bot.
* No other use of the results. In particular no rule in (a)-(e) is revisited
  after seeing them.

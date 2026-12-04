"""Public dashboard data (read-only, stdlib only).

Reads the PAPER account 'monthly' and SPY from Alpaca and writes ``data.json``
for ops/site/index.html. The account's daily values are kept by this script
(``--prev`` = the last data.json, else ops/site/seed_curve.json): each run
upserts the current session's point, so nothing depends on how Alpaca dates its
portfolio history. SPY is rebuilt from split/dividend-adjusted daily bars
(SIP, >= 16 minutes old: allowed on the free plan).

    python ops/site/build_data.py --prev _data/data.json --out _data/data.json

Never prints or writes credentials or the account number.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TRADING = "https://paper-api.alpaca.markets/v2"
DATA = "https://data.alpaca.markets/v2"
START = "2026-11-06"        # first rebalance of the paper account
BASE = 100000.0             # starting equity
DD_LIMIT = float(os.environ.get("BDA_DRAWDOWN_LIMIT_PCT", "15"))


def _keys() -> tuple[str, str]:
    k, s = os.environ.get("ALPACA_API_KEY_MONTHLY"), os.environ.get("ALPACA_SECRET_KEY_MONTHLY")
    if k and s:
        return k, s
    env = {}
    p = os.path.join(REPO, "DataAnalysisPipeline2", "trading_agent", ".env")
    for line in open(p):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            a, b = line.split("=", 1)
            env[a.strip()] = b.strip().strip('"').strip("'")
    return env["ALPACA_API_KEY_MONTHLY"], env["ALPACA_SECRET_KEY_MONTHLY"]


def _get(url: str, keys: tuple[str, str]):
    req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": keys[0], "APCA-API-SECRET-KEY": keys[1]})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def spy_closes(keys, now: dt.datetime) -> dict:
    """{session date: adjusted close} from START; today's bar is ~16 min delayed."""
    end = (now - dt.timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out, token = {}, None
    while True:
        url = (f"{DATA}/stocks/SPY/bars?timeframe=1Day&start={START}&end={end}&feed=sip&limit=1000"
               f"&adjustment=all" + (f"&page_token={token}" if token else ""))
        j = _get(url, keys)
        for b in j.get("bars") or []:
            out[b["t"][:10]] = float(b["c"])
        token = j.get("next_page_token")
        if not token:
            return out


def last_rebalance() -> dict:
    try:
        line = open(os.path.join(REPO, "ops", "rebalance_log.md")).read().strip().splitlines()[-1]
        cells = [c.strip() for c in line.split("|")]
        res = json.loads(cells[3]).get("result", {})
        return {"fecha": cells[1][:10], "ordenes": res.get("submitted"), "fallidas": res.get("failed"),
                "senal": res.get("signal")}
    except Exception:  # noqa: BLE001 -- the log is optional context
        return {}


def build(prev: dict | None, keys=None, now: dt.datetime | None = None) -> dict:
    keys = keys or _keys()
    now = now or dt.datetime.now(dt.timezone.utc)
    acct, clock = _get(f"{TRADING}/account", keys), _get(f"{TRADING}/clock", keys)
    positions = _get(f"{TRADING}/positions", keys)
    spy = spy_closes(keys, now)
    equity, last_eq = float(acct["equity"]), float(acct["last_equity"])
    ny_today = clock["timestamp"][:10]
    sessions = sorted(spy)

    curve = {r["fecha"]: float(r["cuenta"]) for r in (prev or {}).get("curva", [])}
    if not curve:
        with open(os.path.join(HERE, "seed_curve.json")) as f:
            curve = {r["fecha"]: float(r["cuenta"]) for r in json.load(f)}
    if ny_today in spy:                       # a session today (open, or already closed)
        curve[ny_today] = equity
        prior = [d for d in sessions if d < ny_today]
        if prior:
            curve[prior[-1]] = last_eq        # official previous close
    elif sessions:
        curve.setdefault(sessions[-1], equity)

    spy0 = spy[sessions[0]]
    rows = [{"fecha": d, "cuenta": round(curve[d], 2), "sp500": round(BASE * spy[d] / spy0, 2)}
            for d in sessions if d in curve]
    last, prev_row = rows[-1], (rows[-2] if len(rows) > 1 else None)
    peak = max(r["cuenta"] for r in rows)
    month = last["fecha"][:7]
    before = [r for r in rows if r["fecha"][:7] < month]
    m0 = before[-1] if before else {"cuenta": BASE, "sp500": BASE}
    pct = lambda a, b: round((a / b - 1) * 100, 2)  # noqa: E731
    long_mv = float(acct["long_market_value"])
    pos = sorted(({"ticker": p["symbol"], "peso_pct": round(float(p["market_value"]) / equity * 100, 2),
                   "valor_usd": round(float(p["market_value"])),
                   "resultado_pct": round(float(p["unrealized_plpc"]) * 100, 1),
                   "hoy_pct": round(float(p.get("change_today") or 0) * 100, 1)} for p in positions),
                 key=lambda r: -r["peso_pct"])
    return {
        "actualizado_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mercado_abierto": bool(clock["is_open"]),
        "proxima_apertura": clock.get("next_open"),
        "inicio": {"fecha": START, "usd": BASE},
        "valor_usd": round(equity, 2),
        "total": {"cuenta_pct": pct(last["cuenta"], BASE), "sp500_pct": pct(last["sp500"], BASE)},
        "hoy": ({"fecha": last["fecha"], "cuenta_pct": pct(last["cuenta"], prev_row["cuenta"]),
                 "sp500_pct": pct(last["sp500"], prev_row["sp500"])} if prev_row else None),
        "mes": {"mes": month, "cuenta_pct": pct(last["cuenta"], m0["cuenta"]),
                "sp500_pct": pct(last["sp500"], m0["sp500"])},
        "caida": {"desde_max_pct": round((1 - last["cuenta"] / peak) * 100, 2), "maximo_usd": round(peak),
                  "limite_pct": DD_LIMIT},
        "apalancamiento": round(long_mv / equity, 3),
        "prestamo_usd": round(max(-float(acct["cash"]), 0)),
        "rebalanceo": last_rebalance(),
        "curva": rows,
        "posiciones": pos,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prev = None
    if a.prev and os.path.exists(a.prev):
        try:
            prev = json.load(open(a.prev))
        except ValueError:
            prev = None
    d = build(prev)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    os.replace(tmp, a.out)
    print(f"ok {d['actualizado_utc']} open={d['mercado_abierto']} equity={d['valor_usd']} rows={len(d['curva'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

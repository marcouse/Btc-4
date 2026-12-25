import streamlit as st
import ccxt, requests, pandas as pd, numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="BTC Prediction Lab", page_icon="₿", layout="wide")
st.title("₿ BTC Prediction Lab")
st.caption("BTC analysis + Polymarket US public markets • Read-only • v0.5")

st.warning("Exchange prices are predictive proxies only. Your Polymarket US BTC contract screenshot specifies CF Benchmarks BRTI settlement; this app does not ingest BRTI.")

BASE = "https://gateway.polymarket.us"
HEADERS = {"User-Agent": "BTC-Prediction-Lab/0.4", "Accept": "application/json"}

def api_get(path, params=None):
    r = requests.get(BASE + path, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()

def unpack_market_rows(payload):
    """Accept documented list response and common wrapped response shapes."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("markets", "data", "results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                for nested in ("markets", "items", "results"):
                    if isinstance(value.get(nested), list):
                        return value[nested]
    return []

def get_markets():
    # Page through the public crypto inventory. The API may return a full page
    # of hand-listed futures before the short-horizon typed asset-price markets.
    rows=[]; raw_pages=[]; page_size=200
    for offset in range(0, 1200, page_size):
        payload = api_get("/v1/markets", {
            "categories": "crypto", "active": "true", "closed": "false",
            "archived": "false", "limit": page_size, "offset": offset
        })
        batch=unpack_market_rows(payload)
        raw_pages.append(payload)
        rows.extend(batch)
        if len(batch) < page_size:
            break
    btc_typed=[]
    for m in rows:
        terms=m.get("assetPriceTerms") or {}
        asset=terms.get("asset") or {}
        symbol=str(asset.get("symbol", "")).lower()
        index=str(terms.get("indexSymbol", "")).upper()
        mtype=str(terms.get("marketType", "")).upper()
        if symbol == "btc" and "UP_DOWN" in mtype:
            item=dict(m)
            item["_matchedIndexSymbol"]=index
            btc_typed.append(item)
    # Keep BRTI BTC UP/DOWN contracts as the only selectable contracts.
    # Horizon is displayed and checked separately; never silently pick a 15m/1h.
    brti=[m for m in btc_typed if m.get("_matchedIndexSymbol") == "BRTI"]
    return brti, btc_typed, rows, raw_pages

@st.cache_data(ttl=10, show_spinner=False)
def cached_markets():
    return get_markets()

@st.cache_data(ttl=8, show_spinner=False)
def get_bbo(slug):
    return api_get(f"/v1/markets/{slug}/bbo")

@st.cache_data(ttl=8, show_spinner=False)
def get_book(slug):
    return api_get(f"/v1/markets/{slug}/book")

@st.cache_data(ttl=3, show_spinner=False)
def get_reference_history(start_ts, end_ts):
    """Public Polymarket US reference-asset BTC OHLC series at 1-second buckets."""
    r = requests.get(
        BASE + "/v1/asset-prices/history",
        params={
            "assets": "crypto:btc",
            "from": str(int(start_ts)),
            "to": str(int(end_ts)),
            "bucket": "ASSET_PRICE_BUCKET_1S",
        },
        headers=HEADERS, timeout=15,
    )
    r.raise_for_status()
    payload = r.json()
    series = payload.get("series", []) if isinstance(payload, dict) else []
    for item in series:
        asset = item.get("asset") or {}
        if str(asset.get("symbol", "")).lower() == "btc":
            candles = item.get("candles", []) or []
            rows = []
            for candle in candles:
                try:
                    rows.append({
                        "timestamp": int(candle["timestamp"]),
                        "close": float(candle["close"]),
                        "tick_count": int(candle.get("tickCount", candle.get("tick_count", 0)) or 0),
                    })
                except (KeyError, TypeError, ValueError):
                    continue
            return rows, item
    return [], {}

@st.cache_data(ttl=10)
def load_crypto():
    errors=[]
    for eid,sym in [("coinbase","BTC/USD"),("kraken","BTC/USD"),("binance","BTC/USDT")]:
        try:
            ex=getattr(ccxt,eid)({"enableRateLimit":True,"timeout":12000})
            candles=ex.fetch_ohlcv(sym,timeframe="1m",limit=180)
            book=ex.fetch_order_book(sym,limit=20); trades=ex.fetch_trades(sym,limit=200)
            df=pd.DataFrame(candles,columns=["timestamp","open","high","low","close","volume"])
            if len(df)<55: raise RuntimeError("Insufficient candle history")
            return df,book,trades,eid,sym
        except Exception as e: errors.append(f"{eid}: {str(e)[:120]}")
    raise RuntimeError("All exchange sources failed: "+" | ".join(errors))

def score(df,book,trades):
    c=df.close; e9=c.ewm(span=9,adjust=False).mean(); e21=c.ewm(span=21,adjust=False).mean(); e50=c.ewm(span=50,adjust=False).mean()
    d=c.diff(); g=d.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); l=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rsi=(100-100/(1+g/l.replace(0,np.nan))).fillna(50)
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); ms=macd.ewm(span=9,adjust=False).mean()
    tr=pd.concat([df.high-df.low,(df.high-df.close.shift()).abs(),(df.low-df.close.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False).mean(); va=df.volume.rolling(30).mean().iloc[-1]
    vr=float(df.volume.iloc[-1]/va) if va and va>0 else 1
    trend=(.5 if e9.iloc[-1]>e21.iloc[-1] else -.5)+(.5 if e21.iloc[-1]>e50.iloc[-1] else -.5)
    mom=float(np.clip((rsi.iloc[-1]-50)/15,-1,1)); mn=float(np.clip((macd-ms).iloc[-1]/max(float(atr.iloc[-1]),1e-9)*8,-1,1))
    vw=(df.close*df.volume).tail(30).sum()/max(df.volume.tail(30).sum(),1e-9); vws=1 if c.iloc[-1]>vw else -1
    vd=float(np.sign(df.close.iloc[-1]-df.open.iloc[-1])*np.clip((vr-1)/2,0,1))
    hi=float(df.high.iloc[-21:-1].max()); lo=float(df.low.iloc[-21:-1].min()); pos=(float(c.iloc[-1])-lo)/max(hi-lo,1e-9)
    structure=.7 if pos>.75 else -.7 if pos<.25 else float((pos-.5)*1.2)
    bq=sum(float(x[1]) for x in book.get("bids",[])[:10]); aq=sum(float(x[1]) for x in book.get("asks",[])[:10]); bi=(bq-aq)/max(bq+aq,1e-9)
    buy=sum(float(t.get("amount") or 0) for t in trades if t.get("side")=="buy"); sell=sum(float(t.get("amount") or 0) for t in trades if t.get("side")=="sell")
    ti=(buy-sell)/max(buy+sell,1e-9); tech=100*(.25*trend+.2*mom+.15*mn+.15*vws+.1*vd+.15*structure); flow=50*bi+50*ti
    return {"price":float(c.iloc[-1]),"rsi":float(rsi.iloc[-1]),"volume":vr,"atr":float(atr.iloc[-1]),
            "scalp":float(np.clip(.65*(.8*tech+.2*flow)+.35*flow,-100,100)),
            "settle":float(np.clip(.8*tech+.2*flow,-100,100)),"ema9":float(e9.iloc[-1]),
            "ema21":float(e21.iloc[-1]),"ema50":float(e50.iloc[-1]),"high":hi,"low":lo}

def amount(v):
    if isinstance(v,dict): return v.get("value")
    return v

def fmt_time(v):
    if not v: return "Not supplied"
    try: return datetime.fromisoformat(v.replace("Z","+00:00")).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception: return str(v)

try:
    df,book,trades,ex,sym=load_crypto(); s=score(df,book,trades)
    st.success(f"Crypto data connected: {ex.upper()} • {sym}")
    st.caption("Updated "+datetime.now(timezone.utc).strftime("%H:%M:%S UTC"))
    a,b,c=st.columns(3); a.metric("BTC proxy",f"${s['price']:,.2f}"); b.metric("RSI",f"{s['rsi']:.1f}"); c.metric("Volume / avg",f"{s['volume']:.2f}x")
    a,b=st.columns(2); a.metric("Scalp 30–90s",f"{s['scalp']:+.1f}/100","UP bias" if s["scalp"]>=18 else "DOWN bias" if s["scalp"]<=-18 else "Neutral")
    b.metric("Exchange trend score",f"{s['settle']:+.1f}/100","UP bias" if s["settle"]>=18 else "DOWN bias" if s["settle"]<=-18 else "Neutral")
    st.caption("Uncalibrated exchange-based heuristic scores only; not probabilities, not BRTI settlement values, and not trade instructions.")
    ch=df.copy(); ch.index=pd.to_datetime(ch.timestamp,unit="ms",utc=True); st.line_chart(ch.close.tail(90),height=240)
except Exception as e:
    st.error("Crypto data unavailable"); st.code(str(e))

st.divider()
st.header("Polymarket US — BTC contracts")
st.caption("Uses the documented public GET /v1/markets endpoint with crypto/active filters; no account credentials.")
try:
    markets, btc_typed, all_rows, raw_pages=cached_markets()
    if not markets:
        st.warning("No active BTC UP/DOWN contract explicitly marked with BRTI was found in the pages checked. No similarly named market has been substituted.")
        with st.expander("Discovery diagnostics"):
            st.write("Crypto market records scanned:",len(all_rows))
            st.write("Typed BTC UP/DOWN records found:",len(btc_typed))
            st.write("BTC UP/DOWN index symbols:",sorted(set(m.get("_matchedIndexSymbol", "") for m in btc_typed)))
            if btc_typed:
                st.write("Typed BTC candidates (horizon and market type):")
                st.dataframe([{"question":m.get("question"),"slug":m.get("slug"),"index":m.get("_matchedIndexSymbol"),"horizon":(m.get("assetPriceTerms") or {}).get("horizon"),"windowEnd":(m.get("assetPriceTerms") or {}).get("windowEnd")} for m in btc_typed], use_container_width=True)
            st.write("First page response shape:")
            st.json(raw_pages[0] if raw_pages else {})
    else:
        labels=[]
        for m in markets:
            t=m.get("assetPriceTerms") or {}
            horizon=t.get("horizon") or "unknown window"
            end=t.get("windowEnd") or m.get("endDate") or "expiry unknown"
            labels.append(f"{m.get('question') or m.get('title') or m.get('slug')} • {horizon} • ends {end}")
        idx=st.selectbox("Select BTC contract (BRTI only)",range(len(markets)),format_func=lambda i:labels[i])
        m=markets[idx]; terms=m.get("assetPriceTerms") or {}; slug=m.get("slug")
        horizon=str(terms.get("horizon") or "").lower()
        st.caption("Contract is BRTI-indexed. Verify the displayed horizon matches the 5-minute contract you intend to analyze.")
        st.subheader(m.get("question") or m.get("title") or slug)
        st.write("**Market status:**",m.get("status")," • Active:",m.get("active")," • Closed:",m.get("closed"))
        st.write("**Window:**",fmt_time(terms.get("windowStart")),"→",fmt_time(terms.get("windowEnd")))
        st.write("**Settlement index:**",terms.get("indexSymbol") or "Not supplied")
        st.write("**Horizon:**",terms.get("horizon") or "Not supplied")
        st.write("**Typed market format:**",terms.get("marketType") or "Not supplied")
        st.write("**Asset:**",(terms.get("asset") or {}).get("symbol") or "Not supplied")
        st.write("**Opening reference (priceToBeat):**",amount(terms.get("priceToBeat")) or "Not stamped")
        st.write("**Official settlement price:**",amount(terms.get("settlementPrice")) or "Not settled")

        st.subheader("Polymarket BTC reference-price monitor")
        st.caption("Uses Polymarket US public 1-second BTC reference-price candles. The rolling average is indicative; it is not represented as the contract's final settlement average.")
        try:
            now_ts = datetime.now(timezone.utc).timestamp()
            window_end_raw = terms.get("windowEnd")
            window_end_dt = datetime.fromisoformat(window_end_raw.replace("Z", "+00:00")) if window_end_raw else None
            seconds_left = (window_end_dt.timestamp() - now_ts) if window_end_dt else None
            hist_start = int(now_ts - 65)
            hist_end = int(now_ts)
            rows, series_meta = get_reference_history(hist_start, hist_end)
            if rows:
                recent = rows[-60:]
                avg60 = sum(x["close"] for x in recent) / len(recent)
                latest = rows[-1]["close"]
                st.metric("Latest BTC reference price", f"${latest:,.2f}")
                st.metric("Rolling 60-second reference average", f"${avg60:,.2f}", f"{len(recent)} one-second candles")
                opening = amount(terms.get("priceToBeat"))
                if opening is not None:
                    try:
                        opening = float(opening)
                        delta = avg60 - opening
                        pct = delta / opening * 100 if opening else 0.0
                        c1, c2 = st.columns(2)
                        c1.metric("PriceToBeat", f"${opening:,.2f}")
                        c2.metric("Rolling avg vs. open", f"{delta:+,.2f}", f"{pct:+.4f}%")
                        if seconds_left is not None and seconds_left <= 60 and seconds_left >= 0:
                            st.info("Inside the final 60 seconds: the rolling average is an evolving estimate of the closing window, not the completed settlement value.")
                        elif seconds_left is not None and seconds_left < 0:
                            st.info("This contract window has ended. Check the market's official settlement field; do not use the live rolling average as the result.")
                        else:
                            st.info("Indicative position versus PriceToBeat: " + ("ABOVE (UP-side indication)" if delta >= 0 else "BELOW (DOWN-side indication)"))
                    except (TypeError, ValueError):
                        st.warning("The market's priceToBeat value was not numeric.")
                else:
                    st.warning("Opening priceToBeat has not been stamped by Polymarket yet. The app will not invent an opening reference.")
                chart_df = pd.DataFrame(rows)
                chart_df["time"] = pd.to_datetime(chart_df["timestamp"], unit="s", utc=True)
                st.line_chart(chart_df.set_index("time")["close"], height=200)
                st.caption(f"Reference feed returned {len(rows)} one-second candles. Empty-second candles may carry the previous close; tick counts are available from the API.")
            else:
                st.warning("Polymarket's public BTC reference-price endpoint returned no candles for this interval.")
        except Exception as ref_error:
            st.warning("Polymarket BTC reference-price history is temporarily unavailable.")
            st.caption(str(ref_error)[:250])
        st.write("**Minimum qty / tick:**",m.get("minimumTradeQty"),"/",m.get("orderPriceMinTickSize"))
        st.write("**Market rules:**",m.get("rulesDisclaimer") or "Open market details in Polymarket to inspect full rules.")
        if slug:
            try:
                bbo=get_bbo(slug); md=bbo.get("marketData",bbo) if isinstance(bbo,dict) else {}
                a,b,c=st.columns(3)
                a.metric("Best bid",amount(md.get("bestBid")) or "—")
                b.metric("Best ask",amount(md.get("bestAsk")) or "—")
                c.metric("Last trade",amount(md.get("lastTradePx")) or "—")
                with st.expander("Order book"):
                    st.json(get_book(slug))
            except Exception as e: st.warning("BBO/book lookup failed"); st.code(str(e))
        with st.expander("Selected contract raw data"): st.json(m)
except Exception as e:
    st.error("Polymarket US market request failed"); st.code(str(e))

st.info("Important: the Polymarket market record's typed assetPriceTerms and indexSymbol are authoritative metadata for identifying the contract. Do not use a generic spot exchange as the settlement source. Your screenshot's rules specify BRTI 60-second averaging.")
if st.button("Refresh all data"):
    st.cache_data.clear(); st.rerun()

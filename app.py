import streamlit as st
import ccxt, requests, pandas as pd, numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="BTC Prediction Lab", page_icon="₿", layout="wide")
st.title("₿ BTC Prediction Lab")
st.caption("BTC analysis + Polymarket US public markets • Read-only")

st.warning("Exchange prices are predictive proxies only. Your Polymarket US BTC contract screenshot specifies CF Benchmarks BRTI settlement; this app does not ingest BRTI.")

BASE = "https://gateway.polymarket.us"
HEADERS = {"User-Agent": "BTC-Prediction-Lab/0.4", "Accept": "application/json"}

def api_get(path, params=None):
    r = requests.get(BASE + path, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()

def get_markets():
    # Filter at the API rather than scanning the default first page.
    payload = api_get("/v1/markets", {
        "categories": "crypto", "active": "true", "closed": "false",
        "archived": "false", "limit": 200, "offset": 0
    })
    rows = payload.get("markets", []) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise RuntimeError("Unexpected market-list response: " + str(payload)[:1000])
    btc = []
    for m in rows:
        terms = m.get("assetPriceTerms") or {}
        asset = terms.get("asset") or {}
        symbol = str(asset.get("symbol", "")).lower()
        mtype = str(terms.get("marketType", "")).upper()
        horizon = str(terms.get("horizon", "")).lower()
        # Exact typed BTC asset-price markets; don't infer from title alone.
        if symbol == "btc" and (not mtype or "UP_DOWN" in mtype):
            btc.append(m)
    return btc, payload

@st.cache_data(ttl=10, show_spinner=False)
def cached_markets():
    return get_markets()

@st.cache_data(ttl=8, show_spinner=False)
def get_bbo(slug):
    return api_get(f"/v1/markets/{slug}/bbo")

@st.cache_data(ttl=8, show_spinner=False)
def get_book(slug):
    return api_get(f"/v1/markets/{slug}/book")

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
    b.metric("5-minute directional",f"{s['settle']:+.1f}/100","UP bias" if s["settle"]>=18 else "DOWN bias" if s["settle"]<=-18 else "Neutral")
    st.caption("Uncalibrated heuristic scores, not probabilities or trade instructions.")
    ch=df.copy(); ch.index=pd.to_datetime(ch.timestamp,unit="ms",utc=True); st.line_chart(ch.close.tail(90),height=240)
except Exception as e:
    st.error("Crypto data unavailable"); st.code(str(e))

st.divider()
st.header("Polymarket US — BTC contracts")
st.caption("Uses the documented public GET /v1/markets endpoint with crypto/active filters; no account credentials.")
try:
    markets,raw=cached_markets()
    if not markets:
        st.warning("The filtered response contained no typed BTC UP/DOWN markets. Expand diagnostics below; we will not substitute a similarly named market.")
        with st.expander("API diagnostics"):
            st.write("Markets returned:",len(raw.get("markets",[])) if isinstance(raw,dict) else "unknown")
            st.json(raw)
    else:
        labels=[]
        for m in markets:
            t=m.get("assetPriceTerms") or {}
            horizon=t.get("horizon") or "unknown window"
            end=t.get("windowEnd") or m.get("endDate") or "expiry unknown"
            labels.append(f"{m.get('question') or m.get('title') or m.get('slug')} • {horizon} • ends {end}")
        idx=st.selectbox("Select BTC contract",range(len(markets)),format_func=lambda i:labels[i])
        m=markets[idx]; terms=m.get("assetPriceTerms") or {}; slug=m.get("slug")
        st.subheader(m.get("question") or m.get("title") or slug)
        st.write("**Market status:**",m.get("status")," • Active:",m.get("active")," • Closed:",m.get("closed"))
        st.write("**Window:**",fmt_time(terms.get("windowStart")),"→",fmt_time(terms.get("windowEnd")))
        st.write("**Settlement index:**",terms.get("indexSymbol") or "Not supplied")
        st.write("**Horizon:**",terms.get("horizon") or "Not supplied")
        st.write("**Opening reference (priceToBeat):**",amount(terms.get("priceToBeat")) or "Not stamped")
        st.write("**Official settlement price:**",amount(terms.get("settlementPrice")) or "Not settled")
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

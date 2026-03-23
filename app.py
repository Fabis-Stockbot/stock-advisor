import os
import json
import yfinance as yf
import anthropic
from flask import Flask, render_template, request, Response, stream_with_context
from datetime import datetime

app = Flask(__name__)

def get_market_data(ticker: str) -> dict:
    stock = yf.Ticker(ticker)
    qqq = yf.Ticker("QQQ")
    intraday = stock.history(period="1d", interval="5m")
    qqq_intraday = qqq.history(period="1d", interval="5m")
    weekly = stock.history(period="5d", interval="1d")
    info = stock.info

    if intraday.empty:
        return {"error": f"Keine Daten für {ticker} – Markt geschlossen oder falscher Ticker"}

    current_price = float(intraday["Close"].iloc[-1])
    open_price = float(intraday["Open"].iloc[0])
    day_high = float(intraday["High"].max())
    day_low = float(intraday["Low"].min())
    volume_today = int(intraday["Volume"].sum())
    prev_close = float(info.get("previousClose") or intraday["Close"].iloc[0])
    change_day_pct = ((current_price - prev_close) / prev_close) * 100
    rebound_pct = ((current_price - day_low) / day_low) * 100
    drawdown_pct = ((day_low - open_price) / open_price) * 100

    if len(weekly) >= 2:
        week_start = float(weekly["Close"].iloc[0])
        change_week_pct = ((current_price - week_start) / week_start) * 100
    else:
        change_week_pct = 0.0

    qqq_prev = float(qqq.info.get("previousClose", qqq_intraday["Close"].iloc[0]))
    qqq_current = float(qqq_intraday["Close"].iloc[-1])
    qqq_change_pct = ((qqq_current - qqq_prev) / qqq_prev) * 100
    relative_strength = change_day_pct - qqq_change_pct

    hist_30d = stock.history(period="30d", interval="1d")
    avg_volume = float(hist_30d["Volume"].mean()) if not hist_30d.empty else 0
    volume_vs_avg = volume_today / avg_volume if avg_volume > 0 else 1

    hist_200d = stock.history(period="200d", interval="1d")
    ma50 = float(hist_200d["Close"].tail(50).mean()) if len(hist_200d) >= 50 else None
    ma200 = float(hist_200d["Close"].mean()) if len(hist_200d) >= 200 else None

    week52_high = float(info.get("fiftyTwoWeekHigh", 0))
    week52_low = float(info.get("fiftyTwoWeekLow", 0))
    dist_from_ath = ((current_price - week52_high) / week52_high) * 100 if week52_high else 0

    return {
        "ticker": ticker.upper(),
        "name": info.get("longName", ticker),
        "current_price": round(current_price, 2),
        "open": round(open_price, 2),
        "day_high": round(day_high, 2),
        "day_low": round(day_low, 2),
        "prev_close": round(prev_close, 2),
        "change_day_pct": round(change_day_pct, 2),
        "change_week_pct": round(change_week_pct, 2),
        "rebound_pct": round(rebound_pct, 2),
        "drawdown_pct": round(drawdown_pct, 2),
        "volume_today": volume_today,
        "avg_volume_30d": int(avg_volume),
        "volume_vs_avg": round(volume_vs_avg, 2),
        "qqq_change_pct": round(qqq_change_pct, 2),
        "relative_strength": round(relative_strength, 2),
        "week52_high": round(week52_high, 2),
        "week52_low": round(week52_low, 2),
        "dist_from_ath_pct": round(dist_from_ath, 2),
        "ma50": round(ma50, 2) if ma50 else None,
        "ma200": round(ma200, 2) if ma200 else None,
        "above_ma50": bool(current_price > ma50) if ma50 else None,
        "above_ma200": bool(current_price > ma200) if ma200 else None,
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "beta": info.get("beta"),
        "sector": info.get("sector", "–"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

def stream_ai(prompt: str):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic(api_key=api_key)
    with client.messages.stream(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    ) as stream:
        for text in stream.text_stream:
            yield f"data: {json.dumps({'text': text})}\n\n"
    yield "data: [DONE]\n\n"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/marktlage")
def marktlage():
    fokus = request.args.get("fokus", "allgemein")
    def generate():
        prompt = f"""Du bist ein Senior-Investor (20+ Jahre Erfahrung). Antworte auf Deutsch, klar und direkt.

Heute ist {datetime.now().strftime('%A, %d. %B %Y, %H:%M Uhr')}.
Nutzer-Fokus: {fokus}

Beantworte strukturiert:
1. WELTLAGE (Was bewegt heute die Märkte? Geopolitik, Makro, wichtigste News)
2. MARKT-EINFLUSS (Was bedeutet das konkret für Aktien/ETFs?)
3. SEKTOREN (Wer profitiert, wer leidet?)
4. AUSBLICK HEUTE (Was passiert heute noch? Auf was achten?)

Sei konkret, keine Floskeln. Max. 300 Wörter."""
        yield from stream_ai(prompt)
    return Response(stream_with_context(generate()), mimetype="text/event-stream")

@app.route("/api/fundamentals")
def fundamentals():
    ticker = request.args.get("ticker", "NVDA").upper()
    def generate():
        yield f"data: {json.dumps({'text': f'Hole Daten für {ticker}...\n\n'})}\n\n"
        data = get_market_data(ticker)
        if "error" in data:
            yield f"data: {json.dumps({'text': data['error']})}\n\n"
            yield "data: [DONE]\n\n"
            return
        yield f"data: {json.dumps({'text': '✓ Daten geladen\n\n'})}\n\n"

        prompt = f"""Du bist ein Senior-Investor (20+ Jahre). Antworte auf Deutsch.

ECHTZEIT-MARKTDATEN für {ticker}:
{json.dumps(data, indent=2, default=str)}

Analysiere strukturiert:
1. LAGE (Kurs, Tagesperformance, Open/Low/High, Rebound vom Tief)
2. RELATIVE STÄRKE (vs. Nasdaq/QQQ – stärker oder schwächer als Markt?)
3. TECHNISCH (MA50/MA200, Volumen-Signal, wo steht der Kurs strukturell?)
4. FUNDAMENTAL (KGV, Beta, Marktkapital. – fair bewertet?)
5. ERWARTUNG: "Es ist erwartbar dass..." – konkret und ehrlich
6. L&S HINWEIS (für europäischen Trader auf Lang & Schwarz)

Keine Anlageberatung, aber klare datenbasierte Meinung."""
        yield from stream_ai(prompt)
    return Response(stream_with_context(generate()), mimetype="text/event-stream")

@app.route("/api/intraday")
def intraday():
    ticker = request.args.get("ticker", "NVDA").upper()
    situation = request.args.get("situation", "")
    richtung = request.args.get("richtung", "unklar")
    def generate():
        yield f"data: {json.dumps({'text': f'Hole Intraday-Daten für {ticker}...\n\n'})}\n\n"
        data = get_market_data(ticker)
        if "error" in data:
            yield f"data: {json.dumps({'text': data['error']})}\n\n"
            yield "data: [DONE]\n\n"
            return
        yield f"data: {json.dumps({'text': '✓ Analysiere...\n\n'})}\n\n"

        now = datetime.now()
        us_open = "15:30 Uhr CET"

        prompt = f"""Du bist ein erfahrener Derivate-Trader. Antworte auf Deutsch, sehr konkret.

SITUATION: {situation}
BIAS DES TRADERS: {richtung}
AKTUELLE UHRZEIT: {now.strftime('%H:%M Uhr')} (US-Markt öffnet um {us_open})

ECHTZEIT-DATEN {ticker}:
- Kurs: ${data['current_price']} ({data['change_day_pct']:+.2f}% heute)
- Open: ${data['open']} | Low: ${data['day_low']} | High: ${data['day_high']}
- Rebound vom Low: {data['rebound_pct']:+.2f}%
- Relative Stärke vs Nasdaq: {data['relative_strength']:+.2f}pp
- Volumen: {data['volume_vs_avg']:.1f}x Durchschnitt
- Über MA50: {data['above_ma50']} | Über MA200: {data['above_ma200']}

Beantworte:
1. STRUKTUR (Was sagen die Zahlen – bullish oder bearish Setup?)
2. VOR 15:30 (Was ist jetzt auf L&S sinnvoll? Long/Short/Warten?)
3. DERIVAT-SETUP (welche Richtung, welcher Strike ungefähr, welches Ziel?)
4. RISIKO (Was invalidiert die These?)
5. NACH 15:30 (Wie ändert sich das Bild wenn US-Markt öffnet?)

Sei direkt. Keine Ausweichformulierungen."""
        yield from stream_ai(prompt)
    return Response(stream_with_context(generate()), mimetype="text/event-stream")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

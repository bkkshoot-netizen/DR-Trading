import json
import os
import tempfile
import time
import warnings
import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# แยกโฟลเดอร์ cache ของ yfinance เพื่อลดโอกาสเกิด 'database is locked'
YF_CACHE_DIR = os.path.join(tempfile.gettempdir(), "yfinance_dr_cache")
os.makedirs(YF_CACHE_DIR, exist_ok=True)
if hasattr(yf, "set_tz_cache_location"):
  yf.set_tz_cache_location(YF_CACHE_DIR)

# ==========================================
# 1. ตั้งค่าการสแกน DR & ส่งเข้า Google Sheets ผ่าน Apps Script (TF Day)
# ==========================================
PERIOD = "1y"               # ย้อนหลัง 1 ปี เพียงพอสำหรับ RSI(14) และ ATR(14)
RECENT_BUY_DAYS = 5         # นับย้อนหลังกี่วันทำการว่าเป็น BUY ใหม่
ONLY_NEW_BUY = False        # ตั้งเป็น True หากต้องการดูเฉพาะหุ้นที่เพิ่งเกิด NEW_BUY
MAX_HOLD_BARS = 60          # ถือสูงสุดกี่แท่ง

# ชีตใน Google Sheets (แก้ชื่อได้ตามต้องการ)
# SHEET_ALL = ผลสแกนทั้งหมดของรอบล่าสุด | SHEET_NEW = เฉพาะรายการใหม่ที่ไม่มีใน SHEET_ALL รอบก่อน
SHEET_ALL = os.environ.get("DR_OLD_SHEET_NAME", "All_DR")
SHEET_NEW = os.environ.get("DR_NEW_SHEET_NAME", "New_DR")

# Web App URL จาก Google Apps Script (ตั้งใน GitHub Secrets หรือแก้ตรงนี้)
APPS_SCRIPT_WEB_APP_URL = os.environ.get(
    "APPS_SCRIPT_WEB_APP_URL",
    "https://script.google.com/macros/s/YOUR_DEPLOYMENT_ID/exec",
)

RSI_LEN = 14
RSI_OVS_LEVEL = 30.0
ATR_LEN = 14
SL_ATR_MULT = 2.5
TP_ATR_MULT = 8.0

HEADERS_ORDER = [
    "Freshness",
    "Symbol",
    "DR_Ticker",
    "Status",
    "Signal_Date",
    "Bars_Held",
    "DR_Last",
    "DR_Entry",
    "DR_SL",
    "DR_TP",
    "US_Last",
    "US_Entry",
    "US_SL",
    "US_TP",
    "SL_%",
    "TP_%",
    "RR",
    "Now_Ret_%",
    "RSI14",
]

# รายชื่อหุ้นที่ตัดออกตามตาราง exclude
EXCLUDE_TICKERS = {
    "AAPL", "ADBE", "AMD", "BA", "BAC", "BKNG", "CAT", "COIN", "CRM", "DIS",
    "GOOG", "GS", "HOOD", "INTC", "JPM", "MCK", "META", "MRK", "MSFT", "NFLX",
    "NVDA", "PEP", "SBUX", "TSLA", "UNH", "WMT"
}

# รายชื่อ DR ที่ตัดตัวไม่เอาออก (CSCO80, MU80, GE80, ABNB80) และใช้คู่ตามตารางที่ระบุ
RAW_DR_TO_US = {
    "AAPL01": "AAPL", "AAPL80": "AAPL",
    "ABNB06": "ABNB",
    "ADBE80": "ADBE",
    "AMD01": "AMD", "AMD80": "AMD",
    "AMZN01": "AMZN", "AMZN80": "AMZN",
    "AVGO80": "AVGO",
    "BA80": "BA",
    "BAC80": "BAC",
    "BKNG80": "BKNG",
    "CAT80": "CAT",
    "COIN80": "COIN",
    "COSTCO19": "COST",
    "CRM80": "CRM",
    "CSCO06": "CSCO",
    "DIS80": "DIS",
    "GE03": "GE",
    "GOOG01": "GOOG", "GOOG80": "GOOG",
    "GS80": "GS",
    "HOOD80": "HOOD",
    "INTC01": "INTC", "INTC80": "INTC",
    "JPM80": "JPM",
    "KO80": "KO",
    "LLY80": "LLY",
    "MA80": "MA",
    "MCK80": "MCK",
    "META01": "META", "META80": "META",
    "MRK80": "MRK",
    "MSFT01": "MSFT", "MSFT80": "MSFT",
    "MICRON80": "MU",
    "NFLX80": "NFLX",
    "NVDA01": "NVDA", "NVDA06": "NVDA", "NVDA19": "NVDA", "NVDA23": "NVDA", "NVDA80": "NVDA",
    "ORCL80": "ORCL",
    "PEP80": "PEP",
    "PNG80": "PG",
    "PLTR80": "PLTR",
    "QCOM80": "QCOM",
    "SBUX80": "SBUX",
    "TSLA01": "TSLA", "TSLA06": "TSLA", "TSLA19": "TSLA", "TSLA23": "TSLA", "TSLA80": "TSLA",
    "UNH80": "UNH",
    "VISA80": "V",
    "WMT80": "WMT",
}

ACTIVE_DR_TO_US = {
    dr: us for dr, us in sorted(RAW_DR_TO_US.items()) if us not in EXCLUDE_TICKERS
}

FILTERED_US_TO_DR: dict[str, list[str]] = {}
for dr_code, us_sym in ACTIVE_DR_TO_US.items():
  FILTERED_US_TO_DR.setdefault(us_sym, []).append(dr_code)


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
  delta = close.diff()
  gain = delta.clip(lower=0.0)
  loss = -delta.clip(upper=0.0)
  avg_gain = gain.ewm(alpha=1.0 / length, adjust=False).mean()
  avg_loss = loss.ewm(alpha=1.0 / length, adjust=False).mean()
  rs = avg_gain / avg_loss.replace(0.0, np.nan)
  return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def calc_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
  prev_close = df["Close"].shift(1)
  tr1 = df["High"] - df["Low"]
  tr2 = (df["High"] - prev_close).abs()
  tr3 = (df["Low"] - prev_close).abs()
  tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
  return tr.ewm(alpha=1.0 / length, adjust=False).mean()


def extract_df(data: pd.DataFrame, sym: str, is_single: bool) -> pd.DataFrame:
  if data is None or data.empty:
    return pd.DataFrame()
  if isinstance(data.columns, pd.MultiIndex):
    if sym in data.columns.get_level_values(0):
      df = data[sym].copy()
    elif sym in data.columns.get_level_values(-1):
      df = data.xs(sym, axis=1, level=-1).copy()
    else:
      return pd.DataFrame()
  else:
    df = data.copy() if is_single else pd.DataFrame()

  req = {"High", "Low", "Close"}
  if not req.issubset(df.columns):
    return pd.DataFrame()
  return df.dropna(subset=["High", "Low", "Close"])


def fetch_dr_price_lookup(dr_codes: list[str]) -> dict[str, dict[str, object]]:
  """ดึงข้อมูลราคารายวันของ DR บนกระดาน SET (.BK) เพื่อใช้เทียบราคา Entry / SL / TP ฝั่ง DR"""
  bk_tickers = [f"{code}.BK" for code in dr_codes]
  lookup: dict[str, dict[str, object]] = {}
  if not bk_tickers:
    return lookup

  try:
    data = yf.download(
        bk_tickers,
        period="6mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
  except Exception as e:
    print(f"คำเตือน: ดึงข้อมูลราคา DR จากกระดาน SET ไม่สำเร็จ ({e})")
    return lookup

  for code in dr_codes:
    bk_sym = f"{code}.BK"
    df_dr = extract_df(data, bk_sym, len(bk_tickers) == 1)
    if not df_dr.empty:
      df_dr = df_dr.copy()
      df_dr.index = pd.to_datetime(df_dr.index).strftime("%Y-%m-%d")
      lookup[code] = {
          "close": df_dr["Close"],
          "last_close": float(df_dr["Close"].iloc[-1]),
      }
  return lookup


def get_dr_levels(
    dr_code: str,
    sig_date_str: str,
    us_entry: float,
    us_last: float,
    sl_pct: float,
    tp_pct: float,
    dr_lookup: dict[str, dict[str, object]],
) -> dict[str, float | None]:
  """คำนวณราคา DR_Last, DR_Entry, DR_SL, DR_TP"""
  info = dr_lookup.get(dr_code)
  if not info:
    return {"DR_Last": None, "DR_Entry": None, "DR_SL": None, "DR_TP": None}

  dr_last = float(info["last_close"])
  close_series: pd.Series = info["close"]  # type: ignore[assignment]

  if sig_date_str in close_series.index:
    dr_entry = float(close_series.loc[sig_date_str])
  else:
    future_dates = [d for d in close_series.index if d >= sig_date_str]
    if future_dates:
      dr_entry = float(close_series.loc[future_dates[0]])
    elif us_last > 0:
      dr_entry = dr_last * (us_entry / us_last)
    else:
      dr_entry = dr_last

  dr_sl = dr_entry * (1.0 + sl_pct / 100.0)
  dr_tp = dr_entry * (1.0 + tp_pct / 100.0)

  return {
      "DR_Last": round(dr_last, 2),
      "DR_Entry": round(dr_entry, 2),
      "DR_SL": round(dr_sl, 2),
      "DR_TP": round(dr_tp, 2),
  }


def scan_stock(sym: str, df: pd.DataFrame) -> dict | None:
  min_bars = max(RSI_LEN, ATR_LEN) + 5
  if len(df) < min_bars:
    return None

  closes = df["Close"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  dates = df.index

  rsi = calc_rsi(df["Close"], RSI_LEN).to_numpy(dtype=float)
  atr = calc_atr(df, ATR_LEN).to_numpy(dtype=float)

  in_trade = False
  entry_price = np.nan
  sl_price = np.nan
  tp_price = np.nan
  bars_held = 0
  last_buy_idx = -999
  last_buy_date = None

  n = len(df)
  for i in range(1, n):
    if in_trade:
      bars_held += 1
      hit_sl = lows[i] <= sl_price
      hit_tp = highs[i] >= tp_price
      time_exit = (not hit_sl) and (not hit_tp) and (bars_held >= MAX_HOLD_BARS)
      if hit_sl or hit_tp or time_exit:
        in_trade = False

    rsi_cross_up_ovs = (rsi[i - 1] <= RSI_OVS_LEVEL) and (rsi[i] > RSI_OVS_LEVEL)
    if (not in_trade) and rsi_cross_up_ovs and (not np.isnan(atr[i])) and atr[i] > 0:
      in_trade = True
      bars_held = 0
      entry_price = closes[i]
      sl_price = closes[i] - (atr[i] * SL_ATR_MULT)
      tp_price = closes[i] + (atr[i] * TP_ATR_MULT)
      last_buy_idx = i
      last_buy_date = dates[i]

  is_recent_buy = (n - 1 - last_buy_idx) < RECENT_BUY_DAYS
  if ONLY_NEW_BUY:
    if not is_recent_buy:
      return None
  elif not (in_trade or is_recent_buy):
    return None

  last_close = closes[-1]
  now_ret_pct = ((last_close - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
  sl_pct = ((sl_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
  tp_pct = ((tp_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
  rr = (tp_price - entry_price) / max(1e-9, entry_price - sl_price)

  status_parts = []
  if is_recent_buy:
    status_parts.append("NEW_BUY")
  if in_trade:
    status_parts.append("ACTIVE_HOLD")

  return {
      "Symbol": sym,
      "Status": "+".join(status_parts),
      "Signal_Date": last_buy_date.strftime("%Y-%m-%d") if last_buy_date is not None else "-",
      "Bars_Held": bars_held if in_trade else 0,
      "US_Last": round(float(last_close), 2),
      "US_Entry": round(float(entry_price), 2),
      "US_SL": round(float(sl_price), 2),
      "US_TP": round(float(tp_price), 2),
      "SL_%": round(float(sl_pct), 2),
      "TP_%": round(float(tp_pct), 2),
      "RR": round(float(rr), 2),
      "Now_Ret_%": round(float(now_ret_pct), 2),
      "RSI14": round(float(rsi[-1]), 1),
  }


def send_dr_to_apps_script(
    web_app_url: str,
    df: pd.DataFrame,
    old_sheet: str,
    new_sheet: str,
) -> dict:
  if not web_app_url or "YOUR_DEPLOYMENT_ID" in web_app_url:
    raise ValueError("กรุณาตั้งค่า APPS_SCRIPT_WEB_APP_URL ก่อนส่งข้อมูล")

  clean_df = df[HEADERS_ORDER].fillna("") if not df.empty else pd.DataFrame(columns=HEADERS_ORDER)
  payload = {
      "mode": "dr",
      "old_sheet": old_sheet,
      "new_sheet": new_sheet,
      "key_cols": ["Symbol", "DR_Ticker", "Signal_Date"],
      "headers": HEADERS_ORDER,
      "rows": clean_df.to_dict(orient="records") if not clean_df.empty else [],
  }
  resp = requests.post(web_app_url, json=payload, timeout=60, allow_redirects=True)
  resp.raise_for_status()
  try:
    return resp.json()
  except json.JSONDecodeError:
    return {"raw_response": resp.text}


def main():
  symbols = sorted(FILTERED_US_TO_DR.keys())
  us_hits = []

  print(
      f"กำลังสแกน DR ({len(symbols)} หุ้นอ้างอิง / {len(ACTIVE_DR_TO_US)} DR, 1D, "
      f"RSI(14)>{RSI_OVS_LEVEL}, SL={SL_ATR_MULT}x ATR, TP={TP_ATR_MULT}x ATR)..."
  )

  try:
    data = yf.download(
        symbols,
        period=PERIOD,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
  except Exception as e:
    print(f"Error ดึงข้อมูลหุ้นอ้างอิง: {e}")
    return

  for sym in symbols:
    df = extract_df(data, sym, len(symbols) == 1)
    row = scan_stock(sym, df)
    if row is not None:
      us_hits.append(row)

  time.sleep(0.35)

  if not us_hits:
    all_df = pd.DataFrame(columns=HEADERS_ORDER)
    print("\nไม่พบหุ้น DR ที่เข้าเกณฑ์ในขณะนี้")
  else:
    needed_dr_codes = []
    for item in us_hits:
      needed_dr_codes.extend(FILTERED_US_TO_DR.get(item["Symbol"], []))
    dr_lookup = fetch_dr_price_lookup(sorted(list(set(needed_dr_codes))))

    all_rows = []
    for item in us_hits:
      sym = item["Symbol"]
      sig_date = item["Signal_Date"]
      for dr_code in FILTERED_US_TO_DR.get(sym, ["-"]):
        dr_prices = get_dr_levels(
            dr_code=dr_code,
            sig_date_str=sig_date,
            us_entry=item["US_Entry"],
            us_last=item["US_Last"],
            sl_pct=item["SL_%"],
            tp_pct=item["TP_%"],
            dr_lookup=dr_lookup,
        )
        all_rows.append({
            "Freshness": "LATEST",
            "Symbol": sym,
            "DR_Ticker": dr_code,
            "Status": item["Status"],
            "Signal_Date": sig_date,
            "Bars_Held": item["Bars_Held"],
            "DR_Last": dr_prices["DR_Last"],
            "DR_Entry": dr_prices["DR_Entry"],
            "DR_SL": dr_prices["DR_SL"],
            "DR_TP": dr_prices["DR_TP"],
            "US_Last": item["US_Last"],
            "US_Entry": item["US_Entry"],
            "US_SL": item["US_SL"],
            "US_TP": item["US_TP"],
            "SL_%": item["SL_%"],
            "TP_%": item["TP_%"],
            "RR": item["RR"],
            "Now_Ret_%": item["Now_Ret_%"],
            "RSI14": item["RSI14"],
        })

    all_df = pd.DataFrame(all_rows).sort_values(
        by=["Status", "Signal_Date", "Now_Ret_%", "DR_Ticker"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)

    print("\n" + "=" * 155)
    print(f"[{SHEET_ALL}] รายการทั้งหมดของรอบปัจจุบัน: {len(all_df)} รายการ")
    print("=" * 155)
    print(all_df.to_string(index=False))

  result = send_dr_to_apps_script(
      APPS_SCRIPT_WEB_APP_URL,
      all_df,
      SHEET_ALL,
      SHEET_NEW,
  )
  print(f"\nอัปเดต Google Sheets เรียบร้อยแล้ว ({SHEET_ALL} / {SHEET_NEW}):", result)


if __name__ == "__main__":
  main()

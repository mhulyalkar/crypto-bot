import os
from dotenv import load_dotenv

load_dotenv()

# ── Exchange ───────────────────────────────────────────────────────────────────
EXCHANGE_ID      = "coinbase"
API_KEY          = os.getenv("COINBASE_API_KEY", "")
API_SECRET       = os.getenv("COINBASE_API_SECRET", "")
PAPER_TRADING    = True   # set False to place real orders

# ── Scheduler ─────────────────────────────────────────────────────────────────
RUN_INTERVAL_MIN = 15

# ── Screener ──────────────────────────────────────────────────────────────────
SCREENER_UNIVERSE   = 100   # coins pulled in stage 1
SCREENER_CANDIDATES = 30    # pass stage 2 → stage 3
SCREENER_TOP_N      = 10    # final coins to trade per cycle
SCREENER_FALLBACK   = ["BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT","XRP/USDT",
                        "ADA/USDT","DOGE/USDT","AVAX/USDT","LINK/USDT","DOT/USDT"]

# ── ML ────────────────────────────────────────────────────────────────────────
LOOKBACK_DAYS          = 90
RETRAIN_INTERVAL_DAYS  = 7
MIN_CONFIDENCE         = 0.65
LABEL_THRESHOLD_PCT    = 0.005   # 0.5% move = signal
TIMEFRAME              = "30m"
MODEL_PATH             = "model.joblib"

# ── Risk ──────────────────────────────────────────────────────────────────────
STARTING_CAPITAL     = 1000.0
MAX_POSITION_PCT     = 0.20
STOP_LOSS_PCT        = 0.02
TAKE_PROFIT_PCT      = 0.04
MAX_POSITIONS        = 5
DAILY_LOSS_LIMIT_PCT = 0.05

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE    = "trading_bot.log"
TRADES_LOG  = "trades.log"

# ── Alerts ────────────────────────────────────────────────────────────────────
EMAIL_ALERTS  = False
ALERT_EMAIL   = os.getenv("ALERT_EMAIL", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")

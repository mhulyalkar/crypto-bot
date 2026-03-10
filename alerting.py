"""
Logging setup and optional email alerts.
"""
import logging
import smtplib
from email.mime.text import MIMEText

import colorlog
import config


def setup_logging() -> None:
    """Configure colorlog console handler + rotating file handler."""
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        },
    ))

    file_handler = logging.FileHandler(config.LOG_FILE)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    logging.basicConfig(level=logging.INFO, handlers=[handler, file_handler])

    # Separate trades logger
    trades_log = logging.getLogger("trades")
    trades_log.setLevel(logging.INFO)
    trades_log.propagate = False
    th = logging.FileHandler(config.TRADES_LOG)
    th.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    trades_log.addHandler(th)


def send_alert(subject: str, body: str) -> None:
    """Send email alert if EMAIL_ALERTS is enabled."""
    if not config.EMAIL_ALERTS:
        return
    try:
        msg = MIMEText(body)
        msg["Subject"] = f"[CryptoBot] {subject}"
        msg["From"]    = config.ALERT_EMAIL
        msg["To"]      = config.ALERT_EMAIL
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(config.ALERT_EMAIL, config.SMTP_PASSWORD)
            server.send_message(msg)
    except Exception as e:
        logging.getLogger(__name__).warning(f"Email alert failed: {e}")

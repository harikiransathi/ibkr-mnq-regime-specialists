"""Optional Telegram notification helper (reads local config/secrets.yaml if present)."""
from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path

import yaml

log = logging.getLogger("notify")


class Notifier:
    def __init__(self, secrets_path: Path | None = None, enabled: bool = True) -> None:
        self.token = ""
        self.chat_id = ""
        self.enabled = enabled
        if not enabled:
            return
        p = secrets_path or (Path(__file__).resolve().parents[1] / "config" / "secrets.yaml")
        if not p.exists():
            return
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            tg = data.get("telegram", {})
            self.token = str(tg.get("bot_token", "") or "")
            self.chat_id = str(tg.get("chat_id", "") or "")
        except Exception as ex:  # noqa: BLE001
            log.warning("could not read Telegram secrets from %s: %s", p, ex)

    def send(self, text: str) -> bool:
        if not (self.enabled and self.token and self.chat_id):
            return False
        try:
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            payload = json.dumps({"chat_id": self.chat_id, "text": text}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                return resp.status == 200
        except Exception as ex:  # noqa: BLE001
            log.warning("telegram send failed: %s", ex)
            return False

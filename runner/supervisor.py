"""Restarts the regime trader if it exits abnormally before 16:00 ET.

    python -m runner.supervisor --live
    python -m runner.supervisor --paper
    python -m runner.supervisor --dry-run

Exit codes from runner.trader: 0 session finished, 2 refused (config). Any other code during
weekday market hours is a crash and the trader is started again after 10 seconds.
A restart does not cancel protective orders already working at IB.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")
MAX_RESTARTS = 30


def main() -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s supervisor %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(ROOT / "logs" / f"supervisor_{datetime.now(NY):%Y%m%d}.log", encoding="utf-8"),
        ],
    )
    log = logging.getLogger()
    args = [sys.executable, "-u", "-m", "runner.trader", *sys.argv[1:]]
    restarts = 0
    while True:
        log.info("starting: %s", " ".join(args[1:]))
        code = subprocess.call(args, cwd=ROOT)
        now = datetime.now(NY)
        if code == 0:
            log.info("trader finished the session cleanly")
            return
        if code == 2:
            log.critical("trader refused to run (configuration); see the trader log")
            return
        if now.weekday() >= 5 or now.hour >= 16:
            log.error("trader exited with code %s after the session; not restarting", code)
            return
        restarts += 1
        if restarts > MAX_RESTARTS:
            log.critical("trader crashed %d times; giving up. Resting stops remain at IB; check TWS", restarts)
            return
        log.error("trader exited with code %s; restart %d in 10 s", code, restarts)
        time.sleep(10)


if __name__ == "__main__":
    main()

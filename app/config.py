import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
load_dotenv(ROOT / ".env")
TODAY = date.fromisoformat(os.getenv("ASSIGNMENT_DATE", "2026-12-20"))
KEY = None if os.getenv("LOCAL_ONLY", "").lower() == "true" else os.getenv("GOOGLE_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

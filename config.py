"""
KhojAI - Configuration
MongoDB Atlas (cloud) connection settings and app-level constants.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# MongoDB Atlas Configuration (Cloud - No local install needed)
# ---------------------------------------------------------------------------
# Set MONGO_URI in your .env file:
#   MONGO_URI=mongodb+srv://<username>:<password>@cluster0.xxxxx.mongodb.net/
#
# How to get this:
#   1. Go to https://cloud.mongodb.com
#   2. Create a free cluster (M0 - Free tier)
#   3. Click "Connect" → "Drivers" → Copy the connection string
#   4. Replace <username> and <password> with your credentials
# ---------------------------------------------------------------------------

MONGO_URI = os.getenv("MONGO_URI", "")
DB_NAME = os.getenv("DB_NAME", "khoj_ai")
COLLECTION_NAME = "missing_persons"

# ---------------------------------------------------------------------------
# Face Recognition Settings
# ---------------------------------------------------------------------------
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.6"))
DETECTION_MODEL = os.getenv("DETECTION_MODEL", "hog")

# ---------------------------------------------------------------------------
# Alert / Email Settings (optional)
# ---------------------------------------------------------------------------
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SENDER_EMAIL = os.getenv("SENDER_EMAIL", "")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD", "")
ALERT_RECIPIENT = os.getenv("ALERT_RECIPIENT", "")

# ---------------------------------------------------------------------------
# Upload directory (local temp storage for processing)
# ---------------------------------------------------------------------------
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

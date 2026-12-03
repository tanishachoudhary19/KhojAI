# 🔍 KhojAI — AI-Powered Missing Person Detection System

An AI-powered missing person detection system that uses **deep learning-based face recognition** to automate the identification process. Built with **Python**, **face_recognition (dlib/ResNet)**, **OpenCV**, **Streamlit**, and **MongoDB Atlas**.

## How It Works

| Step | Process | Detail |
|------|---------|--------|
| 1 | **Face Detection** | HOG algorithm detects and localizes faces in the uploaded image |
| 2 | **Face Encoding** | ResNet model generates a unique 128-dimensional embedding vector |
| 3 | **Storage** | Encodings + metadata stored in MongoDB Atlas (cloud) |
| 4 | **Matching & Alert** | Euclidean distance comparison; if distance < 0.6 → match → email alert |

## Tech Stack

- **Python 3.9+**
- **Streamlit** — Web UI
- **face_recognition** (dlib) — Face detection (HOG) + 128-d embeddings (ResNet)
- **OpenCV** — Image preprocessing
- **MongoDB Atlas** — Cloud database (no local install needed)
- **smtplib** — Email alerts

## Setup Instructions

### 1. Clone the repo
```bash
git clone <your-repo-url>
cd KhojAI
```

### 2. Install dependencies

> **Note:** `face_recognition` requires `dlib`, which needs CMake.

```bash
# Install CMake first (macOS)
brew install cmake

# (Ubuntu/Debian)
# sudo apt-get install cmake

# Install Python packages
pip install -r requirements.txt
```

### 3. Set up MongoDB Atlas (Free)

1. Go to [https://cloud.mongodb.com](https://cloud.mongodb.com)
2. Create a free account → Create a **Free Cluster (M0)**
3. Under **Database Access** → Add a database user (username + password)
4. Under **Network Access** → Add your IP (or `0.0.0.0/0` for all IPs)
5. Click **Connect** → **Drivers** → **Python** → Copy the connection string

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and paste your MongoDB Atlas connection string:
```
MONGO_URI=mongodb+srv://youruser:yourpassword@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
```

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## Features

- **Register Missing Person** — Upload photo + fill details → face encoding stored in DB
- **Search / Match** — Upload a photo → matched against all registered persons
- **View Records** — Browse, mark as found, or delete records
- **Email Alerts** — Automatic email notification when a match is found (optional)
- **Dashboard** — Stats overview of registered, missing, and found cases

## Email Alerts (Optional)

To enable email alerts on match, add these to your `.env`:
```
SENDER_EMAIL=your-email@gmail.com
SENDER_PASSWORD=your-app-password
ALERT_RECIPIENT=recipient@example.com
```
> For Gmail, use an [App Password](https://support.google.com/accounts/answer/185833) instead of your regular password.

## Project Structure

```
KhojAI/
├── app.py              # Main Streamlit application (UI + routing)
├── config.py           # Configuration (MongoDB, thresholds, email)
├── database.py         # MongoDB Atlas CRUD operations
├── face_utils.py       # Face detection, encoding, and matching
├── alert_utils.py      # Email alert system
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
├── uploads/            # Temp image storage (gitignored)
└── README.md
```

## References

- [face_recognition library](https://github.com/ageitgey/face_recognition)
- [Streamlit documentation](https://docs.streamlit.io/)
- [MongoDB Atlas](https://www.mongodb.com/atlas)

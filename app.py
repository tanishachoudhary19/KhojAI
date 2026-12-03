"""
KhojAI — AI-Powered Missing Person Detection System
Main Streamlit Application

Pages:
  1. Dashboard      → Stats overview
  2. Register       → Report a missing person with photo
  3. Scan & Detect  → Video/CCTV scan for face matching
  4. View Records   → Browse all registered cases
"""

import streamlit as st
from PIL import Image
import io
from datetime import datetime

import database as db
import face_utils
import alert_utils
import config


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="KhojAI — Missing Person Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — polished, modern look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Hero header ── */
    .hero {
        text-align: center;
        padding: 2rem 1rem 1rem;
    }
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }

    /* ── Stat cards ── */
    .stat-card {
        padding: 1.8rem 1rem;
        border-radius: 16px;
        color: #fff;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.12);
        transition: transform 0.2s;
    }
    .stat-card:hover { transform: translateY(-4px); }
    .stat-number { font-size: 2.8rem; font-weight: 800; }
    .stat-label  { font-size: 0.9rem; opacity: 0.85; margin-top: 4px; }

    .grad-purple { background: linear-gradient(135deg, #6366f1, #8b5cf6); }
    .grad-pink   { background: linear-gradient(135deg, #ec4899, #f43f5e); }
    .grad-cyan   { background: linear-gradient(135deg, #06b6d4, #22d3ee); }

    /* ── Pipeline step cards ── */
    .step-card {
        background: #1e1e2e;
        border: 1px solid #2d2d44;
        border-radius: 14px;
        padding: 1.5rem 1rem;
        text-align: center;
        height: 100%;
    }
    .step-icon  { font-size: 2.2rem; margin-bottom: 0.4rem; }
    .step-title { font-size: 0.95rem; font-weight: 700; color: #e2e8f0; margin-bottom: 0.3rem; }
    .step-desc  { font-size: 0.78rem; color: #94a3b8; line-height: 1.4; }

    /* ── Match banner ── */
    .match-banner {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        color: white;
        margin: 0.75rem 0;
        box-shadow: 0 4px 15px rgba(239,68,68,0.3);
    }
    .match-banner b { font-size: 1.05rem; }

    /* ── Person card (View Records) ── */
    .person-card {
        background: #1e1e2e;
        border: 1px solid #2d2d44;
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }

    /* ── Sidebar polish ── */
    section[data-testid="stSidebar"] {
        background: #0f0f1a;
        border-right: 1px solid #1e1e2e;
    }
    section[data-testid="stSidebar"] .stRadio label {
        font-size: 0.95rem;
        padding: 0.4rem 0;
    }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.5rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    /* ── Dividers ── */
    hr { border-color: #2d2d44 !important; }

    /* ── Form fields ── */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        border-radius: 10px;
    }

    /* ── Progress bar ── */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #6366f1, #ec4899);
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <div style="font-size: 2.5rem;">🔍</div>
        <div style="font-size: 1.6rem; font-weight: 800; background: linear-gradient(135deg, #6366f1, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">KhojAI</div>
        <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 2px;">AI-Powered Missing Person Detection</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigate",
        ["🏠 Dashboard", "📝 Register Missing Person", "📹 Scan & Detect", "📋 View All Records"],
        label_visibility="collapsed",
    )

    st.divider()

    # Sidebar info
    st.markdown(f"""
    <div style="font-size: 0.78rem; color: #64748b; line-height: 1.8;">
        ⚙️ Model: <code>{config.DETECTION_MODEL.upper()}</code><br>
        🎯 Threshold: <code>{config.MATCH_THRESHOLD}</code><br>
        📧 Alerts: {"✅ Active" if alert_utils.check_email_configured() else "❌ Not set"}
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: Dashboard
# ═══════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown("""
    <div class="hero">
        <div class="hero-title">🔍 KhojAI</div>
        <div class="hero-sub">AI-Powered Missing Person Detection System using Face Recognition</div>
    </div>
    """, unsafe_allow_html=True)

    try:
        total = db.get_total_count()
        missing = db.get_missing_count()
        found = db.get_found_count()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f"""
            <div class="stat-card grad-purple">
                <div class="stat-number">{total}</div>
                <div class="stat-label">📋 Total Registered</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="stat-card grad-pink">
                <div class="stat-number">{missing}</div>
                <div class="stat-label">🔴 Currently Missing</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="stat-card grad-cyan">
                <div class="stat-number">{found}</div>
                <div class="stat-label">✅ Found / Recovered</div>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"⚠️ Database connection failed: {e}")
        st.info("Make sure your `.env` file has a valid `MONGO_URI` connection string.")

    st.markdown("<br>", unsafe_allow_html=True)

    # How it works — pipeline cards
    st.markdown("### ⚙️ How It Works")
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

    steps = [
        ("🖼️", "Face Detection", "HOG algorithm detects and localizes all faces in the image"),
        ("🧬", "Face Encoding", "ResNet model generates a unique 128-dimensional embedding vector"),
        ("💾", "Store / Compare", "Encodings stored in MongoDB Atlas or compared against database"),
        ("🚨", "Match & Alert", "If distance < threshold → match declared → email alert sent"),
    ]

    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div class="step-card">
                <div class="step-icon">{icon}</div>
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tech stack badges
    st.markdown("### 🛠️ Tech Stack")
    st.markdown("""
    <div style="display: flex; gap: 10px; flex-wrap: wrap; margin-top: 8px;">
        <span style="background: #1e1e2e; border: 1px solid #2d2d44; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; color: #e2e8f0;">🐍 Python</span>
        <span style="background: #1e1e2e; border: 1px solid #2d2d44; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; color: #e2e8f0;">🧠 face_recognition (dlib)</span>
        <span style="background: #1e1e2e; border: 1px solid #2d2d44; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; color: #e2e8f0;">👁️ OpenCV</span>
        <span style="background: #1e1e2e; border: 1px solid #2d2d44; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; color: #e2e8f0;">🎈 Streamlit</span>
        <span style="background: #1e1e2e; border: 1px solid #2d2d44; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; color: #e2e8f0;">🍃 MongoDB Atlas</span>
        <span style="background: #1e1e2e; border: 1px solid #2d2d44; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; color: #e2e8f0;">📧 SMTP Alerts</span>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: Register Missing Person
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📝 Register Missing Person":
    st.markdown("## 📝 Register a Missing Person")
    st.caption("Fill in the details and upload a clear photo of the person's face.")
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

    with st.form("register_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("👤 Full Name *", placeholder="e.g. Rahul Sharma")
            age = st.number_input("🎂 Age *", min_value=1, max_value=120, value=25)
            gender = st.selectbox("⚧ Gender *", ["Male", "Female", "Other"])
            description = st.text_area(
                "📝 Additional Description",
                placeholder="Clothing, distinguishing marks, circumstances, etc.",
                height=100,
            )

        with col2:
            last_seen = st.text_input("📍 Last Seen Location *", placeholder="e.g. Connaught Place, New Delhi")
            contact = st.text_input("📞 Reporter Phone *", placeholder="e.g. 9876543210")
            reporter_email = st.text_input(
                "📧 Reporter Email *",
                placeholder="e.g. reporter@gmail.com",
                help="Match alerts will be sent to this email.",
            )
            uploaded_file = st.file_uploader(
                "📸 Upload Photo *",
                type=["jpg", "jpeg", "png"],
                help="Upload a clear, front-facing photo for best results.",
            )

            if uploaded_file:
                preview_image = Image.open(uploaded_file)
                st.image(preview_image, caption="Preview", width=200)
                uploaded_file.seek(0)

        st.divider()

        submitted = st.form_submit_button("🚀 Register Missing Person", use_container_width=True)

        if submitted:
            if not name or not last_seen or not contact:
                st.error("⚠️ Please fill all required fields (marked with *).")
            elif not uploaded_file:
                st.error("⚠️ Please upload a photo of the missing person.")
            elif not reporter_email or "@" not in reporter_email:
                st.error("⚠️ Please enter a valid reporter email for match alerts.")
            else:
                with st.spinner("🔄 Detecting face & generating encoding..."):
                    image_bytes = uploaded_file.read()
                    encoding, face_count = face_utils.get_face_encoding(image_bytes)

                    if encoding is None:
                        st.error(
                            "❌ No face detected in the uploaded image. "
                            "Please upload a clearer, front-facing photo."
                        )
                    else:
                        if face_count > 1:
                            st.warning(
                                f"⚠️ {face_count} faces detected. Using the first face. "
                                "For best results, upload a single-face photo."
                            )
                        try:
                            person_id = db.register_missing_person(
                                name=name,
                                age=age,
                                gender=gender,
                                last_seen_location=last_seen,
                                contact_info=contact,
                                reporter_email=reporter_email,
                                description=description,
                                face_encoding=encoding,
                                image_bytes=image_bytes,
                            )
                            st.success(
                                f"✅ **{name}** registered successfully!  \n"
                                f"Record ID: `{person_id}`  \n"
                                f"Alert email will be sent to **{reporter_email}** on match."
                            )
                        except Exception as e:
                            st.error(f"Database error: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: Scan & Detect (Video/CCTV Upload)
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📹 Scan & Detect":
    st.markdown("## 📹 Scan Video / CCTV Footage")
    st.caption("Upload a video — we'll scan frames, detect faces, and match against registered missing persons.")
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

    # Settings row
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        frame_skip = st.slider(
            "⏩ Process every Nth frame",
            min_value=1, max_value=60, value=15,
            help="Higher = faster but may miss faces. Lower = thorough but slower.",
        )
    with col_s2:
        st.metric("⚡ Approx. Speed", f"~{60 // frame_skip} checks/sec of video")

    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

    video_file = st.file_uploader(
        "🎥 Upload Video File",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supported formats: MP4, AVI, MOV, MKV",
    )

    if video_file:
        video_bytes = video_file.read()
        st.video(video_bytes)

        st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

        if st.button("🔎 Start Scanning", use_container_width=True, type="primary"):
            try:
                all_persons = db.get_all_missing_persons()
            except Exception as e:
                st.error(f"Database error: {e}")
                all_persons = []

            if len(all_persons) == 0:
                st.info("📭 No missing persons registered yet. Register someone first.")
            else:
                st.divider()
                st.markdown("### 🔄 Scanning...")

                progress_bar = st.progress(0, text="Starting video scan...")
                frame_display = st.empty()
                all_matches_found = {}

                try:
                    for result in face_utils.scan_video_frames(video_bytes, all_persons, frame_skip):
                        progress = min(result["frame_number"] / max(result["total_frames"], 1), 1.0)
                        progress_bar.progress(
                            progress,
                            text=f"Frame {result['frame_number']}/{result['total_frames']}  •  "
                                 f"⏱️ {result['timestamp']}s  •  "
                                 f"👤 {result['faces_found']} face(s)",
                        )

                        if result["faces_found"] > 0:
                            frame_display.image(
                                result["frame_image"],
                                caption=f"Frame {result['frame_number']} — {result['faces_found']} face(s)",
                                width=700,
                            )

                        for match in result["matches"]:
                            pname = match["person"]["name"]
                            if pname not in all_matches_found:
                                all_matches_found[pname] = {
                                    "match": match,
                                    "first_seen_frame": result["frame_number"],
                                    "first_seen_time": result["timestamp"],
                                    "frame_image": result["frame_image"],
                                }

                    progress_bar.progress(1.0, text="✅ Scan complete!")

                except Exception as e:
                    st.error(f"Error processing video: {e}")

                # ── Results ──
                st.divider()
                if all_matches_found:
                    st.markdown(
                        f"### 🚨 {len(all_matches_found)} Unique Match(es) Found!"
                    )

                    for person_name, data in all_matches_found.items():
                        match = data["match"]
                        person = match["person"]

                        st.markdown(
                            f'<div class="match-banner">'
                            f'<b>🚨 {person_name}</b> &nbsp;—&nbsp; '
                            f'Confidence: <b>{match["confidence"]}%</b> &nbsp;|&nbsp; '
                            f'Spotted at: <b>{data["first_seen_time"]}s</b> (frame {data["first_seen_frame"]})'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                        mc1, mc2, mc3 = st.columns([1, 1, 2])
                        with mc1:
                            st.image(data["frame_image"], caption="📹 Detected in Video", width=250)
                        with mc2:
                            if person.get("image"):
                                db_image = face_utils.bytes_to_pil_image(person["image"])
                                st.image(db_image, caption="📸 Registered Photo", width=250)
                        with mc3:
                            st.markdown(f"**👤 Name:** {person['name']}")
                            st.markdown(f"**🎂 Age:** {person['age']}  |  **Gender:** {person['gender']}")
                            st.markdown(f"**📍 Last Seen:** {person['last_seen_location']}")
                            st.markdown(f"**📞 Contact:** {person['contact_info']}")
                            if person.get("reporter_email"):
                                st.markdown(f"**📧 Reporter:** {person['reporter_email']}")
                            st.markdown(f"**📏 Distance:** {match['distance']}  |  **Threshold:** {config.MATCH_THRESHOLD}")

                        email_sent = alert_utils.send_match_alert(
                            person_name=person["name"],
                            confidence=match["confidence"],
                            distance=match["distance"],
                            reporter_email=person.get("reporter_email", ""),
                            last_seen=person.get("last_seen_location", ""),
                            video_timestamp=f"{data['first_seen_time']}s (frame {data['first_seen_frame']})",
                        )
                        if email_sent:
                            st.success(f"📧 Alert sent to **{person.get('reporter_email')}**!")

                        st.divider()
                else:
                    st.info("✅ No missing persons detected in the video.")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4: View All Records
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📋 View All Records":
    st.markdown("## 📋 All Registered Missing Persons")

    try:
        all_persons = db.get_all_missing_persons()

        if len(all_persons) == 0:
            st.info("No records found. Register a missing person first.")
        else:
            st.caption(f"Showing {len(all_persons)} record(s)")
            st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

            for person in all_persons:
                with st.container():
                    col1, col2, col3 = st.columns([1, 3, 1])

                    with col1:
                        if person.get("image"):
                            img = face_utils.bytes_to_pil_image(person["image"])
                            st.image(img, width=150)

                    with col2:
                        status_color = "#ef4444" if person["status"] == "missing" else "#22c55e"
                        st.markdown(f"### {person['name']}")
                        st.markdown(
                            f"**Age:** {person['age']}  |  **Gender:** {person['gender']}  |  "
                            f'**Status:** <span style="color:{status_color}; font-weight:700;">{person["status"].upper()}</span>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"📍 **Last Seen:** {person['last_seen_location']}")
                        st.markdown(f"📞 **Contact:** {person['contact_info']}")
                        if person.get("reporter_email"):
                            st.markdown(f"📧 **Alert Email:** {person['reporter_email']}")
                        if person.get("description"):
                            st.caption(person["description"])

                    with col3:
                        person_id = str(person["_id"])
                        if person["status"] == "missing":
                            if st.button("✅ Mark Found", key=f"found_{person_id}"):
                                db.mark_as_found(person_id)
                                st.success(f"{person['name']} marked as found!")
                                st.rerun()
                        else:
                            st.success("Found ✓")

                        if st.button("🗑️ Delete", key=f"del_{person_id}"):
                            db.delete_person(person_id)
                            st.warning(f"{person['name']} deleted.")
                            st.rerun()

                    st.divider()

    except Exception as e:
        st.error(f"⚠️ Database error: {e}")
        st.info("Check your MongoDB Atlas connection in the `.env` file.")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; padding: 1rem 0; border-top: 1px solid #2d2d44;">
    <span style="color: #64748b; font-size: 0.82rem;">
        KhojAI — AI-Powered Missing Person Detection System<br>
        Built with Streamlit • face_recognition • OpenCV • MongoDB Atlas
    </span>
</div>
""", unsafe_allow_html=True)

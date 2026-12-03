"""
KhojAI - Alert Utilities
Email notification system for when a match is found.
Sends alert to the reporter who registered the missing person.
"""

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import config


def send_match_alert(
    person_name: str,
    confidence: float,
    distance: float,
    reporter_email: str = "",
    last_seen: str = "",
    video_timestamp: str = "",
):
    """
    Send an email alert to the reporter when a missing person match is found.

    Args:
        person_name: Name of the matched missing person
        confidence: Match confidence percentage
        distance: Euclidean distance value
        reporter_email: Email of the person who registered the missing report
        last_seen: Last seen location of the missing person
        video_timestamp: Timestamp in the video where the person was spotted

    Returns:
        True if email sent successfully, False otherwise
    """
    # Need sender credentials configured
    if not config.SENDER_EMAIL or not config.SENDER_PASSWORD:
        return False

    # Determine recipient — reporter's email first, fallback to global config
    recipient = reporter_email or config.ALERT_RECIPIENT
    if not recipient:
        return False

    try:
        subject = f"🚨 KhojAI Alert: {person_name} May Have Been Found!"

        body = f"""
        <html>
        <body style="font-family: Arial, sans-serif; padding: 20px; max-width: 600px; margin: 0 auto;">
            <div style="background: linear-gradient(135deg, #e74c3c, #c0392b); color: white; padding: 20px; border-radius: 10px 10px 0 0; text-align: center;">
                <h2 style="margin: 0;">🚨 Missing Person Match Detected!</h2>
                <p style="margin: 5px 0 0;">KhojAI — AI-Powered Detection System</p>
            </div>

            <div style="background: #fff; border: 1px solid #ddd; border-top: none; padding: 25px; border-radius: 0 0 10px 10px;">
                <p style="font-size: 16px;">A potential match has been found for the missing person you reported:</p>

                <table style="width: 100%; font-size: 15px; border-collapse: collapse; margin: 15px 0;">
                    <tr style="background: #f8f9fa;">
                        <td style="padding: 10px; border: 1px solid #eee;"><b>👤 Person Name</b></td>
                        <td style="padding: 10px; border: 1px solid #eee;">{person_name}</td>
                    </tr>
                    <tr>
                        <td style="padding: 10px; border: 1px solid #eee;"><b>📊 Match Confidence</b></td>
                        <td style="padding: 10px; border: 1px solid #eee;"><b style="color: #e74c3c;">{confidence:.2f}%</b></td>
                    </tr>
                    <tr style="background: #f8f9fa;">
                        <td style="padding: 10px; border: 1px solid #eee;"><b>📏 Distance Score</b></td>
                        <td style="padding: 10px; border: 1px solid #eee;">{distance:.4f} (threshold: {config.MATCH_THRESHOLD})</td>
                    </tr>
                    <tr>
                        <td style="padding: 10px; border: 1px solid #eee;"><b>📍 Last Seen Location</b></td>
                        <td style="padding: 10px; border: 1px solid #eee;">{last_seen or "N/A"}</td>
                    </tr>
                    <tr style="background: #f8f9fa;">
                        <td style="padding: 10px; border: 1px solid #eee;"><b>🎥 Video Timestamp</b></td>
                        <td style="padding: 10px; border: 1px solid #eee;">{video_timestamp or "N/A"}</td>
                    </tr>
                    <tr>
                        <td style="padding: 10px; border: 1px solid #eee;"><b>🕐 Alert Time</b></td>
                        <td style="padding: 10px; border: 1px solid #eee;">{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</td>
                    </tr>
                </table>

                <div style="background: #fff3cd; border: 1px solid #ffc107; padding: 12px; border-radius: 6px; margin-top: 15px;">
                    <b>⚠️ Important:</b> Please verify this match by checking the KhojAI dashboard. AI-based matching may have false positives.
                </div>

                <p style="margin-top: 20px; color: #666; font-size: 13px;">
                    If this is a valid match, please contact your local authorities immediately.
                </p>
            </div>

            <p style="text-align: center; color: #999; font-size: 12px; margin-top: 15px;">
                This is an automated alert from KhojAI — Missing Person Detection System
            </p>
        </body>
        </html>
        """

        msg = MIMEMultipart("alternative")
        msg["From"] = config.SENDER_EMAIL
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "html"))

        with smtplib.SMTP(config.SMTP_SERVER, config.SMTP_PORT) as server:
            server.starttls()
            server.login(config.SENDER_EMAIL, config.SENDER_PASSWORD)
            server.sendmail(config.SENDER_EMAIL, recipient, msg.as_string())

        return True

    except Exception as e:
        print(f"[KhojAI] Email alert failed: {e}")
        return False


def check_email_configured() -> bool:
    """Check if sender email credentials are configured in .env."""
    return bool(config.SENDER_EMAIL and config.SENDER_PASSWORD)

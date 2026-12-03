"""
KhojAI - Face Recognition Utilities
Face detection, encoding generation, and matching logic.

Pipeline (from synopsis):
  1. Face Detection    → HOG algorithm to locate faces
  2. Face Encoding     → ResNet model to generate 128-d embeddings
  3. Matching          → Euclidean distance comparison against database
"""

import face_recognition
import numpy as np
import cv2
from PIL import Image
import io
import tempfile
import config


# ---------------------------------------------------------------------------
# 1. Face Detection — detect and locate faces in an image
# ---------------------------------------------------------------------------
def detect_faces(image_bytes: bytes):
    """
    Detect all face locations in the given image.

    Args:
        image_bytes: Raw image bytes

    Returns:
        Tuple of (rgb_image as numpy array, list of face_locations)
        face_locations are in (top, right, bottom, left) format
    """
    # Convert bytes → numpy array → RGB
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if bgr_image is None:
        raise ValueError("Could not decode the image. Please upload a valid image file.")

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    # Detect faces using HOG (or CNN if configured)
    face_locations = face_recognition.face_locations(
        rgb_image, model=config.DETECTION_MODEL
    )

    return rgb_image, face_locations


# ---------------------------------------------------------------------------
# 2. Face Encoding — generate 128-d embedding for each face
# ---------------------------------------------------------------------------
def get_face_encoding(image_bytes: bytes):
    """
    Detect the face and return its 128-dimensional encoding.

    Args:
        image_bytes: Raw image bytes

    Returns:
        Tuple of (face_encoding as numpy array, face_count)
        Returns (None, 0) if no face found
    """
    rgb_image, face_locations = detect_faces(image_bytes)

    if len(face_locations) == 0:
        return None, 0

    # Generate 128-d embedding using the ResNet model (via dlib)
    encodings = face_recognition.face_encodings(rgb_image, face_locations)

    if len(encodings) == 0:
        return None, 0

    # Return the first face's encoding and total face count
    return encodings[0], len(face_locations)


# ---------------------------------------------------------------------------
# 3. Matching — compare query encoding against all database records
# ---------------------------------------------------------------------------
def find_matches(query_encoding: np.ndarray, registered_persons: list):
    """
    Compare the query face encoding against all registered missing persons
    using Euclidean distance.

    Args:
        query_encoding: 128-d numpy array of the query face
        registered_persons: List of dicts from database, each with 'face_encoding'

    Returns:
        List of match dicts sorted by confidence (highest first):
        [
            {
                "person": <full db record>,
                "distance": float,
                "confidence": float (0-100),
                "is_match": bool
            },
            ...
        ]
    """
    if len(registered_persons) == 0:
        return []

    results = []

    for person in registered_persons:
        db_encoding = person["face_encoding"]

        # Compute Euclidean distance
        distance = np.linalg.norm(query_encoding - db_encoding)

        # Convert distance to confidence percentage
        # distance=0 → 100% confidence, distance=1 → 0%
        confidence = max(0, (1 - distance) * 100)

        results.append({
            "person": person,
            "distance": round(float(distance), 4),
            "confidence": round(float(confidence), 2),
            "is_match": distance < config.MATCH_THRESHOLD,
        })

    # Sort by distance (lowest = best match)
    results.sort(key=lambda x: x["distance"])

    return results


# ---------------------------------------------------------------------------
# Helper — draw bounding boxes on detected faces
# ---------------------------------------------------------------------------
def draw_face_boxes(image_bytes: bytes):
    """
    Detect faces and draw green bounding boxes around them.

    Returns:
        PIL Image with boxes drawn, and count of faces found
    """
    rgb_image, face_locations = detect_faces(image_bytes)

    for top, right, bottom, left in face_locations:
        cv2.rectangle(rgb_image, (left, top), (right, bottom), (0, 255, 0), 2)

    pil_image = Image.fromarray(rgb_image)
    return pil_image, len(face_locations)


# ---------------------------------------------------------------------------
# Helper — convert image bytes to displayable PIL image
# ---------------------------------------------------------------------------
def bytes_to_pil_image(image_bytes: bytes) -> Image.Image:
    """Convert raw image bytes to a PIL Image."""
    return Image.open(io.BytesIO(image_bytes))


# ---------------------------------------------------------------------------
# 4. Video Processing — scan video frames for face matches
# ---------------------------------------------------------------------------
def scan_video_frames(video_bytes: bytes, registered_persons: list, frame_skip: int = 10):
    """
    Process a video file frame-by-frame, detect faces, and match against DB.

    Args:
        video_bytes: Raw video file bytes
        registered_persons: List of dicts from database with face_encoding
        frame_skip: Process every Nth frame (default 10 for speed)

    Yields:
        dict for each processed frame:
        {
            "frame_number": int,
            "frame_image": PIL Image (with boxes drawn),
            "faces_found": int,
            "matches": list of match dicts (same format as find_matches)
        }
    """
    # Write video bytes to a temp file (OpenCV needs a file path)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)

    if not cap.isOpened():
        raise ValueError("Could not open the video file. Please upload a valid video.")

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    try:
        while cap.isOpened():
            ret, bgr_frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Skip frames for performance
            if frame_count % frame_skip != 0:
                continue

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

            # Detect faces in this frame
            face_locations = face_recognition.face_locations(
                rgb_frame, model=config.DETECTION_MODEL
            )

            matches = []
            annotated_frame = rgb_frame.copy()

            if face_locations:
                # Generate encodings for all detected faces
                encodings = face_recognition.face_encodings(rgb_frame, face_locations)

                for face_loc, encoding in zip(face_locations, encodings):
                    top, right, bottom, left = face_loc

                    # Match this face against the database
                    frame_matches = find_matches(encoding, registered_persons)
                    best_matches = [m for m in frame_matches if m["is_match"]]

                    if best_matches:
                        # RED box for matched face
                        cv2.rectangle(annotated_frame, (left, top), (right, bottom), (255, 0, 0), 3)
                        label = f"{best_matches[0]['person']['name']} ({best_matches[0]['confidence']}%)"
                        cv2.putText(
                            annotated_frame, label, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2,
                        )
                        matches.extend(best_matches)
                    else:
                        # GREEN box for unknown face
                        cv2.rectangle(annotated_frame, (left, top), (right, bottom), (0, 255, 0), 2)
                        cv2.putText(
                            annotated_frame, "Unknown", (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                        )

            timestamp = frame_count / fps

            yield {
                "frame_number": frame_count,
                "total_frames": total_frames,
                "timestamp": round(timestamp, 2),
                "frame_image": Image.fromarray(annotated_frame),
                "faces_found": len(face_locations),
                "matches": matches,
            }
    finally:
        cap.release()
        # Clean up temp file
        import os
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def get_encoding_from_frame(rgb_frame: np.ndarray):
    """
    Get face encoding directly from an RGB numpy array (for webcam frames).

    Returns:
        Tuple of (encoding, face_locations) or (None, []) if no face found
    """
    face_locations = face_recognition.face_locations(
        rgb_frame, model=config.DETECTION_MODEL
    )

    if not face_locations:
        return None, []

    encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    if not encodings:
        return None, []

    return encodings[0], face_locations

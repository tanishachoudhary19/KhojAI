"""
KhojAI - Database Layer
MongoDB Atlas operations for storing and retrieving missing person records.
"""

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from datetime import datetime
import numpy as np
import config


def get_database():
    """Connect to MongoDB Atlas and return the database object."""
    if not config.MONGO_URI:
        raise ValueError(
            "MONGO_URI is not set! Please add your MongoDB Atlas connection string "
            "to the .env file.\n"
            "Example: MONGO_URI=mongodb+srv://user:pass@cluster0.xxxxx.mongodb.net/"
        )
    try:
        import certifi

        client = MongoClient(
            config.MONGO_URI,
            serverSelectionTimeoutMS=5000,
            tls=True,
            tlsCAFile=certifi.where(),
        )
        # Verify connection
        client.admin.command("ping")
        return client[config.DB_NAME]
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        raise ConnectionError(
            f"Could not connect to MongoDB Atlas. Check your MONGO_URI and internet.\n"
            f"Error: {e}"
        )


def get_collection():
    """Return the missing_persons collection."""
    db = get_database()
    return db[config.COLLECTION_NAME]


# ---------------------------------------------------------------------------
# Register a missing person
# ---------------------------------------------------------------------------
def register_missing_person(
    name: str,
    age: int,
    gender: str,
    last_seen_location: str,
    contact_info: str,
    reporter_email: str,
    description: str,
    face_encoding: np.ndarray,
    image_bytes: bytes,
) -> str:
    """
    Store a missing person record with their face encoding in MongoDB Atlas.

    Args:
        name: Full name of the missing person
        age: Age at time of disappearance
        gender: Gender
        last_seen_location: Last known location
        contact_info: Phone/email of the reporter
        reporter_email: Email to send alert when match is found
        description: Additional details (clothing, features, etc.)
        face_encoding: 128-dimensional numpy array from face_recognition
        image_bytes: Raw image bytes for storage

    Returns:
        The inserted document's _id as a string
    """
    collection = get_collection()

    document = {
        "name": name,
        "age": age,
        "gender": gender,
        "last_seen_location": last_seen_location,
        "contact_info": contact_info,
        "reporter_email": reporter_email,
        "description": description,
        "face_encoding": face_encoding.tolist(),  # numpy array → list for MongoDB
        "image": image_bytes,
        "status": "missing",
        "registered_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
    }

    result = collection.insert_one(document)
    return str(result.inserted_id)


# ---------------------------------------------------------------------------
# Fetch all records (for matching)
# ---------------------------------------------------------------------------
def get_all_missing_persons():
    """
    Retrieve all missing person records from the database.

    Returns:
        List of dicts with _id, name, age, gender, last_seen_location,
        contact_info, description, face_encoding (as numpy array), image, status
    """
    collection = get_collection()
    records = []

    for doc in collection.find({"status": "missing"}):
        doc["face_encoding"] = np.array(doc["face_encoding"])
        records.append(doc)

    return records


# ---------------------------------------------------------------------------
# Get a single record by ID
# ---------------------------------------------------------------------------
def get_person_by_id(person_id: str):
    """Fetch a single missing person record by its MongoDB _id."""
    from bson.objectid import ObjectId

    collection = get_collection()
    doc = collection.find_one({"_id": ObjectId(person_id)})
    if doc:
        doc["face_encoding"] = np.array(doc["face_encoding"])
    return doc


# ---------------------------------------------------------------------------
# Update status (e.g., mark as found)
# ---------------------------------------------------------------------------
def mark_as_found(person_id: str):
    """Update a missing person's status to 'found'."""
    from bson.objectid import ObjectId

    collection = get_collection()
    collection.update_one(
        {"_id": ObjectId(person_id)},
        {"$set": {"status": "found", "updated_at": datetime.utcnow()}},
    )


# ---------------------------------------------------------------------------
# Get record count
# ---------------------------------------------------------------------------
def get_total_count():
    """Return total number of missing person records."""
    collection = get_collection()
    return collection.count_documents({})


def get_missing_count():
    """Return number of currently missing persons."""
    collection = get_collection()
    return collection.count_documents({"status": "missing"})


def get_found_count():
    """Return number of found persons."""
    collection = get_collection()
    return collection.count_documents({"status": "found"})


# ---------------------------------------------------------------------------
# Delete a record
# ---------------------------------------------------------------------------
def delete_person(person_id: str):
    """Delete a missing person record by its MongoDB _id."""
    from bson.objectid import ObjectId

    collection = get_collection()
    collection.delete_one({"_id": ObjectId(person_id)})

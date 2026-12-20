from flask import Flask, render_template, request, send_from_directory
import sqlite3
import re
import os
from difflib import SequenceMatcher
from datetime import datetime
from werkzeug.utils import secure_filename

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


app = Flask(__name__)

DATABASE = "database.db"
UPLOAD_FOLDER = "uploads"

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# LOAD CLIP AI MODEL
# ============================================================

print("Loading CLIP AI model...")

MODEL_NAME = "openai/clip-vit-base-patch32"

clip_model = CLIPModel.from_pretrained(MODEL_NAME)
clip_processor = CLIPProcessor.from_pretrained(MODEL_NAME)

clip_model.eval()

print("CLIP AI model loaded successfully!")


# ============================================================
# DATABASE
# ============================================================

def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def create_database():
    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_type TEXT NOT NULL,
            item_name TEXT NOT NULL,
            category TEXT NOT NULL,
            location TEXT NOT NULL,
            date TEXT NOT NULL,
            description TEXT NOT NULL,
            image_path TEXT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT NOT NULL
        )
    """)

    connection.commit()

    # Add status column to existing database
    try:
        connection.execute("""
            ALTER TABLE items
            ADD COLUMN status TEXT DEFAULT 'Submitted'
        """)

        connection.commit()

        print("Status column added successfully.")

    except sqlite3.OperationalError:
        # Column already exists
        pass

    # Make sure old records have a status
    connection.execute("""
        UPDATE items
        SET status = 'Submitted'
        WHERE status IS NULL
    """)

    connection.commit()
    connection.close()


# ============================================================
# IMAGE UPLOAD
# ============================================================

def allowed_file(filename):
    return (
        "." in filename
        and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def save_image(image):

    if image is None:
        return None

    if image.filename == "":
        return None

    if not allowed_file(image.filename):
        return None

    filename = secure_filename(image.filename)

    timestamp = datetime.now().strftime(
        "%Y%m%d%H%M%S%f"
    )

    filename = timestamp + "_" + filename

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    image.save(filepath)

    return filename


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = text.lower()

    replacements = {
        "noice": "noise",
        "smart watch": "smartwatch",
        "smart-watch": "smartwatch",
        "i phone": "iphone",
        "cell phone": "phone",
        "mobile phone": "phone",
        "laptop computer": "laptop",
        "ear buds": "earbuds",
        "ear bud": "earbud",
        "back pack": "backpack"
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# TEXT SIMILARITY
# ============================================================

def word_similarity(text1, text2):

    text1 = normalize_text(text1)
    text2 = normalize_text(text2)

    if not text1 or not text2:
        return 0

    words1 = set(text1.split())
    words2 = set(text2.split())

    if not words1 or not words2:
        return 0

    common_words = words1.intersection(words2)

    return len(common_words) / min(
        len(words1),
        len(words2)
    )


def text_similarity(text1, text2):

    text1 = normalize_text(text1)
    text2 = normalize_text(text2)

    if not text1 or not text2:
        return 0

    sequence_score = SequenceMatcher(
        None,
        text1,
        text2
    ).ratio()

    word_score = word_similarity(
        text1,
        text2
    )

    return (
        sequence_score * 0.45
        +
        word_score * 0.55
    )


# ============================================================
# LOCATION SIMILARITY
# ============================================================

def location_similarity(location1, location2):

    location1 = normalize_text(location1)
    location2 = normalize_text(location2)

    if not location1 or not location2:
        return 0

    if location1 == location2:
        return 1

    if (
        location1 in location2
        or
        location2 in location1
    ):
        return 0.9

    return text_similarity(
        location1,
        location2
    )


# ============================================================
# DATE SIMILARITY
# ============================================================

def date_similarity(date1, date2):

    try:

        first_date = datetime.strptime(
            date1,
            "%Y-%m-%d"
        )

        second_date = datetime.strptime(
            date2,
            "%Y-%m-%d"
        )

        difference = abs(
            (first_date - second_date).days
        )

        if difference == 0:
            return 1.0

        elif difference == 1:
            return 0.9

        elif difference == 2:
            return 0.8

        elif difference == 3:
            return 0.7

        elif difference == 4:
            return 0.6

        elif difference == 5:
            return 0.5

        elif difference == 6:
            return 0.4

        elif difference == 7:
            return 0.3

        else:
            return 0.1

    except:
        return 0


# ============================================================
# AI IMAGE FEATURES
# ============================================================

def get_image_features(image_path):

    if not image_path:
        return None

    full_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        image_path
    )

    if not os.path.exists(full_path):
        return None

    try:

        image = Image.open(
            full_path
        ).convert("RGB")

        inputs = clip_processor(
            images=image,
            return_tensors="pt"
        )

        with torch.no_grad():

            outputs = clip_model.vision_model(
                pixel_values=inputs["pixel_values"]
            )

            image_features = clip_model.visual_projection(
                outputs.pooler_output
            )

            image_features = torch.nn.functional.normalize(
                image_features,
                p=2,
                dim=-1
            )

        return image_features

    except Exception as error:

        print(
            "Image processing error:",
            error
        )

        return None


# ============================================================
# AI IMAGE SIMILARITY
# ============================================================

def image_similarity(image1_path, image2_path):

    if not image1_path or not image2_path:
        return None

    features1 = get_image_features(
        image1_path
    )

    features2 = get_image_features(
        image2_path
    )

    if features1 is None or features2 is None:
        return None

    similarity = torch.matmul(
        features1,
        features2.T
    ).item()

    similarity_percentage = similarity * 100

    similarity_percentage = max(
        0,
        min(100, similarity_percentage)
    )

    return similarity_percentage


# ============================================================
# MATCH DETAILS
# ============================================================

def calculate_match_details(
    lost_item,
    found_item
):

    name_score = text_similarity(
        lost_item["item_name"],
        found_item["item_name"]
    )

    description_score = text_similarity(
        lost_item["description"],
        found_item["description"]
    )

    lost_category = normalize_text(
        lost_item["category"]
    )

    found_category = normalize_text(
        found_item["category"]
    )

    if lost_category == found_category:
        category_score = 1
    else:
        category_score = 0

    location_score = location_similarity(
        lost_item["location"],
        found_item["location"]
    )

    date_score = date_similarity(
        lost_item["date"],
        found_item["date"]
    )

    image_score = image_similarity(
        lost_item["image_path"],
        found_item["image_path"]
    )

    # --------------------------------------------------------
    # WEIGHTS
    # --------------------------------------------------------

    name_weight = 30
    description_weight = 25
    category_weight = 10
    location_weight = 5
    date_weight = 5
    image_weight = 25

    weighted_score = 0
    total_weight = 0

    weighted_score += name_score * name_weight
    total_weight += name_weight

    weighted_score += (
        description_score
        * description_weight
    )
    total_weight += description_weight

    weighted_score += (
        category_score
        * category_weight
    )
    total_weight += category_weight

    weighted_score += (
        location_score
        * location_weight
    )
    total_weight += location_weight

    weighted_score += (
        date_score
        * date_weight
    )
    total_weight += date_weight

    # Only use image score when both items have images
    if image_score is not None:

        weighted_score += (
            (image_score / 100)
            * image_weight
        )

        total_weight += image_weight

    final_score = (
        weighted_score
        / total_weight
    ) * 100

    final_score = round(
        final_score
    )

    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    if final_score >= 80:
        confidence = "High"

    elif final_score >= 60:
        confidence = "Medium"

    else:
        confidence = "Possible"

    # --------------------------------------------------------
    # CATEGORY RESULT
    # --------------------------------------------------------

    if category_score == 1:
        category_result = "Same category"
    else:
        category_result = "Different category"

    # --------------------------------------------------------
    # LOCATION RESULT
    # --------------------------------------------------------

    if location_score >= 0.9:
        location_result = "Very similar"

    elif location_score >= 0.6:
        location_result = "Similar"

    else:
        location_result = "Different"

    # --------------------------------------------------------
    # DATE RESULT
    # --------------------------------------------------------

    try:

        first_date = datetime.strptime(
            lost_item["date"],
            "%Y-%m-%d"
        )

        second_date = datetime.strptime(
            found_item["date"],
            "%Y-%m-%d"
        )

        days_difference = abs(
            (first_date - second_date).days
        )

        if days_difference == 0:
            date_result = "Same day"

        elif days_difference == 1:
            date_result = "1 day apart"

        else:
            date_result = (
                f"{days_difference} days apart"
            )

    except:

        date_result = "Date unavailable"

    return {
        "score": final_score,
        "confidence": confidence,

        "name_score": round(
            name_score * 100
        ),

        "description_score": round(
            description_score * 100
        ),

        "category_score": round(
            category_score * 100
        ),

        "location_score": round(
            location_score * 100
        ),

        "date_score": round(
            date_score * 100
        ),

        "image_score": (
            round(image_score)
            if image_score is not None
            else None
        ),

        "category_result": category_result,
        "location_result": location_result,
        "date_result": date_result
    }


# ============================================================
# FIND MATCHES
# ============================================================

def find_matches(lost_item):

    connection = get_db()

    found_items = connection.execute("""
        SELECT *
        FROM items
        WHERE item_type = 'Found'
        AND status != 'Resolved'
        AND id != ?
    """, (
        lost_item["id"],
    )).fetchall()

    connection.close()

    matches = []

    for found_item in found_items:

        details = calculate_match_details(
            lost_item,
            found_item
        )

        if details["score"] >= 25:

            matches.append({
                "item": found_item,
                "score": details["score"],
                "details": details
            })

    matches.sort(
        key=lambda match: match["score"],
        reverse=True
    )

    return matches[:5]


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    search = request.args.get(
        "search",
        ""
    ).strip()

    category = request.args.get(
        "category",
        ""
    ).strip()

    item_type = request.args.get(
        "item_type",
        ""
    ).strip()

    connection = get_db()

    query = """
        SELECT *
        FROM items
        WHERE status != 'Resolved'
    """

    parameters = []

    # SEARCH
    if search:

        query += """
            AND (
                item_name LIKE ?
                OR description LIKE ?
                OR category LIKE ?
                OR location LIKE ?
            )
        """

        search_value = f"%{search}%"

        parameters.extend([
            search_value,
            search_value,
            search_value,
            search_value
        ])

    # CATEGORY
    if category:

        query += """
            AND category = ?
        """

        parameters.append(
            category
        )

    # LOST / FOUND
    if item_type:

        query += """
            AND item_type = ?
        """

        parameters.append(
            item_type
        )

    query += """
        ORDER BY id DESC
    """

    items = connection.execute(
        query,
        parameters
    ).fetchall()

    connection.close()

    return render_template(
        "index.html",
        items=items,
        search=search,
        category=category,
        item_type=item_type
    )


# ============================================================
# REPORT LOST PAGE
# ============================================================

@app.route("/report-lost")
def report_lost():

    return render_template(
        "report-lost.html"
    )


# ============================================================
# REPORT FOUND PAGE
# ============================================================

@app.route("/report-found")
def report_found():

    return render_template(
        "report-found.html"
    )


# ============================================================
# SUBMIT LOST ITEM
# ============================================================

@app.route(
    "/submit-lost",
    methods=["POST"]
)
def submit_lost():

    item_name = request.form["item_name"]
    category = request.form["category"]
    location = request.form["location"]
    date = request.form["date"]
    description = request.form["description"]

    name = request.form["name"]
    email = request.form["email"]
    phone = request.form["phone"]

    image = request.files.get(
        "image"
    )

    image_filename = save_image(
        image
    )

    connection = get_db()

    connection.execute("""
        INSERT INTO items (
            item_type,
            item_name,
            category,
            location,
            date,
            description,
            image_path,
            name,
            email,
            phone,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        "Lost",
        item_name,
        category,
        location,
        date,
        description,
        image_filename,
        name,
        email,
        phone,
        "Submitted"
    ))

    connection.commit()
    connection.close()

    return """
        <h1>Lost Item Submitted Successfully!</h1>

        <p>Your report has been saved.</p>

        <a href="/">
            Return to Home
        </a>
    """


# ============================================================
# SUBMIT FOUND ITEM
# ============================================================

@app.route(
    "/submit-found",
    methods=["POST"]
)
def submit_found():

    item_name = request.form["item_name"]
    category = request.form["category"]
    location = request.form["location"]
    date = request.form["date"]
    description = request.form["description"]

    name = request.form["name"]
    email = request.form["email"]
    phone = request.form["phone"]

    image = request.files.get(
        "image"
    )

    image_filename = save_image(
        image
    )

    connection = get_db()

    connection.execute("""
        INSERT INTO items (
            item_type,
            item_name,
            category,
            location,
            date,
            description,
            image_path,
            name,
            email,
            phone,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        "Found",
        item_name,
        category,
        location,
        date,
        description,
        image_filename,
        name,
        email,
        phone,
        "Submitted"
    ))

    connection.commit()
    connection.close()

    return """
        <h1>Found Item Submitted Successfully!</h1>

        <p>Your report has been saved.</p>

        <a href="/">
            Return to Home
        </a>
    """


# ============================================================
# SERVE UPLOADED IMAGES
# ============================================================

@app.route(
    "/uploads/<filename>"
)
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ============================================================
# UPDATE ITEM STATUS
# ============================================================

@app.route(
    "/update-status/<int:item_id>",
    methods=["POST"]
)
def update_status(item_id):

    status = request.form.get(
        "status"
    )

    allowed_statuses = {
        "Submitted",
        "Claimed",
        "Resolved"
    }

    if status not in allowed_statuses:

        return "Invalid status", 400

    connection = get_db()

    connection.execute("""
        UPDATE items
        SET status = ?
        WHERE id = ?
    """, (
        status,
        item_id
    ))

    connection.commit()
    connection.close()

    return """
        <h1>Status Updated Successfully!</h1>

        <p>
            The item status has been updated.
        </p>

        <a href="/item/{}">
            Return to Item
        </a>
    """.format(item_id)


# ============================================================
# ITEM DETAILS
# ============================================================

@app.route(
    "/item/<int:item_id>"
)
def item_details(item_id):

    connection = get_db()

    item = connection.execute("""
        SELECT *
        FROM items
        WHERE id = ?
    """, (
        item_id,
    )).fetchone()

    connection.close()

    if item is None:

        return """
            <h1>Item Not Found</h1>

            <p>
                The item you are looking for
                does not exist.
            </p>

            <a href="/">
                Return to Home
            </a>
        """, 404

    matches = []

    if item["item_type"] == "Lost":

        print(
            "\nCalculating AI matches for:",
            item["item_name"]
        )

        matches = find_matches(
            item
        )

        print(
            "Matching completed."
        )

    return render_template(
        "item-details.html",
        item=item,
        matches=matches
    )


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    os.makedirs(
        UPLOAD_FOLDER,
        exist_ok=True
    )

    create_database()

    app.run(
        debug=True
    )
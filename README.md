# Campus Lost and Found Application

An AI-powered Campus Lost and Found web application designed to help students report, search and recover misplaced belongings within a campus environment.

## Overview

Finding lost belongings in a college campus can be difficult and time-consuming. This application provides a centralized platform where users can report lost or found items and discover potential matches using AI-based image similarity.

## Technologies Used

- **Backend:** Python, Flask
- **Frontend:** HTML, CSS, JavaScript
- **Database:** SQLite
- **AI Image Matching:** Pretrained CLIP model
- **Similarity Calculation:** Cosine Similarity

## Key Features

- Report lost items with relevant information.
- Report found items.
- Search and filter items by category and type.
- View item details and contact information.
- AI-powered image similarity matching.
- Text, location and date-based similarity comparison.
- Combined similarity score with confidence information.
- Track item statuses: Submitted, Claimed and Resolved.
- Exclude resolved items from active listings and matching.

## AI-Based Matching

The application uses a pretrained CLIP model to compare item images and identify visually similar objects.

It also considers additional information, including:
- Item descriptions
- Location
- Date

These similarity signals contribute to a combined matching score to help identify potential lost-and-found matches.

## Database

The application uses SQLite to store item information and associated records.

## Project Structure

- `app.py` – Main Flask application.
- `database.db` – SQLite database.
- `ai_test.py` – AI testing module.
- `ai_similarity_test.py` – Image similarity testing module.
- `index.html` – Main application page.
- `item-details.html` – Item details page.
- `report-lost.html` – Lost item reporting page.
- `report-found.html` – Found item reporting page.

## How to Run

1. Clone this repository.
2. Install the required Python dependencies.
3. Ensure the database file is available.
4. Run the Flask application:

   `python app.py`

5. Open your browser and visit:

   `http://127.0.0.1:5000`

## Project Objective

To simplify the process of recovering misplaced belongings in educational institutions through a centralized reporting platform and AI-assisted image matching.

---

**Developed as an academic project.**

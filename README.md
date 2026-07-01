# Face Emotion Detection Using RNN

A professional Flask-based web application for detecting human facial emotions from uploaded images and webcam streams using CNN + LSTM deep learning.

## Project Overview

This project includes:
- User authentication with registration, login, profile management
- Image upload-based emotion detection interface
- Prediction history stored in MongoDB
- Dashboard showing prediction statistics
- Modular Flask backend and Bootstrap frontend

## Getting Started

### Prerequisites
- Python 3.11+
- MongoDB running locally or a MongoDB Atlas cluster
- Git

### Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd FaceEmotionDetection
   ```
2. Create a Python virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file if needed and set `MONGODB_URI` and `SECRET_KEY`.

### Run the app

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Default Login Credentials

- Admin login page: `http://127.0.0.1:5000/login`
- Admin email: `admin@faceemotion.com`
- Admin password: `Admin@1234`

If you need a normal account, use `http://127.0.0.1:5000/register`.

## MongoDB Connection Details

- Host: `localhost`
- Port: `27017`
- Database: `face_emotion`
- Collections: `users`, `predictions`, `model_info`

If you want to use MongoDB Atlas, set `MONGODB_URI` in a `.env` file.

## Folder Structure

- `app.py` - Flask application and authentication routes
- `templates/` - HTML templates for the application pages
- `static/` - CSS and JS assets
- `models/` - Saved model files
- `uploads/` - Uploaded images
- `dataset/` - Dataset storage location
- `reports/` - Generated reports
- `graphs/` - Training graphs
- `requirements.txt` - Python dependencies

## Next Modules

This scaffold includes Module 1 and initial frontend/backend integration. Next steps:
- Add dataset preprocessing
- Add training script with CNN + LSTM architecture
- Add prediction and webcam modules
- Add admin panel and analytics dashboard
- Add report generation and deployment instructions

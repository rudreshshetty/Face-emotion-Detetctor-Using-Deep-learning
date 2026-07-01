import os
import time
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, session, Response, jsonify, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from pymongo import MongoClient
from bson.objectid import ObjectId
from predict import EmotionPredictor

# Flask app initialization
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'supersecretkey123')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5 MB limit for uploads

# MongoDB initialization
mongo_uri = os.environ.get('MONGODB_URI', 'mongodb://localhost:27017/')
client = MongoClient(mongo_uri)
db = client['face_emotion']
users_collection = db['users']
predictions_collection = db['predictions']
model_collection = db['model_info']

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
EMOTION_CLASSES = ['Happy', 'Sad', 'Angry', 'Fear', 'Surprise', 'Disgust', 'Neutral']

try:
    emotion_predictor = EmotionPredictor()
except Exception as exc:
    print(f'Warning: Could not initialize emotion predictor: {exc}')
    emotion_predictor = None


def ensure_default_admin():
    """Create a default admin account if none exists."""
    admin_email = os.environ.get('DEFAULT_ADMIN_EMAIL', 'admin@faceemotion.com')
    admin_password = os.environ.get('DEFAULT_ADMIN_PASSWORD', 'Admin@1234')
    admin_user = users_collection.find_one({'email': admin_email, 'role': 'admin'})
    if not admin_user:
        users_collection.insert_one({
            'name': 'Administrator',
            'email': admin_email,
            'password': generate_password_hash(admin_password),
            'created_at': datetime.utcnow(),
            'role': 'admin'
        })
        print('Default admin user created:', admin_email)


def allowed_file(filename):
    """Return True if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def home():
    """Render the home page."""
    return render_template('home.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Register a new user with hashed password and email validation."""
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if not all([name, email, password, confirm_password]):
            flash('Please fill all required fields.', 'warning')
            return redirect(url_for('register'))

        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return redirect(url_for('register'))

        existing_user = users_collection.find_one({'email': email})
        if existing_user:
            flash('Email already registered. Please login.', 'info')
            return redirect(url_for('login'))

        hashed_password = generate_password_hash(password)
        users_collection.insert_one({
            'name': name,
            'email': email,
            'password': hashed_password,
            'created_at': datetime.utcnow(),
            'role': 'user'
        })
        flash('Registration successful. Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Allow existing users to log in with email and password."""
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        if not all([email, password]):
            flash('Please provide both email and password.', 'warning')
            return redirect(url_for('login'))

        user = users_collection.find_one({'email': email})
        if not user or not check_password_hash(user['password'], password):
            flash('Invalid email or password.', 'danger')
            return redirect(url_for('login'))

        session['user_id'] = str(user['_id'])
        session['user_name'] = user['name']
        session['user_email'] = user['email']
        session['role'] = user.get('role', 'user')
        flash('Successfully logged in.', 'success')
        return redirect(url_for('dashboard'))

    return render_template('login.html')


@app.route('/logout')
def logout():
    """Clear user session and redirect to home."""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))


def login_required(view_function):
    """Decorator to require login for protected views."""
    def wrapped_view(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to continue.', 'warning')
            return redirect(url_for('login'))
        return view_function(*args, **kwargs)
    wrapped_view.__name__ = view_function.__name__
    return wrapped_view


def generate_frames():
    """Generate live webcam frames with emotion detection as an MJPEG stream."""
    cap = None
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def _pad_bbox(img, x, y, w, h, pad_ratio=0.20):
        h_img, w_img = img.shape[:2]
        pad = int(max(w, h) * pad_ratio)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        return x1, y1, x2 - x1, y2 - y1

    try:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, 'CAP_DSHOW') else cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError('Camera not available')

        while True:
            success, frame = cap.read()
            if not success:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(60, 60))
            if len(faces) > 0:
                faces = sorted(faces, key=lambda item: item[2] * item[3], reverse=True)[:1]
            else:
                if emotion_predictor:
                    emotion_predictor.reset_smoothing()

            for (x, y, w, h) in faces:
                # pad bbox to include mouth and surrounding context (helps detecting smiles)
                px, py, pw, ph = _pad_bbox(frame, x, y, w, h, pad_ratio=0.25)
                cv2.rectangle(frame, (px, py), (px + pw, py + ph), (0, 255, 0), 2)

                if emotion_predictor:
                    try:
                        # get both tight and padded crops for ensemble
                        tight = frame[y:y+h, x:x+w]
                        padded = frame[py:py+ph, px:px+pw]
                        if hasattr(emotion_predictor, 'predict_ensemble'):
                            emotion, confidence, probabilities = emotion_predictor.predict_ensemble([tight, padded])
                        else:
                            # fallback: use padded crop
                            emotion, confidence, probabilities = emotion_predictor.predict_with_probabilities(padded)
                        if emotion == 'Uncertain' or confidence is None:
                            cv2.putText(frame, 'Uncertain', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        else:
                            label = f'{emotion} ({confidence:.2f})'
                            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    except Exception as exc:
                        print(f'Webcam prediction error: {exc}')
                        cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03)
    except Exception as exc:
        print(f'Webcam stream error: {exc}')
        # Try to show error frame
        try:
            error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(error_frame, 'Camera unavailable', (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', error_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except:
            pass
    finally:
        if cap is not None:
            cap.release()


@app.route('/reload_model', methods=['POST'])
@login_required
def reload_model():
    """Reload the emotion model at runtime without restarting the application."""
    if emotion_predictor is None:
        message = 'Emotion predictor is not initialized. Please start the app after training the model.'
        if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': False, 'message': message}), 500
        flash(message, 'danger')
        return redirect(request.referrer or url_for('dashboard'))

    try:
        emotion_predictor.load_model()
        emotion_predictor.reset_smoothing()
        message = 'Emotion model reloaded successfully.'
        if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': True, 'message': message})
        flash(message, 'success')
    except Exception as exc:
        message = f'Failed to reload emotion model: {exc}'
        if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': False, 'message': message}), 500
        flash(message, 'danger')
    return redirect(request.referrer or url_for('dashboard'))


@app.route('/webcam')
@login_required
def webcam():
    """Render the webcam page."""
    return render_template('webcam.html')


@app.route('/video_feed')
@login_required
def video_feed():
    """Serve the webcam video stream."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/dashboard')
@login_required
def dashboard():
    """Show the user dashboard with prediction statistics."""
    user_id = session['user_id']
    total_predictions = predictions_collection.count_documents({'user_id': ObjectId(user_id)})
    today = datetime.utcnow().date()
    todays_count = predictions_collection.count_documents({
        'user_id': ObjectId(user_id),
        'created_at': {'$gte': datetime(today.year, today.month, today.day)}
    })

    return render_template('dashboard.html', total_predictions=total_predictions,
                           todays_count=todays_count,
                           user_name=session.get('user_name'))


@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_image():
    """Allow users to upload an image for prediction."""
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No image file selected.', 'warning')
            return redirect(url_for('upload_image'))

        file = request.files['image']
        if file.filename == '':
            flash('No image file selected.', 'warning')
            return redirect(url_for('upload_image'))

        if not allowed_file(file.filename):
            flash('Only PNG, JPG, or JPEG files are allowed.', 'danger')
            return redirect(url_for('upload_image'))

        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)
        # Run prediction on the uploaded image
        try:
            img = cv2.imread(save_path)
            if img is None:
                raise ValueError('Uploaded file could not be read as an image')

            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(60, 60))

            if len(faces) == 0:
                flash('No face detected in the uploaded image.', 'warning')
                return redirect(url_for('dashboard'))

            # pick the largest face and pad bbox to include mouth/context
            faces = sorted(faces, key=lambda item: item[2] * item[3], reverse=True)
            x, y, w, h = faces[0]
            pad = int(max(w, h) * 0.25)
            h_img, w_img = img.shape[:2]
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w_img, x + w + pad)
            y2 = min(h_img, y + h + pad)
            face_roi = img[y1:y2, x1:x2]

            if emotion_predictor is None:
                flash('Emotion predictor is not available. Ensure the model is loaded.', 'danger')
                return redirect(url_for('dashboard'))

            # ensemble over tight crop and padded crop to boost smile detection
            tight = img[y:y+h, x:x+w]
            padded = face_roi
            if hasattr(emotion_predictor, 'predict_ensemble'):
                emotion, confidence, probabilities = emotion_predictor.predict_ensemble([tight, padded])
            else:
                emotion, confidence, probabilities = emotion_predictor.predict_with_probabilities(face_roi)

            # Save prediction to DB if user is logged in
            try:
                user_id = session.get('user_id')
                record = {
                    'user_id': ObjectId(user_id) if user_id else None,
                    'image_path': filename,
                    'emotion': emotion,
                    'confidence': float(confidence) if confidence is not None else None,
                    'probabilities': probabilities,
                    'source': 'upload',
                    'created_at': datetime.utcnow()
                }
                predictions_collection.insert_one(record)
            except Exception as exc:
                print(f'Prediction DB save error: {exc}')
                # Don't block the response on DB failures
                pass

            # Prepare top predictions summary
            top_preds = []
            try:
                top_preds = emotion_predictor.get_top_predictions(probabilities, top_n=3)
            except Exception:
                top_preds = []

            top_str = ', '.join([f"{lbl} ({score:.2f})" for lbl, score in top_preds]) if top_preds else ''

            if emotion is None:
                flash('Prediction failed. See server logs for details.', 'danger')
            elif emotion == 'Uncertain' or confidence is None:
                msg = 'Prediction uncertain. Try a clearer image.'
                if top_str:
                    msg += f' Top: {top_str}'
                flash(msg, 'warning')
            else:
                msg = f'Prediction: {emotion} ({confidence:.2f})'
                if top_str:
                    msg += f' — Top: {top_str}'
                flash(msg, 'success')

            return redirect(url_for('dashboard'))
        except Exception as exc:
            print(f'Upload prediction error: {exc}')
            flash(f'Failed to process uploaded image: {exc}', 'danger')
            return redirect(url_for('upload_image'))

    return render_template('upload.html')


@app.route('/history')
@login_required
def history():
    """Show prediction history for the logged-in user."""
    user_id = ObjectId(session['user_id'])
    records = list(predictions_collection.find({'user_id': user_id}).sort('created_at', -1))
    return render_template('history.html', records=records)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    """Allow the user to view and update profile information."""
    user_id = ObjectId(session['user_id'])
    user = users_collection.find_one({'_id': user_id})

    if request.method == 'POST':
        name = request.form.get('name')
        if name:
            users_collection.update_one({'_id': user_id}, {'$set': {'name': name}})
            session['user_name'] = name
            flash('Profile updated successfully.', 'success')
            return redirect(url_for('profile'))

    return render_template('profile.html', user=user)


@app.route('/admin')
def admin_portal():
    """Placeholder admin dashboard route."""
    if session.get('role') != 'admin':
        flash('Admin access required.', 'danger')
        return redirect(url_for('login'))
    return render_template('admin.html')


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    ensure_default_admin()
    app.run(debug=True, use_reloader=False)

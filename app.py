import flask
import numpy as np
import os
import random
import logging
import json
from werkzeug.utils import secure_filename

# Import Database operations
from database import (
    init_db, add_scan, get_all_scans, delete_scan, 
    restore_scan, get_analytics_summary, verify_user
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = flask.Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'waste-segregation-secret-key-12345')

# Fallback/Mock Mode check for TensorFlow dependencies
MOCK_MODE = False
model = None

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    
    model_path = 'waste_model.h5'
    if os.path.exists(model_path):
        model = load_model(model_path)
        logger.info("TensorFlow model loaded successfully.")
    else:
        logger.warning(f"{model_path} not found. Running in MOCK MODE.")
        MOCK_MODE = True
except ImportError:
    logger.warning("TensorFlow/Keras dependencies not found. Running in MOCK MODE.")
    MOCK_MODE = True

# Initialize database tables and insert admin user
init_db()

# Load model metadata if available
metadata = {}
CLASSES_LIST = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
CONFIDENCE_THRESHOLD = 0.60

if os.path.exists('model_metadata.json'):
    try:
        with open('model_metadata.json', 'r') as f:
            metadata = json.load(f)
            CLASSES_LIST = metadata.get('classes', CLASSES_LIST)
            CONFIDENCE_THRESHOLD = metadata.get('confidence_threshold', CONFIDENCE_THRESHOLD)
            logger.info(f"Loaded model metadata: version {metadata.get('model_version')}, threshold {CONFIDENCE_THRESHOLD}")
    except Exception as e:
        logger.error(f"Error loading model_metadata.json: {str(e)}")

classes = {i: cls_name for i, cls_name in enumerate(CLASSES_LIST)}

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Middleware for Authentication
def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in flask.session:
            return flask.redirect(flask.url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated_function

# Client routes
@app.route('/')
def home():
    return flask.render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in flask.request.files:
        return flask.jsonify({'error': 'No file uploaded'}), 400

    file = flask.request.files['file']

    if file.filename == '':
        return flask.jsonify({'error': 'No selected file'}), 400

    # Sanitize filename to prevent directory traversal / security issues
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    result = 'trash'
    confidence = 0.50

    if MOCK_MODE:
        # Mock prediction logic: pick a random class and high confidence score
        result = random.choice(list(classes.values()))
        confidence = round(random.uniform(0.75, 0.99), 4)
        logger.info(f"[MOCK] Predicted: {result} with confidence {confidence}")
    else:
        try:
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            prediction = model.predict(img_array)
            predicted_class = np.argmax(prediction)
            confidence = float(np.max(prediction))
            result = classes[predicted_class]

            # Confidence Calibration Check
            if confidence < CONFIDENCE_THRESHOLD:
                logger.info(f"Inference confidence {confidence:.4f} is below threshold {CONFIDENCE_THRESHOLD}. Overriding class to 'unknown'.")
                result = 'unknown'
        except Exception as e:
            logger.error(f"Error during model prediction: {str(e)}")
            return flask.jsonify({'error': 'Inference failed'}), 500

    # Recommendation guidelines
    guidelines = {
        'cardboard': 'Recyclable. Flatten the box and place it in the paper/cardboard recycling bin.',
        'glass': 'Recyclable. Rinse thoroughly and place in the glass recycling container.',
        'metal': 'Recyclable. Clean off any food residue and place in the metal/can recycling bin.',
        'paper': 'Recyclable. Ensure it is clean and dry, then place in the paper recycling bin.',
        'plastic': 'Recyclable. Check the plastic type code, rinse, and place in the plastic recycling bin.',
        'trash': 'Non-recyclable. Dispose of this item in the general landfill waste bin.',
        'unknown': 'Unrecognized material. Please dispose of this item in the general landfill waste bin, or check local specialty recycling guidelines.'
    }
    
    suggestion = guidelines.get(result, 'Dispose of in accordance with local waste regulations.')

    # Save to SQLite database
    try:
        # Ensure filepath uses standard forward slashes for web access
        web_filepath = filepath.replace('\\', '/')
        add_scan(filename, web_filepath, result, confidence, suggestion)
    except Exception as e:
        logger.error(f"Database insertion failed: {str(e)}")

    return flask.jsonify({
        'class': result,
        'confidence': confidence,
        'filepath': web_filepath,
        'suggestion': suggestion
    })

# Admin routes
@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if 'user_id' in flask.session:
        return flask.redirect(flask.url_for('admin_dashboard'))
        
    error = None
    if flask.request.method == 'POST':
        username = flask.request.form.get('username')
        password = flask.request.form.get('password')
        
        user = verify_user(username, password)
        if user:
            flask.session['user_id'] = user['id']
            flask.session['username'] = user['username']
            flask.session['role'] = user['role']
            return flask.redirect(flask.url_for('admin_dashboard'))
        else:
            error = 'Invalid credentials'
            
    return flask.render_template('login.html', error=error)

@app.route('/admin/logout')
def admin_logout():
    flask.session.clear()
    return flask.redirect(flask.url_for('admin_login'))

@app.route('/admin')
@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    return flask.render_template('dashboard.html')

# Admin REST APIs for dynamic updates (AJAX)
@app.route('/api/admin/analytics', methods=['GET'])
@login_required
def api_analytics():
    try:
        data = get_analytics_summary()
        return flask.jsonify(data)
    except Exception as e:
        return flask.jsonify({'error': str(e)}), 500

@app.route('/api/admin/scans', methods=['GET'])
@login_required
def api_scans():
    try:
        # Admins should see all scans, including soft-deleted ones, so they can restore them
        scans = get_all_scans(include_deleted=True)
        return flask.jsonify(scans)
    except Exception as e:
        return flask.jsonify({'error': str(e)}), 500

@app.route('/api/admin/scan/delete/<int:scan_id>', methods=['POST'])
@login_required
def api_delete_scan(scan_id):
    try:
        delete_scan(scan_id, soft=True)
        return flask.jsonify({'success': True, 'message': 'Scan record soft-deleted successfully'})
    except Exception as e:
        return flask.jsonify({'error': str(e)}), 500

@app.route('/api/admin/scan/restore/<int:scan_id>', methods=['POST'])
@login_required
def api_restore_scan(scan_id):
    try:
        restore_scan(scan_id)
        return flask.jsonify({'success': True, 'message': 'Scan record restored successfully'})
    except Exception as e:
        return flask.jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Bind to all interfaces (0.0.0.0) so it's accessible across local networks if needed
    app.run(host='0.0.0.0', port=5000, debug=True)

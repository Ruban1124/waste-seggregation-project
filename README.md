# EcoScan: AI-Powered Waste Segregation System

EcoScan is a production-ready, full-stack deep learning application built to classify different types of waste materials (cardboard, glass, metal, paper, plastic, and trash) and track classification metrics via an interactive, secure administrative dashboard.

---

## 🚀 Key Features

- **CNN Classification Engine**: Custom Convolutional Neural Network (CNN) built with TensorFlow/Keras to perform waste image classification.
- **Resilient Fallback Mode**: If TensorFlow or the model file `waste_model.h5` is not available, the backend automatically transitions to a warning-logged **Mock Mode** so the application interface, database, and administration panel remain fully functional for development, testing, and reviews.
- **Glassmorphic User UI**: Dynamic Single Page Application (SPA) with drag-and-drop uploading, instant preview, scanning animation sweep, and recommendations.
- **Interactive Admin Portal**:
  - Live statistics reporting (Total Scans, Average Confidence, Top Material Class).
  - Visualization charts (powered by Chart.js) depicting material distributions and scan volume trends over time.
  - CRUD database logging table with search filtration, soft-delete, and restoration of records.
- **Secure Persistence Layer**: Embedded SQLite database architecture with protection against SQL Injection and path traversal.
- **Session-Based Authentication**: Secure session validation guarding all administration panels and REST endpoints.

---

## 📁 Project Structure

```
Waste segregation cnn/
│
├── docs/                           # Comprehensive documentation suite (PDF & MD)
│   ├── documentation.md            # Academic Project Report
│   ├── documentation.pdf           # Printable PDF version
│   ├── API_DOCUMENTATION.md        # API endpoint specifications
│   ├── USER_MANUAL.md              # Operating and Troubleshooting Manual
│   ├── DEPLOYMENT_GUIDE.md         # Production hosting guide
│   ├── TRAINING_GUIDE.md           # Model training and fine-tuning guide
│   ├── DATABASE_DOCUMENTATION.md   # SQLite schema and query logs
│   ├── TESTING_REPORT.md           # QA test logs and metrics
│   └── build_pdf.py                # PDF compilation script
│
├── templates/
│   ├── index.html                  # Client UI (Uploader and Scanner)
│   ├── login.html                  # Admin Portal Login
│   └── dashboard.html              # Admin Dashboard & Analytics
│
├── static/
│   └── uploads/                    # User-uploaded scan images
│
├── app.py                          # Flask server and routing
├── database.py                     # SQLite database management
├── train_v2.py                     # Fine-tuned MobileNetV2 pipeline
├── requirements.txt                # System packages list
└── waste_model.h5                  # Trained CNN model weights
```

---

## 🛠️ Technology Stack

- **Frontend**: HTML5, Vanilla CSS3 (Custom Glassmorphism & Animations), JavaScript (Fetch API, Chart.js)
- **Backend**: Python 3.11, Flask Web Framework
- **Database**: SQLite3
- **Inference & Deep Learning**: TensorFlow 2.x, Keras, NumPy, Pillow
- **Training**: MobileNetV2, Transfer Learning, Scikit-Learn, Matplotlib

---

## 💾 Database Schema

### 1. `users` Table
Stores administrative account login credentials.
- `id` (INTEGER, Primary Key, Autoincrement)
- `username` (TEXT, Unique, Not Null)
- `password` (TEXT, Not Null) - SHA-256 cryptographically hashed password

### 2. `scans` Table
Stores classification outcomes, confidence scores, and recommendations.
- `id` (INTEGER, Primary Key, Autoincrement)
- `filename` (TEXT, Not Null) - Sanitized uploaded image filename
- `filepath` (TEXT, Not Null) - Path for image rendering
- `category` (TEXT, Not Null) - Predicted waste category
- `confidence` (REAL, Not Null) - Confidence percentage
- `suggestion` (TEXT, Not Null) - Custom disposal recommendation
- `timestamp` (TIMESTAMP, default: Current Time)
- `status` (TEXT, default: 'active') - Current status ('active' or 'deleted') for soft delete

---

## 💻 Installation & Setup

1. **Clone the Repository** and open a terminal inside the directory:
   ```bash
   cd "d:\My_projects\Waste segregation cnn"
   ```

2. **Initialize and Activate Python 3.11 Virtual Environment**:
   ```bash
   py -3.11 -m venv venv_compat
   .\venv_compat\Scripts\Activate.ps1   # On Windows (PowerShell)
   ```

3. **Install Dependencies**:
   ```bash
   pip install tensorflow flask numpy pillow scikit-learn matplotlib opencv-python
   ```

4. **Run Model Training (Optional)**:
   ```bash
   python train_v2.py
   ```

5. **Run the Server**:
   ```bash
   python app.py
   ```

6. **Access the Portals**:
   - Client Scanner: [http://127.0.0.1:5000](http://127.0.0.1:5000)
   - Admin Panel: [http://127.0.0.1:5000/admin/login](http://127.0.0.1:5000/admin/login)
     - **Default Username**: `admin`
     - **Default Password**: `admin123`

---

## 🔒 Security Measures

- **SQL Injection Prevention**: Parameterized bindings used exclusively in all SQLite database calls.
- **Directory Traversal Protection**: Uploaded file names are sanitized using `werkzeug.utils.secure_filename` before storage.
- **Route Authorization**: Access to the Admin Panel and API endpoints requires valid session tokens; unauthorized attempts are redirected back to login.

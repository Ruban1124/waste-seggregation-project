import sqlite3
import os
import hashlib
from datetime import datetime

DB_PATH = 'waste_segregation.db'

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create scans table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            category TEXT NOT NULL,
            confidence REAL NOT NULL,
            suggestion TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'active' -- 'active' or 'deleted' for soft delete
        )
    ''')
    
    # Insert default admin user (username: admin, password: admin_password)
    cursor.execute("SELECT * FROM users WHERE username = 'admin'")
    if not cursor.fetchone():
        password = "admin123"
        hashed = hashlib.sha256(password.encode()).hexdigest()
        cursor.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            ("admin", hashed, "admin")
        )
        
    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_user(username, password):
    conn = get_db_connection()
    cursor = conn.cursor()
    hashed = hash_password(password)
    cursor.execute(
        "SELECT * FROM users WHERE username = ? AND password_hash = ?", 
        (username, hashed)
    )
    user = cursor.fetchone()
    conn.close()
    return user

def add_scan(filename, filepath, category, confidence, suggestion):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO scans (filename, filepath, category, confidence, suggestion)
        VALUES (?, ?, ?, ?, ?)
    ''', (filename, filepath, category, confidence, suggestion))
    conn.commit()
    conn.close()

def get_all_scans(include_deleted=False):
    conn = get_db_connection()
    cursor = conn.cursor()
    if include_deleted:
        cursor.execute("SELECT * FROM scans ORDER BY timestamp DESC")
    else:
        cursor.execute("SELECT * FROM scans WHERE status = 'active' ORDER BY timestamp DESC")
    scans = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return scans

def delete_scan(scan_id, soft=True):
    conn = get_db_connection()
    cursor = conn.cursor()
    if soft:
        cursor.execute("UPDATE scans SET status = 'deleted' WHERE id = ?", (scan_id,))
    else:
        cursor.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
    conn.commit()
    conn.close()

def restore_scan(scan_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE scans SET status = 'active' WHERE id = ?", (scan_id,))
    conn.commit()
    conn.close()

def get_analytics_summary():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Total active scans
    cursor.execute("SELECT COUNT(*) FROM scans WHERE status = 'active'")
    total_scans = cursor.fetchone()[0]
    
    # Average confidence
    cursor.execute("SELECT AVG(confidence) FROM scans WHERE status = 'active'")
    avg_confidence = cursor.fetchone()[0] or 0.0
    
    # Counts by category
    cursor.execute('''
        SELECT category, COUNT(*) as count 
        FROM scans 
        WHERE status = 'active' 
        GROUP BY category
    ''')
    category_counts = {row['category']: row['count'] for row in cursor.fetchall()}
    
    # Scans over time (last 7 days)
    cursor.execute('''
        SELECT DATE(timestamp) as scan_date, COUNT(*) as count
        FROM scans
        WHERE status = 'active'
        GROUP BY scan_date
        ORDER BY scan_date DESC
        LIMIT 7
    ''')
    scans_over_time = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    return {
        'total_scans': total_scans,
        'avg_confidence': avg_confidence,
        'category_counts': category_counts,
        'scans_over_time': scans_over_time
    }

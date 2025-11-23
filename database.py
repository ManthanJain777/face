"""
Database module for managing attendance records.
Uses SQLite to store date, time, day, and user_id for each face recognition event.
"""
import sqlite3
import os
from datetime import datetime
from config import ATTENDANCE_DB

def init_database():
    """Initialize the attendance database with required tables"""
    conn = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()
    
    # Create table with user_name column
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            user_name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            day TEXT NOT NULL,
            datetime TEXT NOT NULL,
            exam_center TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Add user_name column if it doesn't exist (for existing databases)
    try:
        cursor.execute("ALTER TABLE attendance ADD COLUMN user_name TEXT")
        # Update existing records to have user_name derived from user_id
        cursor.execute("""
            UPDATE attendance 
            SET user_name = REPLACE(REPLACE(user_id, '_', ' '), '-', ' ')
            WHERE user_name IS NULL OR user_name = ''
        """)
        conn.commit()
        print("[+] Added user_name column to existing database and updated existing records")
    except sqlite3.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            print(f"[!] Database migration note: {e}")
        pass  # Column already exists
    
    # Create index for faster queries
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_user_date ON attendance(user_id, date)
    """)
    
    conn.commit()
    conn.close()
    print(f"[+] Database initialized: {ATTENDANCE_DB}")

def mark_attendance(user_id, user_name=None, exam_center=None):
    """Mark attendance for a user with current date, time, and day"""
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    day = now.strftime("%A")  # Full day name (Monday, Tuesday, etc.)
    datetime_str = now.strftime("%Y-%m-%d %H:%M:%S")
    
    # Use user_id as user_name if not provided
    if user_name is None:
        user_name = user_id
    
    conn = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO attendance (user_id, user_name, date, time, day, datetime, exam_center)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (user_id, user_name, date, time_str, day, datetime_str, exam_center))
    
    conn.commit()
    conn.close()
    
    return {
        "user_id": user_id,
        "user_name": user_name,
        "date": date,
        "time": time_str,
        "day": day,
        "datetime": datetime_str,
        "exam_center": exam_center
    }

def get_attendance_by_user(user_id, date=None):
    """Get attendance records for a specific user"""
    conn = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()
    
    if date:
        cursor.execute("""
            SELECT * FROM attendance 
            WHERE user_id = ? AND date = ?
            ORDER BY datetime DESC
        """, (user_id, date))
    else:
        cursor.execute("""
            SELECT * FROM attendance 
            WHERE user_id = ?
            ORDER BY datetime DESC
        """, (user_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    # Convert to list of dictionaries
    # Handle both old format (without user_name) and new format
    columns = ["id", "user_id", "user_name", "date", "time", "day", "datetime", "exam_center", "created_at"]
    result = []
    for row in rows:
        row_dict = {}
        # Map row values to columns
        for i, col in enumerate(columns):
            if i < len(row):
                row_dict[col] = row[i]
            else:
                row_dict[col] = None
        
        # If user_name is missing (old database format), derive it from user_id
        if not row_dict.get("user_name") and row_dict.get("user_id"):
            row_dict["user_name"] = row_dict["user_id"].replace("_", " ").replace("-", " ").title()
        
        result.append(row_dict)
    return result

def get_all_attendance(date=None):
    """Get all attendance records, optionally filtered by date"""
    conn = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()
    
    if date:
        cursor.execute("""
            SELECT * FROM attendance 
            WHERE date = ?
            ORDER BY datetime DESC
        """, (date,))
    else:
        cursor.execute("""
            SELECT * FROM attendance 
            ORDER BY datetime DESC
        """)
    
    rows = cursor.fetchall()
    conn.close()
    
    # Convert to list of dictionaries
    # Handle both old format (without user_name) and new format
    columns = ["id", "user_id", "user_name", "date", "time", "day", "datetime", "exam_center", "created_at"]
    result = []
    for row in rows:
        row_dict = {}
        # Map row values to columns
        for i, col in enumerate(columns):
            if i < len(row):
                row_dict[col] = row[i]
            else:
                row_dict[col] = None
        
        # If user_name is missing (old database format), derive it from user_id
        if not row_dict.get("user_name") and row_dict.get("user_id"):
            row_dict["user_name"] = row_dict["user_id"].replace("_", " ").replace("-", " ").title()
        
        result.append(row_dict)
    return result

# Initialize database on import
init_database()


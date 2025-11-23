# Face Recognition System for Exam Centers

A face recognition system using Pinecone database for exam center attendance tracking. Designed to work with iPhone cameras for scanning and recognizing faces.

## 🚀 Quick Start

**New to this project?** Start with the **[STARTUP_GUIDE.md](STARTUP_GUIDE.md)** for detailed step-by-step instructions!

## Features

- **Pinecone Database**: Stores face embeddings in Pinecone vector database for scalable face recognition
- **iPhone Integration**: REST API endpoint that accepts images from iPhone cameras
- **Attendance Tracking**: SQLite database stores attendance records with date, time, day, user ID, and user name
- **Automatic Name Extraction**: Automatically extracts user names from filenames (e.g., `Chirayu_Jain.jpg` → "Chirayu Jain")
- **DeepFace Recognition**: Uses DeepFace with SFace model for accurate face recognition

## Quick Setup (5 Steps)

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Get Pinecone API key:** Sign up at https://www.pinecone.io/
3. **Configure:** Copy `env_example.txt` to `.env` and add your API key
4. **Upload faces:** `python setup_pinecone.py`
5. **Start server:** `python app.py`

For detailed instructions, see **[STARTUP_GUIDE.md](STARTUP_GUIDE.md)**

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Pinecone

1. Sign up for a free Pinecone account at https://www.pinecone.io/
2. Get your API key from the Pinecone dashboard
3. Create `.env` file from `env_example.txt`:
   ```bash
   copy env_example.txt .env
   ```
   (On Linux/Mac: `cp env_example.txt .env`)
4. Edit `.env` and add your Pinecone API key:
   ```
   PINECONE_API_KEY=your_actual_api_key_here
   PINECONE_ENVIRONMENT=us-east-1
   PINECONE_INDEX_NAME=face-recognition-exam
   ```

### 3. Upload Face Database to Pinecone

Run the setup script to upload all face images from `face_db/` folder to Pinecone:

```bash
python setup_pinecone.py
```

This script will:
- Create a Pinecone index if it doesn't exist
- Process all images in the `face_db/` folder
- Generate face embeddings using DeepFace
- Upload embeddings to Pinecone with user IDs (filename without extension)

### 4. Start the API Server

```bash
python app.py
```

The server will start on `http://0.0.0.0:5000` (accessible from your iPhone on the same network).

## API Endpoints

### POST /recognize
Recognize a face from an uploaded image.

**Request Options:**

1. **File Upload (multipart/form-data):**
   ```
   POST /recognize
   Content-Type: multipart/form-data
   
   image: <file>
   exam_center: "Center A" (optional)
   ```

2. **Base64 JSON:**
   ```json
   POST /recognize
   Content-Type: application/json
   
   {
     "image": "data:image/jpeg;base64,/9j/4AAQ...",
     "exam_center": "Center A" (optional)
   }
   ```

**Response (Success):**
```json
{
  "success": true,
  "user_id": "Akhilesh",
  "similarity": 0.95,
  "attendance": {
    "user_id": "Akhilesh",
    "date": "2025-01-20",
    "time": "14:30:00",
    "day": "Monday",
    "datetime": "2025-01-20 14:30:00",
    "exam_center": "Center A"
  },
  "message": "Face recognized: Akhilesh"
}
```

**Response (Not Recognized):**
```json
{
  "success": false,
  "error": "Face not recognized (low similarity)",
  "similarity": 0.65
}
```

### GET /attendance
Get all attendance records.

**Query Parameters:**
- `user_id` (optional): Filter by user ID
- `date` (optional): Filter by date (YYYY-MM-DD)

**Example:**
```
GET /attendance?date=2025-01-20
GET /attendance?user_id=Akhilesh
```

### GET /attendance/<user_id>
Get attendance records for a specific user.

**Query Parameters:**
- `date` (optional): Filter by date

**Example:**
```
GET /attendance/Akhilesh?date=2025-01-20
```

### GET /health
Health check endpoint.

## Using from iPhone

### Option 1: Using a Web App (Recommended)

Create a simple HTML page that uses the iPhone camera:

```html
<!DOCTYPE html>
<html>
<head>
    <title>Face Recognition</title>
</head>
<body>
    <h1>Face Recognition Scanner</h1>
    <video id="video" autoplay></video>
    <button onclick="capture()">Capture & Recognize</button>
    <div id="result"></div>

    <script>
        const video = document.getElementById('video');
        const API_URL = 'http://YOUR_SERVER_IP:5000/recognize';

        navigator.mediaDevices.getUserMedia({ video: true })
            .then(stream => video.srcObject = stream);

        function capture() {
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext('2d').drawImage(video, 0, 0);
            
            const imageData = canvas.toDataURL('image/jpeg');
            
            fetch(API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    image: imageData,
                    exam_center: 'Main Hall'
                })
            })
            .then(res => res.json())
            .then(data => {
                document.getElementById('result').innerHTML = 
                    JSON.stringify(data, null, 2);
            });
        }
    </script>
</body>
</html>
```

### Option 2: Using a Mobile App

Use any HTTP client library (like `Alamofire` for Swift) to send POST requests to `/recognize` endpoint with the captured image.

## Database Schema

The attendance database (`attendance.db`) stores:

- `id`: Auto-increment primary key
- `user_id`: User identifier (from face recognition)
- `date`: Date in YYYY-MM-DD format
- `time`: Time in HH:MM:SS format
- `day`: Day of week (Monday, Tuesday, etc.)
- `datetime`: Full datetime string
- `exam_center`: Optional exam center name
- `created_at`: Timestamp of record creation

## File Structure

```
face demo/
├── app.py                 # Flask API server
├── setup_pinecone.py      # Script to upload faces to Pinecone
├── database.py            # SQLite database operations
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create from .env.example)
├── face_db/               # Folder with face images
│   ├── Akhilesh.jpg
│   ├── Ankur.jpg
│   └── ...
└── attendance.db          # SQLite database (created automatically)
```

## Troubleshooting

1. **Pinecone Connection Error**: Make sure your API key is correct in `.env` file
2. **Face Not Recognized**: 
   - Check that faces were uploaded to Pinecone using `setup_pinecone.py`
   - Try adjusting `SIMILARITY_THRESHOLD` in `config.py`
3. **iPhone Can't Connect**: 
   - Make sure iPhone and server are on the same WiFi network
   - Use the computer's local IP address instead of `localhost`
   - Check firewall settings

## Notes

- The system uses cosine similarity for face matching
- Lower `SIMILARITY_THRESHOLD` values mean stricter matching
- Each face recognition automatically creates an attendance record
- The system supports HEIC images from iPhones


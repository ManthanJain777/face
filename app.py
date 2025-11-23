"""
Flask API server for face recognition using Pinecone database.
Designed for iPhone camera integration for exam center attendance.
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from deepface import DeepFace
from pinecone import Pinecone
from config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    FACE_MODEL,
    SIMILARITY_THRESHOLD,
    API_HOST,
    API_PORT,
    DEBUG
)
from database import mark_attendance, get_attendance_by_user, get_all_attendance
from PIL import Image
import io
import base64

app = Flask(__name__)
CORS(app)  # Enable CORS for iPhone requests

# Initialize Pinecone
pinecone_index = None
if not PINECONE_API_KEY:
    print("[!] Warning: PINECONE_API_KEY not set. Face recognition will not work.")
    pc = None
else:
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        pinecone_index = pc.Index(PINECONE_INDEX_NAME)
        # Test connection
        stats = pinecone_index.describe_index_stats()
        print(f"[+] Connected to Pinecone index: {PINECONE_INDEX_NAME}")
        print(f"[+] Index stats: {stats.total_vector_count} vectors")
    except Exception as e:
        print(f"[!] Error connecting to Pinecone: {e}")
        print(f"[!] Make sure the index '{PINECONE_INDEX_NAME}' exists in Pinecone")
        pc = None
        pinecone_index = None

def decode_image(image_data):
    """Decode image from base64 or file upload"""
    try:
        # Try base64 first
        if isinstance(image_data, str):
            if image_data.startswith('data:image'):
                # Remove data URL prefix
                image_data = image_data.split(',')[1]
            img_data = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(img_data))
            img_array = np.array(img)
            # Convert RGB to BGR for OpenCV
            if len(img_array.shape) == 3:
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = img_array
            return img_bgr
        else:
            # File upload
            img = Image.open(io.BytesIO(image_data))
            img_array = np.array(img)
            if len(img_array.shape) == 3:
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = img_array
            return img_bgr
    except Exception as e:
        print(f"[!] Error decoding image: {e}")
        return None

def recognize_face(image):
    """Recognize face from image using Pinecone database"""
    if pinecone_index is None:
        return None, None, 0.0, "Pinecone not configured"
    
    try:
        # Convert BGR to RGB for DeepFace
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Generate embedding
        emb = DeepFace.represent(img_path=img_rgb, model_name=FACE_MODEL, enforce_detection=False)[0]["embedding"]
        emb = np.array(emb).tolist()
        
        # Query Pinecone - get top 3 matches for better validation
        results = pinecone_index.query(
            vector=emb,
            top_k=3,
            include_metadata=True
        )
        
        if results.matches and len(results.matches) > 0:
            match = results.matches[0]
            similarity = match.score  # Cosine similarity (higher is better, ranges from 0 to 1)
            
            # Calculate minimum required similarity (e.g., 0.15 threshold = 85% similarity required)
            min_similarity = 1 - SIMILARITY_THRESHOLD
            
            # Check if second-best match is too close (indicates uncertainty)
            if len(results.matches) > 1:
                second_match = results.matches[1]
                second_similarity = second_match.score
                similarity_gap = similarity - second_similarity
                
                # If second match is within 5% of first, it's too uncertain
                if similarity_gap < 0.05:
                    print(f"[!] Uncertain match: Best={match.id} ({similarity*100:.2f}%), Second={second_match.id} ({second_similarity*100:.2f}%)")
                    return None, None, similarity, f"Uncertain match (top 2 matches too close: {similarity*100:.2f}% vs {second_similarity*100:.2f}%)"
            
            # Check if similarity meets threshold
            if similarity >= min_similarity:
                user_id = match.id
                # Get user_name from metadata, fallback to user_id if not available
                user_name = match.metadata.get("user_name") if match.metadata else None
                if not user_name:
                    # Extract from user_id if metadata doesn't have it
                    user_name = user_id.replace("_", " ").replace("-", " ").title()
                
                # Log all top matches for debugging
                print(f"[+] Face recognized: {user_name} (ID: {user_id}, Similarity: {similarity*100:.2f}%)")
                if len(results.matches) > 1:
                    print(f"    Top matches: ", end="")
                    for i, m in enumerate(results.matches[:3], 1):
                        name = m.metadata.get("user_name", m.id) if m.metadata else m.id
                        print(f"{i}. {name} ({m.score*100:.2f}%)  ", end="")
                    print()
                
                return user_id, user_name, similarity, None
            else:
                # Similarity too low - reject match
                print(f"[!] Similarity too low: {similarity*100:.2f}% (required: {min_similarity*100:.2f}%)")
                return None, None, similarity, f"Face not recognized (similarity {similarity*100:.2f}% too low, need {min_similarity*100:.2f}%+)"
        else:
            return None, None, 0.0, "No matches found"
            
    except Exception as e:
        print(f"[!] Face recognition error: {e}")
        return None, None, 0.0, str(e)

@app.route('/', methods=['GET'])
def index():
    """Root endpoint with API information"""
    return jsonify({
        "message": "Face Recognition API for Exam Centers",
        "version": "1.0",
        "endpoints": {
            "health": "/health - Check server status",
            "recognize": "POST /recognize - Upload image for face recognition",
            "attendance": "GET /attendance - Get all attendance records",
            "attendance_user": "GET /attendance/<user_id> - Get attendance for specific user"
        },
        "usage": {
            "recognize": "POST /recognize with 'image' (base64 or file) and optional 'exam_center'",
            "test_page": "Open test_iphone.html in browser for iPhone testing"
        },
        "status": "running",
        "pinecone_connected": pinecone_index is not None
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "pinecone_connected": pinecone_index is not None
    })

@app.route('/recognize', methods=['POST'])
def recognize():
    """
    Main endpoint for face recognition from iPhone.
    Accepts image as base64 string or file upload.
    """
    try:
        # Get image from request
        image_data = None
        
        if 'image' in request.files:
            # File upload
            file = request.files['image']
            image_data = file.read()
        elif request.is_json and request.json and 'image' in request.json:
            # Base64 string in JSON
            image_data = request.json['image']
        elif 'image' in request.form:
            # Base64 in form data
            image_data = request.form['image']
        else:
            return jsonify({
                "success": False,
                "error": "No image provided. Send 'image' as file, base64 string, or in JSON/form data."
            }), 400
        
        # Decode image
        image = decode_image(image_data)
        if image is None:
            return jsonify({
                "success": False,
                "error": "Failed to decode image"
            }), 400
        
        # Get exam center from request (optional)
        try:
            if request.is_json and request.json:
                exam_center = request.json.get('exam_center')
            else:
                exam_center = request.form.get('exam_center')
        except:
            exam_center = None
        
        # Recognize face
        user_id, user_name, similarity, error = recognize_face(image)
        
        if user_id:
            # Mark attendance with user_name
            attendance_record = mark_attendance(user_id, user_name, exam_center)
            
            return jsonify({
                "success": True,
                "user_id": user_id,
                "user_name": user_name,
                "similarity": float(similarity),
                "attendance": attendance_record,
                "message": f"Face recognized: {user_name}"
            })
        else:
            return jsonify({
                "success": False,
                "error": error or "Face not recognized",
                "similarity": float(similarity) if similarity else 0.0
            }), 404
            
    except Exception as e:
        print(f"[!] Error in /recognize: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/attendance', methods=['GET'])
def get_attendance():
    """Get attendance records"""
    user_id = request.args.get('user_id')
    date = request.args.get('date')
    
    if user_id:
        records = get_attendance_by_user(user_id, date)
    else:
        records = get_all_attendance(date)
    
    return jsonify({
        "success": True,
        "count": len(records),
        "records": records
    })

@app.route('/attendance/<user_id>', methods=['GET'])
def get_user_attendance(user_id):
    """Get attendance records for a specific user"""
    date = request.args.get('date')
    records = get_attendance_by_user(user_id, date)
    
    return jsonify({
        "success": True,
        "user_id": user_id,
        "count": len(records),
        "records": records
    })

if __name__ == '__main__':
    print(f"[+] Starting Face Recognition API Server")
    print(f"[+] Server will be available at http://{API_HOST}:{API_PORT}")
    print(f"[+] Endpoints:")
    print(f"    - POST /recognize - Upload image for face recognition")
    print(f"    - GET /attendance - Get all attendance records")
    print(f"    - GET /attendance/<user_id> - Get attendance for specific user")
    print(f"    - GET /health - Health check")
    
    app.run(host=API_HOST, port=API_PORT, debug=DEBUG)


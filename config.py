import os
from dotenv import load_dotenv

load_dotenv()

# Pinecone Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "face-recognition-exam")

# Face Recognition Settings
FACE_MODEL = "SFace"
SIMILARITY_THRESHOLD = 0.15  # Lower threshold = more strict matching (0.15 = 85% similarity required)
FACE_DB_PATH = "face_db"

# Database Settings
ATTENDANCE_DB = "attendance.db"

# API Settings
API_HOST = "0.0.0.0"  # Listen on all interfaces for iPhone access
API_PORT = 5000
DEBUG = True


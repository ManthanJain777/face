"""
Script to upload face embeddings from face_db folder to Pinecone database.
Run this once to initialize your Pinecone index with face embeddings.
"""
import os
import cv2
import numpy as np
from deepface import DeepFace
from pinecone import Pinecone, ServerlessSpec
from config import (
    PINECONE_API_KEY, 
    PINECONE_ENVIRONMENT, 
    PINECONE_INDEX_NAME,
    FACE_MODEL,
    FACE_DB_PATH
)
from pillow_heif import register_heif_opener
from PIL import Image

# Register HEIC opener for iPhone images
register_heif_opener()

def create_index_if_not_exists(pc, index_name, dimension=512):
    """Create Pinecone index if it doesn't exist. Returns True if index was created."""
    try:
        existing_indexes = [idx.name for idx in pc.list_indexes()]
    except Exception as e:
        print(f"[!] Warning: Could not list indexes: {e}")
        existing_indexes = []
    
    if index_name not in existing_indexes:
        print(f"[+] Creating Pinecone index: {index_name}")
        try:
            # Pinecone v3.0.0 requires spec parameter
            pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region=PINECONE_ENVIRONMENT
                )
            )
            print(f"[+] Index {index_name} created successfully")
            return True
        except Exception as e:
            print(f"[!] Error creating index: {e}")
            print(f"[!] You may need to create the index manually in Pinecone dashboard")
            print(f"[!] Or check if your environment '{PINECONE_ENVIRONMENT}' is correct")
            return False
    else:
        print(f"[+] Index {index_name} already exists")
        return False

def get_embedding_dimension():
    """Get the embedding dimension from the face model"""
    # Test with a dummy image to get dimension
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    try:
        emb = DeepFace.represent(img_path=dummy_img, model_name=FACE_MODEL, enforce_detection=False)[0]["embedding"]
        return len(emb)
    except Exception as e:
        print(f"[!] Error getting embedding dimension: {e}")
        return 512  # Default for SFace model

def upload_faces_to_pinecone():
    """Upload all face images from face_db to Pinecone"""
    if not PINECONE_API_KEY:
        print("[!] Error: PINECONE_API_KEY not set in .env file")
        return
    
    # Initialize Pinecone
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    # Get embedding dimension
    dimension = get_embedding_dimension()
    print(f"[+] Face embedding dimension: {dimension}")
    
    # Create index if needed
    index_created = create_index_if_not_exists(pc, PINECONE_INDEX_NAME, dimension)
    
    # Connect to index (wait a moment if index was just created)
    import time
    if index_created:
        print("[+] Waiting for index to be ready (this may take a minute)...")
        # Wait longer for serverless index to be ready
        time.sleep(10)
        # Try to connect, retry if needed
        max_retries = 6
        for i in range(max_retries):
            try:
                index = pc.Index(PINECONE_INDEX_NAME)
                # Test connection
                index.describe_index_stats()
                print("[+] Index is ready!")
                break
            except Exception as e:
                if i < max_retries - 1:
                    print(f"[+] Waiting for index... ({i+1}/{max_retries})")
                    time.sleep(10)
                else:
                    print(f"[!] Index not ready after waiting. Error: {e}")
                    print("[!] Please wait a few minutes and try again, or check Pinecone dashboard")
                    return
    else:
        index = pc.Index(PINECONE_INDEX_NAME)
    
    # Process all images in face_db
    print(f"\n[+] Processing images from {FACE_DB_PATH}...")
    
    uploaded_count = 0
    failed_count = 0
    
    for filename in os.listdir(FACE_DB_PATH):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".heic")):
            continue
        
        filepath = os.path.join(FACE_DB_PATH, filename)
        user_id = os.path.splitext(filename)[0]
        # Extract user name from filename: replace underscores with spaces and title case
        user_name = user_id.replace("_", " ").replace("-", " ").title()
        
        try:
            # Handle HEIC files
            if filename.lower().endswith(".heic"):
                img = Image.open(filepath)
                img_array = np.array(img)
                if len(img_array.shape) == 3:
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                else:
                    img_bgr = img_array
            else:
                img_bgr = cv2.imread(filepath)
            
            if img_bgr is None:
                print(f"[!] Failed to read {filename}")
                failed_count += 1
                continue
            
            # Convert to RGB for DeepFace
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            # Generate embedding
            print(f"[+] Processing {filename}...")
            emb = DeepFace.represent(img_path=img_rgb, model_name=FACE_MODEL, enforce_detection=False)[0]["embedding"]
            emb = np.array(emb).tolist()
            
            # Upload to Pinecone
            # Use user_id as the vector ID
            index.upsert(vectors=[{
                "id": user_id,
                "values": emb,
                "metadata": {
                    "filename": filename,
                    "user_id": user_id,
                    "user_name": user_name
                }
            }])
            
            uploaded_count += 1
            print(f"[+] Uploaded {filename} (ID: {user_id}, Name: {user_name})")
            
        except Exception as e:
            print(f"[!] Failed to process {filename}: {e}")
            failed_count += 1
    
    print(f"\n[+] Upload complete!")
    print(f"    - Successfully uploaded: {uploaded_count}")
    print(f"    - Failed: {failed_count}")
    print(f"\n[+] Total vectors in index: {index.describe_index_stats().total_vector_count}")

if __name__ == "__main__":
    upload_faces_to_pinecone()


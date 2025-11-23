"""
Setup checker script - Run this to verify your installation and configuration.
This will help identify common errors before running the main application.
"""
import os
import sys

def check_python_version():
    """Check if Python version is compatible"""
    print("=" * 60)
    print("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} - Need Python 3.8+")
        return False

def check_dependencies():
    """Check if all required packages are installed"""
    print("\n" + "=" * 60)
    print("Checking dependencies...")
    required_packages = [
        'flask',
        'flask_cors',
        'pinecone',
        'deepface',
        'cv2',
        'numpy',
        'PIL',
        'pillow_heif',
        'dotenv'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'flask_cors':
                import flask_cors
            elif package == 'pillow_heif':
                import pillow_heif
            elif package == 'dotenv':
                import dotenv
            else:
                __import__(package)
            print(f"✓ {package} - OK")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n[!] Missing packages: {', '.join(missing)}")
        print("[!] Run: pip install -r requirements.txt")
        return False
    return True

def check_env_file():
    """Check if .env file exists and has required variables"""
    print("\n" + "=" * 60)
    print("Checking .env file...")
    
    if not os.path.exists('.env'):
        print("✗ .env file not found")
        print("[!] Create .env file from env_example.txt")
        return False
    
    print("✓ .env file exists")
    
    # Try to load and check
    try:
        from dotenv import load_dotenv
        load_dotenv()
        
        api_key = os.getenv("PINECONE_API_KEY", "")
        if not api_key or api_key == "your_pinecone_api_key_here":
            print("✗ PINECONE_API_KEY not set or still has placeholder value")
            print("[!] Edit .env file and add your Pinecone API key")
            return False
        else:
            print("✓ PINECONE_API_KEY is set")
        
        return True
    except Exception as e:
        print(f"✗ Error reading .env: {e}")
        return False

def check_face_db():
    """Check if face_db folder exists and has images"""
    print("\n" + "=" * 60)
    print("Checking face_db folder...")
    
    if not os.path.exists('face_db'):
        print("✗ face_db folder not found")
        print("[!] Create face_db folder and add face images")
        return False
    
    print("✓ face_db folder exists")
    
    # Check for image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.heic')
    files = [f for f in os.listdir('face_db') if f.lower().endswith(image_extensions)]
    
    if not files:
        print("✗ No image files found in face_db folder")
        print("[!] Add face images (JPG, PNG, or HEIC) to face_db folder")
        return False
    
    print(f"✓ Found {len(files)} image file(s) in face_db")
    return True

def check_pinecone_connection():
    """Check if Pinecone connection works"""
    print("\n" + "=" * 60)
    print("Checking Pinecone connection...")
    
    try:
        from dotenv import load_dotenv
        import os
        from pinecone import Pinecone
        
        load_dotenv()
        api_key = os.getenv("PINECONE_API_KEY", "")
        
        if not api_key:
            print("✗ PINECONE_API_KEY not set")
            return False
        
        try:
            pc = Pinecone(api_key=api_key)
            indexes = list(pc.list_indexes())
            print(f"✓ Connected to Pinecone - Found {len(indexes)} index(es)")
            return True
        except Exception as e:
            print(f"✗ Pinecone connection failed: {e}")
            print("[!] Check your API key and internet connection")
            return False
    except Exception as e:
        print(f"✗ Error checking Pinecone: {e}")
        return False

def check_database():
    """Check if database can be initialized"""
    print("\n" + "=" * 60)
    print("Checking database...")
    
    try:
        import sqlite3
        from config import ATTENDANCE_DB
        
        conn = sqlite3.connect(ATTENDANCE_DB)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()
        conn.close()
        
        print(f"✓ Database {ATTENDANCE_DB} is accessible")
        print(f"  Found {len(tables)} table(s)")
        return True
    except Exception as e:
        print(f"✗ Database error: {e}")
        return False

def main():
    """Run all checks"""
    print("\n" + "=" * 60)
    print("FACE RECOGNITION SYSTEM - SETUP CHECKER")
    print("=" * 60)
    
    results = []
    results.append(("Python Version", check_python_version()))
    results.append(("Dependencies", check_dependencies()))
    results.append(("Environment File", check_env_file()))
    results.append(("Face Database", check_face_db()))
    results.append(("Pinecone Connection", check_pinecone_connection()))
    results.append(("Database", check_database()))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status} - {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All checks passed! You're ready to run the system.")
        print("\nNext steps:")
        print("1. Run: python setup_pinecone.py (to upload faces)")
        print("2. Run: python app.py (to start the server)")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        print("\nFor detailed setup instructions, see STARTUP_GUIDE.md")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()


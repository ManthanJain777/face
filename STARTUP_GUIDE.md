# 🚀 Startup Guide - Face Recognition System for Exam Centers

This guide will walk you through setting up and running the face recognition system step by step.

## 📋 Prerequisites

Before you begin, make sure you have:
- Python 3.8 or higher installed
- A Pinecone account (free tier available at https://www.pinecone.io/)
- Face images in the `face_db/` folder (JPG, PNG, or HEIC format)
- iPhone or any device with a camera for testing

---

## Step 1: Install Python Dependencies

1. Open a terminal/command prompt in the project folder
2. Install all required packages:

```bash
pip install -r requirements.txt
```

**Note:** If you encounter any errors, try:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Step 2: Set Up Pinecone Account

1. **Create a Pinecone Account:**
   - Go to https://www.pinecone.io/
   - Sign up for a free account (no credit card required for free tier)
   - Verify your email address

2. **Get Your API Key:**
   - Log in to Pinecone dashboard
   - Go to "API Keys" section
   - Click "Create API Key"
   - Copy your API key (you'll need it in the next step)

3. **Note Your Environment:**
   - In the Pinecone dashboard, note your environment/region (e.g., `us-east-1`, `us-west-2`)
   - This is usually shown in the dashboard or API keys section

---

## Step 3: Configure Environment Variables

1. **Create `.env` file:**
   - Copy the example file:
     - **Windows:** `copy env_example.txt .env`
     - **Mac/Linux:** `cp env_example.txt .env`

2. **Edit `.env` file:**
   - Open `.env` in a text editor
   - Replace `your_pinecone_api_key_here` with your actual Pinecone API key
   - Update `PINECONE_ENVIRONMENT` if needed (default: `us-east-1`)
   - Save the file

   **Example `.env` file:**
   ```
   PINECONE_API_KEY=abc123def456ghi789
   PINECONE_ENVIRONMENT=us-east-1
   PINECONE_INDEX_NAME=face-recognition-exam
   API_HOST=0.0.0.0
   API_PORT=5000
   DEBUG=True
   ```

---

## Step 4: Prepare Face Database

1. **Check your `face_db/` folder:**
   - Make sure you have face images in this folder
   - Supported formats: `.jpg`, `.jpeg`, `.png`, `.heic`
   - Each image should be named with the person's identifier (e.g., `Akhilesh.jpg`, `Chirayu_Jain.jpg`)

2. **Naming Convention:**
   - Filename without extension becomes the `user_id`
   - Underscores in filename will be converted to spaces for `user_name`
   - Example: `Chirayu_Jain.jpg` → User ID: `Chirayu_Jain`, Name: `Chirayu Jain`

---

## Step 5: Upload Faces to Pinecone

1. **Run the setup script:**
   ```bash
   python setup_pinecone.py
   ```

2. **What happens:**
   - Creates a Pinecone index (if it doesn't exist)
   - Processes all images in `face_db/` folder
   - Generates face embeddings using DeepFace
   - Uploads embeddings to Pinecone with user names

3. **Expected output:**
   ```
   [+] Face embedding dimension: 512
   [+] Index face-recognition-exam already exists
   [+] Processing images from face_db...
   [+] Processing Akhilesh.jpg...
   [+] Uploaded Akhilesh.jpg (ID: Akhilesh, Name: Akhilesh)
   [+] Processing Chirayu_Jain.jpg...
   [+] Uploaded Chirayu_Jain.jpg (ID: Chirayu_Jain, Name: Chirayu Jain)
   ...
   [+] Upload complete!
       - Successfully uploaded: 20
       - Failed: 0
   ```

4. **If you see errors:**
   - Check that your Pinecone API key is correct in `.env`
   - Make sure images in `face_db/` are valid image files
   - Check your internet connection

---

## Step 6: Start the API Server

1. **Start the server:**
   ```bash
   python app.py
   ```

2. **Expected output:**
   ```
   [+] Database initialized: attendance.db
   [+] Connected to Pinecone index: face-recognition-exam
   [+] Starting Face Recognition API Server
   [+] Server will be available at http://0.0.0.0:5000
   [+] Endpoints:
       - POST /recognize - Upload image for face recognition
       - GET /attendance - Get all attendance records
       - GET /attendance/<user_id> - Get attendance for specific user
       - GET /health - Health check
    * Running on http://0.0.0.0:5000
   ```

3. **Keep this terminal window open** - the server needs to keep running

---

## Step 7: Find Your Server IP Address

To access the server from your iPhone, you need your computer's local IP address:

### Windows:
1. Open Command Prompt
2. Type: `ipconfig`
3. Look for "IPv4 Address" under your active network adapter
4. Example: `192.168.1.100`

### Mac/Linux:
1. Open Terminal
2. Type: `ifconfig` or `ip addr`
3. Look for your network interface (usually `en0` or `wlan0`)
4. Find the `inet` address (e.g., `192.168.1.100`)

---

## Step 8: Test from iPhone

### Option A: Using the HTML Test Page

1. **On your computer:**
   - Open `test_iphone.html` in a text editor
   - Note: You'll need to serve this file from a web server or use the method below

2. **On your iPhone:**
   - Make sure iPhone and computer are on the same WiFi network
   - Open Safari browser
   - Type in the address bar: `http://YOUR_IP_ADDRESS:5000/test_iphone.html`
   - Replace `YOUR_IP_ADDRESS` with the IP from Step 7
   - Example: `http://192.168.1.100:5000/test_iphone.html`

3. **Or use a simple HTTP server:**
   - On your computer, in the project folder, run:
     ```bash
     python -m http.server 8000
     ```
   - On iPhone, open: `http://YOUR_IP_ADDRESS:8000/test_iphone.html`

4. **Using the test page:**
   - Allow camera access when prompted
   - Enter exam center name (optional)
   - Enter server URL: `http://YOUR_IP_ADDRESS:5000`
   - Click "Capture & Recognize"
   - Wait for recognition result

### Option B: Using a Mobile App

You can create a simple mobile app that sends POST requests to:
```
POST http://YOUR_IP_ADDRESS:5000/recognize
Content-Type: application/json

{
  "image": "base64_encoded_image_here",
  "exam_center": "Main Hall"
}
```

---

## Step 9: Verify Everything Works

1. **Test Health Endpoint:**
   - Open browser on your computer: `http://localhost:5000/health`
   - Should return: `{"status": "healthy", "pinecone_connected": true}`

2. **Test Face Recognition:**
   - Use the iPhone test page or send a POST request to `/recognize`
   - Should recognize faces and return user information

3. **Check Attendance Records:**
   - Open browser: `http://localhost:5000/attendance`
   - Should show all attendance records with user names, dates, times, etc.

---

## 📱 Quick Reference

### API Endpoints:

1. **POST /recognize** - Recognize a face
   - Send image as base64 or file upload
   - Returns: user_id, user_name, attendance record

2. **GET /attendance** - Get all attendance
   - Query params: `?date=2025-01-20` or `?user_id=Akhilesh`

3. **GET /attendance/<user_id>** - Get user's attendance
   - Example: `/attendance/Akhilesh?date=2025-01-20`

4. **GET /health** - Check server status

### Database Location:
- SQLite database: `attendance.db` (created automatically)
- Contains: user_id, user_name, date, time, day, datetime, exam_center

---

## 🔧 Troubleshooting

### Problem: "PINECONE_API_KEY not set"
**Solution:** Make sure you created `.env` file and added your API key

### Problem: "Camera not accessible" on iPhone
**Solution:** 
- Make sure you're using HTTPS or localhost (Safari allows camera on localhost)
- Check Safari settings: Settings > Safari > Camera permissions

### Problem: "Connection refused" from iPhone
**Solution:**
- Make sure computer and iPhone are on the same WiFi network
- Check Windows Firewall allows port 5000
- Try using `localhost` instead of IP if testing on same device

### Problem: "Face not recognized"
**Solution:**
- Make sure faces were uploaded to Pinecone (run `setup_pinecone.py`)
- Check image quality - good lighting, clear face, front-facing
- Try adjusting `SIMILARITY_THRESHOLD` in `config.py` (lower = stricter)

### Problem: "Module not found" errors
**Solution:**
- Make sure you installed requirements: `pip install -r requirements.txt`
- Try: `pip install --upgrade pip` then reinstall

### Problem: Pinecone index creation fails
**Solution:**
- Free tier has limits - check your Pinecone dashboard
- Make sure your API key has proper permissions
- Try creating the index manually in Pinecone dashboard first

---

## 🎯 Next Steps

1. **Add more faces:** Add more images to `face_db/` and run `setup_pinecone.py` again
2. **Customize settings:** Edit `config.py` to adjust similarity threshold, model, etc.
3. **View attendance:** Query the `/attendance` endpoint or check `attendance.db` directly
4. **Deploy:** When ready, deploy to a cloud server for production use

---

## 📞 Need Help?

- Check the main `README.md` for more details
- Review error messages in the terminal
- Check Pinecone dashboard for index status
- Verify `.env` file has correct values

---

## ✅ Checklist

Before you start using the system, make sure:

- [ ] Python dependencies installed (`pip install -r requirements.txt`)
- [ ] Pinecone account created and API key obtained
- [ ] `.env` file created with correct API key
- [ ] Face images in `face_db/` folder
- [ ] Faces uploaded to Pinecone (`python setup_pinecone.py`)
- [ ] Server running (`python app.py`)
- [ ] Can access server from iPhone (same WiFi network)
- [ ] Test recognition works

**You're all set! 🎉**


# 🎯 Appearance Rating & Video Analysis Platform

A full-stack web application that analyzes videos using Google's Gemini AI to provide comprehensive attractiveness ratings, facial analysis, and behavioral assessments. The platform features a React frontend with real-time video recording/upload capabilities and a FastAPI backend deployed on serverless infrastructure.

## 📋 Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
- [Environment Configuration](#environment-configuration)
- [Running the Application](#running-the-application)
- [Deployment](#deployment)
- [API Documentation](#api-documentation)
- [Key Code Sections](#key-code-sections)

---

## ✨ Features

### Core Functionality
- 🎥 **Video Analysis**: Upload or record videos for AI-powered analysis
- 👤 **Individual Tracking**: Detect and analyze multiple individuals in videos
- 📊 **Comprehensive Metrics**: 
  - Overall attractiveness score
  - Confidence and warmth curves over time
  - Facial features analysis (jawline, eyes, nose, lips)
  - Behavioral metrics (smile authenticity, eye contact, posture)
  - Health indicators (skin health, hair health, fat index)
- 🌍 **Ethnicity Detection**: Automatic detection of ethnicity
- 📈 **Visual Analytics**: Interactive charts and score displays
- ⏱️ **Rate Limiting**: MongoDB-backed cooldown system (30 seconds between analyses)
- 🎨 **Modern UI**: Dark theme with purple/blue gradients and responsive design

### Technical Features
- ⚡ **Serverless Architecture**: Deployed on Vercel with optimized MongoDB connections
- 🔄 **Real-time Processing**: Live video recording with webcam integration
- 📱 **Responsive Design**: Works on desktop, tablet, and mobile devices
- 🔐 **Secure API**: Environment-based configuration for API keys and database URLs

---

## 🛠 Tech Stack

### Frontend
- **React 19** with TypeScript
- **React Router** for navigation
- **Axios** for API communication
- **Chart.js** for data visualization
- **React Webcam** for video recording
- **React Dropzone** for file uploads

### Backend
- **FastAPI** (Python web framework)
- **Google Gemini AI** (Generative AI for video analysis)
- **MongoDB** with Motor (async driver)
- **Uvicorn** (ASGI server)
- **Mangum** (for serverless deployment)

### Deployment
- **Frontend**: Vercel
- **Backend**: Vercel (serverless functions)
- **Database**: MongoDB Atlas

---

## 📁 Project Structure

```
gemini-test/
├── backend/
│   ├── gemini-env/              # Python virtual environment
│   ├── main.py                  # FastAPI application
│   ├── video_analysis.py        # Video analysis logic (if separate)
│   ├── requirements.txt         # Python dependencies
│   ├── .env                     # Environment variables (create this)
│   └── vercel.json             # Vercel deployment config (optional)
│
├── frontend/
│   ├── public/                  # Static assets
│   ├── src/
│   │   ├── components/          # React components
│   │   │   ├── HomePage.tsx     # Upload/Record page
│   │   │   ├── AnalysisPage.tsx # Results display
│   │   │   └── VideoRecordingPage.tsx
│   │   ├── services/
│   │   │   └── api.ts          # API configuration (IMPORTANT!)
│   │   ├── App.tsx
│   │   └── index.tsx
│   ├── package.json
│   └── tsconfig.json
│
├── videos/                      # Sample/test videos
└── README.md
```

---

## 🚀 Setup Instructions

### Prerequisites
- **Python 3.9+** installed
- **Node.js 16+** and npm/yarn installed
- **MongoDB Atlas** account (for database)
- **Google AI Studio** account (for Gemini API key)

---

## 🐍 Backend Setup

### 1. Navigate to Backend Directory
```bash
cd backend
```

### 2. Create Python Virtual Environment
```bash
# Windows
python -m venv gemini-env

# macOS/Linux
python3 -m venv gemini-env
```

### 3. Activate Virtual Environment
```bash
# Windows (PowerShell)
.\gemini-env\Scripts\Activate.ps1

# Windows (Command Prompt)
.\gemini-env\Scripts\activate.bat

# macOS/Linux
source gemini-env/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

**Note**: The `requirements.txt` includes:
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `google-generativeai` - Gemini AI SDK
- `motor` & `pymongo` - MongoDB async driver
- `python-dotenv` - Environment variables
- `python-multipart` - File upload support
- `mangum` - Serverless adapter (commented out for local dev)

### 5. Create `.env` File
Create a `.env` file in the `backend/` directory:

```bash
# backend/.env
GEMINI_API_KEY=your_gemini_api_key_here
MONGODB_URL=mongodb+srv://username:password@cluster.mongodb.net/?retryWrites=true&w=majority
```

**How to get these values:**

#### Gemini API Key:
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Copy and paste into `.env`

#### MongoDB URL:
1. Create a cluster on [MongoDB Atlas](https://www.mongodb.com/cloud/atlas)
2. Create a database user with password
3. Get connection string from "Connect" → "Connect your application"
4. Replace `<username>` and `<password>` with your credentials
5. The database name `gemini_timer` will be auto-created

### 6. Run the Backend Server

#### For Local Development:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Command breakdown:**
- `uvicorn` - ASGI server
- `main:app` - `main.py` file, `app` FastAPI instance
- `--reload` - Auto-reload on code changes
- `--host 0.0.0.0` - Allow external connections
- `--port 8000` - Server port

**Server will start at:** `http://127.0.0.1:8000`

#### For Production (with workers):
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## ⚛️ Frontend Setup

### 1. Navigate to Frontend Directory
```bash
cd frontend
```

### 2. Install Dependencies
```bash
npm install
```

**Key dependencies installed:**
- `react` & `react-dom` - Core React
- `react-router-dom` - Routing
- `axios` - HTTP client
- `react-webcam` - Video recording
- `chart.js` & `react-chartjs-2` - Charts
- `typescript` - Type safety

### 3. Configure API Base URL

**IMPORTANT**: Update the API URL in `src/services/api.ts`:

```typescript
// src/services/api.ts

// For PRODUCTION (deployed backend):
const API_BASE_URL = 'https://appearance-rating-vh88.vercel.app';

// For LOCAL DEVELOPMENT:
// const API_BASE_URL = 'http://127.0.0.1:8000';
```

**When to use which:**

| Scenario | API_BASE_URL |
|----------|--------------|
| **Local Development** (both frontend & backend running locally) | `http://127.0.0.1:8000` |
| **Testing with Production Backend** | `https://appearance-rating-vh88.vercel.app` |
| **Production Deployment** | `https://appearance-rating-vh88.vercel.app` |

### 4. Run the Frontend

#### Development Mode:
```bash
npm start
```
- Opens at `http://localhost:3000`
- Hot reload enabled

#### Production Build:
```bash
npm run build
```
- Creates optimized build in `build/` folder
- Ready for deployment

---

## 🔐 Environment Configuration

### Backend Environment Variables (`.env`)

```bash
# Required
GEMINI_API_KEY=your_gemini_api_key_here
MONGODB_URL=mongodb+srv://username:password@cluster.mongodb.net/?retryWrites=true&w=majority

# Optional (for different Gemini key)
GEMINI_API_KEY_2=alternative_api_key
```

### Frontend Environment (api.ts)

The frontend doesn't use `.env` files. Instead, configure the API URL directly in:
```
frontend/src/services/api.ts
```

---

## 🏃 Running the Application

### Local Development (Full Stack)

1. **Terminal 1 - Backend:**
```bash
cd backend
.\gemini-env\Scripts\Activate.ps1  # Activate virtual env
uvicorn main:app --reload --port 8000
```

2. **Terminal 2 - Frontend:**
```bash
cd frontend
npm start
```

3. **Open Browser:**
   - Frontend: `http://localhost:3000`
   - Backend API: `http://127.0.0.1:8000`
   - API Docs: `http://127.0.0.1:8000/docs`

### Testing the Flow:
1. Go to `http://localhost:3000`
2. Click "Upload Video" or "Record Video"
3. Upload a video or record using webcam
4. Wait for analysis (takes 30-60 seconds)
5. View results on Analysis page

---

## 🌐 Deployment

### Backend Deployment (Vercel)

1. **Create `vercel.json`** in `backend/`:
```json
{
  "version": 2,
  "builds": [
    {
      "src": "main.py",
      "use": "@vercel/python"
    }
  ],
  "routes": [
    {
      "src": "/(.*)",
      "dest": "main.py"
    }
  ],
  "functions": {
    "main.py": {
      "maxDuration": 300
    }
  }
}
```

2. **Set Environment Variables** in Vercel Dashboard:
   - `GEMINI_API_KEY`
   - `MONGODB_URL`

3. **Deploy:**
```bash
vercel --prod
```

### Frontend Deployment (Vercel)

1. **Update `api.ts`** to use production URL:
```typescript
const API_BASE_URL = 'https://appearance-rating-vh88.vercel.app';
```

2. **Build:**
```bash
npm run build
```

3. **Deploy:**
```bash
vercel --prod
```

### MongoDB Setup (Atlas)

1. Create cluster on MongoDB Atlas
2. Create database: `gemini_timer`
3. Create collection: `analysis_timer`
4. Add network access: `0.0.0.0/0` (or specific IPs)
5. Create database user with read/write permissions

---

## 📚 API Documentation

### Base URL
- Local: `http://127.0.0.1:8000`
- Production: `https://appearance-rating-vh88.vercel.app`

### Endpoints

#### 1. Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "ok",
  "mongodb": "connected"
}
```

#### 2. Analyze Video
```http
POST /analyze-video
```
**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` (video file)

**Response:**
```json
{
  "analysisResult": {
    "individuals": [
      {
        "person_id": 1,
        "person_identifier": "Woman with curly hair",
        "detected_ethnicity": "South Asian",
        "overall_attractiveness": 0.82,
        "final_confidence_score": 0.88,
        "final_warmth_score": 0.91,
        "confidence_curve": [0.85, 0.87, ...],
        "warmth_curve": [0.88, 0.90, ...],
        "facial_harmony": 0.85,
        "skin_health": 0.90,
        "hair_health": 0.90,
        "fat_index": 0.15,
        "jawline_quality": 0.80,
        "lips_shape": 0.80,
        "nose_balance": 0.85,
        "eye_area": 0.82,
        "smile_authenticity": 0.92,
        "eye_contact_rhythm": 0.75,
        "posture_dynamics": 0.85,
        "gesture_dynamics": 0.60,
        "overall_fitness_presence": 0.80,
        "improvement_notes": "..."
      }
    ],
    "group_metrics": {
      "synergy_score": null
    },
    "overall_summary": "..."
  },
  "input_tokens": 5856,
  "output_tokens": 651,
  "videoUrl": "data:video/mp4;base64,..."
}
```

#### 3. Check Timer Status
```http
GET /timer-status
```
**Response:**
```json
{
  "can_analyze": true,
  "time_remaining": 0,
  "last_analysis": 1234567890
}
```

---

## 🔑 Key Code Sections

### Backend (`main.py`)

#### 1. MongoDB Connection (Serverless-Optimized)
```python
async def get_mongodb_collection():
    """Get MongoDB collection with lazy connection (serverless-friendly)"""
    client = AsyncIOMotorClient(
        MONGODB_URL,
        maxPoolSize=1,  # Minimal pool for serverless
        minPoolSize=0,  # No persistent connections
        maxIdleTimeMS=30000,  # Close idle connections quickly
        serverSelectionTimeoutMS=5000
    )
    return client[DATABASE_NAME][COLLECTION_NAME], client
```
**Why it's important:** Creates connection per request, perfect for serverless environments.

#### 2. Rate Limiting with MongoDB
```python
async def check_cooldown():
    """Check if 30 seconds have passed since last analysis"""
    last_analysis = await get_last_analysis_time()
    current_time = time.time()
    time_diff = current_time - last_analysis
    
    if time_diff < 30:
        raise HTTPException(
            status_code=429,
            detail={"message": "Please wait", "time_remaining": 30 - int(time_diff)}
        )
    return True
```
**Why it's important:** Prevents API abuse and manages costs.

#### 3. Video Analysis Endpoint
```python
@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    # Check cooldown
    await check_cooldown()
    
    # Upload to Gemini
    uploaded_file = genai.upload_file(path=file_path)
    
    # Analyze with AI
    response = model.generate_content([uploaded_file, prompt])
    
    # Update MongoDB timer
    await set_last_analysis_time(time.time())
    
    return JSONResponse(content=result)
```
**Why it's important:** Core business logic for video analysis.

#### 4. CORS Configuration
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```
**Why it's important:** Allows frontend to communicate with backend.

#### 5. Mangum Handler (for Vercel)
```python
from mangum import Mangum
handler = Mangum(app)
```
**Why it's important:** Required for serverless deployment on Vercel.

### Frontend (`api.ts`)

#### API Configuration
```typescript
const API_BASE_URL = 'https://appearance-rating-vh88.vercel.app';
// const API_BASE_URL = 'http://127.0.0.1:8000'; // Local dev

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 5 minutes for video processing
});
```
**Why it's important:** 
- Controls which backend to use
- Sets timeout for long-running video analysis

#### File Upload
```typescript
async analyzeVideoFile(file: File): Promise<any> {
  const formData = new FormData();
  formData.append('file', file);
  
  const response = await api.post('/analyze-video', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 300000
  });
  return response.data;
}
```
**Why it's important:** Handles video upload with proper timeout.

### Frontend (`AnalysisPage.tsx`)

#### Interface Definition
```typescript
interface AnalysisResult {
  individuals: Array<{
    person_id: number;
    person_identifier: string;
    detected_ethnicity: string;
    overall_attractiveness: number;
    // ... all other fields
  }>;
  group_metrics: { synergy_score: number | null };
  overall_summary: string;
}
```
**Why it's important:** TypeScript type safety for API responses.

---

## 🎨 UI Features

### Split-Screen Layout
- **Left**: Video playback
- **Right**: Person tabs + detailed metrics

### Person Tabs
- Horizontally scrollable
- Shows person number, score, identifier
- Click to switch between individuals

### Metrics Display
- **Main Cards**: Confidence, Warmth, Smile, Eye Contact, etc.
- **Facial Analysis**: Fat index, jawline, lips, nose, eyes
- **Improvement Notes**: Personalized recommendations

### Theme
- Dark background (#0f0f14)
- Purple gradient (#8a2be2 to #4169e1)
- Responsive design (mobile, tablet, desktop)

---

## 🐛 Troubleshooting

### Backend Issues

**Problem**: `ModuleNotFoundError`
```bash
# Solution: Install missing package
pip install <package-name>
```

**Problem**: MongoDB connection error
```bash
# Solution: Check MongoDB URL, network access, and credentials
# Ensure IP 0.0.0.0/0 is whitelisted in Atlas
```

**Problem**: Gemini API error
```bash
# Solution: Verify API key in .env file
# Check quota limits in Google AI Studio
```

### Frontend Issues

**Problem**: CORS error
```bash
# Solution: Ensure backend CORS is configured correctly
# Check if backend is running
```

**Problem**: Timeout error
```bash
# Solution: Increase timeout in api.ts (currently 5 minutes)
# Check backend maxDuration in vercel.json
```

**Problem**: 404 on API calls
```bash
# Solution: Verify API_BASE_URL in api.ts
# Ensure it points to correct backend (local or production)
```

---

## 📝 Important Notes

1. **Video Size Limit**: Gemini API has file size limits (~20MB). Large videos may fail.

2. **Rate Limiting**: 30-second cooldown between analyses (stored in MongoDB).

3. **Timeout**: Frontend timeout is 5 minutes. Backend Vercel limit is 5 minutes (300s).

4. **MongoDB**: Uses connection-per-request pattern for serverless optimization.

5. **API Keys**: Never commit `.env` files to git. Use environment variables in production.

6. **Deployment**: 
   - Backend needs Mangum handler
   - Frontend needs production API URL
   - Both need environment variables set in Vercel


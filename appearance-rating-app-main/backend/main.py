import os
import json
import time
import asyncio
import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError


# Load API key from .env (only if file exists)
try:
    load_dotenv('.env', override=True)
except:
    pass  # .env file not found, use environment variables instead
api_key = os.getenv("GEMINI_API_KEY")
# print(f"Loaded API key: {api_key}")

if not api_key:
    print("⚠️ API key not found! Make sure GEMINI_API_KEY_2 is set in environment variables")
    # Don't raise error here - let it fail gracefully in the endpoint

# Configure Gemini API (only if API key is available)
if api_key:
    genai.configure(api_key=api_key)
else:
    print("⚠️ Gemini API not configured - API key missing")

# ----------------- MongoDB Configuration -----------------

MONGODB_URL = os.getenv("MONGODB_URL")

DATABASE_NAME = "gemini_timer"
COLLECTION_NAME = "analysis_timer"

# ----------------- Serverless-Optimized MongoDB Functions -----------------
async def get_mongodb_collection():
    """Get MongoDB collection with lazy connection (serverless-friendly)"""
    try:
        # Create new client for each request (serverless-friendly)
        client = AsyncIOMotorClient(
            MONGODB_URL,
            maxPoolSize=1,  # Minimal connection pool for serverless
            minPoolSize=0,  # No persistent connections
            maxIdleTimeMS=30000,  # Close idle connections quickly
            serverSelectionTimeoutMS=5000,  # Fast timeout
            connectTimeoutMS=5000,
            socketTimeoutMS=5000
        )
        
        database = client[DATABASE_NAME]
        collection = database[COLLECTION_NAME]
        
        # Quick connection test
        await client.admin.command('ping')
        
        return collection, client
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
        raise HTTPException(status_code=500, detail="Database connection failed")

async def get_last_analysis_time():
    """Get the last analysis time from MongoDB (serverless-optimized)"""
    collection, client = None, None
    try:
        collection, client = await get_mongodb_collection()
        
        result = await collection.find_one({"key": "last_analysis_time"})
        if result:
            return result.get("value", 0)
        else:
            # If no record exists, create one with current time
            current_time = time.time()
            await collection.insert_one({
                "key": "last_analysis_time",
                "value": current_time,
                "updated_at": time.time()
            })
            return current_time
    except Exception as e:
        print(f"❌ Error getting last analysis time from MongoDB: {e}")
        # Fallback to current time if MongoDB fails
        return time.time()
    finally:
        # Always close the connection
        if client:
            client.close()

async def set_last_analysis_time(timestamp: float):
    """Set the last analysis time in MongoDB (serverless-optimized)"""
    collection, client = None, None
    try:
        collection, client = await get_mongodb_collection()
        
        await collection.update_one(
            {"key": "last_analysis_time"},
            {
                "$set": {
                    "value": timestamp,
                    "updated_at": time.time()
                }
            },
            upsert=True
        )
        print(f"✅ Updated last analysis time in MongoDB: {time.strftime('%H:%M:%S', time.localtime(timestamp))}")
    except Exception as e:
        print(f"❌ Error setting last analysis time in MongoDB: {e}")
        # Continue execution even if MongoDB write fails
    finally:
        # Always close the connection
        if client:
            client.close()

# ----------------- Time Tracking Variables -----------------
cooldown_duration = 100

# ----------------- Utility Functions -----------------
async def check_cooldown():
    """Check if API is in cooldown period and return remaining time"""
    current_time = time.time()
    last_analysis_time = await get_last_analysis_time()
    time_since_last_analysis = current_time - last_analysis_time
    
    if time_since_last_analysis < cooldown_duration:
        remaining_time = cooldown_duration - time_since_last_analysis
        print(f"API in cooldown. Waiting {remaining_time:.1f} seconds...")
        return True, remaining_time
    else:
        print("API not in cooldown.")
    return False, 0
    
def parse_json_response(response_text: str):
    """Parse the response text into proper JSON format with error handling"""
    try:
        cleaned_text = response_text.strip()
        if cleaned_text.startswith('```json'):
            cleaned_text = cleaned_text[7:]
        if cleaned_text.startswith('```'):
            cleaned_text = cleaned_text[3:]
        if cleaned_text.endswith('```'):
            cleaned_text = cleaned_text[:-3]
        cleaned_text = cleaned_text.strip()
        parsed_json = json.loads(cleaned_text)
        return parsed_json, None
    except json.JSONDecodeError as e:
        return None, f"JSON parsing error: {str(e)}"
    except Exception as e:
        return None, f"Unexpected error parsing JSON: {str(e)}"


def analyze_video_with_prompt(video_bytes: bytes, text_prompt: str, mime_type: str):
    """Analyzes a video blob with a given text prompt using Gemini API."""
    print(f"Video data received with MIME type '{mime_type}' in server!")
    try:
        # model = genai.GenerativeModel("gemini-2.5-flash")
        model = genai.GenerativeModel("gemini-2.5-pro")
        

        video_blob = {
            "mime_type": mime_type,
            "data": video_bytes
        }

        response = model.generate_content([video_blob, text_prompt])
        print(f"Received response from Gemini API: {response}")
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count
        output_tokens = usage.candidates_token_count

        parsed_json, parse_error = parse_json_response(response.text)

        result = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "raw_response": response.text,
            "parsed_json": parsed_json,
            "parse_error": parse_error,
            "success": parsed_json is not None
        }
        print(f"Result parsed: {result}")
        return result
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini API error: {e}")
    


app = FastAPI()

origins = [
    "https://appearance-rating.vercel.app",
    "https://appearance-rating-rnxwzodp9-ahmad-khakans-projects.vercel.app",
    "http://localhost:3000",
]

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)

# ----------------- FastAPI Events (Removed for Serverless) -----------------
# Startup/shutdown events removed for serverless deployment
# MongoDB connections are handled per-request instead

# @app.get("/health")
# async def health_check():
#     """Health check endpoint for debugging"""
#     try:
#         return {
#             "status": "healthy",
#             "mongodb_url_set": bool(os.getenv("MONGODB_URL")),
#             "gemini_key_set": bool(os.getenv("GEMINI_API_KEY_2")),
#             "timestamp": time.time()
#         }
#     except Exception as e:
#         return {"status": "unhealthy", "error": str(e)}

@app.get("/")
async def root():
    return {"message": "FastAPI backend is running 🚀"}

@app.post("/hello")
async def hello():
    return {"message": "Hello, World!"}

@app.get("/timer-status")
async def get_timer_status():
    """Get current timer status and remaining cooldown time"""
    try:
        current_time = time.time()
        last_analysis_time = await get_last_analysis_time()
        time_since_last_analysis = current_time - last_analysis_time
        
        if time_since_last_analysis < cooldown_duration:
            remaining_time = cooldown_duration - time_since_last_analysis
            return {
                "in_cooldown": True,
                "remaining_seconds": round(remaining_time, 1),
                "last_analysis_time": last_analysis_time,
                "cooldown_duration": cooldown_duration
            }
        else:
            return {
                "in_cooldown": False,
                "remaining_seconds": 0,
                "last_analysis_time": last_analysis_time,
                "cooldown_duration": cooldown_duration
            }
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to get timer status: {str(e)}"}, status_code=500)

# ----------------- API Route -----------------
@app.get("/env-test")
async def env_test():
    return {
        "mongodb_url_set": bool(os.getenv("MONGODB_URL")),
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY_2"))
    }

@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    print("Received video file for analysis.")
    is_in_cooldown, remaining_time = await check_cooldown()
    if is_in_cooldown:
        print(f"API in cooldown. Waiting {remaining_time:.1f} seconds...")
        await asyncio.sleep(remaining_time)
        print("Cooldown period ended. Processing request...")
    print("Timer check complete. Proceeding with analysis.")
    # Read the file data into memory instead of saving to disk
    video_bytes = await file.read()

    text_prompt = """
        You are an AI analyzing a 5–20s video of one or more people.
        Return ONLY valid JSON, no explanations.

        You must use the following **cultural beauty standards dataset** to evaluate each person according to their detected ethnicity.
        Do not compare across groups; evaluate strictly within that cultural context.

        CULTURAL_BEAUTY_DATA = {
        "African_Black": {
            "regions": ["Sub-Saharan Africa", "African diaspora"],
            "beauty_standards": {
            "Body_Aesthetic": "Curvier, fuller, physically strong",
            "Skin_Ideal": "Deep, glowing tones",
            "Facial_Preference": "Bold, expressive features",
            "Hair_Ideals": "Textured, voluminous, symbolic",
            "Expression_of_Beauty": "Celebratory, bold, confident",
            "Cultural_Value": "Pride and individuality"
            }
        },
        "East_Asian": {
            "regions": ["China", "Korea", "Japan", "Taiwan"],
            "beauty_standards": {
            "Body_Aesthetic": "Slimmer, delicate, petite",
            "Skin_Ideal": "Pale, porcelain tone",
            "Facial_Preference": "Small, symmetrical, soft features",
            "Hair_Ideals": "Straight, sleek, neat",
            "Expression_of_Beauty": "Subtle, graceful, youthful",
            "Cultural_Value": "Modesty and harmony"
            }
        },
        "South_Asian": {
            "regions": ["India", "Pakistan", "Bangladesh", "Sri Lanka"],
            "beauty_standards": {
            "Body_Aesthetic": "Curvy yet balanced; feminine hourglass ideal; toned physique",
            "Skin_Ideal": "Even, medium to lighter tones often idealized; golden glow valued",
            "Facial_Preference": "Symmetrical features; big expressive eyes; sharp nose; defined jawline",
            "Hair_Ideals": "Long, thick, dark, shiny hair (symbol of beauty)",
            "Expression_of_Beauty": "Elegant, glamorous, expressive femininity; ornamentation with makeup and jewelry",
            "Cultural_Value": "Beauty linked to tradition, grace, and cultural pride"
            }
        },
        "Southeast_Asian": {
            "regions": ["Thailand", "Vietnam", "Philippines", "Indonesia"],
            "beauty_standards": {
            "Body_Aesthetic": "Slim but soft; youthful proportions; graceful posture",
            "Skin_Ideal": "Fair to medium smooth skin; natural brightness preferred",
            "Facial_Preference": "Soft, round features; delicate facial harmony",
            "Hair_Ideals": "Straight or soft waves; neat and healthy",
            "Expression_of_Beauty": "Natural, graceful, fresh-faced; gentle charm",
            "Cultural_Value": "Harmony, politeness, inner calm reflected outward"
            }
        },
        "Middle_Eastern_North_African": {
            "regions": ["Middle East", "North Africa"],
            "beauty_standards": {
            "Body_Aesthetic": "Voluptuous, feminine; accentuated curves",
            "Skin_Ideal": "Olive to golden tones; luminous and even",
            "Facial_Preference": "Sharp features; almond eyes; defined brows and lips",
            "Hair_Ideals": "Voluminous, dark, styled with care",
            "Expression_of_Beauty": "Dramatic, refined, confident sensuality",
            "Cultural_Value": "Pride, dignity, modesty, allure"
            }
        },
        "Caucasian_European": {
            "regions": ["Europe", "North America (European descent)"],
            "beauty_standards": {
            "Body_Aesthetic": "Lean or athletic; balanced proportions",
            "Skin_Ideal": "Fair or lightly tanned; healthy glow",
            "Facial_Preference": "High cheekbones; defined jawline; symmetry",
            "Hair_Ideals": "Variable: blonde, brunette, or red; styled and polished",
            "Expression_of_Beauty": "Minimalist or chic sophistication",
            "Cultural_Value": "Individuality, freedom, personal style"
            }
        },
        "Hispanic_Latino": {
            "regions": ["Latin America", "Caribbean"],
            "beauty_standards": {
            "Body_Aesthetic": "Curvy, expressive, healthy physique",
            "Skin_Ideal": "Warm, sun-kissed or tan complexion",
            "Facial_Preference": "Expressive eyes; full lips; mixed features celebrated",
            "Hair_Ideals": "Wavy or curly, thick, expressive styles",
            "Expression_of_Beauty": "Bold, passionate, colorful self-expression",
            "Cultural_Value": "Passion, warmth, cultural vibrancy"
            }
        },
        "Indigenous_Native": {
            "regions": ["Americas", "Australia", "Pacific Islands"],
            "beauty_standards": {
            "Body_Aesthetic": "Strong, natural, grounded build",
            "Skin_Ideal": "Natural brown or tan skin with earthy undertones",
            "Facial_Preference": "Strong bone structure; soulful eyes; natural balance",
            "Hair_Ideals": "Natural texture, dark or earthy tones",
            "Expression_of_Beauty": "Deeply spiritual, natural elegance",
            "Cultural_Value": "Connection to nature, ancestry, and inner spirit"
            }
        },
        "Pacific_Islander_Polynesian_Micronesian": {
            "regions": ["Polynesia", "Micronesia", "Melanesia"],
            "beauty_standards": {
            "Body_Aesthetic": "Muscular, powerful, broad-shouldered; symbol of vitality",
            "Skin_Ideal": "Deep golden to brown, sun-rich skin; healthy radiance",
            "Facial_Preference": "Broad face; strong jawline; prominent cheekbones",
            "Hair_Ideals": "Long, thick, often wavy; natural volume valued",
            "Expression_of_Beauty": "Radiant confidence; joyful, familial warmth",
            "Cultural_Value": "Community strength, vitality, and harmony with nature"
            }
        }
        }

        Your evaluation must be **culturally contextual and strict**.

        For each person:
        1. Identify probable ethnicity group (e.g., East Asian, South Asian, African, Caucasian, Hispanic, Middle Eastern, etc.).
        2. Use **beauty, confidence, and warmth standards appropriate to that ethnicity and gender**.
        - Do not compare across ethnic groups.
        - Ratings must reflect balance, harmony, and natural presence *within* that cultural context.
        - Use CULTURAL_BEAUTY_DATA above as reference for contextual judgment.

        Scoring is strict and precise (0.0 = very poor, 0.90 = near flawless). Do not be generous.

        For each person, evaluate:
        - person_identifier (short description)
        - detected_ethnicity (e.g. "East Asian male")
        - overall_attractiveness (0–1)
        - confidence_curve (array 0–1)
        - warmth_curve (array 0–1)
        - final_confidence_score
        - final_warmth_score
        - smile_authenticity
        - eye_contact_rhythm
        - posture_dynamics
        - gesture_dynamics
        - fat_index
        - facial_harmony
        - jawline_quality
        - nose_balance
        - lips_shape
        - eye_area
        - skin_health
        - hair_health
        - overall_fitness_presence
        - improvement_notes (constructive and culturally contextual suggestions)

        If multiple people:
        - synergy_score (0–1)

        Finally:
        - overall_summary (balanced and honest evaluation of group confidence, warmth, and synergy)

        Output format:
        {
        "individuals": [
            {
            "person_id": 1,
            "person_identifier": "Man in blue shirt, left side",
            "detected_ethnicity": "East Asian male",
            "confidence_curve": [...],
            "warmth_curve": [...],
            "overall_attractiveness": 0.42,
            "final_confidence_score": 0.38,
            "final_warmth_score": 0.33,
            "smile_authenticity": 0.3,
            "eye_contact_rhythm": 0.25,
            "posture_dynamics": 0.4,
            "gesture_dynamics": 0.35,
            "fat_index": 0.34,
            "facial_harmony": 0.37,
            "jawline_quality": 0.32,
            "nose_balance": 0.42,
            "lips_shape": 0.39,
            "eye_area": 0.41,
            "skin_health": 0.45,
            "hair_health": 0.40,
            "overall_fitness_presence": 0.38,
            "improvement_notes": "Within East Asian presentation norms that value smooth skin tone, balanced features, and calm confidence, the jawline appeared slightly soft and gaze stability could be improved. A more upright posture and consistent eye engagement would enhance presence in this context."
            }
        ],
        "group_metrics": {
            "synergy_score": 0.28
        },
        "overall_summary": "Group shows moderate warmth and synergy. Confidence varies slightly between members but interactions appear respectful and cohesive."
        }
        """


    # text_prompt = """
    #     You are an AI analyzing a 5–20s video of one or more people.
    #     Return ONLY valid JSON, no explanations.

    #     Your evaluation must be **culturally contextual and strict**.

    #     For each person:
    #     1. Identify probable ethnicity group (e.g., East Asian, South Asian, African, Caucasian, Hispanic, Middle Eastern, etc.).
    #     2. Use **beauty, confidence, and warmth standards appropriate to that ethnicity and gender**.
    #     - Do not compare across ethnic groups.
    #     - Be strict in each ethnic group context.
    #     - Ratings must reflect balance, harmony, and natural presence **within** that cultural context.

    #     Scoring must remain strict and precise (0.0 = very poor, 0.90 = near flawless).
    #     Do not be generous.

    #     For each person, evaluate:

    #     - person_identifier (string: short unique description)
    #     - detected_ethnicity (string: e.g. "East Asian male", "African female")
    #     - overall_attractiveness (0–1, based on facial harmony, confidence, warmth, grooming, and proportionality *within* their ethnic context)
    #     - confidence_curve (time-series 0–1 from posture, steadiness, eye openness, assertiveness)
    #     - warmth_curve (time-series 0–1 from smile authenticity, eye softness, openness)
    #     - final_confidence_score (average of confidence_curve)
    #     - final_warmth_score (average of warmth_curve)
    #     - smile_authenticity (0–1)
    #     - eye_contact_rhythm (0–1, natural vs avoidant)
    #     - posture_dynamics (0–1, uprightness, natural movement)
    #     - gesture_dynamics (0–1, expressiveness & control)

    #     - fat_index (0–1, facial fat distribution)
    #     - facial_harmony (0–1, symmetry, balance, proportions within cultural norms)
    #     - jawline_quality (0–1)
    #     - nose_balance (0–1)
    #     - lips_shape (0–1)
    #     - eye_area (0–1)
    #     - skin_health (0–1)
    #     - hair_health (0–1)
    #     - overall_fitness_presence (0–1, physical tone and vitality impression)

    #     Each person must also include:
    #     - improvement_notes (string: constructive and culturally aware critique of weak areas + practical suggestions relevant to their appearance context. 
    #     It should also include a brief statement describing what aesthetic or behavioral norms were used in this cultural context. 
    #     Example: "Within East Asian presentation norms where natural symmetry and calm expression are valued, minor asymmetry in eyes and lowered posture reduced harmony. Improving uprightness and gaze steadiness would align better with this context.")

    #     If multiple people:
    #     - synergy_score (0–1: synchrony in smiles, gaze, posture, and interaction)
        
    #     Finally:
    #     - overall_summary (balanced, honest evaluation of group confidence, warmth, and synergy)

    #     Output format:
    #     {
    #     "individuals": [
    #         {
    #         "person_id": 1,
    #         "person_identifier": "Man in blue shirt, left side",
    #         "detected_ethnicity": "East Asian male",
    #         "confidence_curve": [...],
    #         "warmth_curve": [...],
    #         "overall_attractiveness": 0.42,
    #         "final_confidence_score": 0.38,
    #         "final_warmth_score": 0.33,
    #         "smile_authenticity": 0.3,
    #         "eye_contact_rhythm": 0.25,
    #         "posture_dynamics": 0.4,
    #         "gesture_dynamics": 0.35,
    #         "fat_index": 0.34,
    #         "facial_harmony": 0.37,
    #         "jawline_quality": 0.32,
    #         "nose_balance": 0.42,
    #         "lips_shape": 0.39,
    #         "eye_area": 0.41,
    #         "skin_health": 0.45,
    #         "hair_health": 0.40,
    #         "overall_fitness_presence": 0.38,
    #         "improvement_notes": "Within East Asian presentation norms that value smooth skin tone, balanced features, and calm confidence, the jawline appeared slightly soft and gaze stability could be improved. A more upright posture and consistent eye engagement would enhance presence in this context."
    #         }
    #     ],
    #     "group_metrics": {
    #         "synergy_score": 0.28
    #     },
    #     "overall_summary": "Group shows moderate warmth and synergy. Confidence varies slightly between members but interactions appear respectful and cohesive."
    #     }
    #     """


    # text_prompt = """
    #     You are an AI analyzing a 5–20s video of one or more people.
    #     Return ONLY valid JSON, no explanations.

    #     Your evaluation must be **culturally contextual and strict**.

    #     For each person:
    #     1. Identify probable ethnicity group (e.g., East Asian, South Asian, African, Caucasian, Hispanic, Middle Eastern, etc.).
    #     2. Use **beauty, confidence, and warmth standards appropriate to that ethnicity and gender**.
    #     - Do not compare across ethnic groups.
    #     - Be strict in each ethnic group context.
    #     - Ratings must reflect balance, harmony, and natural presence **within** that cultural context.

    #     Scoring must remain strict and precise (0.0 = very poor, 0.90 = near flawless).
    #     Do not be generous.

    #     For each person, evaluate:

    #     - person_identifier (string: short unique description)
    #     - detected_ethnicity (string: e.g. "East Asian male", "African female")
    #     - overall_attractiveness (0–1, based on facial harmony, confidence, warmth, grooming, and proportionality *within* their ethnic context)
    #     - confidence_curve (time-series 0–1 from posture, steadiness, eye openness, assertiveness)
    #     - warmth_curve (time-series 0–1 from smile authenticity, eye softness, openness)
    #     - final_confidence_score (average of confidence_curve)
    #     - final_warmth_score (average of warmth_curve)
    #     - smile_authenticity (0–1)
    #     - eye_contact_rhythm (0–1, natural vs avoidant)
    #     - posture_dynamics (0–1, uprightness, natural movement)
    #     - gesture_dynamics (0–1, expressiveness & control)

    #     - fat_index (0–1, facial fat distribution)
    #     - facial_harmony (0–1, symmetry, balance, proportions within cultural norms)
    #     - jawline_quality (0–1)
    #     - nose_balance (0–1)
    #     - lips_shape (0–1)
    #     - eye_area (0–1)
    #     - skin_health (0–1)
    #     - hair_health (0–1)
    #     - overall_fitness_presence (0–1, physical tone and vitality impression)

    #     Each person must also include:
    #     - improvement_notes (string: constructive and culturally aware critique of weak areas + practical suggestions relevant to their appearance context)

    #     If multiple people:
    #     - synergy_score (0–1: synchrony in smiles, gaze, posture, and interaction)
        
    #     Finally:
    #     - overall_summary (balanced, honest evaluation of group confidence, warmth, and synergy)

    #     Output format:
    #     {
    #     "individuals": [
    #         {
    #         "person_id": 1,
    #         "person_identifier": "Man in blue shirt, left side",
    #         "detected_ethnicity": "East Asian male",
    #         "confidence_curve": [...],
    #         "warmth_curve": [...],
    #         "overall_attractiveness": 0.42,
    #         "final_confidence_score": 0.38,
    #         "final_warmth_score": 0.33,
    #         "smile_authenticity": 0.3,
    #         "eye_contact_rhythm": 0.25,
    #         "posture_dynamics": 0.4,
    #         "gesture_dynamics": 0.35,
    #         "fat_index": 0.34,
    #         "facial_harmony": 0.37,
    #         "jawline_quality": 0.32,
    #         "nose_balance": 0.42,
    #         "lips_shape": 0.39,
    #         "eye_area": 0.41,
    #         "skin_health": 0.45,
    #         "hair_health": 0.40,
    #         "overall_fitness_presence": 0.38,
    #         "improvement_notes": "Within East Asian standards, eyes slightly asymmetrical and lower jaw definition could be improved through posture and facial toning. Maintain natural grooming."
    #         }
    #     ],
    #     "group_metrics": {
    #         "synergy_score": 0.28
    #     },
    #     "overall_summary": "Group shows moderate warmth and synergy. Confidence varies slightly between members but interactions appear respectful and cohesive."
    #     }
    #     """

    # text_prompt = """
    #     You are an AI analyzing a 5–20s video of one or more people.
    #     Return ONLY valid JSON, no explanations.

    #     Scoring must be strict and unforgiving (0.0 = very poor, 0.95 = near flawless).
    #     Do not be generous. Facial Features have a bigger effect on the scores. Facial features like v - chin , face fat etc

    #     For each person, evaluate:
        
    #     - person_identifier (string: unique description of the person)
    #     - overall_attractiveness (0–1)(Based on all the factors below: jawline ,eyes ,facial features, fat , attractiveness, confidence, warmth, fitness)
    #     - confidence_curve (time-series 0–1 from posture, steadiness, eye openness, assertiveness)
    #     - warmth_curve (time-series 0–1 from smile authenticity, eye softness, openness)
    #     - final_confidence_score (average of confidence_curve)
    #     - final_warmth_score (average of warmth_curve)
    #     - smile_authenticity (0–1)
    #     - eye_contact_rhythm (0–1, natural vs avoidant)
    #     - posture_dynamics (0–1, uprightness, natural movement)
    #     - gesture_dynamics (0–1, expressiveness & control)

    #     - fat_index (0–1, overall facial fat distribution, facial fat)
    #     - facial_harmony (symmetry, balance, proportions)
    #     - jawline_quality (definition, shape, fat , double chin, chin taper)
    #     - nose_balance (proportion vs lips/face)
    #     - lips_shape (mouth/lip harmony & philtrum balance)
    #     - eye_area (width, symmetry, expression)
    #     - skin_health (clarity, tone, smoothness)
    #     - hair_health (density, hairline, grooming)
    #     - overall_fitness_presence (face tone + physique impression)

    #     Each person must also include:
    #     - improvement_notes (string: blunt critique of weak areas + practical suggestions)

    #     If multiple people:
    #     - synergy_score (0–1: synchrony in smiles, gaze, posture, interaction balance)

    #     Finally:
    #     - overall_summary (brutal pros/cons of group confidence, warmth, attractiveness)

    #     Output format:
    #     {
    #     "individuals": [
    #         {
    #         "person_id": 1,
    #         "person_identifier": "Man in blue shirt, left side",
    #         "confidence_curve": [...],
    #         "warmth_curve": [...],
    #         "overall_attractiveness": 0.42,
    #         "final_confidence_score": 0.38,
    #         "final_warmth_score": 0.33,
    #         "smile_authenticity": 0.3,
    #         "eye_contact_rhythm": 0.25,
    #         "posture_dynamics": 0.4,
    #         "gesture_dynamics": 0.35,
    #         "fat_index": 0.34,
    #         "facial_harmony": 0.37,
    #         "jawline_quality": 0.32,
    #         "nose_balance": 0.42,
    #         "lips_shape": 0.39,
    #         "eye_area": 0.41,
    #         "skin_health": 0.45,
    #         "hair_health": 0.40,
    #         "overall_fitness_presence": 0.38,
    #         "improvement_notes": "Jawline lacks definition, weak gaze, uneven eye symmetry, hair thinning noticeable. Improve posture, grooming, and facial tone."
    #         }
    #     ],
    #     "group_metrics": {
    #         "synergy_score": 0.28
    #     },
    #     "overall_summary": "The group appears underconfident, with limited warmth and poor synergy. Needs stronger posture, eye contact, and grooming improvements."
    #     }
    #     """


    # text_prompt = """
    #     You are an AI analyzing a 5–20s video of 1+ people.
    #     Return ONLY valid JSON, no explanations.

    #     Scoring must be strict and unforgiving. A score of 0.95 is near flawless,
    #     0.0 is highly flawed. Avoid being overly generous.

    #     For each person, evaluate:
    #     - overall_attractiveness ((0-1), Attractiveness, Jawline, Eyes, Nose, Lips, Skin, Hair, Confidence, Warmth, Fitness)
    #     - person_identifier (string) unique description to identify the person in the video

    #     Dynamic traits:
    #     - confidence_curve (time-series 0–1 from posture stability, head steadiness, eye openness, assertiveness)
    #     - warmth_curve (time-series 0–1 from smile authenticity, eye softness, micro-expressions, open gestures)
    #     - final_confidence_score (avg of confidence_curve)
    #     - final_warmth_score (avg of warmth_curve)
    #     - smile_authenticity (0–1, genuine Duchenne vs forced)
    #     - eye_contact_rhythm (0–1, natural vs darting/avoidant)
    #     - posture_dynamics (0–1, uprightness, stability, natural movement)
    #     - gesture_dynamics (0–1, expressiveness of hand/arm/head gestures)

    #     Facial & anatomical traits (all 0–1, harshly rated):
    #     - skin_quality
    #     - hairline_health
    #     - facial_fat_index
    #     - cheekbone_to_face_harmony
    #     - jawline_definition
    #     - jawline_shape
    #     - jawline_size
    #     - double_chin
    #     - nose_proportion  (nose size vs face size, nose to lips ratio)
    #     - mouth_lips_shape
    #     - philtrum_proportion
    #     - V_shape (chin taper)
    #     - eyebrows_symmetry
    #     - face_angle_balance
    #     - eye_width_proportion
    #     - eye_position_symmetry
    #     - facial_muscle_tone
    #     - overall_facial_harmony

    #     Each person must also include:
    #     - improvement_notes: (string) blunt critique of weak areas + suggestions for improvement

    #     If multiple people:
    #     - synergy_score (0–1, synchrony in smiles, gaze, posture, interaction balance)

    #     Finally:
    #     - overall_summary : Brutal pros/cons of group confidence, warmth, attractiveness

    #     Output format:
    #     {
    #     "individuals": [
    #     {
    #         "person_id": 1,
    #         "person_identifier": "Man in blue shirt in most left position",
    #         "confidence_curve": [...],
    #         "warmth_curve": [...],
    #         "overall_attractiveness": 0.42,
    #         "final_confidence_score": 0.38,
    #         "final_warmth_score": 0.33,
    #         "smile_authenticity": 0.3,
    #         "eye_contact_rhythm": 0.25,
    #         "posture_dynamics": 0.4,
    #         "gesture_dynamics": 0.35,
    #         "skin_quality": 0.45,
    #         "hairline_health": 0.4,
    #         "facial_fat_index": 0.6,
    #         "cheekbone_to_face_harmony": 0.38,
    #         "jawline_definition": 0.3,
    #         "jawline_shape": 0.34,
    #         "jawline_size": 0.36,

    #         "double_chin": 0.55,
    #         "nose_proportion": 0.42,
    #         "mouth_lips_shape": 0.39,
    #         "philtrum_proportion": 0.36,
    #         "V_shape": 0.31,
    #         "eyebrows_symmetry": 0.4,
    #         "face_angle_balance": 0.37,
    #         "eye_width_proportion": 0.41,
    #         "eye_position_symmetry": 0.38,
    #         "facial_muscle_tone": 0.4,
    #         "overall_facial_harmony": 0.35,
    #         "improvement_notes": "Jawline lacks definition, excess facial fat blurs V-shape, uneven eye positioning and weak gaze reduce presence. Hairline recession noticeable. Skin could be clearer. Needs improved posture, stronger expression control, and grooming adjustments."
    #     }
    #     ],
    #     "group_metrics": {
    #     "synergy_score": 0.28
    #     },
    #     "overall_summary": "The group appears underconfident and uneven in presentation. Limited warmth and low anatomical harmony. Major improvements needed in posture, gaze control, and grooming."
    #     }
    # """

    # text_prompt = """
    #     You are an AI analyzing a 5–20s video of 1+ people.  
    #     Return ONLY valid JSON, no explanations.  

    #     For each person, evaluate:  
    #     - overall attractiveness (0–1) attractiveness,facial beauty,confidence,warmth,fitness
    #     - person_identifier (string) unique description to identify the person in the video
    #     - confidence_curve (time-series 0–1 from posture stability, head steadiness, eye openness, assertiveness)  
    #     - warmth_curve (time-series 0–1 from smile authenticity, eye softness, micro-expressions, open gestures)  
    #     - final_confidence_score (avg of confidence_curve)  
    #     - final_warmth_score (avg of warmth_curve)  
    #     - smile_authenticity (0–1, genuine Duchenne smile vs forced)  
    #     - eye_contact_rhythm (0–1, natural flow of gaze without darting/avoidance)
    #     - posture_dynamics (0–1, upright, stable, natural movement)  
    #     - gesture_dynamics (0–1, expressiveness of hand/arm/head gestures)  
    #     - cheekbone_to_face_harmony (0–1, balance of cheekbones with face width/length)  
    #     - jawline_definition, jawline_angle, jawline_proportions, jawline_shape, jawline_size, jawline_sharpness (0–1 each)  
    #     - double_chin (0–1, presence of chin fat)  
    #     - fat_index (0–1, overall facial fat distribution)  

    #     If multiple people:  
    #     - synergy_score (0–1, synchrony in smiles, gaze, posture, interaction balance)  

    #     - overall_summary : Pros and cons of confidence, warmth, attractiveness for whole group

    #     Output format:  
    #     {
    #     "individuals": [
    #         {
    #         "person_id": 1,
    #         "person_identifier": "Man in blue shirt in most left position"
    #         "confidence_curve": [...],
    #         "warmth_curve": [...],
    #         "overall_attractiveness": 0.78,
    #         "final_confidence_score": 0.77,
    #         "final_warmth_score": 0.67,
    #         "smile_authenticity": 0.8,
    #         "eye_contact_rhythm": 0.75,
    #         "posture_dynamics": 0.7,
    #         "gesture_dynamics": 0.65,
    #         "cheekbone_to_face_harmony": 0.7,
    #         "jawline_definition": 0.7,
    #         "jawline_angle": 0.68,
    #         "jawline_proportions": 0.72,
    #         "jawline_shape": 0.74,
    #         "jawline_size": 0.71,
    #         "jawline_sharpness": 0.69,
    #         "double_chin": 0.3,
    #         "fat_index": 0.4
    #         }
    #     ],
    #     "group_metrics": {
    #         "synergy_score": 0.72
    #     },
    #     "overall_summary": "The group shows good confidence and warmth, with individual strengths in posture and gesture dynamics. Some areas for improvement include smile authenticity and eye contact rhythm."
    #     }
    # """

    try:
        result = analyze_video_with_prompt(video_bytes, text_prompt, file.content_type)
        
        # Update last analysis time in MongoDB
        current_time = time.time()
        await set_last_analysis_time(current_time)
        
        if result.get("success", False):
            print(f"Analysis completed successfully. Timer reset at {time.strftime('%H:%M:%S')}")
        else:
            print(f"Analysis failed but timer reset at {time.strftime('%H:%M:%S')} to prevent quota abuse")
        
    except Exception as e:
        print(f"An unexpected error occurred during video analysis: {e}")
        return JSONResponse(content={"error": "An unexpected error occurred."}, status_code=500)
    
    return JSONResponse(content=result)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


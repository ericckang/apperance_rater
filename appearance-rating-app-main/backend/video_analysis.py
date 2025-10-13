import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

# Load API key from .env
load_dotenv('.env', override=True)  # Use same override as working test.py
api_key = os.getenv("GEMINI_API_KEY")
# print(api_key)
if not api_key:
    raise ValueError("API key not found! Make sure GEMINI_API_KEY is in .env")

# Configure Gemini API
genai.configure(api_key=api_key)

def parse_json_response(response_text: str):
    """Parse the response text into proper JSON format with error handling"""
    try:
        # Clean the response text - remove markdown code blocks if present
        cleaned_text = response_text.strip()
        
        # Remove markdown code blocks (```json and ```)
        if cleaned_text.startswith('```json'):
            cleaned_text = cleaned_text[7:]  # Remove ```json
        if cleaned_text.startswith('```'):
            cleaned_text = cleaned_text[3:]   # Remove ```
        if cleaned_text.endswith('```'):
            cleaned_text = cleaned_text[:-3]  # Remove trailing ```
        
        cleaned_text = cleaned_text.strip()
        
        # Try to parse as JSON
        parsed_json = json.loads(cleaned_text)
        return parsed_json, None
        
    except json.JSONDecodeError as e:
        error_msg = f"JSON parsing error: {str(e)}"
        return None, error_msg
    except Exception as e:
        error_msg = f"Unexpected error parsing JSON: {str(e)}"
        return None, error_msg

def analyze_video_with_prompt(video_path: str, text_prompt: str, output_file: str = None):
    # Check if video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file '{video_path}' not found!")
    
    # # Upload the video
    # video_file = genai.upload_file(video_path)
    # print(f"Uploaded video: {video_file.uri}")

    # # Use Gemini 2.5 Pro (multimodal)
    # model = genai.GenerativeModel("gemini-2.5-pro")

    # # Send request with text + video
    # response = model.generate_content([video_file, text_prompt])
    # Use Gemini 2.5 Pro (multimodal)
    
    # Use Gemini 2.5 Pro (multimodal)
    model = genai.GenerativeModel("gemini-2.5-pro")

    # Wrap video as inline blob (instead of upload_file)
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    video_blob = {
        "mime_type": "video/mp4",   # adjust if .mov, .avi, etc.
        "data": video_bytes
    }

    # One-call request: video + prompt
    response = model.generate_content([video_blob, text_prompt])

    # Get token usage
    usage = response.usage_metadata
    input_tokens = usage.prompt_token_count
    output_tokens = usage.candidates_token_count

    # Parse the response into proper JSON
    parsed_json, parse_error = parse_json_response(response.text)
    
    result = {
        "prompt": text_prompt,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "raw_response": response.text,
        "parsed_json": parsed_json,
        "parse_error": parse_error,
        "success": parsed_json is not None
    }

    # Save to JSON file if output_file is specified
    if output_file:
        save_json_response(result, output_file)

    return result

def save_json_response(data: dict, output_file: str):
    """Save JSON response to file with overwrite handling"""
    # Check if file exists and ask for confirmation
    if os.path.exists(output_file):
        print(f"⚠️  File '{output_file}' already exists.")
        # overwrite = input("Do you want to overwrite it? (y/n): ").lower().strip()
        # if overwrite not in ['y', 'yes']:
        #     print("❌ Operation cancelled. File not overwritten.")
        #     return False
    
    try:
        # Save the JSON data
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✅ JSON response saved to: {output_file}")
        return True
    except Exception as e:
        print(f"❌ Error saving JSON file: {e}")
        return False

if __name__ == "__main__":
    
    video_path = "low1.mp4"
    output_file = "video_analysis_result.json"

    if not os.path.exists(video_path):
        print(f"❌ Video file '{video_path}' not found!")
        print("Please make sure you have a video file in the current directory.")
        print("Supported formats: .mp4, .avi, .mov, .mkv, .webm")
        exit(1)
    
    text_prompt = """
        You are an AI analyzing a 5–20s video of 1+ people.  
        Return ONLY valid JSON, no explanations.  

        For each person, evaluate:  
        - confidence_curve (time-series 0–1 from posture stability, head steadiness, eye openness, assertiveness)  
        - warmth_curve (time-series 0–1 from smile authenticity, eye softness, micro-expressions, open gestures)  
        - final_confidence_score (avg of confidence_curve)  
        - final_warmth_score (avg of warmth_curve)  
        - smile_authenticity (0–1, genuine Duchenne smile vs forced)  
        - eye_contact_rhythm (0–1, natural flow of gaze without darting/avoidance)
        - posture_dynamics (0–1, upright, stable, natural movement)  
        - gesture_dynamics (0–1, expressiveness of hand/arm/head gestures)  
        - cheekbone_to_face_harmony (0–1, balance of cheekbones with face width/length)  
        - jawline_definition, jawline_angle, jawline_proportions, jawline_shape, jawline_size, jawline_sharpness (0–1 each)  
        - double_chin (0–1, presence of chin fat)  
        - fat_index (0–1, overall facial fat distribution)  

        If multiple people:  
        - synergy_score (0–1, synchrony in smiles, gaze, posture, interaction balance)  

        Output format:  
        {
        "individuals": [
            {
            "person_id": 1,
            "confidence_curve": [...],
            "warmth_curve": [...],
            "final_confidence_score": 0.77,
            "final_warmth_score": 0.67,
            "smile_authenticity": 0.8,
            "eye_contact_rhythm": 0.75,
            "posture_dynamics": 0.7,
            "gesture_dynamics": 0.65,
            "cheekbone_to_face_harmony": 0.7,
            "jawline_definition": 0.7,
            "jawline_angle": 0.68,
            "jawline_proportions": 0.72,
            "jawline_shape": 0.74,
            "jawline_size": 0.71,
            "jawline_sharpness": 0.69,
            "double_chin": 0.3,
            "fat_index": 0.4
            }
        ],
        "group_metrics": {
            "synergy_score": 0.72
        }
        }
    """
        # You are an AI analyzing appearance and interaction in a 5–20s video (1+ people).  
        # Return ONLY valid JSON, no explanations.  

        # For each person:
        # - confidence_curve: [5–20 floats 0–1]
        # - warmth_curve: [5–20 floats 0–1]
        # - final_confidence_score: float 0–1 (avg of curve)
        # - final_warmth_score: float 0–1 (avg of curve)
        # - smile_authenticity: float 0–1
        # - eye_contact_rhythm: float 0–1
        # - posture_dynamics: float 0–1
        # - gesture_dynamics: float 0–1
        # - cheekbone to face harmony: float 0–1
        # - jawline_definition, jawline_angle, jawline_proportions, jawline_shape, jawline_size, jawline_sharpness: floats 0–1
        # - double_chin: float 0–1
        # - fat_index: float 0–1  

        # If multiple people:
        # - synergy_score: float 0–1  

        # Output format:  
        # {
        # "individuals": [
        #     {
        #     "person_id": 1,
        #     "confidence_curve": [...],
        #     "warmth_curve": [...],
        #     "final_confidence_score": 0.77,
        #     "final_warmth_score": 0.67,
        #     "smile_authenticity": 0.8,
        #     "eye_contact_rhythm": 0.75,
        #     "posture_dynamics": 0.7,
        #     "gesture_dynamics": 0.65,
        #     "jawline_definition": 0.7,
        #     "jawline_angle": 0.68,
        #     "jawline_proportions": 0.72,
        #     "jawline_shape": 0.74,
        #     "jawline_size": 0.71,
        #     "jawline_sharpness": 0.69,
        #     "double_chin": 0.3,
        #     "fat_index": 0.4
        #     }
        # ],
        # "group_metrics": {
        #     "synergy_score": 0.72
        # }
        # }



    print(f"🎬 Analyzing video: {video_path}")
    print(f"💾 Output will be saved to: {output_file}")
    print("-" * 50)
    
    result = analyze_video_with_prompt(video_path, text_prompt, output_file)
    
    # Display results
    print("\n📋 Analysis Result:")
    print(f"✅ Success: {result['success']}")
    print(f"📊 Token Usage: {result['input_tokens']} input, {result['output_tokens']} output")
    
    if result['success']:
        print("\n🎯 Parsed JSON Analysis:")
        print(json.dumps(result['parsed_json'], indent=2))
    else:
        print(f"\n❌ JSON Parsing Error: {result['parse_error']}")
        print("\n📝 Raw Response:")
        print(result['raw_response'])
    
    print(f"\n💾 Full result saved to: {output_file}")

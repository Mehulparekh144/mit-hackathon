import os
import json
from pathlib import Path
from dotenv import load_dotenv  # <-- 1. Import the library
from PIL import Image

from services.setup_gemini import get_gemini

load_dotenv()  # <-- 2. Load the .env file at the start

MAX_IMAGES = 10

SYSTEM_PROMPT = """
You are an AI photo analyzer. For EACH image, return one JSON object with:
- "scene_type": one of [landscape, landmark, street, portrait, nature]
- "emotion_score": (int) 1-10
- "composition_score": (int) 1-10
- "short_description": (string) A cinematic description, 10 words or less.

Return ONLY a valid JSON array.
"""

def get_gemini_vision_analysis(image_paths):
    try:

        genai = get_gemini()
        # Use a current Gemini model that supports vision
        # gemini-1.5-pro and gemini-1.5-flash both support vision
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            generation_config={"response_mime_type": "application/json"}
        )

        # Convert to Path object if it's a string
        image_dir = Path(image_paths) if isinstance(image_paths, str) else image_paths
        
        image_paths = sorted([
            p for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp")
            for p in image_dir.glob(ext)
        ])[:MAX_IMAGES]

        if not image_paths:
            print(f"No images found in {image_dir}. Exiting.")
            return []

        print(f"Found {len(image_paths)} images. Analyzing...")

        api_request_parts = [SYSTEM_PROMPT]
        for path in image_paths:
            api_request_parts.append(Image.open(str(path)))

        # 5. Make the one API call
        response = model.generate_content(api_request_parts)

        # 6. Parse the JSON response
        try:
            analysis_results = json.loads(response.text)
        except json.JSONDecodeError:
            print(f"Error: Failed to parse JSON response from API.\n{response.text}")
            analysis_results = []

        # 7. Combine results with original paths and save
        final_output = []
        for i, path in enumerate(image_paths):
            if i < len(analysis_results) and isinstance(analysis_results[i], dict):
                # Valid result found
                data = analysis_results[i]
            else:
                # Handle missing or malformed data for this image
                data = {
                    "scene_type": "error",
                    "emotion_score": 0,
                    "composition_score": 0,
                    "short_description": "Analysis failed for this image.",
                }
            
            data["image_path"] = str(path)
            final_output.append(data)
        
        with open("output/gemini_vision.json", "w", encoding="utf-8") as f:
            json.dump(final_output, f, indent=2)

        return json.dumps(final_output)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return json.dumps([])

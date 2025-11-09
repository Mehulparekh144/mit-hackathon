import json
from services.setup_gemini import get_gemini

def make_story(image_analysis_json):
    try:
        image_analysis_json = json.loads(image_analysis_json)
        genai = get_gemini()

        # Build explicit lines that include real paths
        photo_lines = []
        for img in image_analysis_json:
            photo_lines.append(
                f"image_path:{img['image_path']}, "
                f"scene:{img['scene_type']}, "
                f"emotion:{img['emotion_score']}, "
                f"composition:{img['composition_score']}, "
                f"description:{img['short_description']}"
            )
        photos_text = "\n".join(photo_lines)

        prompt = f"""
You are an expert travel storyteller AI.

Each line below describes a travel photo:

{photos_text}

TASKS:
1. Infer the overall trip theme automatically (destination type, mood, and style).
2. Compose a cinematic title for the short travel film.
3. Write a short outline (4–6 lines) describing the trip's emotional arc:
   beginning → discovery → climax → closure.
4. Create a compact caption (≤10 words) for *each* image_path,
   returning the same image_path values exactly as provided.

OUTPUT (valid JSON only):
{{
  "inferred_trip": "short phrase about what/where the journey might be",
  "title": "short cinematic 3–6 word title",
  "outline": ["...", "..."],
  "captions": [{{"image_path": "<same path>", "text": "..."}}]
}}

Rules:
- Match every input image_path exactly, unchanged.
- Keep tone cinematic and realistic.
- Focus on mood, not facts.
- Return only JSON.
"""

        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            generation_config={"response_mime_type": "application/json"}
        )

        result = model.generate_content(prompt)

        try:
            story = json.loads(result.text)
        except Exception as e:
            print("Parsing error:", e)
            story = {
                "inferred_trip": "Unknown journey",
                "title": "Untitled",
                "outline": [],
                "captions": [
                    {"image_path": d["image_path"], "text": "-"}
                    for d in image_analysis_json
                ],
            }

        # Guarantee one caption per image and preserve paths
        paths = [d["image_path"] for d in image_analysis_json]
        existing = {c["image_path"]: c["text"] for c in story.get("captions", [])}
        story["captions"] = [
            {"image_path": p, "text": existing.get(p, "-")} for p in paths
        ]

        with open("output/story.json", "w", encoding="utf-8") as f:
            json.dump(story, f, indent=2)
        return json.dumps(story)

    except Exception as e:
        print(f"Unexpected error: {e}")
        return json.dumps({})
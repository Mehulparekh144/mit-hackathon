import os
import json
import numpy as np
from pathlib import Path
from PIL import Image
from moviepy import (
    ImageClip,
    TextClip,
    CompositeVideoClip,
    VideoFileClip,
    concatenate_videoclips,
)
from moviepy.video.fx import FadeIn, FadeOut

OUTPUT_DIR = Path("video")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_motion_clips_offline(story_json: str, out_video="final_reel.mp4"):
    """
    Stage 3 — Offline cinematic reel generator (silent version).
    Builds a 9:16 vertical reel with fades, captions, and zooms.
    """

    story = json.load(open(story_json))
    clips = []
    duration = 4
    target_h = 1080
    target_w = int(target_h * 9 / 16)

    for i, cap in enumerate(story["captions"], start=1):
        img_path = cap["image_path"]
        caption = cap["text"]

        print(f"[{i}] {img_path}")

        clip = ImageClip(img_path).with_duration(duration).resized(height=target_h)
        w, h = clip.size
        left, right = max(0, (w - target_w) // 2), max(0, (w - target_w) // 2) + target_w
        clip = clip.cropped(x1=left, x2=right)

        # Cinematic color grading function
        def cinematic_grade(frame):
            """Apply cinematic color grading: contrast, saturation, and vignette."""
            frame = frame.astype(np.float32)
            
            # Increase contrast
            contrast = 1.2
            frame = (frame - 127.5) * contrast + 127.5
            
            # Enhance saturation
            saturation = 1.15
            gray = np.dot(frame[..., :3], [0.299, 0.587, 0.114])
            gray = np.stack([gray, gray, gray], axis=-1)
            frame[..., :3] = gray + saturation * (frame[..., :3] - gray)
            
            # Subtle darkening (slight exposure reduction)
            frame = frame * 0.95
            
            # Add vignette effect
            h, w = frame.shape[:2]
            center_x, center_y = w // 2, h // 2
            y, x = np.ogrid[:h, :w]
            mask = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            max_dist = np.sqrt(center_x**2 + center_y**2)
            vignette = 1 - 0.15 * (mask / max_dist) ** 2
            vignette = np.clip(vignette, 0.7, 1.0)
            frame[..., :3] = frame[..., :3] * vignette[..., np.newaxis]
            
            # Clip and convert back
            frame = np.clip(frame, 0, 255).astype(np.uint8)
            return frame

        # Enhanced Ken Burns effect with zoom and pan
        def ken_burns(get_frame, t):
            # Stronger zoom effect (from 1.0 to 1.2)
            z = 1 + 0.2 * (t / duration)
            frame = get_frame(t)
            
            # Apply cinematic color grading
            frame = cinematic_grade(frame)
            
            im = Image.fromarray(frame)
            w_, h_ = im.size
            
            # Calculate zoomed size
            nw, nh = int(w_ * z), int(h_ * z)
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            
            # Add subtle panning movement (alternate direction based on clip index)
            pan_factor = 0.1  # 10% panning
            pan_offset_x = int((nw - w_) * pan_factor * np.sin(t / duration * np.pi))
            pan_offset_y = int((nh - h_) * pan_factor * 0.3 * (t / duration - 0.5))
            
            # Center crop with panning
            l = (nw - w_) // 2 + pan_offset_x
            t0 = (nh - h_) // 2 + pan_offset_y
            im = im.crop((l, t0, l + w_, t0 + h_))
            
            return np.array(im)

        clip = clip.transform(ken_burns).with_effects([FadeIn(0.5), FadeOut(0.5)])

        txt = (
            TextClip(
                text=caption,
                font=None,
                font_size=40,
                color="white",
                bg_color="black",
                method="caption",
                size=(int(target_w * 0.9), None),
                margin=(10, 8),
            )
            .with_duration(duration)
            .with_position(("center", target_h * 0.85))
            .with_effects([FadeIn(0.5), FadeOut(0.5)])
        )

        final = CompositeVideoClip([clip, txt])
        out_path = OUTPUT_DIR / f"clip_{i:02d}.mp4"
        final.write_videofile(str(out_path), fps=24, codec="libx264", audio=False)
        clips.append(out_path)
        print(f"[✓] Saved {out_path}")

    # merge all silent clips
    video_parts = [VideoFileClip(str(p)) for p in clips]
    final = concatenate_videoclips(video_parts)
    final.write_videofile(out_video, fps=24, codec="libx264", audio=False)
    print(f"[✓] Silent cinematic reel ready → {out_video}")


# if __name__ == "__main__":
#     build_ motion_clips_offline("output/story.json")
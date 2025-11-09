from services import gemini_storybuilder, gemini_vision, veo_video
import os
if __name__ == "__main__":

    # output_dir = "output"
    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)

    # print("Step 1: Analyzing images...")
    # final_output = gemini_vision.get_gemini_vision_analysis("images")

    # if not final_output:
    #     print("Error: Failed to analyze images.")
    #     exit(1)
    
    # print("Step 2: Building story...")
    # story = gemini_storybuilder.make_story(final_output)
    # if not story:
    #     print("Error: Failed to build story.")
    #     exit(1)
    # print("Done!")
    veo_video.build_motion_clips_offline("output/story.json")
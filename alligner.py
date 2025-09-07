import stable_whisper
import json
import os
import sys

def align_audio_to_transcript(audio_path, metadata_json_path, output_dir="output"):
    """
    Performs forced alignment on an audio file using its transcript from a metadata JSON.
    Uses the stable-ts library for robust word-level timestamping.

    Args:
        audio_path (str): The file path to the input audio (e.g., MP3).
        metadata_json_path (str): The file path to the input JSON containing the transcript.
        output_dir (str): The directory where the output JSON will be saved.
    """
    print(f"\nProcessing audio file: {audio_path}")
    print(f"Using metadata from: {metadata_json_path}")

    # --- 1. Validate Input Paths ---
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at '{audio_path}'")
        sys.exit(1)
    if not os.path.exists(metadata_json_path):
        print(f"Error: Metadata JSON file not found at '{metadata_json_path}'")
        sys.exit(1)

    # --- 2. Load Transcript from JSON ---
    try:
        with open(metadata_json_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        transcript_text = metadata.get("text")
        if not transcript_text:
            metadata['word_segments'] = []
            os.makedirs(output_dir, exist_ok=True)
            base_filename = os.path.splitext(os.path.basename(metadata_json_path))[0]
            output_json_path = os.path.join(output_dir, f"{base_filename}_aligned.json")
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=4, ensure_ascii=False)
            print(f"Saved empty alignment to: {output_json_path}")
            return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {metadata_json_path}")
        return

    # --- 3. Load Model and Perform Alignment ---
    try:
        # 'base.en' offers a good balance of accuracy and speed.
        # For faster processing, use 'tiny.en'. For highest accuracy, use 'small.en' or 'medium.en'.
        print("Loading alignment model (this may download the model on the first run)...")
        model = stable_whisper.load_model('medium')
        
        print("Performing alignment... This may take some time depending on the audio length.")
        # The align() method finds the timestamps for each word in the transcript.
        result = model.align(audio_path, transcript_text, language=metadata.get("language", "en"))

    except Exception as e:
        print(f"An error occurred during model loading or alignment: {e}")
        print("Please ensure 'stable-ts' and 'ffmpeg' are installed correctly.")
        return

    # --- 4. Format and Augment Metadata ---
    result_dict = result.to_dict()
    word_segments = []
    # The result contains segments (sentences/phrases) which in turn contain words.
    # We iterate through them to create a flat list of words with their timestamps.
    for segment in result_dict.get('segments', []):
        for word_info in segment.get('words', []):
            word_segments.append({
                'word': word_info['word'],
                'start': word_info['start'],
                'end': word_info['end']
            })

    # Add the new 'word_segments' list to the original metadata dictionary
    metadata['word_segments'] = word_segments
    print(f"Alignment successful. Found {len(word_segments)} word segments.")

    # --- 5. Save the Output ---
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a new filename for the output
    base_filename = os.path.splitext(os.path.basename(metadata_json_path))[0]
    output_json_path = os.path.join(output_dir, f"{base_filename}_aligned.json")
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)
        
    print(f"Successfully saved aligned data to: {output_json_path}")
    
    # --- 6. Display a Sample of the Output ---
    print("\n--- Sample of Aligned Words ---")
    for segment in word_segments[:15]: # Print the first 15 words
        print(f"Word: \"{segment['word'].strip()}\", Start: {segment['start']:.2f}s, End: {segment['end']:.2f}s")
    print("-----------------------------\n")


if __name__ == '__main__':
    # --- IMPORTANT ---
    # Replace these placeholder paths with the actual paths to your files.
    
    # Example for a file in a folder named 'my_emilia_data'
    # audio_file = 'my_emilia_data/EN_B00000_S00040_W000012.mp3'
    # json_file = 'my_emilia_data/EN_B00000_S00040_W000012.json'

    audio_file = "laughs.mp3"
    json_file = "aud.json"
    
    # Call the function with your file paths
    align_audio_to_transcript(
        audio_path=audio_file,
        metadata_json_path=json_file
    )
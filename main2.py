import os
import tempfile
import re # Import the regex module for sentence splitting
from moviepy import VideoFileClip
from faster_whisper import WhisperModel 
from transformers import pipeline # Import the Hugging Face pipeline for local translation
# import time

# --- Configuration for Local Transcription ---
MODEL_SIZE = "large-v3" 
DEVICE = "cuda" 
COMPUTE_TYPE = "float16" 

# Set the source and target languages
SOURCE_LANGUAGE_CODE = "nl" # Dutch
TARGET_LANGUAGE_CODE = "en"  # English

# --- Configuration for Local Translation ---
# Using the highly efficient MarianMT model for NL->EN translation.
# This model is small and fast, designed specifically for this language pair.
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-nl-en"


#Load the model now, better to fail early
translation_pipeline = pipeline(
        "translation", 
        model=TRANSLATION_MODEL, 
        device=0 if DEVICE == "cuda" else -1
    )
# --- Configuration for Output File ---
OUTPUT_TRANSCRIPT_FILE = "transcript_output_translated.srt"

def format_time(seconds: float) -> str:
    """Converts a float time in seconds to HH:MM:SS.mmm format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds_int = int(seconds % 60)
    milliseconds = int(max(0, (seconds - int(seconds))) * 1000)
    return f"{hours:02}:{minutes:02}:{seconds_int:02}.{milliseconds:03}"

def translate_sentences_local(dutch_sentences: list[str]) -> list[str]:
    """
    Translates a list of Dutch sentences to English using a local Hugging Face model 
    (MarianMT). The model is loaded onto the GPU once and reused.
    
    Args:
        dutch_sentences: A list of sentences transcribed in the source language (Dutch).

    Returns:
        A list of sentences translated into the target language (English).
    """
    
    print(f"\n   -> Preparing to translate {len(dutch_sentences)} sentences using {TRANSLATION_MODEL}...")

    # Load the model only if it hasn't been loaded yet
    if translation_pipeline is None:
        print("   -> Loading local translation model (MarianMT)...")
        try:
        
            print("   -> Translation model loaded successfully.")
        except Exception as e:
            print(f"Error loading translation model: {e}")
            print("Please ensure you have the 'transformers' library installed: pip install transformers[sentencepiece] torch")
            # Fallback to returning the original text on failure
            return dutch_sentences 

    # Perform batch translation
    translated_results = translation_pipeline(dutch_sentences)
    
    # Extract the translated text from the pipeline output
    english_sentences = [result['translation_text'] for result in translated_results]

    print("   -> Translation complete.")
    return english_sentences

def transcribe_video(video_path: str) -> str:
    """
    Transcribes and translates the speech from a local video file.
    Segments the output by complete sentences with accurate word-level timestamps.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'")
        return ""

    print(f"Starting transcription for: {video_path}")

    temp_audio_file = ""
    # try:
    # 1. & 2. Extract audio and save to a temporary file
    print("1. Extracting audio from video...")
    
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        temp_audio_file = "temp.mp3"

    video_clip = VideoFileClip(video_path)
    audio_clip = video_clip.audio
    audio_clip.write_audiofile(temp_audio_file,  logger=None)

    print(f"   -> Audio extracted and saved temporarily to {temp_audio_file}")

    # 3. Load the local Whisper model 
    print(f"2. Loading local Whisper model '{MODEL_SIZE}' on {DEVICE}...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

    # 4. Transcribe the audio file 
    print("3. Transcribing audio and processing word-level segments...")

    segments, info = model.transcribe(
        temp_audio_file, 
        beam_size=5,
        language=SOURCE_LANGUAGE_CODE,
        word_timestamps=True # Crucially, enable word timestamps
    )

    # 5. Format segments into a list of Dutch sentences with timestamps
    dutch_sentence_data = []
    current_sentence_text = ""
    current_sentence_start_time = 0.0
    
    sentence_end_punctuation = re.compile(r'[\.\?\!\;]')
    last_word_end_time = 0.0

    for segment in segments:
        if not segment.words:
            current_sentence_text += segment.text.strip() + " "
            continue
        
        # Update last known end time for the final sentence fallback
        last_word_end_time = segment.words[-1].end 

        if not current_sentence_text.strip():
            current_sentence_start_time = segment.words[0].start

        for word_index, word in enumerate(segment.words):
            current_sentence_text += word.word

            if sentence_end_punctuation.search(word.word):
                # Found the end of a sentence.
                final_sentence = current_sentence_text.strip()
                sentence_end_time = word.end

                dutch_sentence_data.append({
                    'start': current_sentence_start_time,
                    'end': sentence_end_time,
                    'text': final_sentence
                })

                # Reset for the next sentence
                current_sentence_text = ""
                if word_index + 1 < len(segment.words):
                    current_sentence_start_time = segment.words[word_index + 1].start
                else:
                    current_sentence_start_time = 0.0
            else:
                current_sentence_text += " "
        
    # Handle any remaining text (final incomplete sentence)
    if current_sentence_text.strip():
        # Use the start time of the first segment if not set
        if current_sentence_start_time == 0.0 and dutch_sentence_data:
            current_sentence_start_time = dutch_sentence_data[-1]['end']
        elif current_sentence_start_time == 0.0 and segments and segments[0].words:
            current_sentence_start_time = segments[0].words[0].start
                
        dutch_sentence_data.append({
            'start': current_sentence_start_time,
            'end': last_word_end_time,
            'text': current_sentence_text.strip()
        })

    print("4. Segmentation complete.")
    
    # 6. Translate the collected sentences using the local model
    english_sentences = translate_sentences_local([item['text'] for item in dutch_sentence_data])
    
    # 7. Reconstruct the final transcript with English text and original timestamps
    transcript_lines = []
    for i, item in enumerate(dutch_sentence_data):
        start_time_str = format_time(item['start'])
        end_time_str = format_time(item['end'])
        
        # Use the translated text for the final output
        english_text = english_sentences[i] if i < len(english_sentences) else "TRANSLATION ERROR"
        
        transcript_lines.append(f"{start_time_str} --> {end_time_str}\n {english_text}\n")

    full_transcript = "\n".join(transcript_lines)

    return full_transcript

    # except Exception as e:
    #     print(f"\nAn error occurred during processing: {e}")
    #     return f"Transcription and Translation failed due to an error: {e}"

    # finally:
    #     # 8. Clean up the temporary audio file
    #     if temp_audio_file and os.path.exists(temp_audio_file):
    #         os.remove(temp_audio_file)
    #         print(f"5. Cleaned up temporary file: {temp_audio_file}")
            
# --- Main Execution Block ---
if __name__ == "__main__":
    
    input_video_file = "/home/my_pc/Downloads/Lubachs06e35.mp4" 

    transcribed_text = transcribe_video(input_video_file)

    if transcribed_text:
        print("\n" + "="*50)
        print("FINAL TRANSCRIPTION (Translated to English):")
        print("="*50)
        print(transcribed_text)
        print("="*50)

        # Save the translated transcript to a text file
        try:
            with open(OUTPUT_TRANSCRIPT_FILE, "w", encoding="utf-8") as f:
                f.write(transcribed_text)
            print(f"\nSuccessfully saved translated transcript to: {OUTPUT_TRANSCRIPT_FILE}")
        except Exception as e:
            print(f"\nError saving transcript to file: {e}")
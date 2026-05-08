import os
import sys
import json
import faiss
import numpy as np
import boto3
import csv
import time
from datetime import datetime
import asyncio
import sounddevice as sd
import scipy.io.wavfile as wav
import config

def record_audio(filename, duration=5, fs=44100):
    print(f"Recording for {duration} seconds...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    wav.write(filename, fs, recording)
    return filename

async def transcribe_audio(file_path, region):
    from amazon_transcribe.client import TranscribeStreamingClient
    from amazon_transcribe.handlers import TranscriptResultStreamHandler
    from amazon_transcribe.model import TranscriptEvent

    class MyEventHandler(TranscriptResultStreamHandler):
        def __init__(self, transcript_result_stream):
            super().__init__(transcript_result_stream)
            self.text = ""

        async def handle_transcript_event(self, transcript_event: TranscriptEvent):
            results = transcript_event.transcript.results
            for result in results:
                if not result.is_partial:
                    for alt in result.alternatives:
                        self.text += alt.transcript + " "

    client = TranscribeStreamingClient(region=region)
    stream = await client.start_stream_transcription(
        language_code="en-US",
        media_sample_rate_hz=44100,
        media_encoding="pcm"
    )

    handler = MyEventHandler(stream.output_stream)
    
    async def write_chunks():
        with open(file_path, 'rb') as f:
            f.read(44)
            while True:
                chunk = f.read(1024 * 8)
                if not chunk:
                    break
                await stream.input_stream.send_audio_event(audio_chunk=chunk)
        await stream.input_stream.end_stream()

    await asyncio.gather(write_chunks(), handler.handle_events())
    return handler.text.strip()

def search_images():
    if not os.path.exists(config.FAISS_INDEX_PATH) or not os.path.exists(config.IMAGE_MAP_PATH):
        print("\nError: Index not found. Please run Setup (Option 1) first.\n")
        return

    index = faiss.read_index(config.FAISS_INDEX_PATH)
    if index.d != config.EMBEDDING_DIMENSION:
        print("\nError: Your text search index is outdated (dimension mismatch).")
        print("Please run Option 5 (Force Re-Index) to rebuild your index.\n")
        return
        
    with open(config.IMAGE_MAP_PATH, "r") as f:
        image_map = json.load(f)

    print("\nHow would you like to search?")
    print("1. Type text")
    print("2. Use voice")
    print("3. Provide an image")
    print("4. Take a live photo")
    choice = input("Enter choice (1/2/3/4) [default=2]: ").strip()
    
    if choice == '1':
        query_text = input("Enter your search description: ").strip()
        if not query_text:
            print("Search description cannot be empty.")
            return
        search_mode = 'text'
    elif choice in ['3', '4']:
        img_path = None
        query_face_embedding = None
        
        if choice == '3':
            img_path = input("Enter the path to the image: ").strip()
            img_path = img_path.strip("\"'")
            if not os.path.exists(img_path):
                print(f"Error: Could not find image at {img_path}")
                return
        else:
            try:
                import cv2
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    print("Error: Could not open camera.")
                    return
                print("\nOpening camera... Press SPACE to capture, or ESC to cancel.\n")
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    cv2.imshow("Capture Photo", frame)
                    key = cv2.waitKey(1)
                    if key == 32:
                        img_path = "temp_live_photo.jpg"
                        cv2.imwrite(img_path, frame)
                        print("Photo captured!")
                        break
                    elif key == 27:
                        print("Capture cancelled.")
                        break
                cap.release()
                cv2.destroyAllWindows()
                if not img_path or not os.path.exists(img_path):
                    return
            except ImportError:
                print("Error: opencv-python is not installed.")
                return
            
        if not img_path:
            return
            
        print("\nAnalyzing input image for faces using Deep Learning...")
        try:
            from deepface import DeepFace
            import logging
            logging.getLogger("deepface").setLevel(logging.ERROR)
            
            objs = DeepFace.represent(img_path=img_path, model_name=config.FACE_MODEL_NAME, enforce_detection=True)
            if objs and len(objs) > 0:
                query_face_embedding = objs[0]['embedding']
                print("Face detected in query image!")
            else:
                print("No face detected in the provided image.")
                return
        except ValueError:
            print("No face detected in the provided image.")
            return
        except Exception as e:
            print(f"Error during face extraction: {e}")
            return
            
        if choice == '4' and os.path.exists(img_path):
            try:
                os.remove(img_path)
            except Exception:
                pass
                
        query_text = "Face Search (Deep Learning)"
        search_mode = 'face'
        
    else:
        input("\nPress ENTER and speak your description...")
        temp_wav = "temp_query.wav"
        record_audio(temp_wav, duration=5)

        print("Processing speech...")
        try:
            query_text = asyncio.run(transcribe_audio(temp_wav, config.AWS_REGION))
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
        except Exception as e:
            print(f"Error during transcription: {e}")
            return

        if not query_text:
            print("Could not hear anything clearly. Please try again.")
            return

        print(f"You said: \"{query_text}\"")
        search_mode = 'text'

    if search_mode == 'text':
        print("Searching your photos (Text/Voice) using Hybrid Model...")
        try:
            from sentence_transformers import SentenceTransformer
            import logging
            logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
            
            text_model = SentenceTransformer(config.TEXT_MODEL_NAME)
            embedding = text_model.encode(query_text)
        except Exception as e:
            print(f"Error generating text embedding: {e}")
            return

        vector = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(vector)
        k = min(6, index.ntotal)
        distances, indices = index.search(vector, k)
        
        if k == 0:
            print("No images in the index. Please run Setup.")
            return
            
    else:
        print("Searching your photos (DeepFace Identity Match)...")
        if not os.path.exists(config.FAISS_FACE_INDEX_PATH) or not os.path.exists(config.FACE_IMAGE_MAP_PATH):
            print("\nError: Face index not found. Please run Setup first.\n")
            return
            
        face_index = faiss.read_index(config.FAISS_FACE_INDEX_PATH)
        if face_index.d != config.FACE_EMBEDDING_DIMENSION:
            print("\nError: Your face search index is outdated (dimension mismatch).")
            print("Please run Option 5 to rebuild your face index.\n")
            return
            
        with open(config.FACE_IMAGE_MAP_PATH, "r") as f:
            face_image_map = json.load(f)
            
        vector = np.array([query_face_embedding], dtype=np.float32)
        faiss.normalize_L2(vector)
        
        k = min(6, face_index.ntotal)
        distances, indices = face_index.search(vector, k)
        
        if k == 0:
            print("No faces in the index. Please run Setup.")
            return
            
        index = face_index
        image_map = face_image_map

    if k == 0:
        print("No images in the index. Please run Setup.")
        return

    scores = []
    if search_mode == 'face':
        for d in distances[0]:
            score = max(0.0, 100.0 - (d * 50))
            scores.append(round(score, 1))
    else:
        for d in distances[0]:
            score = max(0.0, 100.0 - (d * 25))
            scores.append(round(score, 1))

    best_matches = []
    relevant_matches = []

    for i in range(k):
        idx_str = str(indices[0][i])
        if idx_str in image_map:
            match_data = {
                "path": image_map[idx_str],
                "score": scores[i]
            }
            
            if search_mode == 'face':
                if scores[i] < 60.0:
                    continue
                if i < 2:
                    best_matches.append(match_data)
                else:
                    relevant_matches.append(match_data)
            else:
                if scores[i] < 60.0:
                    continue # Skip matches below 60%
                if i < 2:
                    best_matches.append(match_data)
                else:
                    relevant_matches.append(match_data)
                    
    if search_mode == 'face' and not best_matches and not relevant_matches:
        print("\nNo matching faces found in your photos. This appears to be a new person!")
        return
        
    if search_mode == 'text' and not best_matches and not relevant_matches:
        print("\nNo matching images found. All scores were extremely low.")
        return

    if best_matches:
        print("\nBEST MATCHES (>60%):")
        for i, match in enumerate(best_matches):
            filename = os.path.basename(match['path'])
            print(f"{i+1}. {filename:<15} {match['score']}% match")

    if relevant_matches:
        print("\nRELEVANT MATCHES:")
            
        for i, match in enumerate(relevant_matches):
            filename = os.path.basename(match['path'])
            print(f"{i+1}. {filename:<15} {match['score']}% match")

    safe_text = "".join(c for c in query_text if c.isalnum() or c in (' ', '_')).strip().replace(' ', '_')
    if not safe_text:
        safe_text = "query"
    safe_text = safe_text[:30]

    existing_folders = [d for d in os.listdir(config.OUTPUTS_DIR) if d.startswith("search_")]
    next_num = len(existing_folders) + 1
    folder_name = f"search_{next_num:03d}_{safe_text}"
    out_dir = os.path.join(config.OUTPUTS_DIR, folder_name)
    rel_dir = os.path.join(out_dir, "relevant")

    os.makedirs(out_dir, exist_ok=True)
    if relevant_matches:
        os.makedirs(rel_dir, exist_ok=True)

    try:
        with open(config.HISTORY_FILE_PATH, "a", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                query_text,
                folder_name,
                f"Best: {len(best_matches)}",
                f"Relevant: {len(relevant_matches)}"
            ])
    except PermissionError:
        print("Warning: Could not write to search history. Is search_history.csv open in Excel?")

    def safe_copy(src, dst):
        try:
            import shutil
            shutil.copy2(src, dst)
        except Exception as e:
            print(f"Error copying {src}: {e}")

    for i, match in enumerate(best_matches):
        filename = f"match_{i+1}_{match['score']}pct_{os.path.basename(match['path'])}"
        safe_copy(match['path'], os.path.join(out_dir, filename))

    for i, match in enumerate(relevant_matches):
        filename = f"relevant_{i+1}_{match['score']}pct_{os.path.basename(match['path'])}"
        safe_copy(match['path'], os.path.join(rel_dir, filename))

    print(f"\nResults saved to: {out_dir}")

    images_to_show = []
    for m in best_matches[:2]:
        images_to_show.append(m['path'])
    for m in relevant_matches[:2]:
        images_to_show.append(m['path'])
        
    for path in images_to_show:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            try:
                from PIL import Image
                img = Image.open(abs_path)
                img.show()
            except Exception as e:
                print(f"Could not open image via PIL: {e}, trying fallback...")
                if sys.platform == "win32":
                    os.startfile(abs_path)
                elif sys.platform == "darwin":
                    os.system(f"open '{abs_path}'")
                else:
                    os.system(f"xdg-open '{abs_path}'")

def view_history():
    if not os.path.exists(config.HISTORY_FILE_PATH):
        print("\nNo search history found.\n")
        return
        
    print("\n================================================")
    print("Search History")
    print("================================================")
    try:
        with open(config.HISTORY_FILE_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                print(" | ".join(row))
    except Exception as e:
        print(f"Could not read history: {e}")
    print("================================================\n")

def main_menu():
    while True:
        print("\n================================================")
        print("Find what you're looking for")
        print("— Multi-Modal Image Search System —")
        print("================================================")
        print("1. Setup   (Incremental index for new photos)")
        print("2. Search  (text, voice, image, or live photo)")
        print("3. History (view past searches)")
        print("4. Exit")
        print("5. Force Re-Index All Photos (Fixes 'outdated index' errors)")
        
        choice = input("Enter choice (1/2/3/4/5): ").strip()
        
        if choice == '1':
            import setup
            setup.main()
        elif choice == '2':
            search_images()
        elif choice == '3':
            view_history()
        elif choice == '4':
            print("Exiting...")
            break
        elif choice == '5':
            print("\nDeleting old indexes to force a clean setup...")
            files_to_delete = [
                config.FAISS_INDEX_PATH,
                config.IMAGE_MAP_PATH,
                config.FAISS_FACE_INDEX_PATH,
                config.FACE_IMAGE_MAP_PATH
            ]
            for f in files_to_delete:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                        print(f"Deleted: {os.path.basename(f)}")
                    except Exception as e:
                        print(f"Could not delete {f}: {e}")
            
            print("\nStarting clean Setup...")
            import setup
            setup.main()
        else:
            print("Invalid choice, please select 1, 2, 3, 4, or 5.")

if __name__ == "__main__":
    main_menu()

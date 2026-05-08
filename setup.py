import os
import io
import json
import boto3
import faiss
import numpy as np
from PIL import Image
import config
from sentence_transformers import SentenceTransformer

def compress_image_for_rekognition(image_path, max_size=800):
    """Read an image, resize it if it's too large, and return the compressed bytes."""
    with Image.open(image_path) as img:
        # Convert to RGB if necessary (e.g. RGBA)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Calculate new dimensions keeping aspect ratio
        width, height = img.size
        if width > max_size or height > max_size:
            if width > height:
                new_width = max_size
                new_height = int(max_size * height / width)
            else:
                new_height = max_size
                new_width = int(max_size * width / height)
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
        # Save to memory buffer as JPEG
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()

def get_image_labels_and_text(rekognition_client, image_bytes):
    """Use AWS Rekognition to extract labels and OCR text from the image."""
    try:
        # Get dense labels
        label_response = rekognition_client.detect_labels(
            Image={'Bytes': image_bytes},
            MaxLabels=50,
            MinConfidence=55
        )
        labels = [label['Name'] for label in label_response['Labels']]
    except Exception as e:
        print(f"      Label Error: {e}")
        labels = []
        
    try:
        # Get OCR text
        text_response = rekognition_client.detect_text(
            Image={'Bytes': image_bytes}
        )
        ocr_texts = [text['DetectedText'] for text in text_response['TextDetections'] if text['Type'] == 'LINE']
    except Exception as e:
        print(f"      OCR Error: {e}")
        ocr_texts = []
        
    combined = labels + ocr_texts
    return ", ".join(combined)

def main():
    print("================================================")
    print("Photo Indexing Setup (Hybrid AWS + Local Mode)")
    print("================================================")
    
    # Initialize Local Text Model
    print("Loading Local Text Embedding Model...")
    text_model = SentenceTransformer(config.TEXT_MODEL_NAME)
    
    # Initialize AWS
    print("Connecting to AWS Rekognition...")
    session = boto3.Session(region_name=config.AWS_REGION)
    rekognition_client = session.client('rekognition')
    
    # Prepare or load FAISS text/image index
    dimension = config.EMBEDDING_DIMENSION
    existing_paths = set()
    
    if os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.IMAGE_MAP_PATH):
        print("Loading existing image index to check for new photos...")
        try:
            index = faiss.read_index(config.FAISS_INDEX_PATH)
            if index.d != dimension:
                raise Exception("Dimension mismatch. Old index was likely created by CLIP.")
            with open(config.IMAGE_MAP_PATH, "r") as f:
                image_map = json.load(f)
            existing_paths = set(image_map.values())
        except Exception as e:
            print(f"Error loading existing index (creating a new one instead): {e}")
            index = faiss.IndexFlatL2(dimension)
            image_map = {}
    else:
        index = faiss.IndexFlatL2(dimension)
        image_map = {}
        
    # Prepare or load FAISS face index
    face_dimension = config.FACE_EMBEDDING_DIMENSION
    if os.path.exists(config.FAISS_FACE_INDEX_PATH) and os.path.exists(config.FACE_IMAGE_MAP_PATH):
        print("Loading existing face index...")
        try:
            face_index = faiss.read_index(config.FAISS_FACE_INDEX_PATH)
            with open(config.FACE_IMAGE_MAP_PATH, "r") as f:
                face_image_map = json.load(f)
        except Exception as e:
            print(f"Error loading existing face index, creating a new one: {e}")
            face_index = faiss.IndexFlatL2(face_dimension)
            face_image_map = {}
    else:
        face_index = faiss.IndexFlatL2(face_dimension)
        face_image_map = {}
        
    valid_extensions = {".jpg", ".jpeg", ".png"}
    
    # Scan photos directory
    photos = []
    for root, _, files in os.walk(config.PHOTOS_DIR):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in valid_extensions:
                photos.append(os.path.join(root, file))
                
    if not photos:
        print(f"No photos found in {config.PHOTOS_DIR}. Please add some photos and try again.")
        return

    new_photos = [p for p in photos if p not in existing_paths]
    
    if not new_photos:
        print(f"All {len(photos)} photos are already indexed. No new photos to process.")
        return

    print(f"Found {len(new_photos)} new photos (out of {len(photos)} total). Starting indexing...\n")
    
    start_idx = index.ntotal
    for i, photo_path in enumerate(new_photos):
        filename = os.path.basename(photo_path)
        print(f"[{i+1}/{len(new_photos)}] Processing: {filename}...")
        
        try:
            # 1. AWS Rekognition (Labels + OCR)
            image_bytes = compress_image_for_rekognition(photo_path)
            extracted_text = get_image_labels_and_text(rekognition_client, image_bytes)
            print(f"    Extracted: {extracted_text[:100]}...")
            
            if not extracted_text:
                extracted_text = filename.replace("_", " ").replace("-", " ")
                
            # 2. Local Text Embedding
            embedding = text_model.encode(extracted_text)
            
            # 3. Add to FAISS text index
            vector = np.array([embedding], dtype=np.float32)
            faiss.normalize_L2(vector)
            index.add(vector)
            
            # 4. Add to map
            current_idx = start_idx + i
            image_map[str(current_idx)] = photo_path
            
            # 5. DeepFace extraction
            try:
                from deepface import DeepFace
                import logging
                logging.getLogger("deepface").setLevel(logging.ERROR)
                
                objs = DeepFace.represent(img_path=photo_path, model_name=config.FACE_MODEL_NAME, enforce_detection=True)
                if objs and len(objs) > 0:
                    face_embedding = objs[0]['embedding']
                    face_vector = np.array([face_embedding], dtype=np.float32)
                    faiss.normalize_L2(face_vector)
                    face_index.add(face_vector)
                    
                    face_current_idx = face_index.ntotal - 1
                    face_image_map[str(face_current_idx)] = photo_path
                    print(f"    Face extracted and indexed.")
            except ValueError:
                print(f"    No face detected, skipping face index.")
            except Exception as e:
                print(f"    Face extraction error: {e}")
                
        except Exception as e:
            print(f"    Error processing {filename}: {str(e)}")

    # Save index and map
    faiss.write_index(index, config.FAISS_INDEX_PATH)
    with open(config.IMAGE_MAP_PATH, "w") as f:
        json.dump(image_map, f, indent=4)
        
    faiss.write_index(face_index, config.FAISS_FACE_INDEX_PATH)
    with open(config.FACE_IMAGE_MAP_PATH, "w") as f:
        json.dump(face_image_map, f, indent=4)
        
    print("\n================================================")
    print("Indexing Complete!")
    print(f"Successfully indexed {index.ntotal} photos for text/voice search.")
    print(f"Successfully indexed {face_index.ntotal} faces for deep learning face search.")
    print(f"FAISS indexes saved to: {config.FAISS_INDEX_PATH} and {config.FAISS_FACE_INDEX_PATH}")
    print("================================================\n")

if __name__ == "__main__":
    main()

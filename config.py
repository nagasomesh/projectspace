import os

# AWS Configuration
# Make sure to set these to your actual AWS profile or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in your environment
AWS_REGION = "us-east-1"

# Local Text Embedding Model Configuration
# We use all-MiniLM-L6-v2 which produces 384-dimensional embeddings
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Local Paths
PHOTOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photos")
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FAISS_INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_index.bin")
IMAGE_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_map.json")
FAISS_FACE_INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_face_index.bin")
FACE_IMAGE_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_image_map.json")
HISTORY_FILE_PATH = os.path.join(OUTPUTS_DIR, "search_history.csv")

# DeepFace Configuration
FACE_MODEL_NAME = "Facenet"
FACE_EMBEDDING_DIMENSION = 128

# Create directories if they don't exist
os.makedirs(PHOTOS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

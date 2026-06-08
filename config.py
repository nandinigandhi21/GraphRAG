import os
from pathlib import Path

# --- DIRECTORY PATHS ---
# BASE_DIR is automatically detected as the current folder (amaya_graph_rag)
BASE_DIR = Path(__file__).parent.resolve()
INDICES_DIR = BASE_DIR / "indices"
TEMP_PDF_PATH = BASE_DIR / "temp_indexing.pdf"
OUTPUT_ROOT = BASE_DIR / "output"

# Ensure directories exist
for d in [INDICES_DIR, OUTPUT_ROOT]:
    d.mkdir(parents=True, exist_ok=True)

# --- MODEL PATHS (CHANGE THESE FOR OFFLINE MACHINE) ---
# Provide the full path to your models folder here.
# Example: Path("E:/docling_models/models_cache")
MODELS_CACHE = Path("C:/Users/nandi/.cache/huggingface/hub") 

# Tokenizer path: This will now look inside your MODELS_CACHE
TOKENIZER_PATH = str(MODELS_CACHE / "models--docling-project--CodeFormulaV2" / "snapshots")

# --- OFFLINE ENVIRONMENT SETUP ---
def setup_environment():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Additional logic from your main config can go here

setup_environment()

# --- MODEL CONFIGURATION ---
OLLAMA_BASE_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:3b"

# --- REQUEST TIMEOUTS (Seconds) ---
TIMEOUT_SUMMARIZATION = 90
TIMEOUT_NAVIGATION = 90
TIMEOUT_GENERATION = 120

# --- EXTRACTION SETTINGS (Matched to your Engine) ---
USE_OCR = True
USE_FORMULA = False
TABLE_MODE = "accurate" 
# BATCH_SIZE removed for single-pass ingestion

# --- LARGE DOCUMENT SAFETY ---
MAX_NODE_CONTENT_CHARS = 12000 
MAX_SUMMARY_INPUT_CHARS = 4000 

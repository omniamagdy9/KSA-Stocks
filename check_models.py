import joblib
import glob
import os

MODEL_DIR = "models"

model_files = glob.glob(
    os.path.join(MODEL_DIR, "**", "*.joblib"),
    recursive=True
)

print(f"Found {len(model_files)} model files\n")

for path in model_files:
    print("=" * 60)
    print("Testing:", path)

    try:
        model = joblib.load(path)
        print("✅ Loaded successfully:", type(model))

    except Exception as e:
        print("❌ Failed to load")
        print("Error:", repr(e))
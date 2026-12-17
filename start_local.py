"""
Local development startup script.
Starts the FastAPI backend and prints Streamlit run command.
Run:  python start_local.py
"""
import os
import sys
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))


def check_model():
    model_path = os.path.join(ROOT, "models", "best_model.pkl")
    if not os.path.exists(model_path):
        print("Model not found — running training pipeline first...")
        subprocess.run([sys.executable, os.path.join(ROOT, "src", "preprocessing.py")], check=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "src", "train.py")], check=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "src", "evaluate_extended.py")], check=True)
    else:
        print("Model found:", model_path)


def start_backend():
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app",
         "--host", "0.0.0.0", "--port", "8000", "--log-level", "warning"],
        cwd=ROOT,
        env=env,
    )
    # Wait for server to come up
    for i in range(20):
        time.sleep(1)
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=2)
            print("Backend running at http://localhost:8000")
            print("  Swagger docs: http://localhost:8000/docs")
            return proc
        except Exception:
            pass
    raise RuntimeError("Backend failed to start after 20 seconds")


if __name__ == "__main__":
    print("=" * 60)
    print("Headphone Price Predictor — Local Startup")
    print("=" * 60)

    check_model()
    proc = start_backend()

    print()
    print("Start the Streamlit frontend in a second terminal:")
    print("  streamlit run app/dashboard.py")
    print()
    print("Press Ctrl+C to stop the backend.")
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("Backend stopped.")

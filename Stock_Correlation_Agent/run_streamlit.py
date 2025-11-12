import sys
import subprocess
import argparse

def is_streamlit_installed():
    try:
        import streamlit  # noqa: F401
        return True
    except ImportError:
        return False

parser = argparse.ArgumentParser(
    description="Run a Streamlit app. Example: /usr/bin/python3 run_streamlit.py [app.py]"
)
parser.add_argument(
    "filename",
    nargs="?",
    default="app.py",
    help="Streamlit app filename (default: app.py)"
)
args = parser.parse_args()

if not is_streamlit_installed():
    print("Streamlit is not installed in this Python environment.")
    print("Install it with:")
    print(f"  {sys.executable} -m pip install streamlit")
    sys.exit(1)

# If we reach here, Streamlit is available → run it
try:
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", args.filename],
        check=True
    )
except subprocess.CalledProcessError as e:
    print(f"Error running Streamlit app '{args.filename}': {e}")
    sys.exit(e.returncode)

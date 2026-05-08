import os
import subprocess
import shutil

def build():
    print("================================================")
    print("Building Standalone Application")
    print("================================================")

    # Clean previous builds
    for d in ["build", "dist"]:
        if os.path.exists(d):
            shutil.rmtree(d)

    # We only need to build search.py because setup.py is imported in search.py
    # and PyInstaller will trace and include it.
    print("Running PyInstaller...")
    subprocess.run([
        "pyinstaller",
        "--name=SearchImageApp",
        "--onefile",
        "--console",
        # Optionally add data files if needed, e.g., config.py
        # but pyinstaller usually picks up simple imports.
        # However, for boto3/faiss some hidden imports might be needed.
        "--hidden-import=boto3",
        "--hidden-import=faiss",
        "--hidden-import=sounddevice",
        "--hidden-import=scipy",
        "--hidden-import=amazon_transcribe",
        "search.py"
    ], check=True)

    print("\n================================================")
    print("Build Complete!")
    print("Your executable is located in the 'dist' folder.")
    print("You can copy the 'dist/SearchImageApp.exe' to another computer.")
    print("Make sure the other computer has the 'photos' folder and 'config.py' if it relies on local file references.")
    print("================================================\n")

if __name__ == "__main__":
    build()

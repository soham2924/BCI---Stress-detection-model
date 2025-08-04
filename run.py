import os

print("🔄 Running stress classifier...")
os.system("python ml_model.py") 
os.system("python deep_model.py") # or "deep_model.py" if using DL

print("🌿 Launching Virtual Assistant...")
os.system("python virtual_assistant.py")

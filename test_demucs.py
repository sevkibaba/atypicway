import demucs.pretrained
import os

os.environ["TORCH_HOME"] = "models"
m = demucs.pretrained.get_model("htdemucs_6s")
print("Model loaded")

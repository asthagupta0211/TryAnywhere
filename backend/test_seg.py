import rembg
from PIL import Image
import io

print("rembg version:", rembg.__version__)
try:
    session = rembg.new_session("u2net_cloth_seg")
    print("u2net_cloth_seg session created successfully!")
except Exception as e:
    print("Error creating cloth session:", e)
    session = rembg.new_session("u2net")
    print("Fallback u2net session created successfully!")

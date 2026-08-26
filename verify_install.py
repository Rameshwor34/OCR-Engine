import paddle
import cv2
import fitz
import numpy as np

from PIL import Image
from paddleocr import PaddleOCR
from docx import Document
from pptx import Presentation
from pdf2image import convert_from_path

print("=" * 50)

print("Paddle:", paddle.__version__)
print("CUDA:", paddle.is_compiled_with_cuda())
print("Device:", paddle.get_device())

print("=" * 50)

print("OpenCV OK")
print("PyMuPDF OK")
print("NumPy OK")
print("Pillow OK")
print("PaddleOCR OK")
print("DOCX OK")
print("PPTX OK")
print("pdf2image OK")

print("=" * 50)
print("Everything installed successfully.")
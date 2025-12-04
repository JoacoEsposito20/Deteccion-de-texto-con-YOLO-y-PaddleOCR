import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from paddleocr import PaddleOCR
from ultralytics import YOLO

import cv2
import numpy as np

# 1. Cargar modelo personalizado
model1 = YOLO("modelos/y1000.pt")
model2 = YOLO("modelos/y4000.pt")

# 2. Hacer inferencia en una imagen
#Imagen 1
results1_yK = model1("Prueba1.png")
results1_y4K = model2("Prueba1.png")
#Imagen 1
results2_yK = model1("prueba2.jpg")
results2_y4K = model2("prueba2.jpg")

for result in results1_yK:
    result.save(filename="resultado1_yK.jpg") # Guarda la imagen

for result in results1_y4K:
    result.save(filename="resultado2_y4K.jpg") # Guarda la imagen

for result in results2_yK:
    result.save(filename="resultado3_yK.jpg") # Guarda la imagen

for result in results2_y4K:
    result.save(filename="resultado4_y4K.jpg") # Guarda la imagen
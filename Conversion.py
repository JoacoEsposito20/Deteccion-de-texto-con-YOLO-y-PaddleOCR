import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR

# 1. Cargar Modelos
# Tu modelo YOLO entrenado para detectar "Palabras"
yolo_model = YOLO("modelos/y4000.pt") 

# PaddleOCR en inglés (o 'es' para español)
# use_angle_cls=True ayuda si el texto está rotado, pero consume más recursos
ocr_model = PaddleOCR(use_angle_cls=False, lang='es', show_log=False)

def ordenar_cajas(boxes):
    """
    Ordena las cajas de coordenadas para lectura natural (Arriba-Abajo, Izquierda-Derecha).
    El algoritmo simple ordena por Y, y luego por X.
    Para textos complejos (columnas), se requiere un algoritmo más robusto.
    """
    # boxes formato: [x_min, y_min, x_max, y_max]
    # Se permite un margen de error en Y (10 píxeles) para considerar que están en la misma línea
    return sorted(boxes, key=lambda b: (b[1] // 10, b[0]))

def procesar_imagen(ruta_imagen):
    # Cargar imagen
    img = cv2.imread(ruta_imagen)
    if img is None:
        raise ValueError("No se pudo cargar la imagen")

    # 2. Inferencia YOLO
    results = yolo_model(img)
    
    boxes_data = []
    
    # Extraer coordenadas de YOLO
    for result in results:
        for box in result.boxes:
            # Obtener coordenadas xyxy (x_min, y_min, x_max, y_max)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf)
            
            # Guardamos las cajas para ordenarlas después
            boxes_data.append([x1, y1, x2, y2])

    # 3. Ordenar las cajas (Crucial para que el texto tenga sentido)
    boxes_ordenadas = ordenar_cajas(boxes_data)
    
    texto_final = []

    print(f"Detectadas {len(boxes_ordenadas)} palabras. Procesando OCR...")

    # 4. Loop de Recorte y Reconocimiento
    for b in boxes_ordenadas:
        x1, y1, x2, y2 = b
        
        # Validar límites (por si YOLO predice fuera de la imagen)
        h_img, w_img = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        # Hacemos el CROP (Recorte) usando Slicing de Numpy
        # IMPORTANTE: A veces conviene agregar un pequeño padding (margen)
        padding = 2 
        crop = img[max(0, y1-padding):min(h_img, y2+padding), 
                   max(0, x1-padding):min(w_img, x2+padding)]

        try:
            # 5. Inferencia PaddleOCR
            # det=False: No busques texto, yo te doy el texto recortado.
            # cls=False: Si sabes que el texto no está invertido 180°, apágalo para velocidad.
            ocr_result = ocr_model.ocr(crop, det=False, cls=False)
            
            # Paddle devuelve una lista de tuplas, tomamos el texto y confianza
            if ocr_result and ocr_result[0]:
                texto_detectado, confianza_ocr = ocr_result[0][0]
                print(f"Texto: {texto_detectado} | Conf: {confianza_ocr:.2f}")
                texto_final.append(texto_detectado)
                
        except Exception as e:
            print(f"Error en OCR para caja {b}: {e}")

    return " ".join(texto_final)

# Ejecución
if __name__ == "__main__":
    resultado = procesar_imagen("Martinfierro.jpeg")
    print("-" * 30)
    print("RESULTADO FINAL CONCATENADO:")
    print(resultado)
import time
from ultralytics import YOLO
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

model_face = YOLO('models/yolov8n-face.onnx')
fer = HSEmotionRecognizer(model_name='enet_b0_8_best_afew')

def detect_faces(frame):
    try:
        t0 = time.time()
        results = model_face(frame)
        print(f'detect_faces: время выполнения {time.time()-t0:.3f} сек.')
        faces = []
        boxes = []
        for r in results:
            for box in r.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box)
                face_img = frame[y1:y2, x1:x2]
                faces.append(face_img)
                boxes.append((x1, y1, x2, y2))
        return faces, boxes
    except Exception as e:
        print(f'Ошибка в detect_faces: {e}')
        return [], []

def predict_emotion(face_img):
    try:
        t0 = time.time()
        emotion, scores = fer.predict_emotions(face_img)
        print(f'predict_emotion: время выполнения {time.time()-t0:.3f} сек.')
        return emotion, scores
    except Exception as e:
        print(f'Ошибка в predict_emotion: {e}')
        return 'neutral', []

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
from utils import detect_faces, predict_emotion

class VideoTransformer(VideoTransformerBase):
    def transform(self, frame):
        print('Обработка нового кадра!')
        img = frame.to_ndarray(format="bgr24")
        faces, boxes = detect_faces(img)
        for face, (x1, y1, x2, y2) in zip(faces, boxes):
            emotion, scores = predict_emotion(face)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, emotion, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        return img

st.title("Распознавание эмоций в реальном времени")
webrtc_streamer(key="emotion", video_transformer_factory=VideoTransformer, async_processing=True)

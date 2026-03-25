from fastapi import FastAPI,UploadFile,File
import tensorflow as tf
from fastapi.responses import JSONResponse
from PIL import Image
from model import model
import cv2
import numpy as np
import joblib
import os
import io
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title='Brain Tumor')



os.environ['TF_ENABLE_ONEDNN_OPTS']='0'

model.load_weights('backend/BrDX.keras')





label_encoder=joblib.load('backend/le.pkl')







@app.post('/detect')
async def detect_cancer(file:UploadFile=File(...),)->str:
    file_bytes = await file.read()
    image = np.array(Image.open(io.BytesIO(file_bytes)))
    image_resized = cv2.resize(image,(64,64))/255
    predicted = model.predict(np.array([image_resized]))
    predicted_class_index = np.argmax(predicted,axis=1)
    predicted_class = label_encoder.inverse_transform(predicted_class_index)
    predicted_prob = predicted[0][predicted_class_index]
    return JSONResponse({"ErrorCode":0,"Data":{"prediction":predicted_class[0].upper()},"Message":"success"})
        

        
            

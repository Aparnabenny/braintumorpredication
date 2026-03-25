# app/main.py
from fastapi import FastAPI
from sqlmodel import SQLModel
from app.database import engine
from app.auth import router as auth_router

app = FastAPI()

@app.on_event("startup")
def on_startup():
    SQLModel.metadata.create_all(engine)

app.include_router(auth_router)

import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import DB_URI

Base = declarative_base()

def init_db(uri: str = DB_URI):
    engine = create_engine(uri)
    Base.metadata.create_all(engine)
    return engine


def get_session(uri: str = DB_URI):
    engine = create_engine(uri)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()

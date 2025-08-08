# models.py
from sqlalchemy import Column, Integer, Text, String, JSON
from db import Base

class Chunk(Base):
    __tablename__ = "chunks"
    id          = Column(Integer, primary_key=True)
    content     = Column(Text)
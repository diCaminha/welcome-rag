# database.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base, scoped_session

DATABASE_URL = "sqlite:///chunks.db"          # ↙︎  postgres://user:pass@host/db
engine = create_engine(DATABASE_URL, echo=False, future=True)

# Session factory (returns new Session objects)
SessionLocal = sessionmaker(bind=engine,
                            autoflush=False,
                            autocommit=False,
                            future=True)

# Optional: thread-safe global session if you prefer
Session = scoped_session(SessionLocal)

# Base class that all models must inherit
Base = declarative_base()

def init_db() -> None:
    """Create tables once at startup."""
    import chunk_model        # noqa:  F401 (ensures models are imported)
    Base.metadata.create_all(bind=engine)
"""SQLite Database models and CRUD operations for prediction history."""
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from sqlalchemy import Column, Integer, String, Float, Text, DateTime

try:
    from database.connection import Base, engine, SessionLocal
except ModuleNotFoundError:
    from connection import Base, engine, SessionLocal

class PredictionHistory(Base):
    """SQLAlchemy model for storing scan prediction history and AI reports."""
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    prediction = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    llm_report = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        """Convert database model instance to dictionary."""
        return {
            "id": self.id,
            "filename": self.filename,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "llm_report": self.llm_report,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }

def init_db():
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)

def save_prediction_record(
    filename: str,
    prediction: str,
    confidence: float,
    llm_report: Optional[str] = None
) -> Dict[str, Any]:
    """Save a new prediction record to SQLite database."""
    init_db()
    db = SessionLocal()
    try:
        record = PredictionHistory(
            filename=filename,
            prediction=prediction,
            confidence=float(confidence),
            llm_report=llm_report
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.to_dict()
    finally:
        db.close()

def get_all_records(limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch prediction records ordered by created_at descending."""
    init_db()
    db = SessionLocal()
    try:
        records = (
            db.query(PredictionHistory)
            .order_by(PredictionHistory.created_at.desc())
            .limit(limit)
            .all()
        )
        return [r.to_dict() for r in records]
    finally:
        db.close()

def get_record_by_id(record_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a single prediction record by ID."""
    init_db()
    db = SessionLocal()
    try:
        record = db.query(PredictionHistory).filter(PredictionHistory.id == record_id).first()
        return record.to_dict() if record else None
    finally:
        db.close()

# Auto-initialize tables when database/db.py is imported
init_db()

if __name__ == "__main__":
    print("Initializing and testing database/db.py...")
    init_db()
    test_rec = save_prediction_record(
        filename="test_xray.png",
        prediction="Normal",
        confidence=98.5,
        llm_report="Initial test clinical report."
    )
    print("Saved Record:", test_rec)
    all_recs = get_all_records()
    print(f"Total Records in DB: {len(all_recs)}")
    print("SUCCESS: database/db.py initialized and tested cleanly!")

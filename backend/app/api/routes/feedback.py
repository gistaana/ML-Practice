"""Feedback API routes."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Optional

from app.core.database import get_db
from app.models.schemas import FeedbackCreate, FeedbackResponse
from app.services.feedback import FeedbackService

router = APIRouter()
feedback_service = FeedbackService()


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    feedback_data: FeedbackCreate,
    db: Session = Depends(get_db)
):
    """
    Submit feedback on a review finding.
    """
    try:
        feedback = feedback_service.submit_feedback(
            finding_id=feedback_data.finding_id,
            user_verdict=feedback_data.user_verdict,
            user_notes=feedback_data.user_notes,
            db=db
        )
        
        return FeedbackResponse(
            id=feedback.id,
            finding_id=feedback.finding_id,
            user_verdict=feedback.user_verdict,
            user_notes=feedback.user_notes,
            created_at=feedback.created_at
        )
    
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error submitting feedback: {str(e)}")


@router.get("/feedback/stats")
def get_feedback_stats(
    document_id: Optional[int] = None,
    db: Session = Depends(get_db)
):
    """
    Get feedback statistics.
    """
    stats = feedback_service.get_feedback_statistics(db, document_id)
    return stats

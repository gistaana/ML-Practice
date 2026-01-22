"""Feedback service for learning from user corrections."""
from typing import Optional, List, Dict
from sqlalchemy.orm import Session
from app.models.database import Feedback, ReviewFinding, Review, Document
from app.core.redis_client import get_redis
from datetime import datetime, timedelta


class FeedbackService:
    """Manages feedback collection and integration into prompts."""
    
    def __init__(self):
        self.redis = get_redis()
        self.feedback_cache_ttl = 3600  # 1 hour
    
    def submit_feedback(
        self,
        finding_id: int,
        user_verdict: str,
        user_notes: Optional[str],
        db: Session
    ) -> Feedback:
        """
        Submit feedback on a review finding.
        
        Args:
            finding_id: ID of the finding
            user_verdict: "correct", "incorrect", or "needs_review"
            user_notes: Optional notes from user
            db: Database session
        
        Returns:
            Created Feedback object
        """
        # Verify finding exists
        finding = db.query(ReviewFinding).filter(
            ReviewFinding.id == finding_id
        ).first()
        
        if not finding:
            raise ValueError(f"Finding {finding_id} not found")
        
        # Create feedback record
        feedback = Feedback(
            finding_id=finding_id,
            user_verdict=user_verdict,
            user_notes=user_notes
        )
        db.add(feedback)
        db.commit()
        db.refresh(feedback)
        
        # Cache in Redis for quick access
        self._cache_feedback(finding_id, feedback)
        
        return feedback
    
    def _cache_feedback(self, finding_id: int, feedback: Feedback):
        """Cache feedback in Redis."""
        key = f"feedback:finding:{finding_id}"
        data = {
            "verdict": feedback.user_verdict,
            "notes": feedback.user_notes or "",
            "created_at": feedback.created_at.isoformat()
        }
        self.redis.setex(
            key,
            self.feedback_cache_ttl,
            str(data)  # Simple string representation
        )
    
    def get_feedback_for_finding(
        self,
        finding_id: int,
        db: Session
    ) -> Optional[Feedback]:
        """Get most recent feedback for a finding."""
        feedback = db.query(Feedback).filter(
            Feedback.finding_id == finding_id
        ).order_by(Feedback.created_at.desc()).first()
        return feedback
    
    def get_feedback_context_for_document(
        self,
        document_id: int,
        db: Session
    ) -> Optional[str]:
        """
        Get formatted feedback context for a document to include in prompts.
        
        Returns:
            Formatted string with relevant feedback, or None
        """
        # Get all reviews for this document
        reviews = db.query(Review).filter(
            Review.document_id == document_id
        ).all()
        
        if not reviews:
            return None
        
        # Get feedback for findings in these reviews
        review_ids = [r.id for r in reviews]
        findings = db.query(ReviewFinding).filter(
            ReviewFinding.review_id.in_(review_ids)
        ).all()
        
        if not findings:
            return None
        
        # Get feedback for each finding
        feedback_items = []
        for finding in findings:
            feedback = self.get_feedback_for_finding(finding.id, db)
            if feedback:
                feedback_items.append({
                    "finding_id": finding.id,
                    "compliance_status": finding.compliance_status,
                    "user_verdict": feedback.user_verdict,
                    "user_notes": feedback.user_notes,
                    "reasoning": finding.reasoning[:200]  # Truncate for context
                })
        
        if not feedback_items:
            return None
        
        # Format for prompt
        context_parts = [
            "Previous feedback on similar findings:"
        ]
        
        for item in feedback_items[:5]:  # Limit to 5 most recent
            context_parts.append(
                f"- Finding: {item['compliance_status']} | "
                f"User verdict: {item['user_verdict']} | "
                f"Notes: {item['user_notes'] or 'None'}"
            )
        
        return "\n".join(context_parts)
    
    def get_feedback_statistics(
        self,
        db: Session,
        document_id: Optional[int] = None
    ) -> Dict:
        """
        Get feedback statistics.
        
        Returns:
            Dict with feedback counts and accuracy metrics
        """
        query = db.query(Feedback)
        
        if document_id:
            # Filter by document
            reviews = db.query(Review).filter(
                Review.document_id == document_id
            ).all()
            review_ids = [r.id for r in reviews]
            findings = db.query(ReviewFinding).filter(
                ReviewFinding.review_id.in_(review_ids)
            ).all()
            finding_ids = [f.id for f in findings]
            query = query.filter(Feedback.finding_id.in_(finding_ids))
        
        all_feedback = query.all()
        
        if not all_feedback:
            return {
                "total_feedback": 0,
                "correct": 0,
                "incorrect": 0,
                "needs_review": 0,
                "accuracy": None
            }
        
        verdicts = [f.user_verdict for f in all_feedback]
        
        correct_count = verdicts.count("correct")
        incorrect_count = verdicts.count("incorrect")
        needs_review_count = verdicts.count("needs_review")
        
        # Accuracy = correct / (correct + incorrect)
        total_verdicts = correct_count + incorrect_count
        accuracy = correct_count / total_verdicts if total_verdicts > 0 else None
        
        return {
            "total_feedback": len(all_feedback),
            "correct": correct_count,
            "incorrect": incorrect_count,
            "needs_review": needs_review_count,
            "accuracy": accuracy
        }

"""Confidence scoring and uncertainty modeling."""
from typing import Dict, List, Optional
import statistics
from app.config import settings


class ConfidenceScorer:
    """Calculates confidence scores and uncertainty flags."""
    
    def __init__(self):
        self.high_threshold = settings.CONFIDENCE_THRESHOLD_HIGH
        self.medium_threshold = settings.CONFIDENCE_THRESHOLD_MEDIUM
    
    def calculate_confidence(
        self,
        rag_similarities: List[float],
        compliance_status: str,
        reasoning_length: int,
        has_citations: bool,
        multiple_runs: Optional[List[Dict]] = None
    ) -> float:
        """
        Calculate confidence score for a compliance finding.
        
        Args:
            rag_similarities: List of similarity scores from RAG retrieval
            compliance_status: Compliance status from agent
            reasoning_length: Length of reasoning text
            has_citations: Whether regulation sections were cited
            multiple_runs: Optional list of results from multiple agent runs (for consistency check)
        
        Returns:
            Confidence score between 0.0 and 1.0
        """
        confidence_factors = []
        
        # Factor 1: RAG similarity (how relevant are the retrieved regulations?)
        if rag_similarities:
            avg_similarity = statistics.mean(rag_similarities)
            max_similarity = max(rag_similarities)
            # Weighted average favoring max similarity
            rag_score = (avg_similarity * 0.4 + max_similarity * 0.6)
            confidence_factors.append(rag_score)
        else:
            confidence_factors.append(0.3)  # Low confidence if no relevant regulations found
        
        # Factor 2: Reasoning quality
        # Longer, more detailed reasoning suggests higher confidence
        reasoning_score = min(reasoning_length / 200, 1.0)  # Normalize to 0-1
        confidence_factors.append(reasoning_score * 0.3)
        
        # Factor 3: Citations
        citation_score = 1.0 if has_citations else 0.5
        confidence_factors.append(citation_score * 0.2)
        
        # Factor 4: Consistency (if multiple runs available)
        if multiple_runs and len(multiple_runs) > 1:
            statuses = [run.get("compliance_status") for run in multiple_runs]
            consistency = len(set(statuses)) == 1  # All same status
            consistency_score = 1.0 if consistency else 0.5
            confidence_factors.append(consistency_score * 0.1)
        
        # Calculate weighted average
        confidence = sum(confidence_factors)
        
        # Adjust based on compliance status
        # "Uncertain" status should lower confidence
        if compliance_status == "uncertain":
            confidence *= 0.6
        
        return min(max(confidence, 0.0), 1.0)
    
    def should_flag_for_review(
        self,
        confidence: float,
        compliance_status: str,
        risk_level: str
    ) -> bool:
        """
        Determine if a finding should be flagged for human review.
        
        Returns:
            True if should be flagged
        """
        # Always flag uncertain findings
        if compliance_status == "uncertain":
            return True
        
        # Flag low confidence findings
        if confidence < self.medium_threshold:
            return True
        
        # Flag high-risk non-compliant findings regardless of confidence
        if compliance_status == "non_compliant" and risk_level == "high":
            return True
        
        # Flag medium confidence non-compliant findings
        if compliance_status == "non_compliant" and confidence < self.high_threshold:
            return True
        
        return False
    
    def get_confidence_category(self, confidence: float) -> str:
        """Get human-readable confidence category."""
        if confidence >= self.high_threshold:
            return "high"
        elif confidence >= self.medium_threshold:
            return "medium"
        else:
            return "low"
    
    def calculate_overall_confidence(
        self,
        findings: List[Dict]
    ) -> float:
        """
        Calculate overall confidence for a review based on individual findings.
        
        Args:
            findings: List of finding dicts with 'confidence_score' key
        
        Returns:
            Overall confidence score
        """
        if not findings:
            return 0.0
        
        confidences = [f.get("confidence_score", 0.0) for f in findings]
        return statistics.mean(confidences)
    
    def determine_overall_compliance(
        self,
        findings: List[Dict]
    ) -> str:
        """
        Determine overall compliance status from findings.
        
        Returns:
            "compliant", "non_compliant", "partial", or "uncertain"
        """
        if not findings:
            return "uncertain"
        
        statuses = [f.get("compliance_status") for f in findings]
        
        # Count occurrences
        status_counts = {}
        for status in statuses:
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # If all findings are compliant
        if all(s == "compliant" for s in statuses):
            return "compliant"
        
        # If any finding is non_compliant
        if any(s == "non_compliant" for s in statuses):
            # Check if all are non_compliant
            if all(s == "non_compliant" for s in statuses):
                return "non_compliant"
            else:
                return "partial"
        
        # If any uncertain
        if any(s == "uncertain" for s in statuses):
            return "uncertain"
        
        # Mixed compliant and partial
        return "partial"

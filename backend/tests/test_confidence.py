"""Tests for confidence scoring."""
import pytest
from app.services.confidence import ConfidenceScorer


def test_confidence_scorer_initialization():
    """Test confidence scorer can be initialized."""
    scorer = ConfidenceScorer()
    assert scorer is not None
    assert scorer.high_threshold > scorer.medium_threshold


def test_calculate_confidence():
    """Test confidence calculation."""
    scorer = ConfidenceScorer()
    
    confidence = scorer.calculate_confidence(
        rag_similarities=[0.8, 0.9, 0.85],
        compliance_status="compliant",
        reasoning_length=300,
        has_citations=True
    )
    
    assert 0.0 <= confidence <= 1.0


def test_should_flag_for_review():
    """Test human review flagging logic."""
    scorer = ConfidenceScorer()
    
    # Low confidence should be flagged
    assert scorer.should_flag_for_review(0.3, "compliant", "low") == True
    
    # High confidence compliant should not be flagged
    assert scorer.should_flag_for_review(0.9, "compliant", "low") == False
    
    # Uncertain should always be flagged
    assert scorer.should_flag_for_review(0.9, "uncertain", "low") == True
    
    # High-risk non-compliant should be flagged
    assert scorer.should_flag_for_review(0.9, "non_compliant", "high") == True


def test_determine_overall_compliance():
    """Test overall compliance determination."""
    scorer = ConfidenceScorer()
    
    # All compliant
    findings = [
        {"compliance_status": "compliant"},
        {"compliance_status": "compliant"}
    ]
    assert scorer.determine_overall_compliance(findings) == "compliant"
    
    # Mixed
    findings = [
        {"compliance_status": "compliant"},
        {"compliance_status": "non_compliant"}
    ]
    assert scorer.determine_overall_compliance(findings) == "partial"
    
    # All non-compliant
    findings = [
        {"compliance_status": "non_compliant"},
        {"compliance_status": "non_compliant"}
    ]
    assert scorer.determine_overall_compliance(findings) == "non_compliant"

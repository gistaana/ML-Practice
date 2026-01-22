"""Evaluation metrics and benchmarking utilities."""
from typing import List, Dict, Optional
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import statistics


class ComplianceEvaluator:
    """Evaluates compliance review performance."""
    
    def __init__(self):
        pass
    
    def calculate_metrics(
        self,
        predictions: List[str],
        ground_truth: List[str],
        labels: Optional[List[str]] = None
    ) -> Dict:
        """
        Calculate precision, recall, F1, and accuracy.
        
        Args:
            predictions: List of predicted compliance statuses
            ground_truth: List of true compliance statuses
            labels: Optional list of all possible labels
        
        Returns:
            Dict with metrics
        """
        if labels is None:
            labels = ["compliant", "non_compliant", "partial", "uncertain"]
        
        # Filter to only labels that appear in data
        unique_labels = sorted(set(predictions + ground_truth))
        labels = [l for l in labels if l in unique_labels]
        
        precision, recall, f1, support = precision_recall_fscore_support(
            ground_truth,
            predictions,
            labels=labels,
            average=None,
            zero_division=0
        )
        
        # Macro averages
        macro_precision = statistics.mean(precision) if len(precision) > 0 else 0.0
        macro_recall = statistics.mean(recall) if len(recall) > 0 else 0.0
        macro_f1 = statistics.mean(f1) if len(f1) > 0 else 0.0
        
        # Weighted averages
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            ground_truth,
            predictions,
            labels=labels,
            average='weighted',
            zero_division=0
        )
        
        # Overall accuracy
        accuracy = accuracy_score(ground_truth, predictions)
        
        # Per-label metrics
        per_label_metrics = {}
        for i, label in enumerate(labels):
            per_label_metrics[label] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
        
        return {
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_precision),
            "weighted_recall": float(weighted_recall),
            "weighted_f1": float(weighted_f1),
            "per_label": per_label_metrics
        }
    
    def detect_hallucinations(
        self,
        findings: List[Dict],
        ground_truth_citations: List[List[str]]
    ) -> Dict:
        """
        Detect potential hallucinations (citations that don't exist).
        
        Args:
            findings: List of finding dicts with 'relevant_sections' key
            ground_truth_citations: List of lists of valid citation strings
        
        Returns:
            Dict with hallucination metrics
        """
        total_citations = 0
        valid_citations = 0
        invalid_citations = 0
        
        for finding, valid_cites in zip(findings, ground_truth_citations):
            cited_sections = finding.get("relevant_sections", [])
            total_citations += len(cited_sections)
            
            for citation in cited_sections:
                # Simple check: see if citation contains any valid citation text
                # This is a simplified check - in production, would use more sophisticated matching
                is_valid = any(
                    valid_cite.lower() in citation.lower() or citation.lower() in valid_cite.lower()
                    for valid_cite in valid_cites
                )
                
                if is_valid:
                    valid_citations += 1
                else:
                    invalid_citations += 1
        
        hallucination_rate = invalid_citations / total_citations if total_citations > 0 else 0.0
        
        return {
            "total_citations": total_citations,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "hallucination_rate": float(hallucination_rate)
        }
    
    def evaluate_confidence_calibration(
        self,
        predictions: List[str],
        ground_truth: List[str],
        confidence_scores: List[float]
    ) -> Dict:
        """
        Evaluate how well confidence scores correlate with correctness.
        
        Returns:
            Dict with calibration metrics
        """
        if len(predictions) != len(ground_truth) or len(predictions) != len(confidence_scores):
            raise ValueError("All lists must have the same length")
        
        # Calculate correctness
        correct = [pred == truth for pred, truth in zip(predictions, ground_truth)]
        
        # Group by confidence bins
        bins = [0.0, 0.5, 0.7, 0.9, 1.0]
        bin_stats = {}
        
        for i in range(len(bins) - 1):
            bin_name = f"{bins[i]:.1f}-{bins[i+1]:.1f}"
            bin_indices = [
                j for j, conf in enumerate(confidence_scores)
                if bins[i] <= conf < bins[i+1]
            ]
            
            if bin_indices:
                bin_correct = [correct[j] for j in bin_indices]
                bin_confidences = [confidence_scores[j] for j in bin_indices]
                
                bin_stats[bin_name] = {
                    "count": len(bin_indices),
                    "avg_confidence": statistics.mean(bin_confidences),
                    "accuracy": statistics.mean(bin_correct),
                    "calibration_error": abs(
                        statistics.mean(bin_confidences) - statistics.mean(bin_correct)
                    )
                }
        
        # Overall calibration error
        overall_calibration_error = abs(
            statistics.mean(confidence_scores) - statistics.mean(correct)
        )
        
        return {
            "overall_calibration_error": float(overall_calibration_error),
            "bin_stats": bin_stats
        }
    
    def evaluate_review(
        self,
        review_findings: List[Dict],
        ground_truth: List[Dict]
    ) -> Dict:
        """
        Comprehensive evaluation of a review.
        
        Args:
            review_findings: List of finding dicts from review
            ground_truth: List of ground truth dicts with 'compliance_status' and 'relevant_sections'
        
        Returns:
            Comprehensive evaluation metrics
        """
        predictions = [f.get("compliance_status") for f in review_findings]
        true_labels = [gt.get("compliance_status") for gt in ground_truth]
        
        # Basic classification metrics
        classification_metrics = self.calculate_metrics(predictions, true_labels)
        
        # Confidence calibration
        confidence_scores = [f.get("confidence_score", 0.0) for f in review_findings]
        calibration_metrics = self.evaluate_confidence_calibration(
            predictions, true_labels, confidence_scores
        )
        
        # Hallucination detection
        ground_truth_citations = [gt.get("relevant_sections", []) for gt in ground_truth]
        hallucination_metrics = self.detect_hallucinations(
            review_findings, ground_truth_citations
        )
        
        return {
            "classification": classification_metrics,
            "calibration": calibration_metrics,
            "hallucination": hallucination_metrics
        }

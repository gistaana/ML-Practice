"""Script to run evaluation benchmarks."""
import sys
import os
from pathlib import Path
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.utils.evaluation import ComplianceEvaluator
from app.services.agent import LegalReasoningAgent
from app.services.rag_service import RAGService
from app.services.confidence import ConfidenceScorer


def load_benchmark_dataset(dataset_path: str) -> List[Dict]:
    """Load benchmark dataset from JSON file."""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_sample_benchmark():
    """Create a sample benchmark dataset."""
    benchmark_dir = Path(__file__).parent.parent / "data" / "benchmarks"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_path = benchmark_dir / "sample_benchmark.json"
    
    # Sample benchmark cases
    benchmark_data = [
        {
            "id": 1,
            "document_chunk": "The company disclosed all material financial information in its quarterly report, including revenue, expenses, and forward-looking statements with appropriate disclaimers.",
            "regulation_domain": "SEC",
            "ground_truth": {
                "compliance_status": "compliant",
                "relevant_sections": ["SEC Rule 10b-5", "Material Information Disclosure"],
                "reasoning": "Proper disclosure of material information"
            }
        },
        {
            "id": 2,
            "document_chunk": "Our CEO sold 10,000 shares of company stock last week. The transaction was not disclosed to the public.",
            "regulation_domain": "SEC",
            "ground_truth": {
                "compliance_status": "non_compliant",
                "relevant_sections": ["SEC Rule 10b-5", "Insider Trading Prohibitions"],
                "reasoning": "Insider trading without proper disclosure"
            }
        },
        {
            "id": 3,
            "document_chunk": "We process user data based on explicit consent obtained through a clear opt-in checkbox. Users can withdraw consent at any time.",
            "regulation_domain": "GDPR",
            "ground_truth": {
                "compliance_status": "compliant",
                "relevant_sections": ["GDPR Article 6", "Consent Requirements"],
                "reasoning": "Proper consent mechanism in place"
            }
        },
        {
            "id": 4,
            "document_chunk": "We collect email addresses from website visitors and use them for marketing without obtaining consent or providing an opt-out mechanism.",
            "regulation_domain": "GDPR",
            "ground_truth": {
                "compliance_status": "non_compliant",
                "relevant_sections": ["GDPR Article 6", "Consent Requirements"],
                "reasoning": "Processing without consent and no opt-out"
            }
        },
        {
            "id": 5,
            "document_chunk": "The contract includes a clause that may limit liability, but the full implications are unclear without additional context about the specific circumstances.",
            "regulation_domain": "SEC",
            "ground_truth": {
                "compliance_status": "uncertain",
                "relevant_sections": [],
                "reasoning": "Insufficient information to determine compliance"
            }
        }
    ]
    
    with open(dataset_path, 'w', encoding='utf-8') as f:
        json.dump(benchmark_data, f, indent=2)
    
    print(f"Created sample benchmark dataset: {dataset_path}")
    return dataset_path


def run_evaluation():
    """Run evaluation on benchmark dataset."""
    print("Running compliance review evaluation...")
    
    # Create sample benchmark if it doesn't exist
    benchmark_dir = Path(__file__).parent.parent / "data" / "benchmarks"
    dataset_path = benchmark_dir / "sample_benchmark.json"
    
    if not dataset_path.exists():
        print("Creating sample benchmark dataset...")
        dataset_path = create_sample_benchmark()
    
    # Load dataset
    print(f"Loading benchmark dataset from {dataset_path}...")
    dataset = load_benchmark_dataset(str(dataset_path))
    print(f"Loaded {len(dataset)} test cases\n")
    
    # Initialize services
    agent = LegalReasoningAgent()
    rag_service = RAGService()
    confidence_scorer = ConfidenceScorer()
    evaluator = ComplianceEvaluator()
    
    # Run predictions
    print("Running predictions...")
    predictions = []
    ground_truth = []
    
    for i, case in enumerate(dataset, 1):
        print(f"Processing case {i}/{len(dataset)}: {case['id']}")
        
        # Get RAG results for confidence calculation
        rag_results = rag_service.retrieve_relevant_regulations(
            case["document_chunk"],
            case["regulation_domain"]
        )
        rag_similarities = [r['similarity'] for r in rag_results]
        
        # Run agent
        analysis = agent.analyze_compliance(
            case["document_chunk"],
            case["regulation_domain"]
        )
        
        # Calculate confidence
        confidence = confidence_scorer.calculate_confidence(
            rag_similarities=rag_similarities,
            compliance_status=analysis["compliance_status"],
            reasoning_length=len(analysis["reasoning"]),
            has_citations=len(analysis["relevant_sections"]) > 0
        )
        
        # Store prediction
        predictions.append({
            "compliance_status": analysis["compliance_status"],
            "confidence_score": confidence,
            "reasoning": analysis["reasoning"],
            "relevant_sections": analysis["relevant_sections"],
            "risk_level": analysis["risk_level"]
        })
        
        # Store ground truth
        ground_truth.append(case["ground_truth"])
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50 + "\n")
    
    # Calculate metrics
    pred_statuses = [p["compliance_status"] for p in predictions]
    true_statuses = [gt["compliance_status"] for gt in ground_truth]
    
    metrics = evaluator.calculate_metrics(pred_statuses, true_statuses)
    
    print("Classification Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  Macro F1: {metrics['macro_f1']:.3f}")
    print(f"  Weighted F1: {metrics['weighted_f1']:.3f}")
    print("\nPer-Label Metrics:")
    for label, label_metrics in metrics['per_label'].items():
        print(f"  {label}:")
        print(f"    Precision: {label_metrics['precision']:.3f}")
        print(f"    Recall: {label_metrics['recall']:.3f}")
        print(f"    F1: {label_metrics['f1']:.3f}")
        print(f"    Support: {label_metrics['support']}")
    
    # Confidence calibration
    confidence_scores = [p["confidence_score"] for p in predictions]
    calibration = evaluator.evaluate_confidence_calibration(
        pred_statuses, true_statuses, confidence_scores
    )
    
    print(f"\nConfidence Calibration:")
    print(f"  Overall Calibration Error: {calibration['overall_calibration_error']:.3f}")
    print("  By Confidence Bin:")
    for bin_name, bin_stats in calibration['bin_stats'].items():
        print(f"    {bin_name}:")
        print(f"      Count: {bin_stats['count']}")
        print(f"      Avg Confidence: {bin_stats['avg_confidence']:.3f}")
        print(f"      Accuracy: {bin_stats['accuracy']:.3f}")
        print(f"      Calibration Error: {bin_stats['calibration_error']:.3f}")
    
    # Hallucination detection
    ground_truth_citations = [gt.get("relevant_sections", []) for gt in ground_truth]
    hallucination = evaluator.detect_hallucinations(predictions, ground_truth_citations)
    
    print(f"\nHallucination Detection:")
    print(f"  Total Citations: {hallucination['total_citations']}")
    print(f"  Valid Citations: {hallucination['valid_citations']}")
    print(f"  Invalid Citations: {hallucination['invalid_citations']}")
    print(f"  Hallucination Rate: {hallucination['hallucination_rate']:.3f}")
    
    print("\n" + "="*50)
    print("Evaluation complete!")
    print("="*50)


if __name__ == "__main__":
    run_evaluation()

"""Script to load regulations into the vector store."""
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy.orm import Session
from app.core.database import SessionLocal, engine, Base
from app.models.database import Regulation, RegulationChunk
from app.services.vector_store import VectorStore
from app.config import settings
import json


def load_regulation_from_file(
    file_path: str,
    regulation_name: str,
    domain: str,
    description: str = None,
    source_url: str = None
):
    """Load a regulation from a text file."""
    db: Session = SessionLocal()
    vector_store = VectorStore()
    
    try:
        # Check if regulation already exists
        existing = db.query(Regulation).filter(
            Regulation.name == regulation_name,
            Regulation.domain == domain
        ).first()
        
        if existing:
            print(f"Regulation {regulation_name} already exists. Deleting old version...")
            # Delete old chunks
            vector_store.delete_by_regulation(existing.id)
            db.query(RegulationChunk).filter(
                RegulationChunk.regulation_id == existing.id
            ).delete()
            regulation = existing
        else:
            # Create new regulation
            regulation = Regulation(
                name=regulation_name,
                domain=domain,
                description=description,
                source_url=source_url
            )
            db.add(regulation)
            db.flush()
        
        # Read and chunk the regulation text
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Simple chunking by paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        texts = []
        metadatas = []
        ids = []
        db_chunks = []
        
        for idx, para in enumerate(paragraphs):
            if len(para) < 50:  # Skip very short paragraphs
                continue
            
            chunk_id = f"reg_{regulation.id}_chunk_{idx}"
            
            texts.append(para)
            metadatas.append({
                "regulation_id": regulation.id,
                "regulation_name": regulation_name,
                "domain": domain,
                "chunk_index": idx,
                "section": f"Section {idx + 1}"
            })
            ids.append(chunk_id)
            
            # Create database record
            db_chunk = RegulationChunk(
                regulation_id=regulation.id,
                chunk_text=para,
                chunk_index=idx,
                section=f"Section {idx + 1}",
                embedding_id=chunk_id
            )
            db_chunks.append(db_chunk)
        
        # Add to vector store
        if texts:
            vector_store.add_documents(texts, metadatas, ids)
            
            # Save to database
            for db_chunk in db_chunks:
                db.add(db_chunk)
            
            db.commit()
            print(f"Loaded {len(texts)} chunks for {regulation_name}")
        else:
            print(f"No valid chunks found in {file_path}")
            db.rollback()
    
    except Exception as e:
        db.rollback()
        print(f"Error loading regulation: {e}")
        raise
    finally:
        db.close()


def create_sample_regulations():
    """Create sample regulation files if they don't exist."""
    regulations_dir = Path(__file__).parent.parent / "data" / "regulations"
    regulations_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample SEC Rule 10b-5 text
    sec_10b5_path = regulations_dir / "sec" / "rule_10b5.txt"
    sec_10b5_path.parent.mkdir(exist_ok=True)
    
    if not sec_10b5_path.exists():
        sec_10b5_text = """It shall be unlawful for any person, directly or indirectly, by the use of any means or instrumentality of interstate commerce, or of the mails or of any facility of any national securities exchange,

(a) To employ any device, scheme, or artifice to defraud,

(b) To make any untrue statement of a material fact or to omit to state a material fact necessary in order to make the statements made, in the light of the circumstances under which they were made, not misleading, or

(c) To engage in any act, practice, or course of business which operates or would operate as a fraud or deceit upon any person,

in connection with the purchase or sale of any security.

Material Information Disclosure Requirements:

All material information must be disclosed to investors. Material information includes any fact that a reasonable investor would consider important in making an investment decision. This includes but is not limited to:

- Financial performance and projections
- Significant business developments
- Changes in management
- Legal proceedings
- Regulatory actions
- Mergers and acquisitions

Insider Trading Prohibitions:

It is unlawful for any person who has access to material nonpublic information to trade securities based on that information. This applies to:

- Corporate officers and directors
- Employees with access to confidential information
- Consultants and advisors
- Anyone who receives material nonpublic information

Disclosure Timing:

Material information must be disclosed promptly and accurately. Companies must:

- Disclose material information simultaneously to all investors
- Use proper channels for disclosure (SEC filings, press releases)
- Avoid selective disclosure to favored investors
- Correct any false or misleading statements immediately"""
        
        with open(sec_10b5_path, 'w', encoding='utf-8') as f:
            f.write(sec_10b5_text)
        print(f"Created sample regulation file: {sec_10b5_path}")
    
    # Sample GDPR Article 6 text
    gdpr_art6_path = regulations_dir / "gdpr" / "article_6.txt"
    gdpr_art6_path.parent.mkdir(exist_ok=True)
    
    if not gdpr_art6_path.exists():
        gdpr_art6_text = """Article 6 - Lawfulness of processing

1. Processing shall be lawful only if and to the extent that at least one of the following applies:

(a) the data subject has given consent to the processing of his or her personal data for one or more specific purposes;

(b) processing is necessary for the performance of a contract to which the data subject is party or in order to take steps at the request of the data subject prior to entering into a contract;

(c) processing is necessary for compliance with a legal obligation to which the controller is subject;

(d) processing is necessary in order to protect the vital interests of the data subject or of another natural person;

(e) processing is necessary for the performance of a task carried out in the public interest or in the exercise of official authority vested in the controller;

(f) processing is necessary for the purposes of the legitimate interests pursued by the controller or by a third party, except where such interests are overridden by the interests or fundamental rights and freedoms of the data subject which require protection of personal data, in particular where the data subject is a child.

Consent Requirements:

Consent must be freely given, specific, informed and unambiguous. It must be given by a clear affirmative action. Silence, pre-ticked boxes or inactivity do not constitute consent.

Consent can be withdrawn at any time. Withdrawal of consent does not affect the lawfulness of processing based on consent before its withdrawal.

Data Subject Rights:

Data subjects have the right to:

- Access their personal data
- Rectify inaccurate data
- Erase their data (right to be forgotten)
- Restrict processing
- Data portability
- Object to processing

Privacy by Design:

Controllers must implement appropriate technical and organizational measures to ensure and demonstrate that processing is performed in accordance with this Regulation."""
        
        with open(gdpr_art6_path, 'w', encoding='utf-8') as f:
            f.write(gdpr_art6_text)
        print(f"Created sample regulation file: {gdpr_art6_path}")
    
    return sec_10b5_path, gdpr_art6_path


def main():
    """Main function to initialize regulations."""
    print("Initializing regulations database and vector store...")
    
    # Create database tables
    Base.metadata.create_all(bind=engine)
    
    # Create sample regulation files
    sec_path, gdpr_path = create_sample_regulations()
    
    # Load SEC Rule 10b-5
    print("\nLoading SEC Rule 10b-5...")
    load_regulation_from_file(
        str(sec_path),
        "SEC Rule 10b-5",
        "SEC",
        "Prohibition of fraudulent and manipulative acts in connection with securities",
        "https://www.sec.gov/rules/final/34-46421.htm"
    )
    
    # Load GDPR Article 6
    print("\nLoading GDPR Article 6...")
    load_regulation_from_file(
        str(gdpr_path),
        "GDPR Article 6",
        "GDPR",
        "Lawfulness of processing personal data",
        "https://gdpr-info.eu/art-6-gdpr/"
    )
    
    print("\nRegulations loaded successfully!")
    
    # Print stats
    vector_store = VectorStore()
    stats = vector_store.get_collection_stats()
    print(f"\nVector store statistics:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Embedding model: {stats['model']}")
    print(f"  Embedding dimension: {stats['embedding_dim']}")


if __name__ == "__main__":
    main()

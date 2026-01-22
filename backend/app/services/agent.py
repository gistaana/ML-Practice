"""LLM reasoning agent for compliance analysis."""
import json
import re
from typing import Dict, List, Optional, Any
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.llms import HuggingFacePipeline
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
import torch
from pydantic import BaseModel, Field

from app.config import settings
from app.services.rag_service import RAGService


class ComplianceAnalysis(BaseModel):
    """Structured output for compliance analysis."""
    compliance_status: str = Field(
        description="One of: 'compliant', 'non_compliant', 'partial', 'uncertain'"
    )
    reasoning: str = Field(description="Detailed explanation of the compliance assessment")
    relevant_sections: List[str] = Field(
        default_factory=list,
        description="List of regulation sections cited"
    )
    risk_level: str = Field(
        description="Risk level: 'low', 'medium', or 'high'"
    )
    key_issues: List[str] = Field(
        default_factory=list,
        description="List of specific compliance issues identified"
    )


class LegalReasoningAgent:
    """LLM agent for legal compliance reasoning."""
    
    def __init__(self):
        self.rag_service = RAGService()
        self.llm = self._initialize_llm()
        self.parser = PydanticOutputParser(pydantic_object=ComplianceAnalysis)
        
        # Create prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an expert legal compliance analyst. Your task is to analyze document excerpts against regulatory requirements and determine compliance status.

You must provide:
1. A clear compliance status (compliant, non_compliant, partial, or uncertain)
2. Detailed reasoning explaining your assessment
3. Citations to specific regulation sections
4. Risk level assessment
5. Key issues identified

Be precise, cite specific regulation sections, and explain your reasoning clearly. If information is insufficient to make a determination, use status "uncertain" and explain what additional information would be needed.

{format_instructions}

{feedback_context}"""),
            ("human", """Analyze the following document excerpt for compliance with the provided regulations.

REGULATION CONTEXT:
{regulation_context}

DOCUMENT EXCERPT:
{document_chunk}

Provide your compliance analysis:""")
        ])
    
    def _initialize_llm(self):
        """Initialize the LLM based on configuration."""
        if settings.LLM_PROVIDER == "huggingface":
            return self._initialize_huggingface_llm()
        elif settings.LLM_PROVIDER == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not set in environment")
            return ChatOpenAI(
                model_name=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                api_key=settings.OPENAI_API_KEY
            )
        elif settings.LLM_PROVIDER == "anthropic":
            if not settings.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY not set in environment")
            return ChatAnthropic(
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                api_key=settings.ANTHROPIC_API_KEY
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {settings.LLM_PROVIDER}. Use 'huggingface', 'openai', or 'anthropic'")
    
    def _initialize_huggingface_llm(self):
        """Initialize a local Hugging Face model."""
        print(f"Loading Hugging Face model: {settings.LLM_MODEL}")
        print("This may take a few minutes on first run...")
        
        # Determine device
        if settings.LLM_DEVICE == "auto":
            device = 0 if torch.cuda.is_available() else -1
        elif settings.LLM_DEVICE == "cuda":
            device = 0
        else:
            device = -1
        
        # Try to load as a seq2seq model (like T5/FLAN-T5) first
        try:
            tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                settings.LLM_MODEL,
                torch_dtype=torch.float16 if device >= 0 else torch.float32,
                device_map="auto" if device >= 0 else None,
                low_cpu_mem_usage=True
            )
            task = "text2text-generation"
            
            # Create pipeline
            pipe = pipeline(
                task,
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_length=settings.LLM_MAX_LENGTH,
                temperature=settings.LLM_TEMPERATURE if settings.LLM_TEMPERATURE > 0 else None,
                do_sample=settings.LLM_TEMPERATURE > 0,
            )
            
            # Wrap in LangChain
            llm = HuggingFacePipeline(pipeline=pipe)
            print(f"Model loaded successfully on {'GPU' if device >= 0 else 'CPU'}")
            return llm
            
        except Exception as e1:
            # Fallback: try causal model (GPT-style)
            try:
                print(f"Seq2seq model loading failed, trying causal model...")
                tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL)
                model = AutoModelForCausalLM.from_pretrained(
                    settings.LLM_MODEL,
                    torch_dtype=torch.float16 if device >= 0 else torch.float32,
                    device_map="auto" if device >= 0 else None,
                    low_cpu_mem_usage=True
                )
                
                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    max_length=settings.LLM_MAX_LENGTH,
                    temperature=settings.LLM_TEMPERATURE if settings.LLM_TEMPERATURE > 0 else None,
                    do_sample=settings.LLM_TEMPERATURE > 0,
                )
                
                llm = HuggingFacePipeline(pipeline=pipe)
                print(f"Model loaded successfully on {'GPU' if device >= 0 else 'CPU'}")
                return llm
            except Exception as e2:
                raise ValueError(
                    f"Failed to load Hugging Face model '{settings.LLM_MODEL}'. "
                    f"Tried seq2seq (error: {str(e1)}), then causal (error: {str(e2)}). "
                    f"Make sure the model ID is correct and you have enough memory."
                )
    
    def analyze_compliance(
        self,
        document_chunk_text: str,
        regulation_domain: Optional[str] = None,
        regulation_id: Optional[int] = None,
        feedback_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze a document chunk for compliance.
        
        Args:
            document_chunk_text: Text from the document to analyze
            regulation_domain: Domain of regulations to check (e.g., "SEC", "GDPR")
            regulation_id: Specific regulation ID to check
            feedback_context: Optional feedback context to include in prompt
        
        Returns:
            Dict with compliance analysis results
        """
        # Retrieve relevant regulations
        regulation_context = self.rag_service.get_regulation_context(
            document_chunk_text,
            regulation_domain,
            regulation_id
        )
        
        # Prepare feedback context
        feedback_section = ""
        if feedback_context:
            feedback_section = f"\n\nPREVIOUS FEEDBACK TO CONSIDER:\n{feedback_context}"
        
        # Format prompt
        prompt = self.prompt_template.format_messages(
            format_instructions=self.parser.get_format_instructions(),
            feedback_context=feedback_section,
            regulation_context=regulation_context,
            document_chunk=document_chunk_text
        )
        
        # Get LLM response
        try:
            # For Hugging Face models, we need to format the prompt as a single string
            if settings.LLM_PROVIDER == "huggingface":
                # Format as a single prompt string for local models
                prompt_text = self._format_prompt_for_hf(prompt)
                response_obj = self.llm(prompt_text)
                content = response_obj if isinstance(response_obj, str) else response_obj.get("text", str(response_obj))
            else:
                # For API providers, use invoke
                response = self.llm.invoke(prompt)
                content = response.content
            
            # Parse JSON from response
            # Sometimes LLM wraps JSON in markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            # Try to extract JSON if the response isn't pure JSON
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content, re.DOTALL)
            if json_match:
                content = json_match.group(0)
            
            # Parse with Pydantic
            parsed = self.parser.parse(content)
            
            return {
                "compliance_status": parsed.compliance_status,
                "reasoning": parsed.reasoning,
                "relevant_sections": parsed.relevant_sections,
                "risk_level": parsed.risk_level,
                "key_issues": parsed.key_issues,
                "raw_response": content
            }
        
        except Exception as e:
            # Fallback: try to extract basic info from response
            return {
                "compliance_status": "uncertain",
                "reasoning": f"Error parsing LLM response: {str(e)}. Raw response: {response.content if 'response' in locals() else 'No response'}",
                "relevant_sections": [],
                "risk_level": "medium",
                "key_issues": [],
                "raw_response": response.content if 'response' in locals() else str(e)
            }
    
    def _format_prompt_for_hf(self, messages: List[BaseMessage]) -> str:
        """Format LangChain messages as a single string for Hugging Face models."""
        formatted_parts = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted_parts.append(f"System: {msg.content}")
            elif isinstance(msg, HumanMessage):
                formatted_parts.append(f"Human: {msg.content}")
            else:
                formatted_parts.append(str(msg.content))
        
        return "\n\n".join(formatted_parts) + "\n\nAssistant:"
    
    def batch_analyze(
        self,
        document_chunks: List[str],
        regulation_domain: Optional[str] = None,
        regulation_id: Optional[int] = None,
        feedback_context: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Analyze multiple document chunks.
        
        Returns:
            List of analysis results
        """
        results = []
        for chunk_text in document_chunks:
            analysis = self.analyze_compliance(
                chunk_text,
                regulation_domain,
                regulation_id,
                feedback_context
            )
            results.append(analysis)
        
        return results

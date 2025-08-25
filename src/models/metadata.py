"""Metadata models for document chunks and retrieval."""

from datetime import date
from typing import Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field
import uuid


class Metadata(BaseModel):
    """Unified metadata for all document chunks."""
    source_file: str = Field(description="Basename of the source file")
    page_number: Optional[int] = Field(None, description="Page number in the document")
    section_type: Literal["tabular", "textual"] = Field(description="Categorized section type")
    chunk_summary: str = Field(description="1-2 sentence description of the chunk")
    keywords: List[str] = Field(description="List of key terms extracted from the chunk")
    patient_id: str = Field(description="Patient identifier")
    section_name: Optional[
        Literal[
            "Patient Information",
            "Personal Background",
            "Cardiovascular History", 
            "Current Symptoms",
            "Lifestyle and Habits",
            "Psychological and Emotional Well-Being",
            "Drugs and Supplements",
            "Goals and Motivation"
        ]
    ] = Field(None, description="Exact section name for intake forms")
    table_name: Optional[
        Literal[
            "ENDOCRINOLOGY",
            "CLINICAL CHEMISTRY",
            "HEMATOLOGY", 
            "NUTRIENT & VITAMIN",
            "DIABETES MANAGEMENT"
        ]
    ] = Field(None, description="Exact panel name for lab reports")


class RetrievalResult(BaseModel):
    """Result from hybrid retrieval system."""
    chunk_id: str
    content: str
    metadata: Metadata
    score: float
    retrieval_method: Literal["dense", "sparse", "hybrid"]
    rank: int


class QueryAnalysis(BaseModel):
    """Analysis of user query for routing."""
    intent: Literal["lab_value", "summary", "fact_lookup", "normalization", "composite"]
    confidence: float
    patient_id: Optional[str] = None
    date_range: Optional[tuple[date, date]] = None
    section_types: List[str] = []
    entities: List[str] = []
    requires_table_qa: bool = False


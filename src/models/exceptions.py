"""Custom exceptions for the Clinical RAG system."""


class ClinicalRAGError(Exception):
    """Base exception for Clinical RAG system."""
    pass


class ParsingError(ClinicalRAGError):
    """Error during document parsing."""
    pass


class ChunkingError(ClinicalRAGError):
    """Error during document chunking."""
    pass


class IndexingError(ClinicalRAGError):
    """Error during index creation or update."""
    pass


class RetrievalError(ClinicalRAGError):
    """Error during document retrieval."""
    pass


class AgentError(ClinicalRAGError):
    """Error during agent execution."""
    pass


class ConfigurationError(ClinicalRAGError):
    """Error in system configuration."""
    pass


class ValidationError(ClinicalRAGError):
    """Error during data validation."""
    pass


class TableQAError(ClinicalRAGError):
    """Error during table question answering."""
    pass


class RoutingError(ClinicalRAGError):
    """Error during query routing."""
    pass


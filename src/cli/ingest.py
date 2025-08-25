"""CLI for ingesting and indexing medical documents."""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

from ..config.manager import ConfigManager
from ..parsing.pdf_parser import PDFParser
from ..parsing.chunker import DocumentChunker
from ..retrieval.hybrid_retriever import HybridRetriever
from ..models.exceptions import ClinicalRAGError


class DocumentIngester:
    """Handles document ingestion and indexing."""
    
    def __init__(self, config_path: str = "config/default.yaml"):
        """Initialize document ingester.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_manager = ConfigManager(config_path)
        self.setup_components()
    
    def setup_components(self) -> None:
        """Setup ingestion components."""
        try:
            # Get configurations
            retrieval_config = self.config_manager.get_retrieval_config()
            chunking_config = self.config_manager.get_chunking_config()
            paths = self.config_manager.get_paths()
            
            # Setup paths
            storage_path = paths['storage']
            storage_path.mkdir(exist_ok=True)
            
            # Initialize components
            self.pdf_parser = PDFParser(enable_advanced_tables=True)
            self.chunker = DocumentChunker(chunking_config)
            self.retriever = HybridRetriever(retrieval_config, storage_path)
            
        except Exception as e:
            raise ClinicalRAGError(f"Error setting up components: {str(e)}")
    
    def ingest_patient_directory(self, patient_dir: Path) -> None:
        """Ingest all documents for a patient.
        
        Args:
            patient_dir: Path to patient directory
        """
        try:
            print(f"Ingesting documents from: {patient_dir}")
            
            # Find all PDF files
            pdf_files = list(patient_dir.glob("*.pdf"))
            if not pdf_files:
                print(f"No PDF files found in {patient_dir}")
                return
            
            print(f"Found {len(pdf_files)} PDF files")
            
            all_chunks = []
            
            # Process each PDF file
            for pdf_file in pdf_files:
                print(f"\nProcessing: {pdf_file.name}")
                
                # Determine document type
                doc_type = self._determine_document_type(pdf_file)
                print(f"Document type: {doc_type}")
                
                # Parse PDF
                parsed_content = self.pdf_parser.parse_document(pdf_file)
                print(f"Parsed {len(parsed_content['pages'])} pages, {len(parsed_content['tables'])} tables")
                
                # Chunk document
                chunks = self.chunker.chunk_document(parsed_content, doc_type)
                print(f"Created {len(chunks)} chunks")
                
                # Store chunks with content
                for chunk in chunks:
                    chunk['content'] = chunk.get('content', '')
                    chunk['file_path'] = str(pdf_file)
                
                all_chunks.extend(chunks)
            
            # Build retrieval indices
            print(f"\nBuilding indices for {len(all_chunks)} total chunks...")
            self.retriever.build_indices(all_chunks)
            
            print("Ingestion completed successfully!")
            print(f"Total chunks indexed: {len(all_chunks)}")
            
        except Exception as e:
            raise ClinicalRAGError(f"Error during ingestion: {str(e)}")
    
    def ingest_protocols(self, protocols_dir: Path) -> None:
        """Ingest lab protocol documents.
        
        Args:
            protocols_dir: Path to protocols directory
        """
        try:
            print(f"Ingesting protocols from: {protocols_dir}")
            
            # Find protocol PDFs
            pdf_files = list(protocols_dir.glob("*.pdf"))
            if not pdf_files:
                print(f"No protocol PDFs found in {protocols_dir}")
                return
            
            print(f"Found {len(pdf_files)} protocol files")
            
            all_chunks = []
            
            # Process each protocol
            for pdf_file in pdf_files:
                print(f"\nProcessing protocol: {pdf_file.name}")
                
                # Parse PDF
                parsed_content = self.pdf_parser.parse_document(pdf_file)
                print(f"Parsed {len(parsed_content['pages'])} pages, {len(parsed_content['tables'])} tables")
                
                # Chunk as protocol
                chunks = self.chunker.chunk_document(parsed_content, "protocol")
                print(f"Created {len(chunks)} chunks")
                
                # Store chunks with content
                for chunk in chunks:
                    chunk['content'] = chunk.get('content', '')
                    chunk['file_path'] = str(pdf_file)
                
                all_chunks.extend(chunks)
            
            # Build or update indices
            print(f"\nBuilding indices for {len(all_chunks)} protocol chunks...")
            self.retriever.build_indices(all_chunks)
            
            print("Protocol ingestion completed successfully!")
            print(f"Total protocol chunks indexed: {len(all_chunks)}")
            
        except Exception as e:
            raise ClinicalRAGError(f"Error during protocol ingestion: {str(e)}")
    
    def _determine_document_type(self, pdf_file: Path) -> str:
        """Determine the type of document based on filename.
        
        Args:
            pdf_file: PDF file path
            
        Returns:
            Document type string
        """
        filename = pdf_file.name.lower()
        
        if 'lab_report' in filename or 'lab' in filename:
            return 'labs'
        elif 'intake' in filename:
            return 'intake'
        elif 'protocol' in filename:
            return 'protocol'
        else:
            # Try to infer from content or default to generic
            return 'generic'
    
    def get_ingestion_stats(self) -> Dict[str, Any]:
        """Get statistics about ingested documents.
        
        Returns:
            Ingestion statistics
        """
        try:
            retriever_stats = self.retriever.get_index_stats()
            return {
                'total_chunks': retriever_stats.get('total_chunks', 0),
                'dense_index': retriever_stats.get('dense_index', 'not_loaded'),
                'sparse_index': retriever_stats.get('sparse_index', 'not_loaded'),
                'reranker': retriever_stats.get('reranker', 'not_loaded')
            }
        except Exception as e:
            return {'error': str(e)}


def main():
    """Main ingest CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Clinical RAG Document Ingestion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.cli.ingest --patient-dir data/P001/
  python -m src.cli.ingest --protocols data/protocols/
  python -m src.cli.ingest --all-data data/
  python -m src.cli.ingest --stats
        """
    )
    
    parser.add_argument(
        '--patient-dir',
        type=Path,
        help='Patient directory to ingest'
    )
    
    parser.add_argument(
        '--protocols',
        type=Path,
        help='Protocols directory to ingest'
    )
    
    parser.add_argument(
        '--all-data',
        type=Path,
        help='Ingest all data from root data directory'
    )
    
    parser.add_argument(
        '--config',
        default='config/default.yaml',
        help='Configuration file path'
    )
    
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Show ingestion statistics and exit'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize ingester
        ingester = DocumentIngester(args.config)
        
        # Show stats if requested
        if args.stats:
            stats = ingester.get_ingestion_stats()
            print("=== Ingestion Statistics ===")
            import json
            print(json.dumps(stats, indent=2, default=str))
            return
        
        # Check if any ingestion target specified
        if not any([args.patient_dir, args.protocols, args.all_data]):
            parser.print_help()
            return
        
        # Perform ingestion
        if args.all_data:
            # Ingest all data
            data_dir = args.all_data
            
            # Ingest protocols first
            protocols_dir = data_dir / "protocols"
            if protocols_dir.exists():
                ingester.ingest_protocols(protocols_dir)
            
            # Ingest patient directories
            patient_dirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name != "protocols"]
            for patient_dir in patient_dirs:
                if patient_dir.name.startswith('P') or 'patient' in patient_dir.name.lower():
                    ingester.ingest_patient_directory(patient_dir)
            
        elif args.protocols:
            ingester.ingest_protocols(args.protocols)
            
        elif args.patient_dir:
            ingester.ingest_patient_directory(args.patient_dir)
        
        print("\nIngestion completed successfully!")
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()



"""PDF parsing for medical documents with table extraction."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Any
import pdfplumber
import pandas as pd

from ..models.exceptions import ParsingError
from ..models.metadata import Metadata


class PDFParser:
    """Parses PDF documents with table extraction capabilities."""
    
    def __init__(self, enable_advanced_tables: bool = False):
        """Initialize PDF parser."""
        self.enable_advanced_tables = enable_advanced_tables
        self._setup_advanced_parsers()
    
    def _setup_advanced_parsers(self) -> None:
        """Setup advanced table parsing libraries if enabled."""
        self.camelot = None
        self.tabula = None
        
        if self.enable_advanced_tables:
            try:
                import camelot
                self.camelot = camelot
            except ImportError:
                pass
            
            try:
                import tabula
                self.tabula = tabula
            except ImportError:
                pass
    
    def parse_document(self, file_path: Path) -> Dict[str, Any]:
        """Parse a PDF document and extract text and tables."""
        if not file_path.exists():
            raise ParsingError(f"File not found: {file_path}")
        
        # Check file size and basic format
        if file_path.stat().st_size == 0:
            raise ParsingError(f"PDF file is empty: {file_path}")
        
        # Check if file is actually a PDF
        if not self._is_valid_pdf(file_path):
            raise ParsingError(f"File does not appear to be a valid PDF: {file_path}")
        
        try:
            with pdfplumber.open(file_path) as pdf:
                if not pdf.pages:
                    raise ParsingError(f"PDF has no pages: {file_path}")
                return self._extract_content(pdf, file_path)
        except Exception as e:
            # Try to provide more specific error information
            error_msg = str(e)
            if "password" in error_msg.lower():
                raise ParsingError(f"PDF is password protected: {file_path}")
            elif "format" in error_msg.lower() or "not supported" in error_msg.lower():
                raise ParsingError(f"PDF format not supported or corrupted: {file_path}. Try converting to a different PDF version.")
            else:
                raise ParsingError(f"Error parsing PDF {file_path}: {error_msg}")
    
    def _extract_content(self, pdf, file_path: Path) -> Dict[str, Any]:
        """Extract content from PDF pages."""
        content = {
            'file_path': str(file_path),
            'pages': [],
            'tables': [],
            'metadata': self._extract_document_metadata(pdf, file_path)
        }
        
        for page_num, page in enumerate(pdf.pages):
            page_content = self._extract_page_content(page, page_num)
            content['pages'].append(page_content)
            
            tables = self._extract_tables_from_page(page, page_num)
            content['tables'].extend(tables)
        # Save parsed content to file for debugging
        print("file_path: ", file_path)
        self._save_parsed_content(content, file_path)
        return content
    
    def _extract_page_content(self, page, page_num: int) -> Dict[str, Any]:
        """Extract text content from a single page."""
        text = page.extract_text() or ""
        sections = self._identify_sections(text)
        
        return {
            'page_number': page_num + 1,
            'text': text,
            'sections': sections,
            'word_count': len(text.split())
        }
    
    def _extract_tables_from_page(self, page, page_num: int) -> List[Dict[str, Any]]:
        """Extract tables from a page."""
        tables = []
        
        # Extract tables using pdfplumber
        pdfplumber_tables = page.extract_tables()
        for table_idx, table_data in enumerate(pdfplumber_tables):
            if table_data and len(table_data) > 1:  # Skip empty or single-row tables
                table = self._process_table_data(table_data, page_num, table_idx)
                if table:  # Only add non-empty tables
                    tables.append(table)
        
        # Try advanced table extraction if enabled
        if self.enable_advanced_tables:
            advanced_tables = self._extract_advanced_tables(page, page_num)
            tables.extend(advanced_tables)
        
        return tables
    
    def _process_table_data(self, table_data: List[List[str]], page_num: int, table_idx: int) -> Optional[Dict[str, Any]]:
        """Process extracted table data into structured format."""
        # Clean table data
        cleaned_data = []
        for row in table_data:
            cleaned_row = [str(cell).strip() if cell else "" for cell in row]
            if any(cell for cell in cleaned_row):  # Skip completely empty rows
                cleaned_data.append(cleaned_row)
        
        if not cleaned_data:
            return None
        
        # Try to identify header row
        header_row = self._identify_header_row(cleaned_data)
        
        # Create DataFrame
        if header_row:
            df = pd.DataFrame(cleaned_data[header_row:], columns=cleaned_data[header_row-1])
        else:
            df = pd.DataFrame(cleaned_data)
        
        # Identify table type
        table_type = self._identify_table_type(df)
        
        return {
            'table_id': f"table_{page_num}_{table_idx}",
            'page_number': page_num,
            'table_type': table_type,
            'dataframe': df,
            'row_count': len(df),
            'column_count': len(df.columns),
            'header_row': header_row if header_row else 0
        }
    
    def _identify_header_row(self, table_data: List[List[str]]) -> Optional[int]:
        """Identify which row contains the table header."""
        if len(table_data) < 2:
            return None
        
        # Look for row with consistent data types (likely header)
        for i in range(min(3, len(table_data))):  # Check first 3 rows
            row = table_data[i]
            if any(self._is_header_cell(cell) for cell in row):
                return i + 1
        
        return None
    
    def _is_header_cell(self, cell: str) -> bool:
        """Check if a cell looks like a header."""
        if not cell:
            return False
        
        # Common header patterns
        header_patterns = [
            r'^[A-Z\s]+$',  # All caps
            r'^[A-Z][a-z]+(\s+[A-Z][a-z]+)*$',  # Title case
            r'^[A-Za-z]+\s*\([A-Za-z]+\)$',  # Name (Unit)
            r'^[A-Za-z]+\s*[0-9]+$',  # Name 123
        ]
        
        return any(re.match(pattern, cell.strip()) for pattern in header_patterns)
    
    def _identify_table_type(self, df: pd.DataFrame) -> str:
        """Identify the type of table based on content."""
        columns = [col.lower() for col in df.columns]
        column_text = ' '.join(columns)
        
        # Lab result patterns
        if any(pattern in column_text for pattern in ['test', 'result', 'value', 'reference', 'range', 'unit']):
            return 'lab_results'
        
        # Medication patterns
        if any(pattern in column_text for pattern in ['medication', 'drug', 'dose', 'frequency', 'duration']):
            return 'medications'
        
        # Vital signs patterns
        if any(pattern in column_text for pattern in ['bp', 'hr', 'temp', 'weight', 'height', 'bmi']):
            return 'vital_signs'
        
        return 'general'
    
    def _extract_advanced_tables(self, page, page_num: int) -> List[Dict[str, Any]]:
        """Extract tables using advanced parsing methods."""
        tables = []
        
        # Try camelot
        if self.camelot:
            try:
                camelot_tables = self.camelot.read_pdf(str(page), pages=str(page_num + 1))
                for table in camelot_tables:
                    if table.df.shape[0] > 1:  # Skip empty tables
                        table_dict = {
                            'table_id': f"camelot_{page_num}_{len(tables)}",
                            'table_type': 'advanced',
                            'dataframe': table.df,
                            'row_count': len(table.df),
                            'column_count': len(table.df.columns),
                            'accuracy': table.accuracy,
                            'whitespace': table.whitespace
                        }
                        tables.append(table_dict)
            except Exception as e:
                # Log warning but continue with basic table extraction
                print(f"Warning: Advanced table extraction failed: {e}")
        
        return tables
    
    def _identify_sections(self, text: str) -> List[Dict[str, Any]]:
        """Identify document sections from text."""
        sections = []
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Look for ALL CAPS headers (most common in medical documents)
            if re.match(r'^([A-Z][A-Z\s]+)$', line):
                sections.append({
                    'line_number': i + 1,
                    'text': line,
                    'full_line': line
                })
        
        return sections
    
    def _extract_document_metadata(self, pdf, file_path: Path) -> Dict[str, Any]:
        """Extract metadata from PDF document."""
        metadata = {
            'file_name': file_path.name,
            'file_size': file_path.stat().st_size,
            'page_count': len(pdf.pages),
            'title': None,
            'author': None,
            'subject': None,
            'creator': None
        }
        
        # Try to extract PDF metadata
        if pdf.metadata:
            metadata.update({
                'title': pdf.metadata.get('Title'),
                'author': pdf.metadata.get('Author'),
                'subject': pdf.metadata.get('Subject'),
                'creator': pdf.metadata.get('Creator')
            })
        
        return metadata
    
    def _is_valid_pdf(self, file_path: Path) -> bool:
        """Check if file appears to be a valid PDF."""
        try:
            # Check file extension
            if file_path.suffix.lower() != '.pdf':
                return False
            
            # Check file header (PDF files start with %PDF)
            with open(file_path, 'rb') as f:
                header = f.read(4)
                return header == b'%PDF'
        except Exception:
            return False
    
    def _save_parsed_content(self, content: Dict[str, Any], file_path: Path) -> None:
        """Save parsed content to a JSON file for debugging and analysis."""
        try:
            import json
            from datetime import datetime
            
            # Create debug output directory
            debug_dir = Path("debug_output")
            debug_dir.mkdir(exist_ok=True)
            
            # Create filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pdf_name = file_path.stem
            output_file = debug_dir / f"parsed_{pdf_name}_{timestamp}.json"
            
            # Prepare content for JSON serialization
            serializable_content = self._prepare_for_serialization(content)
            
            # Save to file
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(serializable_content, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"Debug: Parsed content saved to {output_file}")
            
        except Exception as e:
            print(f"Warning: Could not save debug content: {e}")
    
    def _prepare_for_serialization(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare content for JSON serialization by handling non-serializable objects."""
        serializable_content = {}
        
        for key, value in content.items():
            if key == 'tables':
                # Handle tables specially - convert DataFrames to dictionaries
                serializable_tables = []
                for table in value:
                    serializable_table = table.copy()
                    if 'dataframe' in serializable_table:
                        # Convert DataFrame to dictionary format
                        df = serializable_table['dataframe']
                        serializable_table['dataframe'] = {
                            'columns': df.columns.tolist(),
                            'data': df.values.tolist(),
                            'shape': df.shape,
                            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
                        }
                    serializable_tables.append(serializable_table)
                serializable_content[key] = serializable_tables
            else:
                serializable_content[key] = value
        
        return serializable_content

"""Document chunking system for medical documents."""

import re
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from collections import Counter

from ..models.exceptions import ChunkingError
from ..models.metadata import Metadata


class DocumentChunker:
    """Intelligent document chunking with medical context awareness."""
    
    def __init__(self, config: Dict[str, Any]):
        self.max_chunks_per_doc = config.get('max_chunks_per_doc', 20)
        self.min_chunk_size = config.get('min_chunk_size', 4)
        self.chunk_size_percentage = config.get('chunk_size_percentage', 0.05)
        self.chunk_size = config.get('chunk_size', 512)
        self.chunk_overlap = config.get('chunk_overlap', 50)
    
    def chunk_document(self, parsed_content: Dict[str, Any], doc_type: str) -> List[Dict[str, Any]]:
        """Chunk a parsed document into manageable pieces."""
        try:
            chunk_methods = {
                "labs": self._chunk_lab_report,
                "intake": self._chunk_intake_form,
                "protocol": self._chunk_protocol
            }
            
            chunk_method = chunk_methods.get(doc_type, self._chunk_generic)
            chunks = chunk_method(parsed_content)
            return self._limit_chunks(chunks)
            
        except Exception as e:
            raise ChunkingError(f"Error chunking {doc_type} document: {str(e)}")
    
    def _chunk_lab_report(self, parsed_content: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk lab report by panels and sections."""
        chunks = []
        file_path = Path(parsed_content['file_path'])
        
        # Extract patient info
        patient_id = self._extract_patient_id(file_path.name)
        patient_name = self._extract_patient_name(parsed_content)
        report_date = self._extract_report_date(parsed_content)
        
        # Chunk by tables (lab panels)
        for table in parsed_content.get('tables', []):
            if table.get('table_type') == 'lab_results':
                chunk = self._create_lab_chunk(table, parsed_content, patient_id, patient_name, report_date)
                chunks.append(chunk)
        
        # Chunk remaining text content
        for page in parsed_content.get('pages', []):
            page_chunks = self._chunk_page_by_sections(page, parsed_content, patient_id, patient_name, report_date)
            chunks.extend(page_chunks)
        
        return chunks
    
    def _chunk_intake_form(self, parsed_content: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk intake form by sections."""
        chunks = []
        file_path = Path(parsed_content['file_path'])
        
        # Extract patient info
        patient_id = self._extract_patient_id(file_path.name)
        patient_name = self._extract_patient_name(parsed_content)
        intake_date = self._extract_report_date(parsed_content)
        
        # Chunk by identified sections
        for page in parsed_content.get('pages', []):
            page_chunks = self._chunk_page_by_sections(page, parsed_content, patient_id, patient_name, intake_date)
            chunks.extend(page_chunks)
        
        return chunks
    
    def _chunk_protocol(self, parsed_content: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk lab protocol by sections."""
        chunks = []
        for page in parsed_content.get('pages', []):
            page_chunks = self._chunk_page_by_sections(page, parsed_content)
            chunks.extend(page_chunks)
        return chunks
    
    def _chunk_generic(self, parsed_content: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generic chunking for unknown document types."""
        chunks = []
        for page in parsed_content.get('pages', []):
            page_chunks = self._chunk_text_by_size(page['text'], page['page_number'])
            for chunk in page_chunks:
                metadata = Metadata(
                    source_file=Path(parsed_content['file_path']).name,
                    page_number=page['page_number'],
                    section_type="textual",
                    chunk_summary=chunk['summary'],
                    keywords=chunk['keywords'],
                    patient_id="UNKNOWN"
                )
                chunks.append({
                    'content': chunk['text'],
                    'metadata': metadata,
                    'chunk_id': chunk['chunk_id']
                })
        return chunks
    
    def _create_lab_chunk(self, table: Dict[str, Any], parsed_content: Dict[str, Any],
                          patient_id: str, patient_name: Optional[str], 
                          report_date: Optional[datetime]) -> Dict[str, Any]:
        """Create a chunk from lab table data."""
        df = table['dataframe']
        
        metadata = Metadata(
            source_file=Path(parsed_content['file_path']).name,
            page_number=table['page_number'],
            section_type="tabular",
            chunk_summary=self._generate_table_summary(df, table),
            keywords=self._extract_table_keywords(df),
            patient_id=patient_id,
            table_name=self._identify_panel_name(df, self._extract_table_keywords(df))
        )
        
        return {
            'content': self._format_table_chunk(df, table),
            'metadata': metadata,
            'chunk_id': str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{parsed_content['file_path']}_{table['table_id']}"))
        }
    
    def _chunk_page_by_sections(self, page: Dict[str, Any], parsed_content: Dict[str, Any],
                               patient_id: Optional[str] = None, patient_name: Optional[str] = None,
                               date: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Chunk a page by identified sections."""
        chunks = []
        text = page['text']
        sections = page.get('sections', [])
        
        if not sections:
            # No sections identified, chunk by size
            text_chunks = self._chunk_text_by_size(text, page['page_number'])
            for chunk in text_chunks:
                metadata = self._create_generic_metadata(parsed_content, page, chunk, patient_id, patient_name, date)
                chunks.append({
                    'content': chunk['text'],
                    'metadata': metadata,
                    'chunk_id': chunk['chunk_id']
                })
            return chunks
        
        # Chunk by sections
        section_texts = self._split_text_by_sections(text, sections)
        
        for i, (section_text, section_info) in enumerate(section_texts):
            if len(section_text.strip()) < self.min_chunk_size:
                continue
            
            # Create metadata based on document type
            if patient_id and patient_name:
                section_name = None
                if 'intake' in parsed_content['file_path'].lower():
                    section_name = self._map_intake_section(section_info.get('text', ''))
                
                metadata = Metadata(
                    source_file=Path(parsed_content['file_path']).name,
                    page_number=page['page_number'],
                    section_type="textual",
                    chunk_summary=self._generate_chunk_summary(section_text, page['page_number']),
                    keywords=self._extract_text_keywords(section_text),
                    patient_id=patient_id,
                    section_name=section_name
                )
            else:
                metadata = Metadata(
                    source_file=Path(parsed_content['file_path']).name,
                    page_number=page['page_number'],
                    section_type="textual",
                    chunk_summary=self._generate_chunk_summary(section_text, page['page_number']),
                    keywords=self._extract_text_keywords(section_text),
                    patient_id="PROTOCOL"
                )
            
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{parsed_content['file_path']}_{page['page_number']}_{i}"))
            chunks.append({
                'content': section_text,
                'metadata': metadata,
                'chunk_id': chunk_id
            })
        
        return chunks
    
    def _chunk_text_by_size(self, text: str, page_number: int) -> List[Dict[str, Any]]:
        """Chunk text by size with overlap."""
        words = text.split()
        
        if len(words) <= self.chunk_size:
            return [{
                'text': text,
                'summary': self._generate_chunk_summary(text, page_number),
                'keywords': self._extract_text_keywords(text),
                'chunk_id': str(uuid.uuid5(uuid.NAMESPACE_DNS, f"text_{page_number}_0"))
            }]
        
        # Calculate chunk boundaries
        chunk_size_words = max(self.min_chunk_size, int(len(words) * self.chunk_size_percentage))
        overlap_words = max(1, int(chunk_size_words * 0.1))
        
        chunks = []
        start = 0
        chunk_idx = 0
        
        while start < len(words):
            end = min(start + chunk_size_words, len(words))
            chunk_words = words[start:end]
            chunk_text = ' '.join(chunk_words)
            
            chunks.append({
                'text': chunk_text,
                'summary': self._generate_chunk_summary(chunk_text, page_number, chunk_idx + 1),
                'keywords': self._extract_text_keywords(chunk_text),
                'chunk_id': str(uuid.uuid5(uuid.NAMESPACE_DNS, f"text_{page_number}_{chunk_idx}"))
            })
            
            start = end - overlap_words
            chunk_idx += 1
        
        return chunks
    
    def _split_text_by_sections(self, text: str, sections: List[Dict[str, Any]]) -> List[tuple[str, Dict[str, Any]]]:
        """Split text by identified sections."""
        if not sections:
            return [(text, {})]
        
        sorted_sections = sorted(sections, key=lambda x: x['line_number'])
        section_texts = []
        lines = text.split('\n')
        
        for i, section in enumerate(sorted_sections):
            start_line = section['line_number'] - 1
            end_line = sorted_sections[i + 1]['line_number'] - 1 if i + 1 < len(sorted_sections) else len(lines)
            section_text = '\n'.join(lines[start_line:end_line])
            section_texts.append((section_text, section))
        
        return section_texts
    
    def _extract_patient_id(self, filename: str) -> str:
        """Extract patient ID from filename."""
        patterns = [r'P(\d+)', r'PATIENT[_-](\d+)', r'(\d{3,})']
        
        for pattern in patterns:
            match = re.search(pattern, filename.upper())
            if match:
                return match.group(1)
        
        return Path(filename).stem
    
    def _extract_patient_name(self, parsed_content: Dict[str, Any]) -> Optional[str]:
        """Extract patient name from document content."""
        text = ' '.join([page.get('text', '') for page in parsed_content.get('pages', [])])
        patterns = [
            r'Patient:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'Name:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*DOB:',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()
        return None
    
    def _extract_report_date(self, parsed_content: Dict[str, Any]) -> Optional[datetime]:
        """Extract report date from document content."""
        text = ' '.join([page.get('text', '') for page in parsed_content.get('pages', [])])
        date_patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})',
            r'([A-Za-z]+\s+\d{1,2},?\s+\d{4})',
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    date_str = match.group(1)
                    for fmt in ['%m/%d/%Y', '%m-%d-%Y', '%Y/%m/%d', '%Y-%m-%d', '%B %d, %Y']:
                        try:
                            return datetime.strptime(date_str, fmt)
                        except ValueError:
                            continue
                except:
                    continue
        return None
    
    def _extract_table_keywords(self, df) -> List[str]:
        """Extract keywords from table data."""
        keywords = [col.lower() for col in df.columns if col]
        
        for col in df.columns:
            if df[col].dtype == 'object':
                sample_values = df[col].dropna().head(3)
                keywords.extend([str(val).lower() for val in sample_values])
        
        keywords = list(set(keywords))
        common_words = {'the', 'and', 'or', 'of', 'in', 'to', 'for', 'with', 'by'}
        keywords = [kw for kw in keywords if kw not in common_words and len(kw) > 2]
        
        return keywords[:20]
    
    def _extract_text_keywords(self, text: str) -> List[str]:
        """Extract keywords from text content."""
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        common_words = {'the', 'and', 'or', 'of', 'in', 'to', 'for', 'with', 'by', 'are', 'was', 'were', 'this', 'that', 'have', 'has', 'had'}
        keywords = [word for word in words if word not in common_words]
        
        word_counts = Counter(keywords)
        return [word for word, count in word_counts.most_common(15)]
    
    def _identify_panel_name(self, df, keywords: List[str]) -> Optional[str]:
        """Identify lab panel name from table data."""
        panel_keywords = {
            'endocrinology': 'ENDOCRINOLOGY',
            'thyroid': 'ENDOCRINOLOGY',
            'hormone': 'ENDOCRINOLOGY',
            'chemistry': 'CLINICAL CHEMISTRY',
            'chem': 'CLINICAL CHEMISTRY',
            'hematology': 'HEMATOLOGY',
            'cbc': 'HEMATOLOGY',
            'nutrient': 'NUTRIENT & VITAMIN',
            'vitamin': 'NUTRIENT & VITAMIN',
            'diabetes': 'DIABETES MANAGEMENT',
            'glucose': 'DIABETES MANAGEMENT',
            'a1c': 'DIABETES MANAGEMENT'
        }
        
        text = ' '.join(keywords + [col.lower() for col in df.columns])
        for keyword, panel in panel_keywords.items():
            if keyword in text:
                return panel
        return None
    
    def _map_intake_section(self, section_text: str) -> str:
        """Map intake section text to standardized section names."""
        section_mapping = {
            'personal': 'Personal Background', 'background': 'Personal Background',
            'cardiovascular': 'Cardiovascular History', 'cardiac': 'Cardiovascular History',
            'symptoms': 'Current Symptoms',
            'medication': 'Drugs and Supplements',
            'medications': 'Drugs and Supplements',
            'supplement': 'Drugs and Supplements',
            'supplements': 'Drugs and Supplements',
            'lifestyle': 'Lifestyle and Habits',
            'habits': 'Lifestyle and Habits',
            'psychological': 'Psychological and Emotional Well-Being',
            'emotional': 'Psychological and Emotional Well-Being',
            'well-being': 'Psychological and Emotional Well-Being',
            'wellbeing': 'Psychological and Emotional Well-Being',
            'goal': 'Goals and Motivation',
            'motivation': 'Goals and Motivation',
            'patient info': 'Patient Information',
            'patient information': 'Patient Information'
        }
        
        section_lower = section_text.lower()
        for key, value in section_mapping.items():
            if key in section_lower:
                return value
        return 'Patient Information'
    
    def _format_table_chunk(self, df, table: Dict[str, Any]) -> str:
        """Format table data as chunk content."""
        content = f"Table: {table['table_id']}\nType: {table['table_type']}\nRows: {len(df)}, Columns: {len(df.columns)}\n\n"
        
        max_display_rows = min(10, len(df))
        content += df.head(max_display_rows).to_string(index=False)
        
        if len(df) > max_display_rows:
            content += f"\n... and {len(df) - max_display_rows} more rows"
        
        return content
    
    def _create_generic_metadata(self, parsed_content: Dict[str, Any], page: Dict[str, Any],
                                chunk: Dict[str, Any], patient_id: Optional[str] = None,
                                patient_name: Optional[str] = None, date: Optional[datetime] = None) -> Metadata:
        """Create generic metadata for text chunks."""
        return Metadata(
            source_file=Path(parsed_content['file_path']).name,
            page_number=page['page_number'],
            section_type="textual",
            chunk_summary=chunk['summary'],
            keywords=chunk['keywords'],
            patient_id=patient_id or "UNKNOWN"
        )
    
    def _limit_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Limit the number of chunks per document."""
        if len(chunks) <= self.max_chunks_per_doc:
            return chunks
        
        def chunk_importance(chunk):
            metadata = chunk['metadata']
            return 2 if hasattr(metadata, 'table_name') and metadata.table_name else 1
        
        sorted_chunks = sorted(chunks, key=chunk_importance, reverse=True)
        return sorted_chunks[:self.max_chunks_per_doc]
    
    def _generate_chunk_summary(self, text: str, page_number: int, chunk_idx: Optional[int] = None) -> str:
        """Generate informative summary for a text chunk."""
        text = text.strip()
        if not text:
            return f"Page {page_number} - Empty content"
        
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return f"Page {page_number} - Text content"
        
        # Extract key information patterns
        summary_parts = []
        
        # Look for section headers
        section_match = re.search(r'^([A-Z][A-Z\s]+)$', sentences[0])
        if section_match:
            summary_parts.append(f"Section: {section_match.group(1).strip()}")
        
        # Look for content patterns
        content_patterns = [
            (['patient', 'name', 'dob', 'age', 'gender'], "Contains patient demographics"),
            (['diagnosis', 'condition', 'symptoms', 'history'], "Contains medical history"),
            (['medication', 'prescription', 'dosage', 'mg', 'mcg'], "Contains medication information"),
            (['test', 'result', 'level', 'value', 'normal', 'abnormal'], "Contains test results"),
            (['blood pressure', 'heart rate', 'temperature', 'weight', 'height'], "Contains vital signs"),
            (['exercise', 'diet', 'smoking', 'alcohol', 'sleep'], "Contains lifestyle information")
        ]
        
        for keywords, description in content_patterns:
            if any(word in text.lower() for word in keywords):
                summary_parts.append(description)
                if len(summary_parts) >= 2:
                    break
        
        # Generate summary
        if summary_parts:
            prefix = f"Page {page_number}, Chunk {chunk_idx}: " if chunk_idx else f"Page {page_number}: "
            return prefix + '; '.join(summary_parts[:2])
        
        # Fallback: use first meaningful sentence
        first_sentence = sentences[0]
        if len(first_sentence) > 50:
            first_sentence = first_sentence[:50] + "..."
        
        prefix = f"Page {page_number}, Chunk {chunk_idx}: " if chunk_idx else f"Page {page_number}: "
        return prefix + first_sentence
    
    def _generate_table_summary(self, df, table: Dict[str, Any]) -> str:
        """Generate informative summary for a table chunk."""
        row_count, col_count = len(df), len(df.columns)
        
        if 'table_type' in table and table['table_type'] == 'lab_results':
            if 'test_name' in df.columns or 'analyte' in df.columns:
                test_count = min(row_count, 10)
                return f"Lab results table with {row_count} tests including {test_count} key measurements"
            else:
                return f"Lab results table with {row_count} rows and {col_count} columns of test data"
        
        # Generic table summary
        if row_count > 0 and col_count > 0:
            col_names = ' '.join([col.lower() for col in df.columns if col])
            
            if any(word in col_names for word in ['date', 'time', 'timestamp']):
                return f"Time-series data table with {row_count} records and {col_count} measurement columns"
            elif any(word in col_names for word in ['name', 'id', 'patient']):
                return f"Patient data table with {row_count} records containing {col_count} information fields"
            elif any(word in col_names for word in ['value', 'result', 'level', 'score']):
                return f"Results table with {row_count} data points across {col_count} measurement categories"
            else:
                return f"Data table with {row_count} rows and {col_count} columns of structured information"
        
        return f"Table {table.get('table_id', 'unknown')} with {row_count} rows"

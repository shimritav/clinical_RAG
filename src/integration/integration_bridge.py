"""Integration bridge for LlamaIndex TableQA functionality."""

import pandas as pd
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import json

from ..models.exceptions import TableQAError


class LlamaIndexBridge:
    """Bridge class for LlamaIndex TableQA integration."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize LlamaIndex bridge.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.max_rows_display = config.get('max_rows_display', 50)
        self.engine_type = config.get('engine', 'PandasQueryEngine')
        
        # Initialize LlamaIndex components
        self._setup_llama_index()
    
    def _setup_llama_index(self) -> None:
        """Setup LlamaIndex components."""
        try:
            from llama_index.core import VectorStoreIndex, Document
            from llama_index.core.query_engine import PandasQueryEngine
            from llama_index.core.tools import QueryEngineTool
            
            self.llama_index_available = True
            self.PandasQueryEngine = PandasQueryEngine
            self.Document = Document
            self.VectorStoreIndex = VectorStoreIndex
            self.QueryEngineTool = QueryEngineTool
            
        except ImportError:
            self.llama_index_available = False
            print("Warning: LlamaIndex not available. TableQA functionality will be limited.")
    
    def create_table_qa_engine(self, table_data: Union[pd.DataFrame, Dict[str, Any]], 
                              table_metadata: Dict[str, Any]) -> Any:
        """Create a TableQA engine for a specific table.
        
        Args:
            table_data: Table data (DataFrame or table dict)
            table_metadata: Table metadata
            
        Returns:
            TableQA engine instance
        """
        if not self.llama_index_available:
            raise TableQAError("LlamaIndex is not available")
        
        try:
            # Extract DataFrame
            if isinstance(table_data, dict):
                df = table_data.get('dataframe')
                if df is None:
                    raise TableQAError("No DataFrame found in table data")
            else:
                df = table_data
            
            # Create PandasQueryEngine
            engine = self.PandasQueryEngine(
                df=df,
                verbose=True,
                max_rows_display=self.max_rows_display
            )
            
            return engine
            
        except Exception as e:
            raise TableQAError(f"Error creating TableQA engine: {str(e)}")
    
    def query_table(self, engine: Any, query: str, table_context: Optional[str] = None) -> Dict[str, Any]:
        """Query a table using the TableQA engine.
        
        Args:
            engine: TableQA engine instance
            query: Query string
            table_context: Optional context about the table
            
        Returns:
            Query response dictionary
        """
        if not self.llama_index_available:
            raise TableQAError("LlamaIndex is not available")
        
        try:
            # Enhance query with table context if available
            enhanced_query = query
            if table_context:
                enhanced_query = f"Given this table context: {table_context}\n\nQuery: {query}"
            
            # Execute query
            response = engine.query(enhanced_query)
            
            # Extract response components
            result = {
                'answer': str(response),
                'source_nodes': [],
                'metadata': {},
                'table_info': self._extract_table_info(engine)
            }
            
            # Extract source nodes if available
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    result['source_nodes'].append({
                        'content': str(node.content),
                        'metadata': node.metadata
                    })
            
            # Extract metadata if available
            if hasattr(response, 'metadata'):
                result['metadata'] = response.metadata
            
            return result
            
        except Exception as e:
            raise TableQAError(f"Error querying table: {str(e)}")
    
    def _extract_table_info(self, engine: Any) -> Dict[str, Any]:
        """Extract information about the table from the engine.
        
        Args:
            engine: TableQA engine instance
            
        Returns:
            Table information dictionary
        """
        try:
            df = engine.df
            return {
                'shape': df.shape,
                'columns': list(df.columns),
                'dtypes': df.dtypes.to_dict(),
                'sample_data': df.head(3).to_dict('records')
            }
        except:
            return {}
    
    def create_multi_table_engine(self, tables: List[Dict[str, Any]]) -> Any:
        """Create a multi-table query engine.
        
        Args:
            tables: List of table dictionaries
            
        Returns:
            Multi-table engine instance
        """
        if not self.llama_index_available:
            raise TableQAError("LlamaIndex is not available")
        
        try:
            # Create individual table engines
            table_engines = []
            for table in tables:
                engine = self.create_table_qa_engine(table, {})
                table_name = table.get('table_id', f"table_{len(table_engines)}")
                
                # Create tool for each table
                tool = self.QueryEngineTool(
                    query_engine=engine,
                    name=table_name,
                    description=f"Query engine for {table_name}"
                )
                table_engines.append(tool)
            
            # Create vector store index from tools
            index = self.VectorStoreIndex.from_tools(table_engines)
            
            return index
            
        except Exception as e:
            raise TableQAError(f"Error creating multi-table engine: {str(e)}")
    
    def query_multiple_tables(self, multi_engine: Any, query: str) -> Dict[str, Any]:
        """Query multiple tables using the multi-table engine.
        
        Args:
            multi_engine: Multi-table engine instance
            query: Query string
            
        Returns:
            Query response dictionary
        """
        if not self.llama_index_available:
            raise TableQAError("LlamaIndex is not available")
        
        try:
            # Execute query
            response = multi_engine.query(query)
            
            # Extract response components
            result = {
                'answer': str(response),
                'source_nodes': [],
                'metadata': {},
                'tools_used': []
            }
            
            # Extract source nodes if available
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    result['source_nodes'].append({
                        'content': str(node.content),
                        'metadata': node.metadata
                    })
            
            # Extract metadata if available
            if hasattr(response, 'metadata'):
                result['metadata'] = response.metadata
            
            # Extract tools used if available
            if hasattr(response, 'tool_calls'):
                for tool_call in response.tool_calls:
                    result['tools_used'].append({
                        'tool_name': tool_call.tool_name,
                        'args': tool_call.args
                    })
            
            return result
            
        except Exception as e:
            raise TableQAError(f"Error querying multiple tables: {str(e)}")
    
    def analyze_table_structure(self, table_data: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze the structure of a table for better query understanding.
        
        Args:
            table_data: Table data
            
        Returns:
            Table structure analysis
        """
        try:
            # Extract DataFrame
            if isinstance(table_data, dict):
                df = table_data.get('dataframe')
                if df is None:
                    return {}
            else:
                df = table_data
            
            # Analyze structure
            analysis = {
                'shape': df.shape,
                'columns': list(df.columns),
                'column_types': df.dtypes.to_dict(),
                'missing_values': df.isnull().sum().to_dict(),
                'unique_values': {col: df[col].nunique() for col in df.columns},
                'sample_values': {col: df[col].dropna().head(3).tolist() for col in df.columns}
            }
            
            # Identify potential lab result columns
            lab_patterns = ['test', 'result', 'value', 'reference', 'range', 'unit']
            analysis['lab_columns'] = [
                col for col in df.columns 
                if any(pattern in col.lower() for pattern in lab_patterns)
            ]
            
            # Identify potential date columns
            date_patterns = ['date', 'time', 'collected', 'reported']
            analysis['date_columns'] = [
                col for col in df.columns 
                if any(pattern in col.lower() for pattern in date_patterns)
            ]
            
            return analysis
            
        except Exception as e:
            print(f"Warning: Could not analyze table structure: {e}")
            return {}
    
    def suggest_queries(self, table_analysis: Dict[str, Any]) -> List[str]:
        """Suggest potential queries based on table structure.
        
        Args:
            table_analysis: Table structure analysis
            
        Returns:
            List of suggested queries
        """
        suggestions = []
        
        if not table_analysis:
            return suggestions
        
        # Suggest queries based on lab columns
        if table_analysis.get('lab_columns'):
            suggestions.extend([
                "What are the normal ranges for the lab tests?",
                "Which lab values are outside the reference range?",
                "Show me the latest lab results",
                "What is the trend of [specific test] over time?"
            ])
        
        # Suggest queries based on date columns
        if table_analysis.get('date_columns'):
            suggestions.extend([
                "What are the most recent results?",
                "Show me results from the last 6 months",
                "What is the date range of this data?",
                "Are there any missing dates in the data?"
            ])
        
        # General suggestions
        suggestions.extend([
            "How many rows are in this table?",
            "What are the column names and their data types?",
            "Are there any missing values in the data?",
            "Show me a summary of the numerical columns"
        ])
        
        return suggestions
    
    def validate_table_query(self, query: str, table_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Validate if a query is appropriate for the given table.
        
        Args:
            query: Query string
            table_analysis: Table structure analysis
            
        Returns:
            Validation result dictionary
        """
        validation = {
            'is_valid': True,
            'warnings': [],
            'suggestions': [],
            'required_columns': []
        }
        
        query_lower = query.lower()
        
        # Check for lab-specific queries
        if any(word in query_lower for word in ['lab', 'test', 'result', 'value']):
            if not table_analysis.get('lab_columns'):
                validation['warnings'].append("Query mentions lab values but table doesn't appear to contain lab results")
        
        # Check for date-specific queries
        if any(word in query_lower for word in ['trend', 'over time', 'history', 'last']):
            if not table_analysis.get('date_columns'):
                validation['warnings'].append("Query asks for temporal analysis but table doesn't appear to have date columns")
        
        # Check for specific column references
        import re
        column_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
        mentioned_columns = re.findall(column_pattern, query)
        
        available_columns = [col.lower() for col in table_analysis.get('columns', [])]
        for col in mentioned_columns:
            if col.lower() not in available_columns:
                validation['warnings'].append(f"Query mentions column '{col}' which doesn't exist in the table")
                validation['required_columns'].append(col)
        
        # Generate suggestions based on available columns
        if table_analysis.get('lab_columns'):
            validation['suggestions'].append("You can ask about specific lab values, reference ranges, and trends")
        
        if table_analysis.get('date_columns'):
            validation['suggestions'].append("You can ask about temporal patterns and recent results")
        
        # Update validity based on warnings
        if validation['warnings']:
            validation['is_valid'] = False
        
        return validation
    
    def get_engine_capabilities(self) -> Dict[str, Any]:
        """Get information about the engine's capabilities.
        
        Returns:
            Capabilities dictionary
        """
        return {
            'llama_index_available': self.llama_index_available,
            'engine_type': self.engine_type,
            'max_rows_display': self.max_rows_display,
            'supported_operations': [
                'table_query',
                'multi_table_query',
                'table_analysis',
                'query_validation',
                'query_suggestions'
            ] if self.llama_index_available else []
        }



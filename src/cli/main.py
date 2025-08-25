"""Main CLI interface for the Clinical RAG system."""

import argparse
import sys
from pathlib import Path
from typing import Optional, Dict, Any

from ..config.manager import ConfigManager
from ..agents.router import AgentRouter
from ..retrieval.hybrid_retriever import HybridRetriever
from ..integration.integration_bridge import LlamaIndexBridge
from ..models.exceptions import ClinicalRAGError


class ClinicalRAGCLI:
    """Main CLI interface for the Clinical RAG system."""
    
    def __init__(self, config_path: str = "config/default.yaml"):
        """Initialize CLI interface.
        
        Args:
            config_path: Path to configuration file
        """
        try:
            self.config_manager = ConfigManager(config_path)
            self.setup_components()
        except Exception as e:
            print(f"Error initializing CLI: {e}")
            sys.exit(1)
    
    def setup_components(self) -> None:
        """Setup system components."""
        try:
            # Get configurations
            openai_config = self.config_manager.get_openai_config()
            retrieval_config = self.config_manager.get_retrieval_config()
            agents_config = self.config_manager.get_agents_config()
            paths = self.config_manager.get_paths()
            
            # Setup storage and output paths
            storage_path = paths['storage']
            storage_path.mkdir(exist_ok=True)
            
            output_path = paths['output']
            output_path.mkdir(exist_ok=True)
            
            # Initialize components
            self.retriever = HybridRetriever(retrieval_config, storage_path)
            
            # Initialize router with OpenAI config
            router_config = self.config_manager.get('router', {})
            router_config['api_key'] = openai_config['api_key']
            self.router = AgentRouter(router_config)
            
            # Initialize LlamaIndex bridge
            table_qa_config = agents_config.get('table_qa', {})
            self.llama_bridge = LlamaIndexBridge(table_qa_config)
            
        except Exception as e:
            raise ClinicalRAGError(f"Error setting up components: {str(e)}")
    
    def run_query(self, query: str, patient_id: Optional[str] = None, 
                  force_agent: Optional[str] = None) -> str:
        """Run a query through the Clinical RAG system.
        
        Args:
            query: User query
            patient_id: Optional patient ID filter
            force_agent: Force use of specific agent
            
        Returns:
            Query response
        """
        try:
            # Route query if no agent forced
            if force_agent:
                execution_plan = {
                    'intent': 'forced',
                    'agent_sequence': [force_agent],
                    'filters': {},
                    'context': {}
                }
            else:
                # Get routing analysis
                routing_analysis = self.router.route_query(query)
                execution_plan = self.router.get_execution_plan(routing_analysis)
            
            # Apply patient ID filter if provided
            if patient_id:
                execution_plan['filters']['patient_id'] = patient_id
            
            # Execute agents
            response = self._execute_agents(query, execution_plan)
            
            return response
            
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    def _execute_agents(self, query: str, execution_plan: Dict[str, Any]) -> str:
        """Execute the sequence of agents for a query.
        
        Args:
            query: User query
            execution_plan: Execution plan from router
            
        Returns:
            Combined response from all agents
        """
        responses = []
        
        for agent_name in execution_plan['agent_sequence']:
            try:
                if agent_name == 'table_qa':
                    response = self._execute_table_qa(query, execution_plan)
                elif agent_name == 'summary':
                    response = self._execute_summary(query, execution_plan)
                elif agent_name == 'search':
                    response = self._execute_search(query, execution_plan)
                elif agent_name == 'normalize':
                    response = self._execute_normalize(query, execution_plan)
                else:
                    response = f"Unknown agent: {agent_name}"
                
                responses.append(f"=== {agent_name.upper()} AGENT ===\n{response}")
                
            except Exception as e:
                responses.append(f"=== {agent_name.upper()} AGENT ERROR ===\nError: {str(e)}")
        
        # Combine responses
        if len(responses) == 1:
            return responses[0]
        else:
            return "\n\n".join(responses)
    
    def _execute_table_qa(self, query: str, execution_plan: Dict[str, Any]) -> str:
        """Execute TableQA agent.
        
        Args:
            query: User query
            execution_plan: Execution plan
            
        Returns:
            TableQA response
        """
        try:
            # Get relevant tables from retrieval
            filters = execution_plan.get('filters', {})
            retrieval_results = self.retriever.retrieve(query, filters)
            
            # Find table chunks
            table_chunks = [
                result for result in retrieval_results 
                if result.metadata.anchors.get('table_id')
            ]
            
            if not table_chunks:
                return "No relevant tables found for this query."
            
            # Create TableQA engine for the first relevant table
            table_chunk = table_chunks[0]
            table_data = self._get_table_data(table_chunk)
            
            if not table_data:
                return "Could not retrieve table data for analysis."
            
            # Create and query engine
            engine = self.llama_bridge.create_table_qa_engine(table_data, {})
            result = self.llama_bridge.query_table(engine, query)
            
            return result['answer']
            
        except Exception as e:
            return f"TableQA error: {str(e)}"
    
    def _execute_summary(self, query: str, execution_plan: Dict[str, Any]) -> str:
        """Execute Summary agent.
        
        Args:
            query: User query
            execution_plan: Execution plan
            
        Returns:
            Summary response
        """
        try:
            # Get relevant chunks
            filters = execution_plan.get('filters', {})
            retrieval_results = self.retriever.retrieve(query, filters)
            
            if not retrieval_results:
                return "No relevant information found for summarization."
            
            # Create context for summary
            context = "\n\n".join([
                f"Source: {result.metadata.source_file}\n{result.content}"
                for result in retrieval_results[:3]  # Use top 3 results
            ])
            
            # Generate summary using OpenAI
            openai_config = self.config_manager.get_openai_config()
            from langchain_openai import ChatOpenAI
            
            llm = ChatOpenAI(
                model=openai_config['model'],
                temperature=0,
                api_key=openai_config['api_key']
            )
            
            summary_prompt = f"""Based on the following medical information, provide a concise summary addressing the query: "{query}"

Context:
{context}

Summary:"""
            
            response = llm.invoke(summary_prompt)
            return response.content
            
        except Exception as e:
            return f"Summary error: {str(e)}"
    
    def _execute_search(self, query: str, execution_plan: Dict[str, Any]) -> str:
        """Execute Search agent.
        
        Args:
            query: User query
            execution_plan: Execution plan
            
        Returns:
            Search response
        """
        try:
            # Get relevant chunks
            filters = execution_plan.get('filters', {})
            retrieval_results = self.retriever.retrieve(query, filters)
            
            if not retrieval_results:
                return "No relevant information found."
            
            # Format search results
            results = []
            for i, result in enumerate(retrieval_results[:5], 1):  # Top 5 results
                source = result.metadata.source_file
                content_preview = result.content[:200] + "..." if len(result.content) > 200 else result.content
                
                results.append(f"{i}. Source: {source}\n   {content_preview}")
            
            return f"Found {len(results)} relevant results:\n\n" + "\n\n".join(results)
            
        except Exception as e:
            return f"Search error: {str(e)}"
    
    def _execute_normalize(self, query: str, execution_plan: Dict[str, Any]) -> str:
        """Execute Normalize agent.
        
        Args:
            query: User query
            execution_plan: Execution plan
            
        Returns:
            Normalization response
        """
        try:
            # Get relevant chunks (focus on protocols)
            filters = execution_plan.get('filters', {})
            filters['section_type'] = 'textual'
            retrieval_results = self.retriever.retrieve(query, filters)
            
            if not retrieval_results:
                return "No reference information found for normalization."
            
            # Create context for normalization
            context = "\n\n".join([
                f"Source: {result.metadata.source_file}\n{result.content}"
                for result in retrieval_results[:2]  # Use top 2 results
            ])
            
            # Generate normalization response using OpenAI
            openai_config = self.config_manager.get_openai_config()
            from langchain_openai import ChatOpenAI
            
            llm = ChatOpenAI(
                model=openai_config['model'],
                temperature=0,
                api_key=openai_config['api_key']
            )
            
            normalize_prompt = f"""Based on the following medical reference information, answer the query about units, reference ranges, or conversions: "{query}"

Reference Information:
{context}

Answer:"""
            
            response = llm.invoke(normalize_prompt)
            return response.content
            
        except Exception as e:
            return f"Normalization error: {str(e)}"
    
    def _get_table_data(self, table_chunk) -> Optional[Dict[str, Any]]:
        """Get table data from a table chunk.
        
        Args:
            table_chunk: Table chunk from retrieval
            
        Returns:
            Table data dictionary or None
        """
        # This is a simplified version - in production, you'd have a more sophisticated
        # way to retrieve the actual table data based on the chunk metadata
        try:
            # For now, return a mock table structure
            # In production, you'd retrieve the actual table from storage
            return {
                'table_id': table_chunk.metadata.anchors.get('table_id'),
                'dataframe': None,  # Would be actual DataFrame
                'metadata': table_chunk.metadata.dict()
            }
        except:
            return None
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information and status.
        
        Returns:
            System information dictionary
        """
        try:
            return {
                'config_loaded': True,
                'retriever_status': self.retriever.get_index_stats(),
                'llama_index_capabilities': self.llama_bridge.get_engine_capabilities(),
                'storage_paths': {k: str(v) for k, v in self.config_manager.get_paths().items()}
            }
        except Exception as e:
            return {
                'config_loaded': False,
                'error': str(e)
            }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Clinical RAG CLI System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.cli.main "What are my latest LDL levels?"
  python -m src.cli.main --patient-id P001 "Summarize cardiovascular status"
  python -m src.cli.main --force-agent table_qa "Show lipid panel trend (6 months)"
  python -m src.cli.main --info
        """
    )
    
    parser.add_argument(
        'query',
        nargs='?',
        help='Query to process'
    )
    
    parser.add_argument(
        '--patient-id',
        help='Patient ID to filter results'
    )
    
    parser.add_argument(
        '--force-agent',
        choices=['table_qa', 'summary', 'search', 'normalize'],
        help='Force use of specific agent'
    )
    
    parser.add_argument(
        '--config',
        default='config/default.yaml',
        help='Configuration file path'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show system information and exit'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize CLI
        cli = ClinicalRAGCLI(args.config)
        
        # Show system info if requested
        if args.info:
            system_info = cli.get_system_info()
            print("=== Clinical RAG System Information ===")
            import json
            print(json.dumps(system_info, indent=2, default=str))
            return
        
        # Check if query provided
        if not args.query:
            parser.print_help()
            return
        
        # Process query
        print(f"Processing query: {args.query}")
        if args.patient_id:
            print(f"Patient ID filter: {args.patient_id}")
        if args.force_agent:
            print(f"Forced agent: {args.force_agent}")
        
        print("\n" + "="*50 + "\n")
        
        response = cli.run_query(args.query, args.patient_id, args.force_agent)
        print(response)
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

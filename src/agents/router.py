"""Intelligent agent router for query intent detection and agent selection."""

import re
from typing import Dict, List, Any, Optional, Literal
from datetime import datetime, timedelta
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import BaseOutputParser
from langchain.output_parsers import PydanticOutputParser

from ..models.exceptions import RoutingError
from ..models.metadata import QueryAnalysis


class AgentRouter:
    """Intelligent router that analyzes queries and selects appropriate agents."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize agent router.
        
        Args:
            config: Router configuration
        """
        self.config = config
        self.routing_model = ChatOpenAI(
            model=config.get('routing_model', 'gpt-4o-mini'),
            temperature=0,
            api_key=config.get('api_key')
        )
        self.confidence_threshold = config.get('confidence_threshold', 0.7)
        
        # Initialize output parser
        self.output_parser = PydanticOutputParser(pydantic_object=QueryAnalysis)
        
        # Define routing prompt
        self.routing_prompt = self._create_routing_prompt()
    
    def _create_routing_prompt(self) -> ChatPromptTemplate:
        """Create the routing prompt template.
        
        Returns:
            ChatPromptTemplate for routing
        """
        template = """You are an intelligent medical query router. Analyze the user's query and determine the best agent to handle it.

Available intents:
- lab_value: Queries about specific lab values, trends, or lab results
- summary: Requests for medical summaries, patient overviews, or comprehensive assessments
- fact_lookup: Specific fact-finding questions about medications, conditions, or procedures
- normalization: Questions about units, reference ranges, or conversions
- composite: Complex queries requiring multiple agents or orchestration

Available section types:
- Labs: Lab reports, test results, panels
- Intake: Patient intake forms, medical history, assessments
- Protocol: Lab protocols, reference ranges, guidelines

Analyze the following query and provide routing information:

Query: {query}

{format_instructions}

Consider:
1. What is the user asking for? (lab values, summary, specific facts, etc.)
2. What type of medical information is needed?
3. What is your confidence in this classification?
4. Are there any specific entities (patient IDs, dates, test names) mentioned?
5. Does this require table analysis (lab values) or text analysis?

Respond with the routing analysis in the specified format."""

        return ChatPromptTemplate.from_template(template)
    
    def route_query(self, query: str, context: Optional[Dict[str, Any]] = None) -> QueryAnalysis:
        """Route a query to the appropriate agent.
        
        Args:
            query: User query
            context: Optional context information
            
        Returns:
            QueryAnalysis with routing information
        """
        try:
            # Prepare prompt
            prompt = self.routing_prompt.format_prompt(
                query=query,
                format_instructions=self.output_parser.get_format_instructions()
            )
            
            # Get routing decision
            response = self.routing_model.invoke(prompt.to_messages())
            
            # Parse response
            routing_analysis = self.output_parser.parse(response.content)
            
            # Validate confidence
            if routing_analysis.confidence < self.confidence_threshold:
                # Fallback to composite routing for low confidence
                routing_analysis.intent = "composite"
                routing_analysis.confidence = 0.5
            
            # Extract additional context from query
            self._extract_query_context(query, routing_analysis)
            
            return routing_analysis
            
        except Exception as e:
            raise RoutingError(f"Error routing query: {str(e)}")
    
    def _extract_query_context(self, query: str, analysis: QueryAnalysis) -> None:
        """Extract additional context from the query.
        
        Args:
            query: User query
            analysis: QueryAnalysis object to update
        """
        # Extract patient ID
        patient_patterns = [
            r'patient\s+([A-Z]\d+)',
            r'P(\d+)',
            r'patient\s+(\d+)',
        ]
        
        for pattern in patient_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                analysis.patient_id = match.group(1)
                break
        
        # Extract date ranges
        date_patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s*[-–]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})\s*[-–]\s*(\d{4}[/-]\d{1,2}[/-]\d{1,2})',
            r'last\s+(\d+)\s+(?:months?|weeks?|days?)',
            r'past\s+(\d+)\s+(?:months?|weeks?|days?)',
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                if 'last' in pattern or 'past' in pattern:
                    # Relative date range
                    amount = int(match.group(1))
                    unit = match.group(2) if len(match.groups()) > 1 else 'months'
                    end_date = datetime.now()
                    
                    if 'month' in unit:
                        start_date = end_date - timedelta(days=amount * 30)
                    elif 'week' in unit:
                        start_date = end_date - timedelta(weeks=amount)
                    else:
                        start_date = end_date - timedelta(days=amount)
                    
                    analysis.date_range = (start_date, end_date)
                else:
                    # Absolute date range
                    try:
                        start_date = self._parse_date(match.group(1))
                        end_date = self._parse_date(match.group(2))
                        if start_date and end_date:
                            analysis.date_range = (start_date, end_date)
                    except:
                        pass
                break
        
        # Extract section types
        section_keywords = {
            'labs': ['lab', 'test', 'result', 'panel', 'blood', 'chemistry'],
            'intake': ['intake', 'history', 'assessment', 'symptoms', 'medications'],
            'protocol': ['protocol', 'reference', 'range', 'guideline', 'normal']
        }
        
        query_lower = query.lower()
        for section, keywords in section_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                analysis.section_types.append(section)
        
        # Extract entities
        entity_patterns = [
            r'\b(?:LDL|HDL|triglycerides|glucose|A1C|hemoglobin|cholesterol)\b',
            r'\b(?:metformin|insulin|aspirin|statin|beta.?blocker)\b',
            r'\b(?:diabetes|hypertension|hyperlipidemia|anemia|thyroid)\b',
        ]
        
        for pattern in entity_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            analysis.entities.extend(matches)
        
        # Determine if table QA is needed
        table_qa_keywords = ['trend', 'level', 'value', 'result', 'panel', 'test']
        analysis.requires_table_qa = any(keyword in query_lower for keyword in table_qa_keywords)
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse date string to datetime object.
        
        Args:
            date_str: Date string
            
        Returns:
            Parsed datetime or None
        """
        date_formats = [
            '%m/%d/%Y', '%m-%d-%Y',
            '%Y/%m/%d', '%Y-%m-%d',
            '%m/%d/%y', '%m-%d-%y',
            '%B %d, %Y', '%b %d, %Y'
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue
        
        return None
    
    def get_agent_sequence(self, analysis: QueryAnalysis) -> List[str]:
        """Get the sequence of agents to execute for a query.
        
        Args:
            analysis: Query analysis
            
        Returns:
            List of agent names in execution order
        """
        if analysis.intent == "composite":
            # Determine agent sequence based on query complexity
            agents = []
            
            if analysis.requires_table_qa:
                agents.append("table_qa")
            
            if "summary" in analysis.intent or "overview" in analysis.intent:
                agents.append("summary")
            
            if analysis.entities:
                agents.append("search")
            
            if any(word in analysis.intent.lower() for word in ["unit", "range", "normal", "reference"]):
                agents.append("normalize")
            
            # Ensure we have at least one agent
            if not agents:
                agents = ["search", "summary"]
            
            return agents
        
        else:
            # Single agent routing
            agent_mapping = {
                "lab_value": ["table_qa"],
                "summary": ["summary"],
                "fact_lookup": ["search"],
                "normalization": ["normalize"]
            }
            
            return agent_mapping.get(analysis.intent, ["search"])
    
    def should_orchestrate(self, analysis: QueryAnalysis) -> bool:
        """Determine if multiple agents should be orchestrated.
        
        Args:
            analysis: Query analysis
            
        Returns:
            True if orchestration is needed
        """
        return (
            analysis.intent == "composite" or
            len(self.get_agent_sequence(analysis)) > 1 or
            analysis.confidence < self.confidence_threshold
        )
    
    def get_execution_plan(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        """Get detailed execution plan for the query.
        
        Args:
            analysis: Query analysis
            
        Returns:
            Execution plan dictionary
        """
        agent_sequence = self.get_agent_sequence(analysis)
        
        plan = {
            'intent': analysis.intent,
            'confidence': analysis.confidence,
            'requires_orchestration': self.should_orchestrate(analysis),
            'agent_sequence': agent_sequence,
            'filters': {},
            'context': {}
        }
        
        # Add metadata filters
        if analysis.patient_id:
            plan['filters']['patient_id'] = analysis.patient_id
        
        if analysis.date_range:
            plan['filters']['date_range'] = analysis.date_range
        
        if analysis.section_types:
            plan['filters']['section_types'] = analysis.section_types
        
        # Add context information
        if analysis.entities:
            plan['context']['entities'] = analysis.entities
        
        if analysis.requires_table_qa:
            plan['context']['table_qa_required'] = True
        
        return plan
    
    def validate_routing(self, analysis: QueryAnalysis) -> bool:
        """Validate that routing analysis is complete and reasonable.
        
        Args:
            analysis: Query analysis to validate
            
        Returns:
            True if routing is valid
        """
        # Check required fields
        if not analysis.intent:
            return False
        
        if analysis.confidence < 0 or analysis.confidence > 1:
            return False
        
        # Check intent validity
        valid_intents = ["lab_value", "summary", "fact_lookup", "normalization", "composite"]
        if analysis.intent not in valid_intents:
            return False
        
        # Check date range validity
        if analysis.date_range:
            start_date, end_date = analysis.date_range
            if start_date and end_date and start_date > end_date:
                return False
        
        return True
    
    def get_fallback_routing(self, query: str) -> QueryAnalysis:
        """Get fallback routing when primary routing fails.
        
        Args:
            query: User query
            
        Returns:
            Fallback QueryAnalysis
        """
        # Simple keyword-based fallback
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['lab', 'test', 'result', 'value']):
            intent = "lab_value"
        elif any(word in query_lower for word in ['summary', 'overview', 'status']):
            intent = "summary"
        elif any(word in query_lower for word in ['unit', 'range', 'normal']):
            intent = "normalization"
        else:
            intent = "fact_lookup"
        
        return QueryAnalysis(
            intent=intent,
            confidence=0.5,
            patient_id=None,
            date_range=None,
            section_types=[],
            entities=[],
            requires_table_qa=False
        )


"""
Metadata filtering for efficient search
"""
from typing import Optional, List, Dict
from datetime import datetime, timedelta
import re

class MetadataFilterExtractor:
    """Extract filters from natural language queries"""
    
    def extract_filters(self, query: str) -> Dict:
        """
        Extract metadata filters from query
        
        Examples:
            "What did John say?" → {'contact_name': 'John'}
            "Messages from last week" → {'start_date': '2024-01-15'}
        """
        filters = {}
        remaining_query = query
        
        # Extract contact names
        contact = self._extract_contact(query)
        if contact:
            filters['contact_name'] = contact
            remaining_query = remaining_query.replace(contact, '')
        
        # Extract dates
        date_filter = self._extract_date(query)
        if date_filter:
            filters.update(date_filter)
            for phrase in ['last week', 'yesterday', 'today', 'last month']:
                remaining_query = remaining_query.replace(phrase, '')
        
        # Clean up remaining query
        filters['semantic_query'] = remaining_query.strip()
        
        return filters
    
    def _extract_contact(self, query: str) -> Optional[str]:
        """Extract contact name from query"""
        patterns = [
            r'(?:from|by)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:said|sent|wrote)',
            r'(?:with|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query)
            if match:
                return match.group(1)
        
        return None
    
    def _extract_date(self, query: str) -> Dict:
        """Extract date range from query"""
        query_lower = query.lower()
        today = datetime.now().date()
        
        date_map = {
            'today': 0,
            'yesterday': 1,
            'last week': 7,
            'last month': 30
        }
        
        for phrase, days_ago in date_map.items():
            if phrase in query_lower:
                start_date = today - timedelta(days=days_ago)
                return {'start_date': start_date.isoformat()}
        
        return {}
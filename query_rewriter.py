"""
Query rewriting for better retrieval
"""
from openai import OpenAI

class QueryRewriter:
    def __init__(self, client: OpenAI):
        self.client = client
    
    def rewrite(self, query: str) -> str:
        """Rewrite vague query to be more specific"""
        prompt = f"""You are helping search WhatsApp chats.

User's query: "{query}"

Rewrite to be more specific and searchable:
- Include relevant keywords
- Preserve names and dates
- Remove filler words

Return only the rewritten query."""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=100
        )
        
        return response.choices[0].message.content.strip()
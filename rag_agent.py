from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from typing import List, Dict, TypedDict, Annotated
import operator
from config import Config


class GraphState(TypedDict):
    """State for LangGraph agent"""
    query: str
    search_results: List[Dict]
    context: str
    answer: str
    metadata: Dict
    conversation_history: Annotated[List, operator.add]


class WhatsAppRAGAgent:
    """
    Advanced RAG agent using LangGraph for WhatsApp chat analysis
    
    Features:
    - Conversational memory
    - Query rewriting
    - Context-aware retrieval
    - Structured responses
    - Analytics generation
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        
        
        
        # ✅ ADD THESE (after line 42)
        try:
            from cache import RAGCache
            from query_rewriter import QueryRewriter
            from openai import OpenAI
            
            self.cache = RAGCache(Config.CACHE_DIR)
            self.query_rewriter = QueryRewriter(OpenAI(api_key=Config.OPENAI_API_KEY))
            print("✓ Cache and query rewriter initialized")
        except Exception as e:
            print(f"⚠ Optional components not loaded: {e}")
            self.cache = None
            self.query_rewriter = None
        
        # Initialize ChatOpenAI
        self.llm = ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            openai_api_key=Config.OPENAI_API_KEY,
            max_tokens=4000
        )
        
        # Initialize LangGraph workflow
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()
        
        # Conversation memory
        self.conversation_history = []
        
        print(f"✓ RAG Agent initialized with {Config.LLM_MODEL}")
    
    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow for RAG"""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("retrieve", self._retrieve_context)
        workflow.add_node("generate", self._generate_answer)
        
        # Define edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        return workflow
    
    def _retrieve_context(self, state: GraphState) -> Dict:
        """Retrieve relevant context from vector store"""
        query = state["query"]
        
        # ✅ ADD THIS - Check cache FIRST (add after line 70)
        if hasattr(self, 'cache'):
            cached = self.cache.get_query_result(f"retrieve_{query}")
            if cached:
                print("✓ Cache hit!")
                return cached
        
        # ✅ ADD THIS - Query rewriting (add after cache check)
        original_query = query
        if hasattr(self, 'query_rewriter') and Config.ENABLE_QUERY_REWRITING:
            try:
                query = self.query_rewriter.rewrite(query)
                print(f"Query rewritten: '{original_query}' → '{query}'")
            except Exception as e:
                print(f"⚠ Query rewriting failed: {e}")
                query = original_query
        
        # Check if vector store is initialized
        if not self.vector_store:
            return {
                "search_results": [],
                "context": "Vector store not initialized. Please add documents first."
            }
        
        try:
            doc_count = self.vector_store.get_collection_count()
            print(f"✓ Retrieving from vector store with {doc_count} documents")
            
            if doc_count == 0:
                return {
                    "search_results": [],
                    "context": "Vector store is empty. Please add documents first."
                }
        except Exception as e:
            print(f"⚠ Error checking vector store: {e}")
        
        # Perform semantic search
        try:
            results = self.vector_store.search_with_scores(
            query=query,
            n_results=20  # Changed from 5 to 20
    )
        except Exception as e:
            print(f"❌ Error during search: {e}")
            return {
                "search_results": [],
                "context": f"Error during search: {str(e)}"
            }
        
        # Format search results
        try:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            
            # Extract documents
            docs = [doc for doc, score in results]
            
            # Rerank
            pairs = [[query, doc.page_content] for doc in docs]
            rerank_scores = reranker.predict(pairs)
            
            # Sort by rerank scores and take top 5
            reranked = sorted(zip(docs, rerank_scores), key=lambda x: x[1], reverse=True)
            final_results = [(doc, 1-score) for doc, score in reranked[:5]]  # Keep top 5 after reranking
            
            print(f"✓ Reranked {len(results)} → {len(final_results)} results")
        except Exception as e:
            # Fallback to original top 5 if reranking fails
            print(f"⚠ Reranking failed: {e}, using top 5")
            final_results = results[:5]

        # Format search results
        search_results = []
        context_parts = []

        for i, (doc, score) in enumerate(final_results):
            search_results.append({
                'content': doc.page_content,
                'metadata': doc.metadata,
                'score': float(score)
            })
            
            context_parts.append(f"[Source {i+1}] (Relevance: {1-score:.2f})\n{doc.page_content}\n")

        context = "\n".join(context_parts)

        # ✅ Build result and cache it
        result = {
            "search_results": search_results,
            "context": context
        }

        # Save to cache
        if hasattr(self, 'cache'):
            self.cache.set_query_result(f"retrieve_{query}", result)

        return result
    
    def _generate_answer(self, state: GraphState) -> Dict:
        """Generate answer using LLM"""
        query = state["query"]
        context = state["context"]
        
        # Build prompt
        system_prompt = """You are an expert WhatsApp chat analyzer assistant. Your role is to help users understand and analyze their WhatsApp conversations.

**Your Capabilities:**
- Answer questions about specific conversations, contacts, and messages
- Analyze communication patterns, trends, and behaviors
- Provide insights about message frequency, timing, and content
- Extract information about URLs, media, and mentions
- Compare conversations across different time periods
- Identify most active contacts and groups

**Important Guidelines:**
1. **Base answers ONLY on the provided context** - Do not make assumptions or use external knowledge
2. **Be specific and precise** - Reference actual data from conversations when possible
3. **Handle multiple languages** - The chats may contain English, Hindi, Tamil, emojis, and other languages
4. **Acknowledge media messages** - Note when conversations include images, audio, or video
5. **Provide context** - Include timestamps, contact names, and conversation types
6. **Be analytical** - When asked about patterns, provide quantitative insights
7. **If information is insufficient**, clearly state what's missing and offer alternatives

**Response Format:**
- Start with a direct answer to the question
- Provide supporting details from the context
- Include relevant statistics or patterns if applicable
- Be conversational and helpful, not robotic"""

        user_prompt = f"""Based on the WhatsApp chat data below, please answer this question:

**Question:** {query}

**Context from WhatsApp Chats:**
{context}

**Instructions:**
- Provide a clear, well-structured answer
- Reference specific messages, contacts, or time periods when relevant
- If the context doesn't contain enough information, say so clearly
- Be helpful and insightful in your analysis"""

        # Create messages
        messages = [
            SystemMessage(content=system_prompt)
        ]
        
        # Add conversation history for context
        if hasattr(self, 'conversation_history') and self.conversation_history:
            for msg in self.conversation_history[-10:]:
                if msg['role'] == 'user':
                    messages.append(HumanMessage(content=msg['content']))
                else:
                    messages.append(AIMessage(content=msg['content']))
        
        # Add current query
        messages.append(HumanMessage(content=user_prompt))
        
        # Generate response
        
        
        response = self.llm.invoke(messages)
        answer = response.content
        
        # CHECK FAITHFULNESS (new)
        try:
            from openai import OpenAI
            client = OpenAI(api_key=Config.OPENAI_API_KEY)
            
            faith_prompt = f"""Is this answer supported by the context? Return JSON.

    Context: {context[:2000]}
    Answer: {answer}

    JSON: {{"faithfulness_score": 0.0-1.0}}"""

            faith_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": faith_prompt}],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            import json
            faith_result = json.loads(faith_response.choices[0].message.content)
            faith_score = faith_result.get('faithfulness_score', 0.8)
            
            # If low faithfulness, regenerate with strict prompt
            if faith_score < 0.7:
                print(f"⚠ Low faithfulness ({faith_score:.2f}), regenerating with strict prompt")
                
                strict_prompt = f"""Answer using ONLY the context. Do not add anything not stated.

    Context: {context}
    Question: {query}

    If not in context, say "I don't have that information."
    Answer:"""
                
                strict_messages = [
                    SystemMessage(content="You are a strict WhatsApp analyzer. Use ONLY provided context."),
                    HumanMessage(content=strict_prompt)
                ]
                
                strict_response = self.llm.invoke(strict_messages)
                answer = strict_response.content
        
        except Exception as faith_err:
            print(f"⚠ Faithfulness check failed: {faith_err}")
            faith_score = None
        
        # Extract metadata from search results
        metadata = {
            'sources_used': len(state["search_results"]),
            'contacts_mentioned': self._extract_contacts(state["search_results"]),
            'time_range': self._extract_time_range(state["search_results"]),
            'faithfulness_score': faith_score  # NEW
        }
        
        return {
            "answer": answer,
            "metadata": metadata
        }
    
    def _extract_contacts(self, search_results: List[Dict]) -> List[str]:
        """Extract unique contacts from search results"""
        contacts = set()
        for result in search_results:
            metadata = result.get('metadata', {})
            if 'contact_name' in metadata:
                contacts.add(metadata['contact_name'])
        return list(contacts)
    
    def _extract_time_range(self, search_results: List[Dict]) -> Dict:
        """Extract time range from search results"""
        times = []
        for result in search_results:
            metadata = result.get('metadata', {})
            if 'start_time' in metadata:
                times.append(metadata['start_time'])
            if 'end_time' in metadata:
                times.append(metadata['end_time'])
        
        if times:
            return {
                'earliest': min(times),
                'latest': max(times)
            }
        return {}
    
    def generate_answer(self, query: str, use_conversation_history: bool = True) -> Dict:
        """Generate answer for a query"""
        
        # ✅ EXPANDED: Comprehensive metadata/analytics detection
        analytics_keywords = [
            # Data structure queries
            'chat_type', 'chat type', 'chat types', 'message type', 'message types',
            'type of chat', 'types of message', 'kind of chat', 'category',
            
            # Count/Statistics queries
            'how many', 'count', 'total', 'number of', 'amount of',
            'statistics', 'stats', 'overview', 'summary', 'breakdown',
            
            # Ranking/Comparison queries
            'most', 'top', 'highest', 'least', 'lowest', 'bottom',
            'active', 'popular', 'frequent', 'common', 'rare',
            'compare', 'comparison', 'versus', 'vs', 'difference between',
            
            # Contact/People queries
            'unique contacts', 'all contacts', 'list contacts', 'contacts',
            'participants', 'members', 'people', 
            
            # Temporal/Date queries
            'date range', 'time range', 'when', 'first message', 'last message',
            'recent', 'old', 'duration', 'period', 'timeframe',
            
            # Aggregation queries
            'average', 'mean', 'median', 'sum', 'percentage', 'percent',
            'ratio', 'proportion', 'distribution',
            
            
            # Message content type queries
            'media', 'image', 'video', 'audio', 'document',
            'text message', 'link', 'url',
            
            # Analytics terms
            'analytics', 'report', 'insights', 'metrics', 'data',
            'analyze', 'analysis', 'pattern', 'trend',
            
            # List/Enumeration queries
            'list all', 'show all', 'what are', 'which are',
            'enumerate', 'display all',
            
            
        ]
        
        query_lower = query.lower()
        is_analytics_query = any(keyword in query_lower for keyword in analytics_keywords)
        
        if is_analytics_query and hasattr(self, 'analytics_data'):
            # Answer from analytics data, not RAG
            return self._answer_from_analytics(query)
        # Check if vector store is initialized
        if not self.vector_store:
            return {
                'answer': "I encountered an error: Vector store not initialized. Please add documents first.",
                'sources': [],
                'metadata': {},
                'query': query
            }
        
        try:
            doc_count = self.vector_store.get_collection_count()
            if doc_count == 0:
                return {
                    'answer': "I encountered an error: Vector store is empty. Please add documents first.",
                    'sources': [],
                    'metadata': {},
                    'query': query
                }
            print(f"✓ Using vector store with {doc_count} documents for query: {query}")
        except Exception as e:
            return {
                'answer': f"I encountered an error checking vector store: {str(e)}",
                'sources': [],
                'metadata': {},
                'query': query
            }
        
        # Prepare initial state
        initial_state = {
            "query": query,
            "search_results": [],
            "context": "",
            "answer": "",
            "metadata": {},
            "conversation_history": self.conversation_history if use_conversation_history else []
        }
        
        # Run workflow
        try:
            result = self.app.invoke(initial_state)
            
            # Update conversation history
            self.conversation_history.append({
                "role": "user",
                "content": query
            })
            self.conversation_history.append({
                "role": "assistant",
                "content": result["answer"]
            })
            
            # Keep only last 10 exchanges
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            return {
                'answer': result["answer"],
                'sources': result["search_results"],
                'metadata': result["metadata"],
                'query': query
            }
        
        except Exception as e:
            return {
                'answer': f"I encountered an error: {str(e)}",
                'sources': [],
                'metadata': {},
                'query': query
            }
    def _answer_from_analytics(self, query: str) -> Dict:
        """Answer metadata questions using comprehensive analytics data"""
        
        # ✅ DEBUG LOGGING - Let's see what we actually have!
        print("\n" + "="*70)
        print("🔍 DEBUG: ANALYTICS DATA INSPECTION")
        print("="*70)
        print(f"Has analytics_data attribute: {hasattr(self, 'analytics_data')}")
        
        if hasattr(self, 'analytics_data'):
            print(f"analytics_data type: {type(self.analytics_data)}")
            print(f"analytics_data is empty: {not bool(self.analytics_data)}")
            print(f"\nTop-level keys in analytics_data:")
            print(list(self.analytics_data.keys()) if isinstance(self.analytics_data, dict) else "NOT A DICT!")
            
            if isinstance(self.analytics_data, dict):
                print(f"\n📊 Checking for 'chat_types':")
                print(f"  - In root: {'chat_types' in self.analytics_data}")
                print(f"  - Value: {self.analytics_data.get('chat_types', 'NOT FOUND')}")
                
                print(f"\n📊 Checking for 'overview' key:")
                print(f"  - Has 'overview': {'overview' in self.analytics_data}")
                if 'overview' in self.analytics_data:
                    overview = self.analytics_data.get('overview', {})
                    print(f"  - Keys in overview: {list(overview.keys()) if isinstance(overview, dict) else 'NOT A DICT'}")
                    print(f"  - chat_types in overview: {overview.get('chat_types', 'NOT FOUND')}")
                
                print(f"\n🔑 ALL DATA KEYS:")
                for key in self.analytics_data.keys():
                    value = self.analytics_data[key]
                    print(f"  - {key}: {type(value).__name__} = {str(value)[:100]}")
        
        print("="*70 + "\n")
        
        # Build comprehensive analytics context
        overview = self.analytics_data.get('overview', {}) if self.analytics_data else {}
        contact_patterns = self.analytics_data.get('contact_patterns', {})
        message_patterns = self.analytics_data.get('message_patterns', {})
        temporal_patterns = self.analytics_data.get('temporal_patterns', {})
        
        analytics_context = f"""
            📊 WHATSAPP DATA ANALYTICS SUMMARY
            {'='*60}

            OVERVIEW:
            - Total Messages: {overview.get('total_messages', 0):,}
            - Unique Contacts: {overview.get('unique_contacts', 0)}
            - Date Range: {overview.get('date_range', {}).get('start', 'N/A')} to {overview.get('date_range', {}).get('end', 'N/A')}
            - Duration: {overview.get('date_range', {}).get('duration_days', 0)} days

            CHAT TYPES:
            {self._format_dict(overview.get('chat_types', {}))}

            MESSAGE TYPES:
            {self._format_dict(overview.get('message_types', {}))}

            DIRECTION SPLIT:
            {self._format_dict(overview.get('direction_split', {}))}

            TOP 10 CONTACTS BY MESSAGE COUNT:
            {self._format_dict(contact_patterns.get('top_contacts', {}))}

            GROUP CHATS:
            {', '.join(overview.get('group_chats', [])[:10])}
            {'...' if len(overview.get('group_chats', [])) > 10 else ''}

            INDIVIDUAL CHATS:
            {', '.join(overview.get('individual_chats', [])[:10])}
            {'...' if len(overview.get('individual_chats', [])) > 10 else ''}

            MESSAGE TYPE DISTRIBUTION:
            {self._format_dict(message_patterns.get('message_type_distribution', {}))}

            TEMPORAL PATTERNS:
            - Peak Hour: {temporal_patterns.get('peak_hour', 'N/A')}
            - Most Active Day: {temporal_patterns.get('most_active_day', 'N/A')}
            {'='*60}
            """
        
        # Enhanced system prompt
        system_prompt = """You are a WhatsApp data analytics assistant. Your role is to answer questions about chat statistics, metadata, and patterns using the provided analytics data.

    IMPORTANT GUIDELINES:
    1. **Use ONLY the analytics data provided** - do not make up numbers or information
    2. **Be precise and specific** - cite exact numbers when available
    3. **Format answers clearly** - use bullet points or tables when showing multiple items
    4. **Highlight key insights** - point out interesting patterns or anomalies
    5. **Be comprehensive** - if multiple chat types exist, mention ALL of them
    6. **Use proper formatting** - make numbers readable with commas (e.g., 8,550 not 8550)

    RESPONSE STYLE:
    - Start with a direct answer to the question
    - Provide supporting details from the analytics
    - Include relevant percentages or comparisons when helpful
    - Keep responses concise but complete"""

        user_prompt = f"""Based on the WhatsApp analytics data below, please answer this question:

    **Question:** {query}

    **Analytics Data:**
    {analytics_context}

    **Instructions:**
    - Answer using ONLY the data provided above
    - If the data doesn't contain the exact information requested, provide the closest relevant data available
    - Be specific, accurate, and comprehensive"""

        # Generate answer
        messages = [
            SystemMessage(content=system_prompt)
        ]
        
        # Add conversation history
        if hasattr(self, 'conversation_history') and self.conversation_history:
            for msg in self.conversation_history[-10:]:
                if msg['role'] == 'user':
                    messages.append(HumanMessage(content=msg['content']))
                else:
                    messages.append(AIMessage(content=msg['content']))
        
        # Add current query
        messages.append(HumanMessage(content=user_prompt))
        
        try:
            response = self.llm.invoke(messages)
            
            return {
                'answer': response.content,
                'sources': [],
                'metadata': {
                    'source': 'analytics',
                    'data_type': 'metadata_query',
                    'analytics_used': True
                },
                'query': query
            }
        
        except Exception as e:
            return {
                'answer': f"I encountered an error while analyzing the data: {str(e)}",
                'sources': [],
                'metadata': {'source': 'analytics', 'error': True},
                'query': query
            }
    
    def generate_analytics_report(self, analytics_data: Dict) -> str:
        """Generate a comprehensive analytics report using LLM"""
        
        prompt = f"""Generate a comprehensive analytics report for this WhatsApp chat data:

**Overview:**
- Total Messages: {analytics_data['overview'].get('total_messages', 0)}
- Date Range: {analytics_data['overview'].get('date_range', {}).get('start')} to {analytics_data['overview'].get('date_range', {}).get('end')}
- Duration: {analytics_data['overview'].get('date_range', {}).get('duration_days', 0)} days
- Unique Contacts: {analytics_data['overview'].get('unique_contacts', 0)}

**Temporal Patterns:**
{self._format_dict(analytics_data.get('temporal_patterns', {}))}

**Contact Patterns:**
{self._format_dict(analytics_data.get('contact_patterns', {}))}

**Message Patterns:**
{self._format_dict(analytics_data.get('message_patterns', {}))}

**Engagement Metrics:**
{self._format_dict(analytics_data.get('engagement_metrics', {}))}

Please provide:
1. A brief executive summary (2-3 sentences)
2. Key insights about communication patterns
3. Notable trends or interesting findings
4. Recommendations based on the data

Keep the report concise but insightful."""

        try:
            messages = [
                SystemMessage(content="You are a data analyst specializing in communication patterns and WhatsApp analytics."),
            
            ]
            if hasattr(self, 'conversation_history') and self.conversation_history:
                for msg in self.conversation_history[-10:]:
                    if msg['role'] == 'user':
                        messages.append(HumanMessage(content=msg['content']))
                    else:
                        messages.append(AIMessage(content=msg['content']))

            messages.append(HumanMessage(content=prompt))
            
            response = self.llm.invoke(messages)
            return response.content
        
        except Exception as e:
            return f"Could not generate analytics report: {str(e)}"
    
    def _format_dict(self, data: Dict, indent: int = 0) -> str:
        """Format dictionary for display"""
        lines = []
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append("  " * indent + f"{key}:")
                lines.append(self._format_dict(value, indent + 1))
            elif isinstance(value, list):
                lines.append("  " * indent + f"{key}: {', '.join(map(str, value[:5]))}")
            else:
                lines.append("  " * indent + f"{key}: {value}")
        return "\n".join(lines)
    
    def answer_with_context(self, query: str, context_filter: Dict = None) -> Dict:
        """
        Answer query with additional context filtering
        
        Args:
            query: User's question
            context_filter: Metadata filters (e.g., {'contact_name': 'John', 'chat_type': 'Group'})
        """
        # If filter provided, do filtered search
        if context_filter:
            results = self.vector_store.search_with_scores(
                query=query,
                n_results=5,
                filter_dict=context_filter
            )
            
            # Build context
            context_parts = []
            search_results = []
            
            for i, (doc, score) in enumerate(results):
                search_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'score': float(score)
                })
                context_parts.append(f"[Source {i+1}]\n{doc.page_content}\n")
            
            context = "\n".join(context_parts)
            
            # Generate answer
            system_prompt = "You are a WhatsApp chat analyzer. Answer questions based ONLY on the provided filtered context."
            user_prompt = f"Question: {query}\n\nFiltered Context:\n{context}\n\nProvide a detailed answer based on this specific filtered data."
            
            messages = [
                SystemMessage(content=system_prompt)
            ]
            
            # Add conversation history for follow-up context
            if hasattr(self, 'conversation_history') and self.conversation_history:
                for msg in self.conversation_history[-10:]:
                    if msg['role'] == 'user':
                        messages.append(HumanMessage(content=msg['content']))
                    else:
                        messages.append(AIMessage(content=msg['content']))
            
            # Add current query
            messages.append(HumanMessage(content=user_prompt))
            
            try:
                response = self.llm.invoke(messages)
                
                return {
                    'answer': response.content,
                    'sources': search_results,
                    'metadata': {
                        'filter_applied': context_filter,
                        'sources_used': len(search_results)
                    },
                    'query': query
                }
            except Exception as e:
                return {
                    'answer': f"Error: {str(e)}",
                    'sources': [],
                    'metadata': {},
                    'query': query
                }
        else:
            # Use normal workflow
            return self.generate_answer(query)
    
    def clear_conversation_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        print("✓ Conversation history cleared")
    
    def get_suggested_questions(self, analytics_data: Dict) -> List[str]:
        """Generate suggested questions based on the data"""
        
        # Build prompt for question generation
        prompt = f"""Based on this WhatsApp chat data summary, generate 8 interesting and insightful questions a user might want to ask:

**Data Summary:**
- Total Messages: {analytics_data['overview'].get('total_messages', 0)}
- Unique Contacts: {analytics_data['overview'].get('unique_contacts', 0)}
- Top Contacts: {list(analytics_data['contact_patterns'].get('top_contacts', {}).keys())[:5]}
- Message Types: {list(analytics_data['message_patterns'].get('message_type_distribution', {}).keys())}

Generate questions that:
1. Analyze communication patterns
2. Compare contacts or time periods
3. Identify trends
4. Extract specific information
5. Explore engagement metrics

Format: Return exactly 8 questions, one per line, without numbering or bullet points."""

        try:
            messages = [
                SystemMessage(content="You are an assistant that helps users explore their WhatsApp chat data."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            questions = [q.strip() for q in response.content.split('\n') if q.strip() and not q.strip()[0].isdigit()]
            return questions[:8]
        
        except Exception as e:
            # Return default questions if generation fails
            return [
                "Who are my most active contacts?",
                "What time of day do I message the most?",
                "How many messages do I send vs receive?",
                "Which groups am I most active in?",
                "What are the most common topics discussed?",
                "Show me conversations from last week",
                "How has my messaging activity changed over time?",
                "Which contacts send me the most media?"
            ]
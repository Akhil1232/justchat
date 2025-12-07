import pandas as pd
from typing import List, Dict, Tuple, Optional
import re
from datetime import datetime, timedelta
from collections import defaultdict
import hashlib
from config import Config



class WhatsAppProcessor:
    """
    Production-ready WhatsApp chat processor with:
    - Conversation threading
    - Message type detection
    - URL and mention extraction
    - Time-based segmentation
    - Rich metadata
    - Multi-language support
    """
    
    def __init__(self):
        self.data = None
        self.metadata = {}
        self.conversations = []
        
    def load_file(self, file_path: str) -> pd.DataFrame:
        """Load WhatsApp CSV with proper encoding handling"""
        try:
            # Try UTF-8 first
            self.data = pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                # Fall back to latin-1
                self.data = pd.read_csv(file_path, encoding='latin-1')
            except Exception as e:
                # Try other encodings
                for encoding in ['cp1252', 'iso-8859-1', 'utf-16']:
                    try:
                        self.data = pd.read_csv(file_path, encoding=encoding)
                        break
                    except:
                        continue
                else:
                    raise Exception(f"Could not load CSV with any encoding: {str(e)}")
        
        # Validate required columns
        required_columns = ['Date_Time', 'Contact_Name', 'Message_Content']
        missing = [col for col in required_columns if col not in self.data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Parse datetime
        self.data['Date_Time'] = pd.to_datetime(self.data['Date_Time'], errors='coerce')
        
        # Remove rows with invalid datetime
        self.data = self.data.dropna(subset=['Date_Time'])
        
        # Sort by datetime
        self.data = self.data.sort_values('Date_Time').reset_index(drop=True)
        # 🚫 Remove media-only placeholder messages
        before = len(self.data)
        self.data = self.data[~self.data['Message_Content'].astype(str).str.match(r'^\[Media|^\[Encrypted|^\[Media/No Text\]')]
        after = len(self.data)
        print(f"🧹 Removed {before - after} media placeholder messages")

        
        # Extract metadata
        self._extract_metadata()
        
        print(f"✓ Loaded {len(self.data)} messages from WhatsApp chat")
        
        return self.data
    
    def _extract_metadata(self):
        """Extract comprehensive metadata from WhatsApp data"""
        self.metadata = {
            'total_messages': len(self.data),
            'date_range': {
                'start': self.data['Date_Time'].min(),
                'end': self.data['Date_Time'].max(),
                'duration_days': (self.data['Date_Time'].max() - self.data['Date_Time'].min()).days
            },
            'unique_contacts': self.data['Contact_Name'].nunique(),
            'contacts': self.data['Contact_Name'].value_counts().to_dict(),
            'message_types': self.data['Message_Type'].value_counts().to_dict() if 'Message_Type' in self.data.columns else {},
            'chat_types': self.data['Chat_Type'].value_counts().to_dict() if 'Chat_Type' in self.data.columns else {},
            'direction_split': self.data['Direction'].value_counts().to_dict() if 'Direction' in self.data.columns else {},
            'group_chats': self.data[self.data['Chat_Type'] == 'Group']['Contact_Name'].unique().tolist() if 'Chat_Type' in self.data.columns else [],
            'individual_chats': self.data[self.data['Chat_Type'] == 'Individual']['Contact_Name'].unique().tolist() if 'Chat_Type' in self.data.columns else []
        }
    
    def _extract_urls(self, text: str) -> List[str]:
        """Extract URLs from message content"""
        if pd.isna(text) or text == '':
            return []
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.findall(url_pattern, str(text))
    
    def _extract_mentions(self, text: str) -> List[str]:
        """Extract @mentions from message content"""
        if pd.isna(text) or text == '':
            return []
        mention_pattern = r'@\d{10,15}'
        return re.findall(mention_pattern, str(text))
    
    def _extract_emojis(self, text: str) -> List[str]:
        """Extract emojis from message content"""
        if pd.isna(text):
            return []
        emoji_pattern = re.compile("["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map symbols
            u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE)
        return emoji_pattern.findall(str(text))
    
    def _is_media_message(self, text: str) -> bool:
        """Check if message is media-only"""
        if pd.isna(text):
            return True
        text_str = str(text).strip()
        return text_str in ['[Media/No Text]', ''] or text_str.startswith('[Media') or text_str.startswith('[Encrypted')
    
    def _segment_conversations(self, time_gap_minutes: int = None) -> List[List[int]]:
        """
        Segment messages into conversations based on time gaps and contacts
        Returns list of conversation segments (each segment is list of indices)
        """
        if time_gap_minutes is None:
            time_gap_minutes = Config.CONVERSATION_TIME_GAP
            
        conversations = []
        current_conversation = []
        
        for i in range(len(self.data)):
            if i == 0:
                current_conversation.append(i)
                continue
            
            curr_time = self.data.iloc[i]['Date_Time']
            prev_time = self.data.iloc[i-1]['Date_Time']
            curr_contact = self.data.iloc[i]['Contact_Name']
            prev_contact = self.data.iloc[i-1]['Contact_Name']
            
            # Check time gap and contact change
            time_diff = (curr_time - prev_time).total_seconds() / 60
            
            # Start new conversation if:
            # 1. Time gap > threshold
            # 2. OR contact changed
            if time_diff > time_gap_minutes or curr_contact != prev_contact:
                if current_conversation:
                    conversations.append(current_conversation)
                current_conversation = [i]
            else:
                current_conversation.append(i)
        
        # Add last conversation
        if current_conversation:
            conversations.append(current_conversation)
        
        return conversations
    
    def prepare_documents(self, 
                         strategy: str = 'conversation',
                         conversation_size: int = None,
                         time_gap_minutes: int = None) -> List[Dict]:
        """
        Prepare documents with multiple chunking strategies
        
        Args:
            strategy: 'conversation' (recommended), 'temporal', or 'hybrid'
            conversation_size: Max messages per conversation chunk
            time_gap_minutes: Gap to consider new conversation
        """
        if self.data is None:
            raise ValueError("No data loaded. Please load a file first.")
        
        if conversation_size is None:
            conversation_size = Config.MAX_MESSAGES_PER_CHUNK
        
        if strategy == 'conversation':
            documents = self._prepare_conversation_documents(conversation_size, time_gap_minutes)
        elif strategy == 'temporal':
            documents = self._prepare_temporal_documents()
        elif strategy == 'hybrid':
            # Combine conversation and temporal
            conv_docs = self._prepare_conversation_documents(conversation_size, time_gap_minutes)
            temp_docs = self._prepare_temporal_documents()
            documents = conv_docs + temp_docs
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        print(f"✓ Prepared {len(documents)} documents using '{strategy}' strategy")
        return documents
    
    def _prepare_conversation_documents(self, max_size: int, time_gap: int) -> List[Dict]:
        """
        RECOMMENDED: Prepare documents as conversation chunks
        Maintains context and flow of conversations
        """
        import sys
        
        print("\n" + "="*60)
        print("🔄 Starting Conversation Document Preparation")
        print("="*60)
        
        conversations = self._segment_conversations(time_gap_minutes=time_gap)
        documents = []
        
        total_conversations = len(conversations)
        total_chunks_estimated = sum((len(conv) + max_size - 1) // max_size for conv in conversations)
        
        print(f"📊 Found {total_conversations} conversations")
        print(f"📦 Estimated {total_chunks_estimated} chunks to create")
        print(f"⚙️  Max messages per chunk: {max_size}")
        print(f"⏱️  Time gap threshold: {time_gap} minutes")
        print("-" * 60)
        
        chunk_counter = 0
        
        for conv_idx, conv_indices in enumerate(conversations):
            # Progress logging
            if (conv_idx + 1) % 50 == 0 or conv_idx == 0:
                progress_pct = (conv_idx + 1) / total_conversations * 100
                print(f"📝 Processing conversation {conv_idx + 1}/{total_conversations} ({progress_pct:.1f}%)")
                sys.stdout.flush()
            
            # Split large conversations into smaller chunks
            for chunk_start in range(0, len(conv_indices), max_size):
                chunk_indices = conv_indices[chunk_start:chunk_start + max_size]
                chunk_messages = self.data.iloc[chunk_indices]
                
                # Build conversation text
                conversation_parts = []
                first_msg = chunk_messages.iloc[0]
                last_msg = chunk_messages.iloc[-1]
                
                contact = first_msg['Contact_Name']
                chat_type = first_msg.get('Chat_Type', 'Unknown')
                
                # Header
                conversation_parts.append(f"CONVERSATION WITH: {contact}")
                conversation_parts.append(f"TYPE: {chat_type}")
                conversation_parts.append(f"TIME RANGE: {first_msg['Date_Time'].strftime('%Y-%m-%d %H:%M')} to {last_msg['Date_Time'].strftime('%Y-%m-%d %H:%M')}")
                conversation_parts.append(f"MESSAGES: {len(chunk_messages)}")
                conversation_parts.append("=" * 50)
                
                # Add individual messages with context
                for i, (idx, msg) in enumerate(chunk_messages.iterrows()):
                    sender = msg.get('Direction', 'Unknown')
                    sender_name = msg.get('Sender_Name', sender)
                    msg_time = msg['Date_Time'].strftime('%Y-%m-%d %H:%M:%S')
                    msg_content = msg.get('Message_Content', '')
                    msg_type = msg.get('Message_Type', 'Text')
                    
                    if self._is_media_message(msg_content):
                        msg_line = f"[{msg_time}] {sender_name} ({sender}): [{msg_type} message]"
                    else:
                        # Truncate very long messages
                        content_preview = msg_content[:500] + "..." if len(str(msg_content)) > 500 else msg_content
                        msg_line = f"[{msg_time}] {sender_name} ({sender}): {content_preview}"
                    
                    conversation_parts.append(msg_line)
                
                conversation_text = "\n".join(conversation_parts)
                
                # Rich metadata for filtering and analysis
                metadata = {
                    'doc_type': 'conversation',
                    'conversation_id': f"conv_{conv_idx}",
                    'chunk_id': chunk_start // max_size,
                    'contact_name': str(contact),  # Ensure string
                    'chat_type': str(chat_type),
                    'start_time': str(first_msg['Date_Time']),
                    'end_time': str(last_msg['Date_Time']),
                    'start_timestamp': int(first_msg['Date_Time'].timestamp()),
                    'end_timestamp': int(last_msg['Date_Time'].timestamp()),
                    'message_count': int(len(chunk_messages)),
                    'has_media': bool(any(chunk_messages['Message_Type'] != 'Text') if 'Message_Type' in chunk_messages.columns else False),
                }

                # Store row indices as comma-separated string (ChromaDB doesn't support lists)
                if len(chunk_indices) <= 100:
                    metadata['row_indices'] = ','.join(map(str, chunk_indices))
                else:
                    metadata['row_indices'] = ','.join(map(str, chunk_indices[:100]))
                    metadata['row_indices_truncated'] = True

                # Message type distribution (will be converted to JSON string in _clean_metadata)
                if 'Message_Type' in chunk_messages.columns:
                    msg_types = chunk_messages['Message_Type'].value_counts().to_dict()
                    # Convert to simple string representation
                    metadata['message_types_text'] = ', '.join([f"{k}:{v}" for k, v in list(msg_types.items())[:5]])

                # Direction split
                if 'Direction' in chunk_messages.columns:
                    direction_split = chunk_messages['Direction'].value_counts().to_dict()
                    metadata['sent_count'] = int(direction_split.get('Sent', 0))
                    metadata['received_count'] = int(direction_split.get('Received', 0))

                # Extract URLs from entire conversation
                all_urls = []
                for msg_content in chunk_messages['Message_Content']:
                    all_urls.extend(self._extract_urls(msg_content))
                if all_urls:
                    unique_urls = list(set(all_urls))[:10]  # Limit to 10 URLs
                    metadata['urls'] = ' | '.join(unique_urls)  # Store as pipe-separated string
                    metadata['url_count'] = len(unique_urls)

                # Extract emojis
                all_emojis = []
                for msg_content in chunk_messages['Message_Content']:
                    all_emojis.extend(self._extract_emojis(msg_content))
                if all_emojis:
                    metadata['has_emojis'] = True
                    metadata['emoji_count'] = len(all_emojis)

                documents.append({
                    'text': conversation_text,
                    'metadata': metadata
                })
                
                chunk_counter += 1
        
        print("-" * 60)
        print(f"✅ Document preparation complete!")
        print(f"📦 Created {len(documents)} document chunks")
        print(f"📊 Average messages per chunk: {sum(doc['metadata']['message_count'] for doc in documents) / len(documents):.1f}")
        print("="*60 + "\n")
        
        return documents
    
    def _prepare_temporal_documents(self) -> List[Dict]:
        """
        Prepare documents grouped by time periods (daily summaries)
        Good for temporal analysis and trends
        """
        documents = []
        
        # Group by date
        self.data['date_only'] = self.data['Date_Time'].dt.date
        
        for date, group in self.data.groupby('date_only'):
            # Create daily summary
            text_parts = []
            text_parts.append(f"DAILY SUMMARY FOR: {date}")
            text_parts.append(f"Total Messages: {len(group)}")
            text_parts.append("=" * 50)
            
            # Contact activity
            contact_counts = group['Contact_Name'].value_counts()
            text_parts.append("\nMOST ACTIVE CONTACTS:")
            for contact, count in contact_counts.head(10).items():
                text_parts.append(f"  - {contact}: {count} messages")
            
            # Chat type distribution
            if 'Chat_Type' in group.columns:
                text_parts.append("\nCHAT TYPE DISTRIBUTION:")
                for chat_type, count in group['Chat_Type'].value_counts().items():
                    text_parts.append(f"  - {chat_type}: {count} messages")
            
            # Time distribution (hourly)
            if 'Hour' in group.columns:
                hourly = group['Hour'].value_counts().sort_index()
                peak_hour = hourly.idxmax()
                text_parts.append(f"\nPEAK ACTIVITY HOUR: {peak_hour}:00 ({hourly[peak_hour]} messages)")
            
            # Key message samples
            text_parts.append("\nSAMPLE MESSAGES:")
            for idx, row in group.head(30).iterrows():
                sender = row.get('Direction', 'Unknown')
                content = row.get('Message_Content', '')
                contact = row['Contact_Name']
                time = row['Date_Time'].strftime('%H:%M')
                
                if not self._is_media_message(content):
                    preview = content[:150] + "..." if len(str(content)) > 150 else content
                    text_parts.append(f"[{time}] {contact} ({sender}): {preview}")
            
            document_text = "\n".join(text_parts)
            
            metadata = {
                'doc_type': 'daily_summary',
                'date': str(date),
                'timestamp': int(datetime.combine(date, datetime.min.time()).timestamp()),
                'message_count': len(group),
                'unique_contacts': group['Contact_Name'].nunique(),
                'contact_list': group['Contact_Name'].unique().tolist()[:20]  # Limit to 20
            }
            
            # Add contact breakdown
            metadata['top_contacts'] = contact_counts.head(10).to_dict()
            
            documents.append({
                'text': document_text,
                'metadata': metadata
            })
        
        return documents
    
    def get_analytics_summary(self) -> Dict:
        """Get comprehensive analytics for the chat data"""
        if self.data is None:
            return {}
        
        analytics = {
            'overview': self.metadata,
            'temporal_patterns': self._get_temporal_patterns(),
            'contact_patterns': self._get_contact_patterns(),
            'message_patterns': self._get_message_patterns(),
            'engagement_metrics': self._get_engagement_metrics()
        }
        
        return analytics
    
    def _get_temporal_patterns(self) -> Dict:
        """Analyze temporal patterns"""
        patterns = {}
        
        if 'Hour' in self.data.columns:
            hourly = self.data['Hour'].value_counts().sort_index()
            patterns['hourly_distribution'] = hourly.to_dict()
            patterns['peak_hour'] = int(hourly.idxmax())
            patterns['lowest_hour'] = int(hourly.idxmin())
        
        if 'Day_of_Week' in self.data.columns:
            daily = self.data['Day_of_Week'].value_counts().sort_index()
            patterns['daily_distribution'] = daily.to_dict()
            patterns['most_active_day'] = int(daily.idxmax())
        
        # Messages per day trend
        self.data['date_only'] = self.data['Date_Time'].dt.date
        daily_counts = self.data['date_only'].value_counts().sort_index()
        patterns['avg_messages_per_day'] = float(daily_counts.mean())
        patterns['messages_per_day_recent'] = daily_counts.tail(30).to_dict()
        
        return patterns
    
    def _get_contact_patterns(self) -> Dict:
        """Analyze contact-specific patterns"""
        patterns = {}
        
        # Top contacts
        patterns['top_contacts'] = self.data['Contact_Name'].value_counts().head(15).to_dict()
        
        # Sent vs Received by contact
        if 'Direction' in self.data.columns:
            direction_by_contact = self.data.groupby(['Contact_Name', 'Direction']).size().unstack(fill_value=0)
            if 'Sent' in direction_by_contact.columns:
                patterns['top_outgoing'] = direction_by_contact['Sent'].sort_values(ascending=False).head(10).to_dict()
            if 'Received' in direction_by_contact.columns:
                patterns['top_incoming'] = direction_by_contact['Received'].sort_values(ascending=False).head(10).to_dict()
        
        # Group vs Individual chats
        if 'Chat_Type' in self.data.columns:
            patterns['chat_type_split'] = self.data['Chat_Type'].value_counts().to_dict()
        
        return patterns
    
    def _get_message_patterns(self) -> Dict:
        """Analyze message content patterns"""
        patterns = {}
        
        # Message length stats
        if 'Message_Length' in self.data.columns:
            patterns['avg_message_length'] = float(self.data['Message_Length'].mean())
            patterns['median_message_length'] = float(self.data['Message_Length'].median())
            patterns['max_message_length'] = int(self.data['Message_Length'].max())
        
        # Media vs text distribution
        if 'Message_Type' in self.data.columns:
            patterns['message_type_distribution'] = self.data['Message_Type'].value_counts().to_dict()
        
        # URL frequency
        url_messages = self.data['Message_Content'].apply(lambda x: len(self._extract_urls(x)) > 0)
        patterns['messages_with_urls'] = int(url_messages.sum())
        patterns['url_percentage'] = float(url_messages.mean() * 100)
        
        # Emoji usage
        emoji_messages = self.data['Message_Content'].apply(lambda x: len(self._extract_emojis(x)) > 0)
        patterns['messages_with_emojis'] = int(emoji_messages.sum())
        patterns['emoji_percentage'] = float(emoji_messages.mean() * 100)
        
        return patterns
    
    def _get_engagement_metrics(self) -> Dict:
        """Calculate engagement metrics"""
        metrics = {}
        
        # Response time analysis (if possible)
        if 'Direction' in self.data.columns:
            # Calculate response patterns
            sent_count = (self.data['Direction'] == 'Sent').sum()
            received_count = (self.data['Direction'] == 'Received').sum()
            
            metrics['sent_messages'] = int(sent_count)
            metrics['received_messages'] = int(received_count)
            metrics['response_ratio'] = float(sent_count / received_count) if received_count > 0 else 0
        
        # Active days
        active_days = self.data['Date_Time'].dt.date.nunique()
        total_days = (self.data['Date_Time'].max() - self.data['Date_Time'].min()).days + 1
        metrics['active_days'] = active_days
        metrics['total_days'] = total_days
        metrics['activity_rate'] = float(active_days / total_days * 100) if total_days > 0 else 0
        
        return metrics
    
    def get_column_info(self) -> Dict:
        """Get detailed column information"""
        if self.data is None:
            return {}
        
        column_info = {}
        for col in self.data.columns:
            if col == 'date_only':  # Skip temporary column
                continue
            column_info[col] = {
                'dtype': str(self.data[col].dtype),
                'non_null_count': int(self.data[col].notna().sum()),
                'unique_count': int(self.data[col].nunique()),
                'sample_values': [str(v) for v in self.data[col].dropna().head(3).tolist()]
            }
        
        return column_info

    # ADD THESE METHODS TO YOUR WhatsAppProcessor CLASS

def _get_adaptive_time_gap(self, hour: int) -> int:
    """
    Adaptive time gap based on time of day
    People respond faster during daytime vs nighttime
    """
    if 9 <= hour <= 18:  # Work hours
        return 45  # Shorter gap (people respond quicker)
    elif 18 <= hour <= 23:  # Evening
        return 60  # Normal gap
    else:  # Night/early morning
        return 90  # Longer gap (slower responses)

def _segment_conversations_smart(self, adaptive: bool = True) -> List[List[int]]:
    """
    IMPROVED: Smarter conversation segmentation
    - Adaptive time gaps based on time of day
    - Detects topic shifts
    - Considers conversation density
    """
    from config import Config
    
    conversations = []
    current_conversation = []
    
    for i in range(len(self.data)):
        if i == 0:
            current_conversation.append(i)
            continue
        
        curr_row = self.data.iloc[i]
        prev_row = self.data.iloc[i-1]
        
        curr_time = curr_row['Date_Time']
        prev_time = prev_row['Date_Time']
        curr_contact = curr_row['Contact_Name']
        prev_contact = prev_row['Contact_Name']
        
        # Calculate time difference
        time_diff_minutes = (curr_time - prev_time).total_seconds() / 60
        
        # Get adaptive time gap if enabled
        if adaptive and Config.ADAPTIVE_TIME_GAP:
            hour = prev_time.hour
            time_threshold = self._get_adaptive_time_gap(hour)
        else:
            time_threshold = Config.CONVERSATION_TIME_GAP
        
        # Decision: Start new conversation?
        start_new = False
        
        # 1. Contact changed
        if curr_contact != prev_contact:
            start_new = True
        
        # 2. Time gap exceeded
        elif time_diff_minutes > time_threshold:
            start_new = True
        
        # 3. Very long message (might be topic shift)
        elif len(str(curr_row.get('Message_Content', ''))) > 500:
            if time_diff_minutes > time_threshold * 0.5:
                start_new = True
        
        # Execute decision
        if start_new:
            if current_conversation:
                conversations.append(current_conversation)
            current_conversation = [i]
        else:
            current_conversation.append(i)
    
    # Add last conversation
    if current_conversation:
        conversations.append(current_conversation)
    
    return conversations

def _prepare_conversation_documents_improved(self) -> List[Dict]:
    """
    IMPROVED: Better chunking with overlap and size balancing
    """
    from config import Config
    import sys
    
    print("\n" + "="*60)
    print("🔄 Starting IMPROVED Conversation Document Preparation")
    print("="*60)
    
    # Use smart segmentation
    conversations = self._segment_conversations_smart(adaptive=True)
    documents = []
    
    total_conversations = len(conversations)
    
    print(f"📊 Found {total_conversations} conversations")
    print(f"⚙️  Target chunk size: {Config.TARGET_CHUNK_SIZE} messages")
    print(f"⚙️  Min size: {Config.MIN_CHUNK_SIZE}, Max size: {Config.MAX_CHUNK_SIZE}")
    print(f"⚙️  Overlap: {Config.CHUNK_OVERLAP} messages")
    print("-" * 60)
    
    chunk_counter = 0
    
    for conv_idx, conv_indices in enumerate(conversations):
        # Progress logging
        if (conv_idx + 1) % 50 == 0 or conv_idx == 0:
            progress_pct = (conv_idx + 1) / total_conversations * 100
            print(f"📝 Processing conversation {conv_idx + 1}/{total_conversations} ({progress_pct:.1f}%)")
            sys.stdout.flush()
        
        # Skip very short conversations
        if len(conv_indices) < Config.MIN_CHUNK_SIZE:
            # Still create a document but mark as short
            chunk_messages = self.data.iloc[conv_indices]
            doc = self._create_document_from_chunk(
                chunk_messages, 
                conv_idx, 
                0, 
                is_short=True
            )
            documents.append(doc)
            chunk_counter += 1
            continue
        
        # Smart chunking with overlap
        chunk_start = 0
        chunk_num = 0
        
        while chunk_start < len(conv_indices):
            # Determine chunk size (adaptive)
            remaining = len(conv_indices) - chunk_start
            
            if remaining <= Config.MAX_CHUNK_SIZE:
                # Last chunk - take all remaining
                chunk_size = remaining
            elif remaining <= Config.MAX_CHUNK_SIZE + Config.MIN_CHUNK_SIZE:
                # Would leave a tiny chunk - split evenly
                chunk_size = remaining // 2
            else:
                # Normal chunk
                chunk_size = Config.TARGET_CHUNK_SIZE
            
            # Get chunk indices
            chunk_end = min(chunk_start + chunk_size, len(conv_indices))
            chunk_indices = conv_indices[chunk_start:chunk_end]
            
            # Get messages for this chunk
            chunk_messages = self.data.iloc[chunk_indices]
            
            # Create document
            doc = self._create_document_from_chunk(
                chunk_messages, 
                conv_idx, 
                chunk_num,
                is_short=False
            )
            documents.append(doc)
            
            chunk_counter += 1
            chunk_num += 1
            
            # Move to next chunk with overlap
            if chunk_end < len(conv_indices):
                chunk_start = chunk_end - Config.CHUNK_OVERLAP
            else:
                break
    
    print("-" * 60)
    print(f"✅ Document preparation complete!")
    print(f"📦 Created {len(documents)} document chunks")
    
    if documents:
        avg_msgs = sum(doc['metadata']['message_count'] for doc in documents) / len(documents)
        print(f"📊 Average messages per chunk: {avg_msgs:.1f}")
    
    print("="*60 + "\n")
    
    return documents

def _create_document_from_chunk(
    self, 
    chunk_messages, 
    conv_idx: int, 
    chunk_num: int,
    is_short: bool = False
) -> Dict:
    """
    Helper method to create a document from a chunk of messages
    Extracted for reuse
    """
    first_msg = chunk_messages.iloc[0]
    last_msg = chunk_messages.iloc[-1]
    
    contact = first_msg['Contact_Name']
    chat_type = first_msg.get('Chat_Type', 'Unknown')
    
    # Build conversation text
    conversation_parts = []
    
    # Header
    conversation_parts.append(f"CONVERSATION WITH: {contact}")
    conversation_parts.append(f"TYPE: {chat_type}")
    conversation_parts.append(f"TIME RANGE: {first_msg['Date_Time'].strftime('%Y-%m-%d %H:%M')} to {last_msg['Date_Time'].strftime('%Y-%m-%d %H:%M')}")
    conversation_parts.append(f"MESSAGES: {len(chunk_messages)}")
    
    if is_short:
        conversation_parts.append("NOTE: Short conversation")
    
    conversation_parts.append("=" * 50)
    
    # Add individual messages
    for idx, msg in chunk_messages.iterrows():
        sender = msg.get('Direction', 'Unknown')
        sender_name = msg.get('Sender_Name', sender)
        msg_time = msg['Date_Time'].strftime('%Y-%m-%d %H:%M:%S')
        msg_content = msg.get('Message_Content', '')
        msg_type = msg.get('Message_Type', 'Text')
        
        if self._is_media_message(msg_content):
            msg_line = f"[{msg_time}] {sender_name} ({sender}): [{msg_type} message]"
        else:
            content_preview = msg_content[:500] + "..." if len(str(msg_content)) > 500 else msg_content
            msg_line = f"[{msg_time}] {sender_name} ({sender}): {content_preview}"
        
        conversation_parts.append(msg_line)
    
    conversation_text = "\n".join(conversation_parts)
    
    # Create metadata
    metadata = {
        'doc_type': 'conversation',
        'conversation_id': f"conv_{conv_idx}",
        'chunk_id': chunk_num,
        'contact_name': str(contact),
        'chat_type': str(chat_type),
        'start_time': str(first_msg['Date_Time']),
        'end_time': str(last_msg['Date_Time']),
        'start_timestamp': int(first_msg['Date_Time'].timestamp()),
        'end_timestamp': int(last_msg['Date_Time'].timestamp()),
        'message_count': int(len(chunk_messages)),
        'is_short_conversation': is_short,
        'has_media': bool(any(chunk_messages['Message_Type'] != 'Text') if 'Message_Type' in chunk_messages.columns else False),
    }
    
    # Add row indices
    row_indices = chunk_messages.index.tolist()
    if len(row_indices) <= 100:
        metadata['row_indices'] = ','.join(map(str, row_indices))
    else:
        metadata['row_indices'] = ','.join(map(str, row_indices[:100]))
        metadata['row_indices_truncated'] = True
    
    # Message type distribution
    if 'Message_Type' in chunk_messages.columns:
        msg_types = chunk_messages['Message_Type'].value_counts().to_dict()
        metadata['message_types_text'] = ', '.join([f"{k}:{v}" for k, v in list(msg_types.items())[:5]])
    
    # Direction split
    if 'Direction' in chunk_messages.columns:
        direction_split = chunk_messages['Direction'].value_counts().to_dict()
        metadata['sent_count'] = int(direction_split.get('Sent', 0))
        metadata['received_count'] = int(direction_split.get('Received', 0))
    
    # Extract URLs
    all_urls = []
    for msg_content in chunk_messages['Message_Content']:
        all_urls.extend(self._extract_urls(msg_content))
    if all_urls:
        unique_urls = list(set(all_urls))[:10]
        metadata['urls'] = ' | '.join(unique_urls)
        metadata['url_count'] = len(unique_urls)
    
    # Extract emojis
    all_emojis = []
    for msg_content in chunk_messages['Message_Content']:
        all_emojis.extend(self._extract_emojis(msg_content))
    if all_emojis:
        metadata['has_emojis'] = True
        metadata['emoji_count'] = len(all_emojis)
    
    return {
        'text': conversation_text,
        'metadata': metadata
    }

# UPDATE THE prepare_documents METHOD
def prepare_documents(self, 
                     strategy: str = 'conversation',
                     conversation_size: int = None,
                     time_gap_minutes: int = None,
                     use_improved: bool = True) -> List[Dict]:
    """
    Prepare documents with multiple chunking strategies
    
    Args:
        strategy: 'conversation' (recommended), 'temporal', or 'hybrid'
        conversation_size: Deprecated - now uses adaptive sizing
        time_gap_minutes: Deprecated - now uses adaptive gaps
        use_improved: Use improved chunking (recommended)
    """
    if self.data is None:
        raise ValueError("No data loaded. Please load a file first.")
    
    # Use improved chunking
    if use_improved and strategy == 'conversation':
        documents = self._prepare_conversation_documents_improved()
    elif strategy == 'conversation':
        # Fallback to old method
        documents = self._prepare_conversation_documents(
            conversation_size or Config.TARGET_CHUNK_SIZE,
            time_gap_minutes or Config.CONVERSATION_TIME_GAP
        )
    elif strategy == 'temporal':
        documents = self._prepare_temporal_documents()
    elif strategy == 'hybrid':
        conv_docs = self._prepare_conversation_documents_improved()
        temp_docs = self._prepare_temporal_documents()
        documents = conv_docs + temp_docs
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    print(f"✓ Prepared {len(documents)} documents using '{strategy}' strategy")
    return documents
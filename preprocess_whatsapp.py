import re
import unicodedata
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0  # ensure reproducible language detection

class WhatsAppPreprocessor:
    """Preprocessing pipeline for WhatsApp chat data."""

    def __init__(self, enable_lang_detect=True, merge_short_msgs=True):
        self.enable_lang_detect = enable_lang_detect
        self.merge_short_msgs = merge_short_msgs

    def clean_message(self, text: str) -> str:
        """Clean message content: remove media, links, emojis, noise."""
        if not isinstance(text, str):
            return ""

        # Normalize Tamil + English mixed scripts
        text = unicodedata.normalize("NFC", text)

        # Replace common placeholders and links
        text = re.sub(r"\[Media/No Text\]", "<MEDIA>", text)
        text = re.sub(r"http\S+", "<LINK>", text)
        text = re.sub(r"Messages and calls are end-to-end encrypted.*", "", text)

        # Remove emojis and non-language noise
        text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
        text = re.sub(r"\s+", " ", text)
        text = text.strip()

        return text

    def detect_language(self, text: str) -> str:
        """Detects message language (English/Tamil/Other)."""
        if not self.enable_lang_detect:
            return "unknown"
        try:
            return detect(text)
        except:
            return "unknown"

    def preprocess_dataframe(self, df):
        """Clean all text and optionally detect language."""
        df = df.copy()
        df["Message_Content"] = df["Message_Content"].astype(str)
        df["Message_Content"] = df["Message_Content"].apply(self.clean_message)

        # Remove empty/system messages
        df = df[df["Message_Content"].str.len() > 1]

        # Optional language detection
        if self.enable_lang_detect:
            df["Language"] = df["Message_Content"].apply(self.detect_language)

        # Optional message merging (same sender within short intervals)
        if self.merge_short_msgs:
            df = self.merge_consecutive_messages(df)

        return df.reset_index(drop=True)

    def merge_consecutive_messages(self, df, min_gap_seconds=60):
        """Merge consecutive messages from the same sender within small gaps."""
        import pandas as pd
        merged_rows = []
        prev_row = None

        for _, row in df.iterrows():
            if (
                prev_row is not None
                and row["Sender_Name"] == prev_row["Sender_Name"]
                and abs(
                    pd.to_datetime(row["Date_Time"]) - pd.to_datetime(prev_row["Date_Time"])
                ).total_seconds()
                < min_gap_seconds
            ):
                prev_row["Message_Content"] += " " + row["Message_Content"]
            else:
                if prev_row is not None:
                    merged_rows.append(prev_row)
                prev_row = row

        if prev_row is not None:
            merged_rows.append(prev_row)

        return pd.DataFrame(merged_rows)

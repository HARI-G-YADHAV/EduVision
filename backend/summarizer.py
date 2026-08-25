import nltk
import os
from pathlib import Path
import logging

# Create a custom download directory within the user's home directory
nltk_data_dir = str(Path.home() / "nltk_data")
os.makedirs(nltk_data_dir, exist_ok=True)

# Download punkt and add the custom directory to NLTK's search path
nltk.download('punkt', download_dir=nltk_data_dir)
nltk.data.path.append(nltk_data_dir)

print(f"✅ NLTK data directory: {nltk_data_dir}")
print(f"✅ NLTK search paths: {nltk.data.path}")

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TransformersSummarizer:
    """Summarize text using Hugging Face transformers models."""
    
    def __init__(self, model_name="facebook/bart-large-cnn"):
        """Initialize the summarizer with a model."""
        logger.info(f"Loading summarization model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.summarizer = pipeline("summarization", model=self.model, tokenizer=self.tokenizer)
    
    def summarize(self, text, max_length=150, min_length=40):
        """Summarize the input text.
        
        Args:
            text: Text to summarize
            max_length: Maximum length of the summary
            min_length: Minimum length of the summary
            
        Returns:
            Summarized text
        """
        try:
            logger.info(f"Summarizing text: {len(text)} characters")
            
            # Process text in chunks if it's too long
            if len(text) > 1000:
                chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                summaries = []
                
                for chunk in chunks:
                    result = self.summarizer(chunk, max_length=max_length//len(chunks), 
                                          min_length=min_length//len(chunks))
                    summaries.append(result[0]['summary_text'])
                
                final_summary = " ".join(summaries)
            else:
                result = self.summarizer(text, max_length=max_length, min_length=min_length)
                final_summary = result[0]['summary_text']
            
            logger.info(f"Summarization completed: {len(final_summary)} characters")
            return final_summary
            
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}")
            raise

# Additional verification that punkt is available
try:
    nltk.data.find('tokenizers/punkt')
    print("✅ punkt is available!")
except LookupError:
    print("❌ punkt is missing. Trying to download again...")
    nltk.download('punkt', download_dir=nltk_data_dir)


class SumySummarizer:
    """Summarize text using Sumy library (extractive summarization)."""
    
    def __init__(self, method="lsa"):
        """Initialize the Sumy summarizer with a method.
        
        Args:
            method: Summarization method ('lsa', 'lex_rank', 'text_rank', 'luhn')
        """
        try:
            from sumy.parsers.plaintext import PlaintextParser
            from sumy.nlp.tokenizers import Tokenizer
            from sumy.summarizers.lsa import LsaSummarizer
            from sumy.summarizers.lex_rank import LexRankSummarizer
            from sumy.summarizers.text_rank import TextRankSummarizer
            from sumy.summarizers.luhn import LuhnSummarizer
            from sumy.nlp.stemmers import Stemmer
            from sumy.utils import get_stop_words
        except ImportError:
            raise ImportError("Sumy not installed. Install with 'pip install sumy'")
            
        logger.info(f"Initializing Sumy summarizer with method: {method}")
        
        self.method = method
        self.language = "english"
        self.stemmer = Stemmer(self.language)
        self.stop_words = get_stop_words(self.language)
        
        # Initialize the appropriate summarizer
        if method == "lsa":
            self.summarizer = LsaSummarizer(self.stemmer)
        elif method == "lex_rank":
            self.summarizer = LexRankSummarizer(self.stemmer)
        elif method == "text_rank":
            self.summarizer = TextRankSummarizer(self.stemmer)
        elif method == "luhn":
            self.summarizer = LuhnSummarizer(self.stemmer)
        else:
            raise ValueError(f"Unknown summarization method: {method}")
            
        self.summarizer.stop_words = self.stop_words
        
        # Store required classes
        self.PlaintextParser = PlaintextParser
        self.Tokenizer = Tokenizer
    
    def summarize(self, text, sentences_count=5):
        """Summarize the input text.
        
        Args:
            text: Text to summarize
            sentences_count: Number of sentences in the summary
            
        Returns:
            Summarized text
        """
        try:
            logger.info(f"Summarizing text with Sumy {self.method}: {len(text)} characters")
            
            # Parse the text
            parser = self.PlaintextParser.from_string(text, self.Tokenizer(self.language))
            
            # Generate summary
            summary_sentences = self.summarizer(parser.document, sentences_count)
            
            # Join the sentences into a string
            summary = " ".join(str(sentence) for sentence in summary_sentences)
            
            logger.info(f"Sumy summarization completed: {len(summary)} characters")
            return summary
            
        except Exception as e:
            logger.error(f"Error summarizing with Sumy: {str(e)}")
            raise


class CustomSummarizer:
    def __init__(self):
        from transformers import pipeline
        self.summarizer = pipeline("summarization", model="./my_summarizer", tokenizer="./my_summarizer")

    def summarize(self, text, max_length=130, min_length=30, do_sample=False):
        chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
        summary = ""
        for chunk in chunks:
            try:
                res = self.summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=do_sample)
                summary += res[0]['summary_text'] + " "
            except Exception as e:
                summary += "[Summary error] "
        return summary.strip()
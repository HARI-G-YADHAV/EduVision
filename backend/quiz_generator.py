from transformers import pipeline

class SimpleQuizGenerator:
    def __init__(self):
        # Load the Hugging Face model for question generation
        self.question_generator = pipeline("text2text-generation", model="t5-small")

    def generate_quiz(self, text):
        """Generate questions from the text summary."""
        questions = []
        
        # Example of generating questions
        question_prompts = [
            f"Generate a question from this text: {text}",
            f"Ask a question based on this summary: {text}"
        ]
        
        for prompt in question_prompts:
            questions += self.question_generator(prompt, max_length=50, num_return_sequences=2)
        
        return [{"question": q['generated_text'], "answer": "Answer not provided in this context"} for q in questions]


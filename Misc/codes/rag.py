import os
import requests
from bs4 import BeautifulSoup
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from groq import Groq
import textwrap  # For dedenting code strings

class PythonErrorExplainer:
    def __init__(self):
        self.docs = self._fetch_and_parse_docs()
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_db = self._build_vector_db()
        self.groq_client = Groq(api_key=os.environ.get('GROQ_API_KEY'))

    def _fetch_and_parse_docs(self):
        """Fetch and parse the Python exceptions documentation."""
        url = 'https://docs.python.org/3/library/exceptions.html'
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract sections for exceptions hierarchy and descriptions
        docs = []
        current_section = None
        for element in soup.find_all(['h2', 'h3', 'dl', 'p']):
            if element.name == 'h2' or element.name == 'h3':
                current_section = element.text.strip()
            elif element.name == 'dl':
                terms = element.find_all('dt')
                descs = element.find_all('dd')
                for term, desc in zip(terms, descs):
                    exception_name = term.text.strip()
                    description = desc.text.strip()
                    docs.append(f"{exception_name}: {description}")
            elif element.name == 'p' and current_section:
                docs.append(f"{current_section}: {element.text.strip()}")
        
        # Split into chunks for better retrieval (e.g., each exception as a chunk)
        return [chunk for chunk in docs if chunk]

    def _build_vector_db(self):
        """Embed documents and build FAISS index for retrieval."""
        embeddings = self.embedder.encode(self.docs)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings))
        return {'index': index, 'embeddings': embeddings}

    def _retrieve_context(self, query, top_k=3):
        """Retrieve top-k relevant document chunks based on query embedding."""
        query_embedding = self.embedder.encode([query])[0]
        distances, indices = self.vector_db['index'].search(np.array([query_embedding]), top_k)
        return [self.docs[idx] for idx in indices[0]]

    def explain_error(self, buggy_code):
        """Execute the code, capture error, retrieve context, and generate explanation."""
        # Dedent the code to handle indented strings properly
        buggy_code = textwrap.dedent(buggy_code)
        
        error_message = None
        error_type = None
        try:
            exec(buggy_code)
        except Exception as e:
            error_type = type(e).__name__
            error_message = str(e)
        
        if not error_message:
            return "No error occurred during execution."
        
        query = f"{error_type}: {error_message}"
        context = self._retrieve_context(query)
        context_str = "\n".join(context)
        
        # Generate natural language explanation using Groq
        prompt = (
            f"Based on the following Python error and relevant documentation context, "
            f"provide a clear, natural language explanation of the error, including why it occurred "
            f"and how to fix it. Error: {query}\nContext:\n{context_str}"
        )
        
        response = self.groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",  # Updated to use GPT-OSS-120B as requested
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=300
        )
        
        return response.choices[0].message.content.strip()

# Example usage with a full codebase containing a bug
if __name__ == "__main__":
    explainer = PythonErrorExplainer()
    buggy_code = """
def calculate_average(numbers):
    if not numbers:
        return 0
    total = sum(numbers)
    count = len(numbers)
    average = total / count  # This is fine here
    
def process_data(data):
    # Some processing
    result = []
    for item in data:
        result.append(item * 2)
    return result

# Main execution with a bug
data = [1, 2, 3]
processed = process_data(data)
average = calculate_average([])  # This will cause division by zero if count=0, but in function it's handled
x = 1 / 0  # Intentional bug: division by zero
print(average)
"""
    explanation = explainer.explain_error(buggy_code)
    print(explanation)
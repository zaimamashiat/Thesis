import traceback
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Step 1: Prepare Knowledge Base
url = "https://docs.python.org/3/library/exceptions.html"
loader = WebBaseLoader(url)
documents = loader.load()

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = text_splitter.split_documents(documents)

# Step 2: Embed documents using CodeBERT
embedding_model = HuggingFaceEmbeddings(
    model_name="microsoft/codebert-base",
    model_kwargs={"device": "cpu"}  # Use "cuda" for GPU if available
)

# Step 3: Store embeddings in FAISS
vector_store = FAISS.from_documents(split_docs, embedding_model)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Step 4: Capture errors
def capture_error(code: str) -> str:
    try:
        exec(code)
        return "No error occurred."
    except Exception as e:
        return f"{type(e).__name__}: {str(e)}"

# Step 5: Generate explanation
def generate_explanation(code: str) -> str:
    # Initialize Groq LLM
    llm = ChatGroq(
        # groq_api_key= Replace with your Groq API key
        model_name="openai/gpt-oss-120b",
        temperature=0.2,
        max_tokens=200
    )

    # Prompt template for natural-language explanation
    prompt = PromptTemplate(
        input_variables=["code", "error", "context"],
        template="""
Explain in simple natural language why the following Python code fails, or if it runs successfully. 
Do not use headings, bullet points, or markdown. Write one coherent explanation combining what the code is doing and why it fails.

Code: {code}
Error: {error}
Context: {context}
Explanation:"""
    )

    # LLM chain
    chain = LLMChain(llm=llm, prompt=prompt)

    # Capture error
    error_message = capture_error(code)
    if error_message == "No error occurred.":
        return "The code runs successfully without errors."

    # Retrieve context from the knowledge base
    retrieved_docs = retriever.invoke(error_message)
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    # Generate explanation
    explanation = chain.run(code=code, error=error_message, context=context)
    return explanation

# Example usage
if __name__ == "__main__":
    # Single buggy code example
    buggy_code = "print(1 / 0)"
    print("Code:\n", buggy_code)
    print("Explanation:\n", generate_explanation(buggy_code))

    # Multiple test cases
    test_cases = [
    """
# SyntaxError example
def greet():
    print 'hello'

greet()
""",
    """
# NameError example
def show_var():
    print(undefined_var)

show_var()
""",
    """
# TypeError example
def add_values():
    result = 'a' + 1
    print(result)

add_values()
"""
]

    for code in test_cases:
        print("\nCode:\n", code)
        print("Explanation:\n", generate_explanation(code))

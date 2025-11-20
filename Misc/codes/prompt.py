Zaima
.zaima
In voice

nobodyfromfuture — 3/4/2025 11:48 PM
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
ZAIMA
You missed a call from 
nobodyfromfuture
 that lasted a few seconds. — 3/4/2025 11:48 PM
Zaima — 4/9/2025 2:04 AM
https://discord.gg/tKbPwry6
nobodyfromfuture — 4/18/2025 2:46 AM
https://car-workshop-eight.vercel.app/
Car Work Appointment System
Online appointment system for car mechanics
nobodyfromfuture — 4/23/2025 2:24 AM
https://youtu.be/I2I71UKwJRM?si=GJ3Rjtw4SkwnxkI5
YouTube
Md. Shamim Mia
Lecture 9: Subnetting (Part: 1)
Image
https://youtu.be/IH_6vJkzHXY?si=WhJQZBGxwETF_kO5
YouTube
Md. Shamim Mia
Lecture 9: Subnetting (Part: 2)
Image
Zaima — 8/26/2025 10:27 AM
hello
```
import json  # Not needed for CSV, but retained for potential use
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from datasets import Dataset

# Load PyResBugs dataset from CSV (adjust path as needed)
data_df = pd.read_csv('path/to/pyresbugs.csv')

# Prepare data: faulty (label 1), fixed (label 0)
# Assuming columns 'faulty_code' and 'fixed_code' exist
faulty_codes = data_df['faulty_code'].tolist()
fixed_codes = data_df['fixed_code'].tolist()

texts = faulty_codes + fixed_codes
labels = [1] * len(faulty_codes) + [0] * len(fixed_codes)

# Split into train/test
train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels, test_size=0.2, random_state=42)

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base')

# Tokenize function
def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=512)

# Create datasets
train_dataset = Dataset.from_dict({'text': train_texts, 'labels': train_labels}).map(tokenize_function, batched=True)
test_dataset = Dataset.from_dict({'text': test_texts, 'labels': test_labels}).map(tokenize_function, batched=True)

# Model
model = AutoModelForSequenceClassification.from_pretrained('microsoft/codebert-base', num_labels=2)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True
)

# Custom compute metrics
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    return {'precision': precision, 'recall': recall, 'f1': f1}

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

# Fine-tune the model
trainer.train()

# Evaluate
results = trainer.evaluate()
print("Evaluation Results:", results)

# Save the model
trainer.save_model('./bug_detection_model')
tokenizer.save_pretrained('./bug_detection_model')

# Testing Code: Load the model and perform inference on sample codes
# Reload the model for testing (simulates deployment)
loaded_model = AutoModelForSequenceClassification.from_pretrained('./bug_detection_model')
loaded_tokenizer = AutoTokenizer.from_pretrained('./bug_detection_model')

def detect_bug(code: str) -> str:
    inputs = loaded_tokenizer(code, return_tensors='pt', padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = loaded_model(**inputs)
    logits = outputs.logits
    pred_label = logits.argmax(-1).item()
    confidence = torch.softmax(logits, dim=-1).max().item()
    result = "Buggy" if pred_label == 1 else "Non-buggy"
    return f"{result} (Confidence: {confidence:.4f})"

# Example test cases
buggy_example = """
def add(a, b):
    return a + c  # Intentional bug: undefined 'c'
... (10 lines left)
Collapse
message.txt
4 KB
Zaima — 9/10/2025 12:57 AM
parsos
Zaima — 10/4/2025 2:13 AM
https://docs.google.com/document/d/1A78-ywU1rqMQG5Ex9lDamkdABFQhI0cS1tQiCsscslc/edit?usp=sharing
Google Docs
Thesis Documentation
Requirements: Zaima This section determines the requirements and standards for carrying out the pipeline, which detects errors in Python code and produces the corrected code accordingly. The methodology has been divided into three pipelines: Retrieval Augmented Generation, Fine-tuning with Code ...
Image
3.9 Economic Analysis

The economic analysis examines the cost-effectiveness and financial sustainability of deploying the debugging pipeline.

3.9.1 Cost Components

Development Costs

Personnel: AI engineers, backend developers, QA.

Infrastructure: Local servers for sandboxing, GPU/CPU for fine-tuning.

Tooling: Free/open-source tools for AST, Pylint; paid API usage for OpenAI and Groq.

Operational Costs

OpenAI & Groq API Calls: Cost per request for bug explanation, fix generation, and test generation.

Cloud Hosting: Storage, bandwidth, and containerized execution environments.

Maintenance: Continuous dataset updates and retraining.

3.9.2 Cost Benefits

Time Savings: Automating debugging reduces developer hours significantly, translating into lower labor costs.

Error Reduction: Early detection and fixing reduce post-deployment failures, saving future costs.

Educational Impact: Helps beginner developers learn debugging faster, potentially reducing training costs.

3.9.3 Scalability Considerations

Initial investment is moderate due to infrastructure and model fine-tuning, but operational costs scale efficiently with batching and caching mechanisms.

Cloud API usage can be optimized by locally hosting models for frequently encountered error types, reducing dependency on external APIs.
Zaima — 10/7/2025 3:46 AM
`
import importlib.util
import sys
from io import StringIO
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import unittest

# Optional: Groq GPT-OSS client
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# =============================
# HELPER: Clean code output
# =============================
def clean_code(code_str):
    """Remove markdown fences and extra spaces."""
    code_str = re.sub(r"```(?:python)?\n", "", code_str)
    code_str = code_str.replace("```", "")
    return code_str.strip()

# =============================
# Run Unit Tests Dynamically
# =============================
def run_unit_tests(test_file, module_name):
    """Run a unittest file and capture results."""
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(open(test_file).read(), module.__dict__)
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(module)
    stream = StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2)
    result = runner.run(suite)
    return stream.getvalue()

# =============================
# Generate Fix Explanation using CodeT5
# =============================
def generate_fix_explanation(model_path, buggy_code, max_length=256):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    except Exception as e:
        print(f"Tokenizer loading failed: {e}\nUsing fallback pretrained tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("Salesforce/codet5-base", use_fast=False)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    inputs = tokenizer(buggy_code, return_tensors="pt", truncation=True, padding=True)
    outputs = model.generate(**inputs, max_length=max_length)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# =============================
# Generate Fixed Code via Grok GPT-OSS
# =============================
def generate_fixed_code_grok(buggy_code, explanation, groq_client=None):
    prompt = (
        "You are a Python expert. Given the buggy code and a fix explanation, "
        "return only a corrected Python module with proper exceptions, "
        "docstrings, and standard Python syntax. Output valid Python code only.\n\n"
        f"Buggy code:\n{buggy_code}\n\nFix explanation:\n{explanation}"
    )

    if groq_client and GROQ_AVAILABLE:
        try:
            completion = groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": prompt}]
            )
            return clean_code(completion.choices[0].message.content)
        except Exception as e:
            print(f"Error generating fixed code with Grok API: {e}")

    # Fallback simulation
    print("Simulating fixed code (Grok unavailable or invalid API key)...")
    simulated_code = """
def divide(a, b):
    \"\"\"Return the result of dividing `a` by `b`.

    Raises:
        ValueError: If `b` is zero.
    \"\"\"
    if b == 0:
        raise ValueError("Division by zero is not allowed")
    return a / b
"""
    return clean_code(simulated_code)

# =============================
# Generate Unit Tests via Grok GPT-OSS
# =============================
def generate_unit_tests_grok(module_name, groq_client=None):
    prompt = (
        f"You are a Python expert. Read the Python module file '{module_name}.py'. "
        "Generate a full unittest suite covering all public functions. "
        "Include normal, edge, and exception cases. "
        "Return only Python code, with TestCase class and methods starting with test_."
    )

... (78 lines left)
Collapse
message.txt
7 KB
Zaima — 10/8/2025 3:39 AM
#calc bleu score fopr fix explanation
take 15 error test cases and find the logical, syntax and runtime error accuracy via unittest
#then caslculate accuarcy using 80% on unittest and 20%^on bleu code
for those 15 codes give the average percentage for logical syntax and runtime
Zaima — 10/8/2025 3:47 AM
Forwarded

from dotenv import load_dotenv
load_dotenv()
import ast
import os
import unittest
import sys
import json
import requests
from io import StringIO
from pylint.lint import Run
from pylint.reporters.text import TextReporter

class WritableObject:
    def __init__(self):
        self.content = []
    def write(self, st):
        self.content.append(st)
    def read(self):
        return ''.join(self.content)

def clean_code(content):
    """Remove Markdown formatting and extra whitespace from code."""
    content = content.strip()
    if content.startswith('```python'):
        content = content[10:]
    if content.endswith('```'):
        content = content[:-3]
    content = content.strip()
    return content

def update_test_import(test_file, current_module, original_module="calculator"):
    """Update the import statement in the test file to match the current module name."""
    with open(test_file, "r") as f:
        test_code = f.read()
    test_code = test_code.replace(f"from {original_module} import", f"from {current_module} import")
    with open(test_file, "w") as f:
        f.write(test_code)

def fix_syntax(code, syntax_error, api_key):
    """Fix syntax errors using Groq API."""
    syntax_fix_prompt = (
        f"The following Python code has a syntax error: {syntax_error}\n\n"
        f"Code:\n{code}\n\n"
        f"Provide a detailed natural language explanation of how to fix the syntax error. "
        f"Do not include code snippets or Markdown formatting.\n"
    )
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": syntax_fix_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        fix_explanation = response.json()["choices"][0]["message"]["content"]
        print("Syntax Fix Explanation:\n", fix_explanation)
    except requests.RequestException as e:
        print(f"Error generating syntax fix explanation with Groq API: {e}")
        return None, None
    
    # Generate corrected code
    code_fix_prompt = (
        f"Based on the following syntax error and fix explanation, generate the corrected Python code. "
        f"Output only the fixed code, without additional text, explanations, Markdown formatting such as ```python or ```, "
        f"example usage, instantiation, or print statements.\n\n"
        f"Original Code:\n{code}\n\nSyntax Error:\n{syntax_error}\n\nFix Explanation:\n{fix_explanation}"
    )
    
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": code_fix_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        fixed_code = clean_code(response.json()["choices"][0]["message"]["content"])
        return fix_explanation, fixed_code
    except requests.RequestException as e:
        print(f"Error generating fixed code with Groq API: {e}")
        return None, None

def generate_unit_tests(code, module_name, api_key):
    """Generate a unit test file for any Python codebase using Groq API."""
    test_prompt = (
... (220 lines left)
Collapse
message.txt
13 KB
﻿
nobodyfromfuture
nobodyfromfuture
 
 
Life is a Journey, not a DESTINATION!!!
from dotenv import load_dotenv
load_dotenv()
import ast
import os
import unittest
import sys
import json
import requests
from io import StringIO
from pylint.lint import Run
from pylint.reporters.text import TextReporter

class WritableObject:
    def __init__(self):
        self.content = []
    def write(self, st):
        self.content.append(st)
    def read(self):
        return ''.join(self.content)

def clean_code(content):
    """Remove Markdown formatting and extra whitespace from code."""
    content = content.strip()
    if content.startswith('```python'):
        content = content[10:]
    if content.endswith('```'):
        content = content[:-3]
    content = content.strip()
    return content

def update_test_import(test_file, current_module, original_module="calculator"):
    """Update the import statement in the test file to match the current module name."""
    with open(test_file, "r") as f:
        test_code = f.read()
    test_code = test_code.replace(f"from {original_module} import", f"from {current_module} import")
    with open(test_file, "w") as f:
        f.write(test_code)

def fix_syntax(code, syntax_error, api_key):
    """Fix syntax errors using Groq API."""
    syntax_fix_prompt = (
        f"The following Python code has a syntax error: {syntax_error}\n\n"
        f"Code:\n{code}\n\n"
        f"Provide a detailed natural language explanation of how to fix the syntax error. "
        f"Do not include code snippets or Markdown formatting.\n"
    )
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": syntax_fix_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        fix_explanation = response.json()["choices"][0]["message"]["content"]
        print("Syntax Fix Explanation:\n", fix_explanation)
    except requests.RequestException as e:
        print(f"Error generating syntax fix explanation with Groq API: {e}")
        return None, None
    
    # Generate corrected code
    code_fix_prompt = (
        f"Based on the following syntax error and fix explanation, generate the corrected Python code. "
        f"Output only the fixed code, without additional text, explanations, Markdown formatting such as ```python or ```, "
        f"example usage, instantiation, or print statements.\n\n"
        f"Original Code:\n{code}\n\nSyntax Error:\n{syntax_error}\n\nFix Explanation:\n{fix_explanation}"
    )
    
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": code_fix_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        fixed_code = clean_code(response.json()["choices"][0]["message"]["content"])
        return fix_explanation, fixed_code
    except requests.RequestException as e:
        print(f"Error generating fixed code with Groq API: {e}")
        return None, None

def generate_unit_tests(code, module_name, api_key):
    """Generate a unit test file for any Python codebase using Groq API."""
    test_prompt = (
        f"Analyze the following Python code and generate a complete, valid unit test file using the `unittest` framework. "
        f"The code may contain classes, standalone functions, or a mix of both. For each public function or method "
        f"(excluding those starting with '_'), create test cases that cover:\n"
        f"- Normal cases (typical inputs and expected outputs).\n"
        f"- Edge cases (e.g., zero, negative, empty, or boundary inputs).\n"
        f"- Exception cases (e.g., invalid inputs that raise errors).\n"
        f"Infer the functionality of each function/method based on its name, parameters, docstring (if available), and code body. "
        f"Include a `setUp` method for classes to initialize instances. Ensure the output is formatted as executable Python code "
        f"with proper imports and a `Test{module_name.capitalize()}` class. Include a docstring for each test method. "
        f"Output only the test file content, without additional explanations or Markdown formatting such as ```python or ```.\n\n"
        f"Code:\n{code}\n\n"
        f"Module name: {module_name}"
    )
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": test_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        test_code = clean_code(response.json()["choices"][0]["message"]["content"])
    except requests.RequestException as e:
        print(f"Error generating unit tests with Groq API: {e}")
        return None
    
    # Write test file
    test_file = f"test_{module_name}.py"
    try:
        with open(test_file, "w") as f:
            f.write(test_code)
        return test_file
    except Exception as e:
        print(f"Error writing test file {test_file}: {e}")
        return None

def run_pipeline(code_file):
    # Validate input file
    if not os.path.isfile(code_file):
        print(f"Error: File {code_file} does not exist.")
        sys.exit(1)
    
    # Extract module name without extension
    original_module = os.path.splitext(os.path.basename(code_file))[0]
    module_name = original_module
    syntax_fixed = False
    
    # Step 1: Syntax check with AST
    try:
        with open(code_file, "r") as f:
            code = f.read()
    except Exception as e:
        print(f"Error reading code file {code_file}: {e}")
        sys.exit(1)
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")
    
    syntax_errors = ""
    try:
        ast.parse(code)
        print("Syntax validation successful.")
    except SyntaxError as e:
        syntax_errors = str(e)
        print("Syntax error detected:", syntax_errors)
        
        # Step 2: Fix syntax errors using Groq API
        print("Attempting to fix syntax errors with Groq API...")
        fix_explanation, fixed_code = fix_syntax(code, syntax_errors, api_key)
        if not fixed_code:
            print("Failed to fix syntax errors. Exiting.")
            sys.exit(1)
        
        # Save syntactically corrected code to a temporary file
        temp_file = f"temp_{original_module}.py"
        try:
            with open(temp_file, "w") as f:
                f.write(fixed_code)
            print(f"Syntactically corrected code saved to: {temp_file}")
            code = fixed_code
            code_file = temp_file
            module_name = os.path.splitext(os.path.basename(code_file))[0]
            syntax_fixed = True
        except Exception as e:
            print(f"Error writing temporary file {temp_file}: {e}")
            sys.exit(1)
    
    # Step 3: Logical and style check with Pylint
    pylint_output = WritableObject()
    try:
        Run([code_file], reporter=TextReporter(pylint_output))
    except SystemExit as e:
        if e.code != 0:
            print(f"Pylint completed with issues (exit code: {e.code})")
    except Exception as e:
        print(f"Pylint error: {str(e)}")
    pylint_result = pylint_output.read()
    print("Pylint analysis results:\n", pylint_result if pylint_result else "No Pylint issues detected.")
    
    # Compile issues
    issues = ""
    if syntax_errors:
        issues += f"Syntax errors:\n{syntax_errors}\n\n"
    if pylint_result:
        issues += f"Pylint issues:\n{pylint_result}\n"
    
    if not issues.strip():
        print("No issues detected. Proceeding to unit testing.")
    
    # Step 4: Generate unit tests using Groq API
    print("Generating unit test file with Groq API...")
    test_file = generate_unit_tests(code, original_module, api_key)  # Use original_module for prompt
    if not test_file:
        print("Unit test generation failed. Skipping unit testing.")
        return
    
    print(f"Generated test file: {test_file}")
    
    # Step 5: Run unit tests on (corrected) original code
    print("Running unit tests on" + (" syntax-corrected code..." if syntax_fixed else " original code..."))
    current_module = os.path.splitext(os.path.basename(code_file))[0]
    update_test_import(test_file, current_module, original_module)
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.dirname(code_file), pattern=f"test_{original_module}.py")
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    print("Original Code Unit Test Summary:", test_result)
    
    # Step 6: Obtain fix explanation for logical/style issues from Groq API
    explanation_prompt = (
        f"Provide a detailed natural language explanation of how to fix the following issues "
        f"in this Python code. Focus on clarity and step-by-step guidance. Do not include code snippets or Markdown formatting.\n\n"
        f"Code:\n{code}\n\nIssues:\n{issues}"
    )
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": explanation_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        fix_explanation = response.json()["choices"][0]["message"]["content"]
        print("Fix Explanation in Natural Language:\n", fix_explanation)
    except requests.RequestException as e:
        print(f"Error generating fix explanation with Groq API: {e}")
        return
    
    # Step 7: Generate fixed code for logical/style issues using Groq API
    fix_prompt = (
        f"Based on the following fix explanation, generate the corrected Python code. "
        f"Output only the fixed code, without additional text, explanations, Markdown formatting such as ```python or ```, "
        f"example usage, instantiation, or print statements.\n\n"
        f"Original Code:\n{code}\n\nFix Explanation:\n{fix_explanation}\n\nIssues:\n{issues}"
    )
    
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": fix_prompt}]
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        fixed_code = clean_code(response.json()["choices"][0]["message"]["content"])
        print("Fixed Code:\n", fixed_code)
    except requests.RequestException as e:
        print(f"Error generating fixed code with Groq API: {e}")
        return
    
    # Write fixed code to a new file
    fixed_file = f"fixed_{original_module}.py"
    try:
        with open(fixed_file, "w") as f:
            f.write(fixed_code)
        print(f"Fixed code saved to: {fixed_file}")
    except Exception as e:
        print(f"Error writing fixed code to {fixed_file}: {e}")
        return
    
    # Step 8: Run unit tests on fixed code
    print("Running unit tests on fixed code...")
    fixed_module = os.path.splitext(os.path.basename(fixed_file))[0]
    update_test_import(test_file, fixed_module, original_module)
    suite = loader.discover(start_dir=os.path.dirname(fixed_file), pattern=f"test_{original_module}.py")
    test_result = runner.run(suite)
    print("Fixed Code Unit Test Summary:", test_result)

# Example usage
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python thesis.py <code_file>")
        sys.exit(1)
    run_pipeline(sys.argv[1])
import importlib.util
import sys
from io import StringIO
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import unittest
import ast
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from typing import Dict, List, Tuple
import traceback
import time

# Optional: Groq GPT-OSS client
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    print("WARNING: Groq library not available. Install with: pip install groq")

# =============================
# HELPER: Clean code output
# =============================
def clean_code(code_str):
    """Remove markdown fences, explanations, and extract only Python code."""
    # Remove markdown code blocks
    code_str = re.sub(r"```(?:python)?\n", "", code_str)
    code_str = code_str.replace("```", "")
    
    # Remove common explanatory text patterns
    lines = code_str.split('\n')
    code_lines = []
    in_code = False
    
    for line in lines:
        # Skip explanation lines
        if any(phrase in line.lower() for phrase in ['here is', 'here\'s', 'this code', 'the corrected', 'explanation:', 'note:']):
            continue
        # Start collecting from import or def or class
        if line.strip().startswith(('import ', 'from ', 'def ', 'class ', '@')):
            in_code = True
        if in_code or line.strip().startswith('#'):
            code_lines.append(line)
    
    result = '\n'.join(code_lines).strip()
    return result if result else code_str.strip()

# =============================
# Validate Python Code
# =============================
def validate_code(code_str):
    """Check if code is valid Python and can be compiled."""
    try:
        ast.parse(code_str)
        compile(code_str, '<string>', 'exec')
        return True, None
    except SyntaxError as e:
        return False, f"Syntax Error: {e}"
    except Exception as e:
        return False, f"Validation Error: {e}"

# =============================
# Run Unit Tests Dynamically
# =============================
def run_unit_tests(test_file, module_name):
    """Run a unittest file and capture results."""
    try:
        spec = importlib.util.spec_from_loader(module_name, loader=None)
        module = importlib.util.module_from_spec(spec)
        with open(test_file, 'r') as f:
            code = f.read()
        exec(code, module.__dict__)
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(module)
        stream = StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
        return stream.getvalue(), result
    except Exception as e:
        return f"Error: {str(e)}\n{traceback.format_exc()}", None

# =============================
# Calculate BLEU Score
# =============================
def calculate_bleu_score(reference, candidate):
    """Calculate BLEU score between reference and candidate code."""
    # Tokenize by splitting on whitespace and special characters
    ref_tokens = re.findall(r'\w+|[^\w\s]', reference.lower())
    cand_tokens = re.findall(r'\w+|[^\w\s]', candidate.lower())
    
    if not ref_tokens or not cand_tokens:
        return 0.0
    
    smoothing = SmoothingFunction().method1
    score = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothing)
    return score

# =============================
# Classify Error Type
# =============================
def classify_error_type(buggy_code):
    """Classify error as syntax, runtime, or logical."""
    # Try to compile (syntax check)
    try:
        compile(buggy_code, '<string>', 'exec')
    except SyntaxError:
        return "syntax"
    
    # Try to execute (runtime check)
    try:
        exec(buggy_code, {})
        return "logical"  # Runs but produces wrong output
    except Exception as e:
        return "runtime"

# =============================
# Generate Fix Explanation using CodeT5
# =============================
def generate_fix_explanation(model_path, buggy_code, max_length=128):
    """Generate fix explanation with improved context."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    except Exception as e:
        print(f"Tokenizer loading failed: {e}\nUsing fallback pretrained tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("Salesforce/codet5-base", use_fast=False)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    
    # Simple prompt for CodeT5
    inputs = tokenizer(buggy_code, return_tensors="pt", truncation=True, padding=True, max_length=512)
    outputs = model.generate(
        **inputs, 
        max_length=max_length, 
        num_beams=5, 
        temperature=0.7,
        do_sample=True,
        top_p=0.95,
        early_stopping=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# =============================
# Generate Fixed Code via Groq - SIMPLIFIED
# =============================
def generate_fixed_code_grok(buggy_code, explanation, groq_client, attempt=1):
    """Generate fixed code with simplified, more reliable prompting."""
    
    prompt = f"""Fix this Python code. Return ONLY the corrected Python code, nothing else.

Buggy Code:
{buggy_code}

Issue: {explanation}

Requirements:
1. Add proper error handling (try-except)
2. Validate inputs
3. Handle edge cases
4. Keep it simple and working

Return only the fixed Python code:"""

    try:
        completion = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,  # Very low for consistency
            max_completion_tokens=2048,
            top_p=0.8,
            stream=False  # Disable streaming for reliability
        )
        
        full_response = completion.choices[0].message.content
        print(full_response)
        
        cleaned_code = clean_code(full_response)
        
        # Validate
        is_valid, error = validate_code(cleaned_code)
        if is_valid:
            return cleaned_code
        else:
            print(f"\n⚠ Validation failed: {error}")
            if attempt < 3:
                print(f"Retrying... (Attempt {attempt + 1}/3)")
                time.sleep(1)
                return generate_fixed_code_grok(buggy_code, explanation + f"\n\nPrevious error: {error}", groq_client, attempt + 1)
            return cleaned_code
                
    except Exception as e:
        print(f"\nError: {e}")
        raise

# =============================
# Generate Unit Tests - MUCH MORE EXPLICIT
# =============================
def generate_unit_tests_grok(module_name, fixed_code, groq_client, attempt=1):
    """Generate unit tests with very explicit requirements."""
    
    # Extract function names from fixed code
    functions = re.findall(r'def (\w+)\(', fixed_code)
    func_list = ', '.join(functions) if functions else 'the functions'
    
    prompt = f"""Generate Python unittest code. Return ONLY the test code, nothing else.

Module name: {module_name}
Functions to test: {func_list}

Module Code:
{fixed_code}

Create a test file with this EXACT structure:

import unittest
import {module_name}

class Test{module_name.title().replace('_', '')}(unittest.TestCase):
    
    def test_function_normal_case(self):
        # Test with valid inputs
        result = {module_name}.function_name(valid_args)
        self.assertEqual(result, expected_value)
    
    def test_function_edge_case(self):
        # Test edge cases
        result = {module_name}.function_name(edge_case_args)
        self.assertIsNotNone(result)
    
    def test_function_exception(self):
        # Test exception handling
        with self.assertRaises(ExpectedError):
            {module_name}.function_name(invalid_args)

if __name__ == '__main__':
    unittest.main()

CRITICAL: 
- Write at least 5 test methods
- Use actual function names from the module
- Use real test values
- Import {module_name} at the top
- Include if __name__ == '__main__': unittest.main()

Return only the complete test code:"""

    try:
        completion = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_completion_tokens=3096,
            top_p=0.8,
            stream=False
        )
        
        full_response = completion.choices[0].message.content
        print(full_response)
        
        cleaned_code = clean_code(full_response)
        
        # Ensure unittest import exists
        if 'import unittest' not in cleaned_code:
            cleaned_code = f"import unittest\nimport {module_name}\n\n" + cleaned_code
        
        if f'import {module_name}' not in cleaned_code:
            cleaned_code = cleaned_code.replace('import unittest', f'import unittest\nimport {module_name}')
        
        # Ensure main block exists
        if "if __name__ == '__main__':" not in cleaned_code:
            cleaned_code += "\n\nif __name__ == '__main__':\n    unittest.main()\n"
        
        # Validate
        is_valid, error = validate_code(cleaned_code)
        if is_valid:
            return cleaned_code
        else:
            print(f"\n⚠ Test validation failed: {error}")
            if attempt < 2:
                print(f"Retrying test generation... (Attempt {attempt + 1}/2)")
                time.sleep(1)
                return generate_unit_tests_grok(module_name, fixed_code, groq_client, attempt + 1)
            return cleaned_code
            
    except Exception as e:
        print(f"\nError: {e}")
        raise

# =============================
# Evaluate Single Test Case
# =============================
def evaluate_test_case(buggy_code, reference_fix, model_path, groq_client, module_name, case_num):
    """Evaluate a single test case and return metrics."""
    print("\n" + "="*70)
    print(f"TEST CASE {case_num}")
    print("="*70)
    print("BUGGY CODE:")
    print(buggy_code)
    
    # Classify error type
    error_type = classify_error_type(buggy_code)
    print(f"\nError Type: {error_type.upper()}")
    
    # Generate fix explanation
    print("\n--- Generating Fix Explanation ---")
    try:
        explanation = generate_fix_explanation(model_path, buggy_code)
        print(f"Explanation: {explanation}")
        
        # Calculate BLEU score
        bleu_score = calculate_bleu_score(reference_fix, explanation)
        print(f"BLEU Score: {bleu_score:.4f}")
    except Exception as e:
        print(f"Error generating explanation: {e}")
        explanation = "Fix the error in the code"
        bleu_score = 0.0
    
    # Generate fixed code
    print("\n--- Generating Fixed Code ---")
    try:
        fixed_code = generate_fixed_code_grok(buggy_code, explanation, groq_client)
        
        # Save fixed code
        with open(f"{module_name}.py", "w") as f:
            f.write(fixed_code)
        print(f"\n✓ Saved to {module_name}.py")
    except Exception as e:
        print(f"✗ Error generating fixed code: {e}")
        return None
    
    # Generate unit tests
    print("\n--- Generating Unit Tests ---")
    try:
        test_code = generate_unit_tests_grok(module_name, fixed_code, groq_client)
        test_file = f"test_{module_name}.py"
        with open(test_file, "w") as f:
            f.write(test_code)
        print(f"\n✓ Saved to {test_file}")
    except Exception as e:
        print(f"✗ Error generating tests: {e}")
        return None
    
    # Run unit tests
    print("\n--- Running Unit Tests ---")
    test_output, test_result = run_unit_tests(test_file, module_name)
    print(test_output)
    
    # Calculate accuracy
    if test_result and test_result.testsRun > 0:
        passed = test_result.testsRun - len(test_result.failures) - len(test_result.errors)
        unittest_accuracy = (passed / test_result.testsRun) * 100
        print(f"\n✓ Tests Run: {test_result.testsRun}")
        print(f"✓ Passed: {passed}")
        print(f"✓ Unit Test Accuracy: {unittest_accuracy:.2f}%")
    else:
        unittest_accuracy = 0
        print("\n✗ No tests were run")
    
    # Combined accuracy
    combined = (0.2 * bleu_score * 100) + (0.8 * unittest_accuracy)
    
    return {
        'error_type': error_type,
        'bleu_score': bleu_score,
        'unittest_accuracy': unittest_accuracy,
        'combined_accuracy': combined,
        'passed': combined >= 60  # Pass threshold
    }

# =============================
# Evaluate Multiple Test Cases
# =============================
def evaluate_multiple_cases(test_cases: List[Dict], model_path, groq_client):
    """Evaluate multiple test cases and generate report."""
    results = {
        'syntax': {'cases': [], 'total': 0, 'passed': 0},
        'runtime': {'cases': [], 'total': 0, 'passed': 0},
        'logical': {'cases': [], 'total': 0, 'passed': 0}
    }
    
    all_results = []
    
    for i, test_case in enumerate(test_cases, 1):
        try:
            result = evaluate_test_case(
                test_case['buggy_code'],
                test_case['reference_fix'],
                model_path,
                groq_client,
                f"temp_module_{i}",
                i
            )
            
            if result:
                error_type = result['error_type']
                results[error_type]['cases'].append(result)
                results[error_type]['total'] += 1
                if result['passed']:
                    results[error_type]['passed'] += 1
                all_results.append(result)
            
            time.sleep(2)  # Rate limiting
            
        except Exception as e:
            print(f"\n✗ Failed test case {i}: {e}")
            traceback.print_exc()
    
    # Generate report
    print("\n\n" + "="*70)
    print("FINAL EVALUATION REPORT")
    print("="*70)
    
    for error_type in ['syntax', 'runtime', 'logical']:
        data = results[error_type]
        if data['total'] > 0:
            cases = data['cases']
            avg_bleu = sum(c['bleu_score'] for c in cases) / len(cases)
            avg_unittest = sum(c['unittest_accuracy'] for c in cases) / len(cases)
            avg_combined = sum(c['combined_accuracy'] for c in cases) / len(cases)
            success_rate = (data['passed'] / data['total']) * 100
            
            print(f"\n{error_type.upper()} ERRORS:")
            print(f"  Cases: {data['total']}")
            print(f"  Passed: {data['passed']}")
            print(f"  Success Rate: {success_rate:.2f}%")
            print(f"  Avg BLEU: {avg_bleu:.4f} ({avg_bleu*100:.2f}%)")
            print(f"  Avg Unit Test: {avg_unittest:.2f}%")
            print(f"  Avg Combined (20% BLEU + 80% Tests): {avg_combined:.2f}%")
    
    if all_results:
        final_bleu = sum(r['bleu_score'] for r in all_results) / len(all_results)
        final_unittest = sum(r['unittest_accuracy'] for r in all_results) / len(all_results)
        final_combined = sum(r['combined_accuracy'] for r in all_results) / len(all_results)
        total_passed = sum(1 for r in all_results if r['passed'])
        overall_success = (total_passed / len(all_results)) * 100
        
        print(f"\n{'='*70}")
        print("OVERALL PERFORMANCE:")
        print(f"  Total Cases: {len(all_results)}")
        print(f"  Passed Cases: {total_passed}")
        print(f"  Overall Success Rate: {overall_success:.2f}%")
        print(f"  Avg BLEU Score: {final_bleu:.4f} ({final_bleu*100:.2f}%)")
        print(f"  Avg Unit Test Accuracy: {final_unittest:.2f}%")
        print(f"  FINAL COMBINED ACCURACY: {final_combined:.2f}%")
        print(f"{'='*70}")
    
    return results

# =============================
# MAIN
# =============================
if __name__ == "__main__":
    # 15 Test cases covering syntax, runtime, and logical errors
    test_cases = [
        # RUNTIME ERRORS
        {
            'buggy_code': '''def divide(a, b):
    return a / b
result = divide(10, 0)
print(result)''',
            'reference_fix': 'check if divisor is zero before division'
        },
        {
            'buggy_code': '''def get_item(lst, index):
    return lst[index]
result = get_item([1, 2, 3], 5)''',
            'reference_fix': 'validate index is within list bounds'
        },
        {
            'buggy_code': '''def convert_to_int(value):
    return int(value)
result = convert_to_int("abc")''',
            'reference_fix': 'handle invalid string to int conversion'
        },
        {
            'buggy_code': '''def open_file(filename):
    f = open(filename, 'r')
    return f.read()
content = open_file("nonexistent.txt")''',
            'reference_fix': 'check if file exists before opening'
        },
        {
            'buggy_code': '''def get_value(d, key):
    return d[key]
result = get_value({}, 'missing')''',
            'reference_fix': 'check if key exists in dictionary'
        },
        # LOGICAL ERRORS
        {
            'buggy_code': '''def calculate_average(numbers):
    total = sum(numbers)
    return total / len(numbers)
avg = calculate_average([])''',
            'reference_fix': 'handle empty list case'
        },
        {
            'buggy_code': '''def is_even(n):
    return n % 2 == 1
print(is_even(4))''',
            'reference_fix': 'fix modulo check for even numbers'
        },
        {
            'buggy_code': '''def factorial(n):
    if n == 0:
        return 0
    return n * factorial(n - 1)
print(factorial(5))''',
            'reference_fix': 'factorial of zero should be one'
        },
        {
            'buggy_code': '''def find_max(lst):
    max_val = 0
    for num in lst:
        if num > max_val:
            max_val = num
    return max_val
print(find_max([-5, -2, -10]))''',
            'reference_fix': 'initialize max with first element or negative infinity'
        },
        {
            'buggy_code': '''def reverse_string(s):
    return s[::-2]
print(reverse_string("hello"))''',
            'reference_fix': 'use correct slice to reverse string'
        },
        # SYNTAX ERRORS
        {
            'buggy_code': '''def greet(name)
    print("Hello", name)
greet("World")''',
            'reference_fix': 'add colon after function definition'
        },
        {
            'buggy_code': '''def add_numbers(a, b):
    result = a + b
   return result
print(add_numbers(5, 3))''',
            'reference_fix': 'fix indentation of return statement'
        },
        {
            'buggy_code': '''def multiply(x, y):
    return x * y
result = multiply(3, 4
print(result)''',
            'reference_fix': 'close the function call parenthesis'
        },
        {
            'buggy_code': '''def create_list():
    items = [1, 2, 3,
    return items
print(create_list())''',
            'reference_fix': 'close the list bracket'
        },
        {
            'buggy_code': '''def check_value(x):
    if x > 0
        return "positive"
    return "negative"
print(check_value(5))''',
            'reference_fix': 'add colon after if condition'
        }
    ]
    
    if not GROQ_AVAILABLE:
        print("ERROR: Install groq: pip install groq")
        sys.exit(1)
    
    try:
        # groq_client = Groq(api_key)
        print("✓ Groq initialized\n")
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    
    model_path = r"C:\Users\Zaima\Downloads\bug_exp (1)\bug_exp\bug_exp\bug_explainer_model\checkpoint-60000"
    
    # Run evaluation on all 15 test cases
    results = evaluate_multiple_cases(test_cases, model_path, groq_client)
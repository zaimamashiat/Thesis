from dotenv import load_dotenv
load_dotenv()
import os
import unittest
import sys
import json
import requests
import multiprocessing
import time
import re
from io import StringIO

class TimeoutException(Exception):
    pass

# -------------------- Test Runner --------------------
def _run_tests_worker(test_file, return_dict):
    """Worker function to run tests in separate process."""
    try:
        import io
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=".", pattern=test_file)
        stream = io.StringIO()
        runner = unittest.TextTestRunner(verbosity=2, stream=stream)
        result = runner.run(suite)
        return_dict['tests_run'] = result.testsRun
        return_dict['failures'] = len(result.failures)
        return_dict['errors'] = len(result.errors)
        return_dict['skipped'] = len(result.skipped)
        return_dict['success'] = True
        return_dict['output'] = stream.getvalue()
    except Exception as e:
        return_dict['error'] = str(e)
        return_dict['success'] = False

class WritableObject:
    def __init__(self):
        self.content = []
    def write(self, st):
        self.content.append(st)
    def read(self):
        return ''.join(self.content)

# -------------------- Code Cleaning --------------------
def smart_clean_code(content):
    """Keep imports and functions, remove top-level test code."""
    content = content.strip()
    if content.startswith('```python'):
        content = content[10:]
    elif content.startswith('```'):
        content = content[3:]
    if content.endswith('```'):
        content = content[:-3]
    content = content.strip()
    
    lines = content.split('\n')
    cleaned_lines = []
    in_function = False
    function_indent = 0
    
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            cleaned_lines.append(line)
            continue
        if stripped.startswith('def ') or stripped.startswith('class '):
            in_function = True
            function_indent = len(line) - len(line.lstrip())
            cleaned_lines.append(line)
            continue
        if in_function:
            current_indent = len(line) - len(line.lstrip())
            if not stripped or current_indent > function_indent:
                cleaned_lines.append(line)
            else:
                in_function = False
    return '\n'.join(cleaned_lines)

# -------------------- Test File Update --------------------
def update_test_import(test_file, current_module, original_module="calculator"):
    """Update import statements in generated test files."""
    try:
        with open(test_file, "r") as f:
            test_code = f.read()
        test_code = test_code.replace(f"from {original_module} import", f"from {current_module} import")
        test_code = test_code.replace(f"import {original_module}", f"import {current_module}")
        with open(test_file, "w") as f:
            f.write(test_code)
    except Exception as e:
        print(f"Error updating test import: {e}")

# -------------------- API Call with Retry --------------------
def make_api_call_with_retry(headers, payload, max_retries=3, base_delay=2):
    """Make API call with exponential backoff."""
    for attempt in range(max_retries):
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429 and attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"⚠ Rate limit. Waiting {delay}s...")
                time.sleep(delay)
            else:
                raise
        except requests.RequestException as e:
            if attempt < max_retries - 1:
                print(f"⚠ Retry in {base_delay}s...")
                time.sleep(base_delay)
            else:
                raise
    return None

# -------------------- Runtime Error Detection --------------------
def detect_runtime_error(code, module_name):
    """Run code to detect runtime errors."""
    code_file = f"{module_name}_runtime_test.py"
    try:
        with open(code_file, "w") as f:
            f.write(code)
        import subprocess
        result = subprocess.run([sys.executable, code_file], capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return result.stderr[:200]
        return None
    except subprocess.TimeoutExpired:
        return "TIMEOUT: Infinite loop detected"
    finally:
        if os.path.exists(code_file):
            os.remove(code_file)

# -------------------- Syntax Fix --------------------
def fix_syntax(code, syntax_error, api_key):
    """Fix syntax errors using API."""
    code_fix_prompt = f"fix\n{syntax_error}\n{code}"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": "llama3-70b-8192", "messages":[{"role":"user","content":code_fix_prompt}], "temperature":0.1}
    try:
        result = make_api_call_with_retry(headers, payload)
        if not result:
            return None
        fixed_code = smart_clean_code(result["choices"][0]["message"]["content"])
        return fixed_code
    except:
        return None

# -------------------- Generate Unit Tests --------------------
def generate_unit_tests_for_correct_code(code, module_name, api_key):
    """Generate tests for correct code."""
    test_prompt = f"""
    Generate unittest tests for CORRECT Python code.
    Code:
    ```python
    {code}
    ```
    Import: from {module_name} import *
    """
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": "llama3-70b-8192", "messages":[{"role":"user","content":test_prompt}], "temperature":0.2}
    try:
        result = make_api_call_with_retry(headers, payload)
        if not result:
            return None
        test_code = smart_clean_code(result["choices"][0]["message"]["content"])
        if "unittest.main()" not in test_code:
            test_code += "\n\nif __name__ == '__main__':\n    unittest.main()\n"
        return test_code
    except:
        return None

# -------------------- Run Unit Tests Safely --------------------
def run_unit_tests_safe(test_file, timeout_seconds=10):
    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    process = multiprocessing.Process(target=_run_tests_worker, args=(test_file, return_dict))
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        return None, True, ""
    if return_dict.get('success'):
        class TestResult:
            def __init__(self, tests_run, failures, errors, skipped):
                self.testsRun = tests_run
                self.failures = ['dummy']*failures
                self.errors = ['dummy']*errors
                self.skipped = ['dummy']*skipped
        result = TestResult(return_dict.get('tests_run',0), return_dict.get('failures',0),
                            return_dict.get('errors',0), return_dict.get('skipped',0))
        return result, False, return_dict.get('output',"")
    return None, False, ""

# -------------------- Full Pipeline for One Test Case --------------------
def run_pipeline_on_code(test_case, api_key):
    id = test_case['id']
    name = test_case.get('name', f"Bug {id}")
    code = test_case['code']
    module_name = f"test_module_{id}"
    results = {'id': id, 'name': name, 'syntax_fixed': False, 'runtime_fixed': False, 'logical_fixed': False,
               'unit_tests_passed_original': 0, 'unit_tests_passed_fixed':0, 'total_unit_tests':0,
               'timeout_original': False, 'timeout_fixed': False, 'had_syntax_error': False}

    code_file = f"{module_name}.py"
    code_cleaned = smart_clean_code(code)
    with open(code_file, "w") as f:
        f.write(code_cleaned)
    
    # Syntax check
    try:
        compile(code, "test.py", 'exec')
    except SyntaxError as e:
        results['had_syntax_error'] = True
        fixed_code = fix_syntax(code, str(e), api_key)
        if fixed_code:
            try:
                compile(fixed_code, "test.py", 'exec')
                code = fixed_code
                code_cleaned = fixed_code
                with open(code_file, "w") as f:
                    f.write(code_cleaned)
                results['syntax_fixed'] = True
            except SyntaxError:
                return results
    
    # Runtime test
    runtime_error = detect_runtime_error(code, module_name)
    
    # Generate tests
    test_code = generate_unit_tests_for_correct_code(code, module_name, api_key)
    if not test_code:
        return results
    test_file = f"test_{module_name}.py"
    with open(test_file, "w") as f:
        f.write(test_code)
    
    # Run tests
    test_result, timed_out, test_output = run_unit_tests_safe(test_file)
    if timed_out:
        results['timeout_original'] = True
    elif test_result:
        results['total_unit_tests'] = test_result.testsRun
        results['unit_tests_passed_original'] = test_result.testsRun - len(test_result.failures) - len(test_result.errors)
    
    # Cleanup
    for f in [code_file, test_file, f"fixed_{module_name}.py"]:
        if os.path.exists(f):
            os.remove(f)
    return results

# -------------------- Main --------------------
def main():
    api_key = os.getenv("GROQ_API_KEY") or "dummy_api_key"
    print("="*80)
    print("BUG FIX PIPELINE")
    print("="*80)
    
    TEST_CASES = []
    with open(r"D:\Thesis\compare\python_train.json","r") as f:
        for line in f:
            if line.strip():
                fixed_line = re.sub(r'([\{,]\s*)(\w+)(\s*:)', r'\1"\2"\3', line)
                TEST_CASES.append(json.loads(fixed_line))
    
    all_results = []
    for test_case in TEST_CASES:
        result = run_pipeline_on_code(test_case, api_key)
        all_results.append(result)
    
    # Summary
    total = len(all_results)
    syntax_fixed = sum(1 for r in all_results if r.get('syntax_fixed'))
    runtime_fixed = sum(1 for r in all_results if r.get('runtime_fixed'))
    logical_fixed = sum(1 for r in all_results if r.get('logical_fixed'))
    print(f"Total: {total} | Syntax fixed: {syntax_fixed} | Runtime fixed: {runtime_fixed} | Logical fixed: {logical_fixed}")
    
    # Save results
    with open("evaluation_results.json","w") as f:
        json.dump(all_results, f, indent=2)

if __name__ == "__main__":
    try:
        multiprocessing.set_start_method('spawn')
    except RuntimeError:
        pass
    main()

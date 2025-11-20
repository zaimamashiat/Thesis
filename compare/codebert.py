import os
import json
import unittest
import requests
from io import StringIO
import re
import sys
from transformers import RobertaTokenizer, RobertaForMaskedLM
import torch

# =============================
# Helper Functions
# =============================
def debug_json_structure(json_file_path, num_entries=2):
    """Debug function to inspect JSON file structure."""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        
        print(f"File size: {len(content)} characters")
        print(f"First 200 characters:\n{content[:200]}\n")
        
        # Try parsing
        try:
            data = json.loads(content)
            print(f"Parsed as JSON: {type(data)}")
            
            # Handle wrapped data
            if isinstance(data, dict):
                print(f"Top-level keys: {list(data.keys())}")
                # Look for dataset key
                for key in ['BUGGY_CODE_DATASET', 'data', 'codes', 'entries', 'dataset']:
                    if key in data:
                        actual_data = data[key]
                        print(f"\nFound dataset in '{key}' field: {type(actual_data)}")
                        if isinstance(actual_data, list):
                            print(f"Number of entries: {len(actual_data)}")
                            data = actual_data
                            break
            
            if isinstance(data, list):
                print(f"Number of entries in list: {len(data)}")
                for i, entry in enumerate(data[:num_entries]):
                    print(f"\nEntry {i}: {type(entry)}")
                    if isinstance(entry, dict):
                        print(f"  Keys: {list(entry.keys())}")
                        print(f"  ID: {entry.get('id', 'N/A')}")
                        code = entry.get('code', '')
                        print(f"  Code length: {len(code)} characters")
                        print(f"  Code preview: {code[:100]}...")
            elif isinstance(data, dict):
                print(f"Single entry with keys: {list(data.keys())}")
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            # Try JSON Lines
            lines = content.split('\n')
            print(f"\nTrying JSON Lines format ({len(lines)} lines)...")
            for i, line in enumerate(lines[:num_entries]):
                if line.strip():
                    try:
                        entry = json.loads(line)
                        print(f"\nLine {i}: {type(entry)}")
                        if isinstance(entry, dict):
                            print(f"  Keys: {list(entry.keys())}")
                    except:
                        print(f"Line {i}: Not valid JSON")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def clean_code(content):
    """Remove Markdown formatting and extra whitespace from code."""
    content = content.strip()
    if content.startswith('```python'):
        content = content[10:]
    elif content.startswith('```'):
        content = content[3:]
    if content.endswith('```'):
        content = content[:-3]
    return content.strip()

def load_code_from_json(json_file_path, entry_id=None):
    """Load Python code from JSON file."""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            
            # Try to parse as JSON array
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                # If fails, try to parse as JSON Lines (one JSON object per line)
                data = []
                for line in content.split('\n'):
                    line = line.strip()
                    if line:
                        try:
                            data.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        
        # Handle wrapped JSON (e.g., {"BUGGY_CODE_DATASET": [...]})
        if isinstance(data, dict):
            # Look for common wrapper keys
            for key in ['BUGGY_CODE_DATASET', 'data', 'codes', 'entries', 'dataset']:
                if key in data and isinstance(data[key], list):
                    data = data[key]
                    print(f"Found dataset in '{key}' field with {len(data)} entries")
                    break
            else:
                # If no wrapper found, treat as single entry
                data = [data]
        elif not isinstance(data, list):
            print(f"Unexpected data format: {type(data)}")
            return None
        
        if entry_id is not None:
            # Find specific entry by ID
            for entry in data:
                if isinstance(entry, dict) and entry.get('id') == entry_id:
                    return entry.get('code', '')
            print(f"Entry with id {entry_id} not found.")
            print(f"Available IDs: {[e.get('id') for e in data[:10] if isinstance(e, dict)]}...")
            return None
        else:
            # Return all entries
            return data
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        import traceback
        traceback.print_exc()
        return None

# =============================
# Generate Unit Tests via Groq API
# =============================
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
        f"Output only the test file content, without additional explanations or Markdown formatting.\n\n"
        f"Code:\n{code}\n\nModule name: {module_name}"
    )
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": test_prompt}],
        "temperature": 0.3
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        test_code = clean_code(response.json()["choices"][0]["message"]["content"])
        return test_code
    except requests.RequestException as e:
        print(f"Error generating unit tests with Groq API: {e}")
        return None

# =============================
# Run Unit Tests
# =============================
def run_unit_tests(module_name, test_code):
    """Run unit tests dynamically and return results."""
    # Write test file
    test_file = f"test_{module_name}.py"
    try:
        with open(test_file, "w", encoding='utf-8') as f:
            f.write(test_code)
    except Exception as e:
        print(f"Error writing test file: {e}")
        return None, None, 0, 0
    
    # Run tests
    try:
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromName(test_file[:-3])
        stream = StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
        
        output = stream.getvalue()
        passed = result.testsRun - len(result.failures) - len(result.errors)
        total = result.testsRun
        
        return output, result, passed, total
    except Exception as e:
        print(f"Error running tests: {e}")
        return str(e), None, 0, 0
    finally:
        # Cleanup
        if os.path.exists(test_file):
            try:
                os.remove(test_file)
            except:
                pass

# =============================
# Fix Code with CodeBERT
# =============================
class CodeBERTFixer:
    def __init__(self):
        """Initialize CodeBERT model for code fixing."""
        print("Loading CodeBERT model...")
        self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
        self.model = RobertaForMaskedLM.from_pretrained("microsoft/codebert-base")
        self.model.eval()
        print("CodeBERT model loaded successfully.")
    
    def fix_code_with_groq(self, code, error_message, api_key):
        """Use Groq API to fix code based on error message."""
        fix_prompt = (
            f"The following Python code has errors. Fix the code to make it work correctly.\n\n"
            f"Error:\n{error_message}\n\n"
            f"Code:\n{code}\n\n"
            f"Provide only the corrected Python code without any explanations or Markdown formatting."
        )
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        payload = {
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [{"role": "user", "content": fix_prompt}],
            "temperature": 0.2
        }
        
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            fixed_code = clean_code(response.json()["choices"][0]["message"]["content"])
            return fixed_code
        except requests.RequestException as e:
            print(f"Error fixing code with Groq API: {e}")
            return None
    
    def analyze_and_fix(self, code, test_result, api_key):
        """Analyze test failures and fix code."""
        if test_result is None:
            return code
        
        # Extract error messages
        errors = []
        for failure in test_result.failures:
            errors.append(failure[1])
        for error in test_result.errors:
            errors.append(error[1])
        
        if not errors:
            return code
        
        error_summary = "\n\n".join(errors[:3])  # Limit to first 3 errors
        print(f"\nAttempting to fix code based on {len(errors)} error(s)...")
        
        fixed_code = self.fix_code_with_groq(code, error_summary, api_key)
        return fixed_code if fixed_code else code

# =============================
# Main Testing Pipeline
# =============================
def test_and_fix_pipeline(json_file, api_key, entry_id=None, max_fix_attempts=2, limit=None):
    """
    Complete pipeline: Load code, generate tests, run tests, fix code, re-run tests.
    
    Args:
        json_file: Path to JSON file with code entries
        api_key: Groq API key
        entry_id: Specific entry ID to test (None for all entries)
        max_fix_attempts: Maximum number of fix attempts
        limit: Maximum number of entries to process (None for all)
    """
    # Load code entries
    if entry_id is not None:
        code = load_code_from_json(json_file, entry_id)
        if code is None:
            return
        entries = [{"id": entry_id, "code": code}]
    else:
        entries = load_code_from_json(json_file)
        if not entries:
            print("No entries found in JSON file.")
            return
        
        # Apply limit if specified
        if limit is not None and limit > 0:
            print(f"\nProcessing first {limit} entries out of {len(entries)} total entries.")
            entries = entries[:limit]
        else:
            print(f"\nProcessing all {len(entries)} entries.")
    
    # Initialize CodeBERT fixer
    fixer = CodeBERTFixer()
    
    # Results storage
    results = []
    
    for idx, entry in enumerate(entries):
        # Ensure entry is a dictionary
        if not isinstance(entry, dict):
            print(f"\nSkipping entry {idx}: Invalid format (expected dict, got {type(entry)})")
            continue
            
        entry_id = entry.get('id', idx)
        code = entry.get('code', '')
        
        if not code:
            print(f"\nSkipping entry {entry_id}: No code found.")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing Entry {idx + 1}/{len(entries)} (ID: {entry_id})")
        print(f"{'='*60}")
        
        module_name = f"module_{entry_id}"
        
        # Write code to file
        code_file = f"{module_name}.py"
        try:
            with open(code_file, "w", encoding='utf-8') as f:
                f.write(code)
        except Exception as e:
            print(f"Error writing code file: {e}")
            continue
        
        # Generate tests
        print("\nGenerating unit tests...")
        test_code = generate_unit_tests(code, module_name, api_key)
        
        if test_code is None:
            print("Failed to generate tests.")
            results.append({
                "id": entry_id,
                "initial_accuracy": 0,
                "final_accuracy": 0,
                "tests_passed": 0,
                "total_tests": 0
            })
            continue
        
        # Run initial tests
        print("\nRunning initial tests...")
        output, result, passed, total = run_unit_tests(module_name, test_code)
        
        if total == 0:
            print("No tests were run.")
            initial_accuracy = 0
        else:
            initial_accuracy = (passed / total) * 100
            print(f"\nInitial Results: {passed}/{total} tests passed ({initial_accuracy:.1f}%)")
        
        # Attempt to fix code if tests failed
        final_passed = passed
        final_total = total
        final_accuracy = initial_accuracy
        
        attempt = 0
        current_code = code
        
        while attempt < max_fix_attempts and final_passed < final_total:
            attempt += 1
            print(f"\n--- Fix Attempt {attempt}/{max_fix_attempts} ---")
            
            # Fix code
            fixed_code = fixer.analyze_and_fix(current_code, result, api_key)
            
            if fixed_code == current_code:
                print("No changes made to code.")
                break
            
            # Write fixed code
            try:
                with open(code_file, "w", encoding='utf-8') as f:
                    f.write(fixed_code)
                current_code = fixed_code
            except Exception as e:
                print(f"Error writing fixed code: {e}")
                break
            
            # Re-run tests
            print("Re-running tests with fixed code...")
            output, result, final_passed, final_total = run_unit_tests(module_name, test_code)
            
            if final_total > 0:
                final_accuracy = (final_passed / final_total) * 100
                print(f"Results after fix: {final_passed}/{final_total} tests passed ({final_accuracy:.1f}%)")
                
                if final_passed == final_total:
                    print("All tests passed!")
                    break
        
        # Store results
        results.append({
            "id": entry_id,
            "initial_accuracy": initial_accuracy,
            "final_accuracy": final_accuracy,
            "initial_passed": passed,
            "final_passed": final_passed,
            "total_tests": final_total,
            "fix_attempts": attempt
        })
        
        # Cleanup
        if os.path.exists(code_file):
            try:
                os.remove(code_file)
            except:
                pass
    
    # Summary Report
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    
    for result in results:
        print(f"\nEntry ID {result['id']}:")
        print(f"  Initial: {result['initial_passed']}/{result['total_tests']} tests passed ({result['initial_accuracy']:.1f}%)")
        print(f"  Final:   {result['final_passed']}/{result['total_tests']} tests passed ({result['final_accuracy']:.1f}%)")
        print(f"  Improvement: {result['final_accuracy'] - result['initial_accuracy']:.1f}%")
    
    # Overall statistics
    if results:
        avg_initial = sum(r['initial_accuracy'] for r in results) / len(results)
        avg_final = sum(r['final_accuracy'] for r in results) / len(results)
        total_passed = sum(r['final_passed'] for r in results)
        total_tests = sum(r['total_tests'] for r in results)
        
        print(f"\n{'='*60}")
        print(f"Average Initial Accuracy: {avg_initial:.1f}%")
        print(f"Average Final Accuracy: {avg_final:.1f}%")
        print(f"Overall: {total_passed}/{total_tests} tests passed ({(total_passed/total_tests*100) if total_tests > 0 else 0:.1f}%)")
        print(f"{'='*60}")
    
    return results

# =============================
# Usage Example
# =============================
if __name__ == "__main__":
    # Configuration
    JSON_FILE = r"D:\Thesis\compare\python_train.json"
    GROQ_API_KEY =  # Replace with your actual API key
    
    # First, debug the JSON structure
    print("Debugging JSON file structure...\n")
    debug_json_structure(JSON_FILE, num_entries=2)
    
    print("\n" + "="*60)
    
    # Ask user what to run
    print("Options:")
    print("1. Test a specific entry by ID")
    print("2. Test first N entries")
    print("3. Test ALL entries")
    choice = input("\nEnter your choice (1/2/3) or press Enter for option 3: ").strip()
    
    entry_id = None
    limit = None
    
    if choice == "1":
        entry_id = int(input("Enter entry ID: "))
    elif choice == "2":
        limit = int(input("Enter number of entries to test: "))
    else:
        print("Running ALL entries...")
    
    print("="*60 + "\n")
    
    # Run the pipeline
    results = test_and_fix_pipeline(
        json_file=JSON_FILE,
        api_key=GROQ_API_KEY,
        entry_id=entry_id,
        max_fix_attempts=2,
        limit=limit
    )
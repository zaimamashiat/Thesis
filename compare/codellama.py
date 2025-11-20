import os
import json
import unittest
import requests
from io import StringIO
import re
import sys
import shutil
from groq import Groq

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
    if not content:
        return ""
    
    content = content.strip()
    
    # Remove markdown code blocks
    if content.startswith('```python'):
        content = content[9:]
    elif content.startswith('```'):
        content = content[3:]
    
    if content.endswith('```'):
        content = content[:-3]
    
    # Remove any leading/trailing whitespace again
    content = content.strip()
    
    # Check if there's explanatory text before code
    lines = content.split('\n')
    
    # Find where actual code starts (look for import, def, class, etc.)
    code_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and (
            stripped.startswith('import ') or 
            stripped.startswith('from ') or
            stripped.startswith('def ') or
            stripped.startswith('class ') or
            stripped.startswith('@') or
            (i > 0 and lines[i-1].strip().startswith('"""'))
        ):
            code_start = i
            break
    
    if code_start > 0:
        content = '\n'.join(lines[code_start:])
    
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
# Generate Unit Tests via Groq API (OpenAI OSS)
# =============================
def generate_unit_tests(code, module_name, groq_client):
    """Generate a unit test file for any Python codebase using OpenAI OSS via Groq."""
    test_prompt = f"""Create a complete unit test file for the following Python code using the unittest framework.

PYTHON CODE TO TEST:
```python
{code}
```

MODULE NAME: {module_name}

REQUIREMENTS:
1. Import from module as: from {module_name} import *
2. Create a test class named Test{module_name.capitalize()}
3. For each public function/method (not starting with _):
   - Write test cases for normal inputs
   - Write test cases for edge cases (empty, zero, negative, boundary values)
   - Write test cases for error conditions if applicable
4. Use descriptive test method names starting with test_
5. Include docstrings for each test method
6. Use self.assertEqual, self.assertTrue, self.assertRaises as appropriate
7. If testing classes, include setUp method to initialize instances

OUTPUT:
Provide ONLY the complete Python test file code. No explanations, no markdown formatting, just raw Python code that can be executed directly."""
    
    try:
        completion = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": test_prompt}],
            temperature=0.3,
            max_completion_tokens=4096,
            top_p=1,
            reasoning_effort="medium"
        )
        test_code = clean_code(completion.choices[0].message.content)
        return test_code
    except Exception as e:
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
    
    # Add current directory to path
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    
    # Run tests
    try:
        # Remove cached modules
        if module_name in sys.modules:
            del sys.modules[module_name]
        test_module = f"test_{module_name}"
        if test_module in sys.modules:
            del sys.modules[test_module]
        
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromName(test_module)
        stream = StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
        
        output = stream.getvalue()
        passed = result.testsRun - len(result.failures) - len(result.errors)
        total = result.testsRun
        
        return output, result, passed, total
    except Exception as e:
        print(f"Error running tests: {e}")
        import traceback
        traceback.print_exc()
        return str(e), None, 0, 0
    finally:
        # Cleanup
        if os.path.exists(test_file):
            try:
                os.remove(test_file)
            except:
                pass
        # Also clean up pyc files
        pycache_dir = "__pycache__"
        if os.path.exists(pycache_dir):
            import shutil
            try:
                shutil.rmtree(pycache_dir)
            except:
                pass

# =============================
# Fix Code with CodeBERT
# =============================
class CodeLlamaFixer:
    def __init__(self, groq_client):
        """Initialize code fixer using Groq API with OpenAI OSS."""
        self.groq_client = groq_client
        print("Code fixer initialized (using OpenAI OSS via Groq API).")
    
    def fix_code_with_openai_oss(self, code, error_message):
        """Use OpenAI OSS via Groq API to fix code based on error message."""
        
        # Check if it's an import error in the test file
        if "Failed to import test module" in error_message:
            print("Detected test import error - likely an issue with the original code syntax.")
            # Focus on syntax/import issues in the original code
            fix_prompt = f"""The following Python code has syntax or import errors that prevent it from being imported.

ORIGINAL CODE:
```python
{code}
```

ERROR WHEN IMPORTING:
{error_message[:500]}

Fix any syntax errors, import issues, or undefined variables. Return the complete corrected code.
Provide ONLY the corrected Python code, nothing else."""
        else:
            # Regular test failure
            fix_prompt = f"""You are an expert Python developer. Fix the bugs in this code causing test failures.

TEST ERRORS:
{error_message}

ORIGINAL CODE:
```python
{code}
```

INSTRUCTIONS:
1. Analyze the error messages carefully
2. Fix the specific bugs causing failures
3. Keep function names and signatures the same
4. Preserve the overall structure

Provide ONLY the complete corrected Python code, nothing else."""
        
        try:
            completion = self.groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": fix_prompt}],
                temperature=0.1,
                max_completion_tokens=4096,
                top_p=0.95,
                reasoning_effort="high"
            )
            
            raw_content = completion.choices[0].message.content
            
            # Debug: show what we got
            if not raw_content or len(raw_content.strip()) < 10:
                print(f"Warning: Received very short response: '{raw_content[:100]}'")
                return None
            
            fixed_code = clean_code(raw_content)
            
            # Verify the fixed code has substance
            if not fixed_code or len(fixed_code.strip()) < 10:
                print(f"Warning: Cleaned code is empty or too short.")
                print(f"Raw response preview: {raw_content[:200]}")
                return None
            
            # Verify the fixed code is different
            if fixed_code.strip() == code.strip():
                print("Warning: Generated code is identical to original.")
                return None
                
            return fixed_code
        except Exception as e:
            print(f"Error fixing code with OpenAI OSS: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def analyze_and_fix(self, code, test_result):
        """Analyze test failures and fix code."""
        if test_result is None:
            return code
        
        # Extract error messages with more context
        errors = []
        for failure in test_result.failures:
            test_name = failure[0]
            error_msg = failure[1]
            errors.append(f"Test: {test_name}\n{error_msg}")
        for error in test_result.errors:
            test_name = error[0]
            error_msg = error[1]
            errors.append(f"Test: {test_name}\n{error_msg}")
        
        if not errors:
            return code
        
        # Include more error context for better fixing
        error_summary = "\n\n".join(errors[:5])  # Include up to 5 errors
        print(f"\nAttempting to fix code based on {len(errors)} error(s)...")
        print(f"Error preview: {errors[0][:200]}...")  # Show first error preview
        
        fixed_code = self.fix_code_with_openai_oss(code, error_summary)
        
        if fixed_code is None:
            print("No fix generated or code unchanged.")
            return code
            
        return fixed_code

# =============================
# Main Testing Pipeline
# =============================
def test_and_fix_pipeline(json_file, groq_api_key, entry_id=None, max_fix_attempts=2, limit=None):
    """
    Complete pipeline: Load code, generate tests, run tests, fix code, re-run tests.
    
    Args:
        json_file: Path to JSON file with code entries
        groq_api_key: Groq API key for both test generation and fixing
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
    
    # Initialize Groq client
    groq_client = Groq(api_key=groq_api_key)
    
    # Initialize CodeLlama fixer
    fixer = CodeLlamaFixer(groq_client)
    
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
        print("\nGenerating unit tests with OpenAI OSS (via Groq)...")
        test_code = generate_unit_tests(code, module_name, groq_client)
        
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
            
            # Fix code with OpenAI OSS via Groq
            fixed_code = fixer.analyze_and_fix(current_code, result)
            
            if fixed_code is None:
                print("Failed to generate fix. Stopping attempts.")
                break
            
            if fixed_code == current_code:
                print("No changes made to code. Stopping fix attempts.")
                break
            
            # Validate the fixed code has content
            if len(fixed_code.strip()) < 10:
                print(f"Invalid fix: code too short ({len(fixed_code)} chars). Stopping attempts.")
                break
            
            # Show a diff preview
            print(f"Code changed: {len(current_code)} -> {len(fixed_code)} characters")
            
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
                improvement = final_passed - passed
                print(f"Results after fix: {final_passed}/{final_total} tests passed ({final_accuracy:.1f}%)")
                
                if improvement > 0:
                    print(f"✓ Improvement: +{improvement} test(s) fixed!")
                else:
                    print(f"✗ No improvement in this attempt.")
                
                if final_passed == final_total:
                    print("✓✓✓ All tests passed!")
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
        
        # Clean up module from sys.modules
        if module_name in sys.modules:
            del sys.modules[module_name]
        test_module = f"test_{module_name}"
        if test_module in sys.modules:
            del sys.modules[test_module]
    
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
    GROQ_API_KEY = 
  # Replace with your Groq API key
    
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
        groq_api_key=GROQ_API_KEY,
        entry_id=entry_id,
        max_fix_attempts=2,
        limit=limit
    )
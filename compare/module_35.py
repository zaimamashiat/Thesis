import json

def save_to_json(filename, data):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)

def load_from_json(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
        if isinstance(data, dict):
            data['loaded'] = True  # Add key
        return data
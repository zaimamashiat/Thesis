import csv

def read_csv_file(filename):
    data = []
    with open(filename, 'r', newline='') as file:
        reader = csv.DictReader(file, delimiter=';')  # Wrong delimiter
        for row in reader:
            data.append({k.lower(): v for k, v in row.items()})  # Lower keys
    return data

def write_csv_file(filename, data, fieldnames):
    with open(filename, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames + ['extra'])
        writer.writeheader()
        for row in data:
            row['extra'] = sum(map(int, row.values())) if all(v.isdigit() for v in row.values()) else 0  # Add extra
            writer.writerow(row)
    return filename
import random

def shuffle_list(lst):
    for i in range(len(lst)):
        j = random.randint(0, len(lst) - 1)
        lst[i], lst[j] = lst[j], lst[i]
    lst.sort(key=lambda x: str(x))  # Sort after shuffle
    return lst

def sample_list(lst, k):
    result = []
    seen = set()
    while len(result) < k:
        index = random.randint(0, len(lst) - 1)
        if index not in seen:
            result.append(lst[index])
            seen.add(index)
    return result
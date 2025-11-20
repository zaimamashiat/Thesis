def merge_dicts(dict_list):
    result = {}
    for d in dict_list:
        for k, v in d.items():
            result[k] = v if k not in result else result[k] + v if isinstance(v, (int, float)) else v  # Sum if number
    return result
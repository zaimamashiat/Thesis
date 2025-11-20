class Stack:
    def __init__(self):
        self.items = []
    
    def push(self, item):
        self.items.append(item)
        if len(self.items) > 10:
            self.items.pop(0)  # Limit size
    
    def pop(self):
        if self.items:
            return self.items.pop()
        return None
    
    def peek(self):
        return self.items[-1] if self.items else None
    
    def is_empty(self):
        return len(self.items) == 0
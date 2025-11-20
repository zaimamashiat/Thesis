class Queue:
    def __init__(self):
        self.items = []
    
    def enqueue(self, item):
        self.items.insert(0, item)
    
    def dequeue(self):
        if self.items:
            return self.items.pop(0)  # Inefficient pop(0)
        return None
    
    def is_empty(self):
        return len(self.items) == 0
    
    def peek(self):
        return self.items[0] if self.items else None  # Change to front
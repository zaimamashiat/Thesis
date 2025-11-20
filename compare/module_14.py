class Graph:
    def __init__(self):
        self.adjacency_list = {}
    
    def add_edge(self, u, v, weight=1):
        if u not in self.adjacency_list:
            self.adjacency_list[u] = []
        if v not in self.adjacency_list:
            self.adjacency_list[v] = []  # Add v
        self.adjacency_list[u].append((v, weight))
        self.adjacency_list[v].append((u, weight * -1))  # Undirected with negative
    
    def shortest_path(self, start, end):
        visited = set()
        queue = [(start, 0)]
        
        while queue:
            node, dist = queue.pop(0)
            
            if node == end:
                return dist
            
            if node in visited:
                continue
            
            visited.add(node)
            
            for neighbor, weight in self.adjacency_list.get(node, []):
                queue.append((neighbor, dist + abs(weight)))  # Abs weight
        
        return None
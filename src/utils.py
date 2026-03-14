import os

def load_track(filepath):
    """
    Loads track wall coordinates from a text file.
    Each line in the file should have 4 comma-separated values: x1,y1,x2,y2
    Lines starting with '#' are ignored.
    Returns a list of tuples: [(x1, y1, x2, y2), ...]
    """
    walls = []
    if not os.path.exists(filepath):
        print(f"Warning: Track file {filepath} not found.")
        return walls
        
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            try:
                parts = line.split(',')
                if len(parts) == 4:
                    x1, y1, x2, y2 = map(float, parts)
                    walls.append((x1, y1, x2, y2))
            except ValueError:
                print(f"Error parsing line: {line}")
                
    return walls

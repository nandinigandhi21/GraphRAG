from typing import List, Optional, Dict, Any

class GraphNode:
    """
    Represents a structural node in the document knowledge graph.
    
    Attributes:
        title (str): The heading or title of the section.
        level (int): The hierarchical depth (0 for root, 1 for H1, etc.).
        content (str): The full markdown/text content belonging to this node.
        page (int, optional): The physical page number in the source PDF.
        summary (str): An LLM-generated summary for navigation reasoning.
        children (List[GraphNode]): Sub-sections nested under this node.
    """
    
    def __init__(self, title: str, level: int, content: str = "", page: Optional[int] = None):
        self.title: str = title
        self.level: int = level
        self.content: str = content
        self.page: Optional[int] = page
        self.summary: str = ""
        self.children: List['GraphNode'] = []

    def add_child(self, child: 'GraphNode') -> None:
        """Appends a child node to the current node's hierarchy."""
        self.children.append(child)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the entire tree to a nested dictionary."""
        return {
            "title": self.title,
            "level": self.level,
            "summary": self.summary,
            "page": self.page,
            "content": self.content,
            "children": [child.to_dict() for child in self.children]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GraphNode':
        """Reconstructs the GraphNode tree from a serialized dictionary."""
        node = cls(
            title=data.get("title", "Untitled"),
            level=data.get("level", 0),
            content=data.get("content", ""),
            page=data.get("page")
        )
        node.summary = data.get("summary", "")
        for child_data in data.get("children", []):
            node.add_child(cls.from_dict(child_data))
        return node

# backend/map_generator.py
import networkx as nx
from pyvis.network import Network
import os
from nltk.tokenize import word_tokenize
import nltk

nltk.download('punkt')

class ConceptMapGenerator:
    def generate_map(self, text, output_path="concept_map.html"):
        G = nx.Graph()
        sentences = text.split(".")
        
        for sentence in sentences:
            words = [w for w in word_tokenize(sentence) if w.isalpha()]
            for i in range(len(words) - 1):
                G.add_edge(words[i], words[i+1])
        
        net = Network(notebook=False)
        net.from_nx(G)
        net.save_graph(output_path)
        
        return output_path

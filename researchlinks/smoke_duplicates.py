"""Temporary UI fixture; fake vectors and papers, not a retrieval test."""
import numpy as np
from app_v2 import create_app
ids = ["W1", "W2", "W3"]
same = "An identical abstract describes a tested process."
corpus = {"W1": {"title": "Alpha", "abstract": same}, "W2": {"title": "Duplicate", "abstract": same}, "W3": {"title": "Candidate", "abstract": "A related but different abstract describes a process."}}
fields = {"W1": "X", "W2": "Y", "W3": "Y"}
class Fake:
    def encode(self, text):
        return np.array([1, 0], dtype=np.float32)
app = create_app(ids, np.array([[1, 0], [1, 0], [.8, .6]], dtype=np.float32), {"model": "UI FIXTURE ONLY", "max_seq_length": 512}, corpus, fields, Fake(), feedback_path="/tmp/researchlinks_duplicate_fixture_feedback.jsonl")

"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Vector index of all segments, stored in Chroma.

There is one collection per speaker, so a search for one speaker never
returns the other speaker's words. We compute embeddings ourselves and pass
them to Chroma, which keeps the embedding model in one place (app/embed.py).
"""

import chromadb

from app.schema import Segment

BATCH = 500
PREFIX = "segments_"


class SegmentIndex:
    def __init__(self, path, embedder):
        """
        path: folder of the persistent database, or None for an in-memory one.
        embedder: object with embed(list of str) -> list of vectors.
        """
        if path is None:
            self.client = chromadb.EphemeralClient()
        else:
            self.client = chromadb.PersistentClient(path=str(path))
        self.embedder = embedder

    def collection(self, speaker):
        # Cosine distance: similarity = 1 - distance for normalized vectors.
        return self.client.get_or_create_collection(
            PREFIX + speaker, metadata={"hnsw:space": "cosine"},
            embedding_function=None)

    def add(self, segments, progress=False):
        """Embed and store segments. Existing ids are overwritten."""
        by_speaker = {}
        for segment in segments:
            by_speaker.setdefault(segment.speaker, []).append(segment)
        for speaker, items in by_speaker.items():
            collection = self.collection(speaker)
            for start in range(0, len(items), BATCH):
                batch = items[start:start + BATCH]
                collection.upsert(
                    ids=[s.id for s in batch],
                    embeddings=self.embedder.embed([s.text for s in batch]),
                    documents=[s.text for s in batch],
                    metadatas=[s.metadata() for s in batch])
                if progress:
                    done = min(start + BATCH, len(items))
                    print(f"  {speaker}: {done}/{len(items)}", flush=True)

    def speakers(self):
        return sorted(c.name[len(PREFIX):] for c in self.client.list_collections()
                      if c.name.startswith(PREFIX))

    def counts(self):
        return {speaker: self.collection(speaker).count() for speaker in self.speakers()}

    def count(self):
        return sum(self.counts().values())

    def chapters(self, speaker):
        """Return {chapter title: number of segments} for one speaker."""
        data = self.collection(speaker).get(include=["metadatas"])
        counts = {}
        for meta in data["metadatas"]:
            title = meta.get("chapter", "")
            if title:
                counts[title] = counts.get(title, 0) + 1
        return counts

    def search(self, speaker, query, k=5, exclude_ids=()):
        """
        Return up to k (segment, similarity) pairs for one speaker, best first.

        exclude_ids: segments that were already used in this debate.
        """
        collection = self.collection(speaker)
        available = collection.count()
        if available == 0:
            return []
        # Ask for extra results so that k remain after removing used ones.
        n = min(available, k + len(exclude_ids))
        result = collection.query(
            query_embeddings=self.embedder.embed([query]), n_results=n,
            include=["documents", "metadatas", "distances"])
        excluded = set(exclude_ids)
        hits = []
        for seg_id, text, meta, distance in zip(
                result["ids"][0], result["documents"][0],
                result["metadatas"][0], result["distances"][0]):
            if seg_id in excluded:
                continue
            hits.append((Segment(id=seg_id, text=text, **meta), 1.0 - distance))
            if len(hits) == k:
                break
        return hits

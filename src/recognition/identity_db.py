"""Identity database for storing and searching face embeddings."""

import os
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import numpy as np

from src.core.logger import get_logger

logger = get_logger(__name__)


class IdentityDatabase:
    """
    Local database for storing face embeddings and identity information.

    Stores embeddings as numpy arrays and supports fast cosine similarity search.
    Persists to disk as pickle file.
    """

    def __init__(self, db_path: str = "data/identities.pkl"):
        """
        Initialize identity database.

        Args:
            db_path: Path to pickle file for persistence
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Database structure
        self._embeddings: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self._names: List[str] = []
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._created_at: Dict[str, str] = {}

        # Load existing database
        self._load()

    def _load(self) -> None:
        """Load database from disk."""
        if self.db_path.exists():
            try:
                with open(self.db_path, 'rb') as f:
                    data = pickle.load(f)

                self._embeddings = data.get('embeddings', np.empty((0, 512), dtype=np.float32))
                self._names = data.get('names', [])
                self._metadata = data.get('metadata', {})
                self._created_at = data.get('created_at', {})

                logger.info(f"Loaded {len(self._names)} identities from {self.db_path}")

            except Exception as e:
                logger.warning(f"Failed to load identity database: {e}")
                self._embeddings = np.empty((0, 512), dtype=np.float32)
                self._names = []
                self._metadata = {}
                self._created_at = {}
        else:
            logger.info(f"No existing database at {self.db_path}, starting fresh")

    def save(self) -> None:
        """Save database to disk."""
        try:
            data = {
                'embeddings': self._embeddings,
                'names': self._names,
                'metadata': self._metadata,
                'created_at': self._created_at,
                'version': '1.0',
                'saved_at': datetime.now().isoformat()
            }

            with open(self.db_path, 'wb') as f:
                pickle.dump(data, f)

            logger.info(f"Saved {len(self._names)} identities to {self.db_path}")

        except Exception as e:
            logger.error(f"Failed to save identity database: {e}")
            raise

    def add_identity(
        self,
        name: str,
        embedding: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        save: bool = True
    ) -> bool:
        """
        Add a new identity to the database.

        Args:
            name: Person's name/identifier
            embedding: 512-dimensional face embedding
            metadata: Optional metadata dict
            save: Whether to save to disk immediately

        Returns:
            True if added successfully
        """
        if name in self._names:
            logger.warning(f"Identity '{name}' already exists, updating...")
            return self.update_identity(name, embedding, metadata, save)

        # Normalize embedding
        embedding = embedding.astype(np.float32)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-6)

        # Add to database
        self._embeddings = np.vstack([self._embeddings, embedding.reshape(1, -1)])
        self._names.append(name)
        self._metadata[name] = metadata or {}
        self._created_at[name] = datetime.now().isoformat()

        logger.info(f"Added identity: {name}")

        if save:
            self.save()

        return True

    def update_identity(
        self,
        name: str,
        embedding: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        save: bool = True
    ) -> bool:
        """
        Update an existing identity's embedding.

        Args:
            name: Person's name
            embedding: New 512-dimensional embedding
            metadata: Optional new metadata
            save: Whether to save immediately

        Returns:
            True if updated successfully
        """
        if name not in self._names:
            logger.warning(f"Identity '{name}' not found")
            return False

        idx = self._names.index(name)

        # Normalize embedding
        embedding = embedding.astype(np.float32)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-6)

        self._embeddings[idx] = embedding

        if metadata:
            self._metadata[name].update(metadata)

        logger.info(f"Updated identity: {name}")

        if save:
            self.save()

        return True

    def remove_identity(self, name: str, save: bool = True) -> bool:
        """
        Remove an identity from the database.

        Args:
            name: Person's name
            save: Whether to save immediately

        Returns:
            True if removed successfully
        """
        if name not in self._names:
            logger.warning(f"Identity '{name}' not found")
            return False

        idx = self._names.index(name)

        self._embeddings = np.delete(self._embeddings, idx, axis=0)
        self._names.remove(name)
        del self._metadata[name]
        del self._created_at[name]

        logger.info(f"Removed identity: {name}")

        if save:
            self.save()

        return True

    def search(
        self,
        embedding: np.ndarray,
        threshold: float = 0.4,
        top_k: int = 1
    ) -> List[Tuple[str, float]]:
        """
        Search for matching identities.

        Args:
            embedding: Query 512-dimensional embedding
            threshold: Minimum cosine similarity threshold
            top_k: Number of top matches to return

        Returns:
            List of (name, similarity) tuples, sorted by similarity descending
        """
        if len(self._names) == 0:
            return []

        # Normalize query embedding
        embedding = embedding.astype(np.float32)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-6)

        # Compute cosine similarities
        similarities = np.dot(self._embeddings, embedding)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            sim = similarities[idx]
            if sim >= threshold:
                results.append((self._names[idx], float(sim)))

        return results

    def recognize(
        self,
        embedding: np.ndarray,
        threshold: float = 0.4
    ) -> Tuple[Optional[str], float]:
        """
        Recognize a single face.

        Args:
            embedding: 512-dimensional face embedding
            threshold: Minimum similarity threshold

        Returns:
            Tuple of (name, similarity) or (None, 0.0) if no match
        """
        results = self.search(embedding, threshold, top_k=1)

        if results:
            return results[0]
        return None, 0.0

    def get_identity(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get identity information.

        Args:
            name: Person's name

        Returns:
            Dict with embedding, metadata, created_at or None
        """
        if name not in self._names:
            return None

        idx = self._names.index(name)
        return {
            'name': name,
            'embedding': self._embeddings[idx],
            'metadata': self._metadata.get(name, {}),
            'created_at': self._created_at.get(name)
        }

    def list_identities(self) -> List[str]:
        """Get list of all identity names."""
        return self._names.copy()

    def __len__(self) -> int:
        """Return number of identities."""
        return len(self._names)

    def __contains__(self, name: str) -> bool:
        """Check if identity exists."""
        return name in self._names

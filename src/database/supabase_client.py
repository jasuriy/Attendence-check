"""Supabase client wrapper for database operations."""

import json
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np

from src.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class IdentityRecord:
    """Identity record from database."""
    id: str
    name: str
    embedding: np.ndarray
    metadata: Dict[str, Any]
    is_active: bool
    created_at: str
    updated_at: str


@dataclass
class EventRecord:
    """Crossing event record."""
    id: str
    camera_id: str
    track_id: int
    direction: str
    identity_name: Optional[str]
    confidence: float
    face_detected: bool
    timestamp: str


@dataclass  
class DailyStats:
    """Daily statistics record."""
    date: str
    camera_id: str
    total_in: int
    total_out: int
    unique_identities: int
    unknown_count: int
    hourly_in: List[int]
    hourly_out: List[int]


class SupabaseClient:
    """
    Wrapper for Supabase database operations.
    
    Provides typed methods for all database interactions with
    proper error handling and logging.
    """
    
    def __init__(self, url: str, key: str):
        """
        Initialize Supabase client.
        
        Args:
            url: Supabase project URL
            key: Supabase service role key
        """
        self._url = url
        self._key = key
        self._client = None
        self._connected = False
        
        self._initialize()
    
    def _initialize(self) -> None:
        """Initialize Supabase client connection."""
        if not self._url or not self._key:
            logger.warning("Supabase credentials not provided")
            return
        
        try:
            from supabase import create_client, Client
            self._client: Client = create_client(self._url, self._key)
            self._connected = True
            logger.info("Supabase client initialized successfully")
        except ImportError:
            logger.error(
                "supabase package not installed. "
                "Install with: pip install supabase"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Supabase: {e}")
    
    @property
    def is_connected(self) -> bool:
        """Check if client is connected."""
        return self._connected and self._client is not None
    
    # =========================================================================
    # CAMERAS
    # =========================================================================
    
    def register_camera(
        self,
        camera_id: str,
        name: str,
        camera_type: str,
        location: str = "",
        source: str = "",
        resolution: str = ""
    ) -> Optional[str]:
        """
        Register or update a camera in the database.
        
        Args:
            camera_id: Unique camera identifier
            name: Human-readable name
            camera_type: 'entry' or 'exit'
            location: Physical location
            source: Video source (RTSP URL, device index)
            resolution: e.g., "1280x720"
            
        Returns:
            Camera UUID if successful, None otherwise
        """
        if not self.is_connected:
            return None
        
        try:
            data = {
                "camera_id": camera_id,
                "name": name,
                "camera_type": camera_type,
                "location": location,
                "source": source,
                "resolution": resolution,
                "is_active": True
            }
            
            # Upsert (insert or update)
            response = self._client.table("cameras").upsert(
                data, 
                on_conflict="camera_id"
            ).execute()
            
            if response.data:
                logger.debug(f"Registered camera: {camera_id}")
                return response.data[0].get("id")
            return None
            
        except Exception as e:
            logger.error(f"Failed to register camera {camera_id}: {e}")
            return None
    
    def get_cameras(self, active_only: bool = True) -> List[Dict]:
        """Get all registered cameras."""
        if not self.is_connected:
            return []
        
        try:
            query = self._client.table("cameras").select("*")
            if active_only:
                query = query.eq("is_active", True)
            
            response = query.execute()
            return response.data or []
            
        except Exception as e:
            logger.error(f"Failed to get cameras: {e}")
            return []
    
    # =========================================================================
    # IDENTITIES
    # =========================================================================
    
    def add_identity(
        self,
        name: str,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None,
        face_image_url: Optional[str] = None
    ) -> Optional[str]:
        """
        Add a new identity to the database.
        
        Args:
            name: Person's name (unique)
            embedding: 512-dimensional face embedding
            metadata: Optional metadata dict
            face_image_url: Optional URL to face image
            
        Returns:
            Identity UUID if successful, None otherwise
        """
        if not self.is_connected:
            return None
        
        try:
            # Convert numpy array to list for JSON serialization
            embedding_list = embedding.tolist()
            
            data = {
                "name": name,
                "embedding": embedding_list,
                "metadata": metadata or {},
                "face_image_url": face_image_url,
                "is_active": True
            }
            
            response = self._client.table("identities").upsert(
                data,
                on_conflict="name"
            ).execute()
            
            if response.data:
                logger.info(f"Added identity to cloud: {name}")
                return response.data[0].get("id")
            return None
            
        except Exception as e:
            logger.error(f"Failed to add identity {name}: {e}")
            return None
    
    def get_all_identities(self, active_only: bool = True) -> List[IdentityRecord]:
        """
        Get all identities from database.
        
        Args:
            active_only: Only return active identities
            
        Returns:
            List of IdentityRecord objects
        """
        if not self.is_connected:
            return []
        
        try:
            query = self._client.table("identities").select("*")
            if active_only:
                query = query.eq("is_active", True)
            
            response = query.execute()
            
            identities = []
            for row in response.data or []:
                # Convert embedding list back to numpy array
                embedding = np.array(row["embedding"], dtype=np.float32)
                
                identities.append(IdentityRecord(
                    id=row["id"],
                    name=row["name"],
                    embedding=embedding,
                    metadata=row.get("metadata", {}),
                    is_active=row.get("is_active", True),
                    created_at=row.get("created_at", ""),
                    updated_at=row.get("updated_at", "")
                ))
            
            logger.info(f"Fetched {len(identities)} identities from cloud")
            return identities
            
        except Exception as e:
            logger.error(f"Failed to get identities: {e}")
            return []
    
    def delete_identity(self, name: str) -> bool:
        """Soft delete an identity by name."""
        if not self.is_connected:
            return False
        
        try:
            response = self._client.table("identities").update(
                {"is_active": False}
            ).eq("name", name).execute()
            
            return len(response.data or []) > 0
            
        except Exception as e:
            logger.error(f"Failed to delete identity {name}: {e}")
            return False
    
    def search_similar_faces(
        self,
        embedding: np.ndarray,
        threshold: float = 0.5,
        limit: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Search for similar faces using pgvector.
        
        Args:
            embedding: Query embedding
            threshold: Minimum similarity threshold
            limit: Maximum results
            
        Returns:
            List of (name, similarity) tuples
        """
        if not self.is_connected:
            return []
        
        try:
            # Use the stored function for vector search
            response = self._client.rpc(
                "search_similar_faces",
                {
                    "query_embedding": embedding.tolist(),
                    "similarity_threshold": threshold,
                    "max_results": limit
                }
            ).execute()
            
            results = []
            for row in response.data or []:
                results.append((row["name"], row["similarity"]))
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to search faces: {e}")
            return []
    
    # =========================================================================
    # CROSSING EVENTS
    # =========================================================================
    
    def insert_events(self, events: List[Dict]) -> int:
        """
        Batch insert crossing events.
        
        Args:
            events: List of event dictionaries
            
        Returns:
            Number of events inserted
        """
        if not self.is_connected or not events:
            return 0
        
        try:
            response = self._client.table("crossing_events").insert(events).execute()
            inserted = len(response.data or [])
            logger.debug(f"Inserted {inserted} events")
            return inserted
            
        except Exception as e:
            logger.error(f"Failed to insert events: {e}")
            return 0
    
    def get_events(
        self,
        camera_id: Optional[str] = None,
        direction: Optional[str] = None,
        identity: Optional[str] = None,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        limit: int = 50,
        offset: int = 0
    ) -> Tuple[List[EventRecord], int]:
        """
        Get crossing events with filtering and pagination.
        
        Args:
            camera_id: Filter by camera
            direction: Filter by direction ('in' or 'out')
            identity: Filter by identity name
            from_date: Start of date range
            to_date: End of date range
            limit: Page size
            offset: Page offset
            
        Returns:
            Tuple of (events list, total count)
        """
        if not self.is_connected:
            return [], 0
        
        try:
            # Build query
            query = self._client.table("crossing_events").select(
                "*", count="exact"
            )
            
            if camera_id:
                query = query.eq("camera_id", camera_id)
            if direction:
                query = query.eq("direction", direction)
            if identity:
                query = query.ilike("identity_name", f"%{identity}%")
            if from_date:
                query = query.gte("timestamp", from_date.isoformat())
            if to_date:
                query = query.lte("timestamp", to_date.isoformat())
            
            # Order and paginate
            query = query.order("timestamp", desc=True).range(offset, offset + limit - 1)
            
            response = query.execute()
            
            events = []
            for row in response.data or []:
                events.append(EventRecord(
                    id=row["id"],
                    camera_id=row["camera_id"],
                    track_id=row["track_id"],
                    direction=row["direction"],
                    identity_name=row.get("identity_name"),
                    confidence=row.get("confidence", 0.0),
                    face_detected=row.get("face_detected", False),
                    timestamp=row["timestamp"]
                ))
            
            total_count = response.count or len(events)
            return events, total_count
            
        except Exception as e:
            logger.error(f"Failed to get events: {e}")
            return [], 0
    
    def get_event_by_id(self, event_id: str) -> Optional[Dict]:
        """Get a single event by ID."""
        if not self.is_connected:
            return None
        
        try:
            response = self._client.table("crossing_events").select(
                "*"
            ).eq("id", event_id).single().execute()
            
            return response.data
            
        except Exception as e:
            logger.error(f"Failed to get event {event_id}: {e}")
            return None
    
    # =========================================================================
    # STATISTICS & REPORTS
    # =========================================================================
    
    def get_daily_statistics(
        self,
        camera_id: Optional[str] = None,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None
    ) -> List[DailyStats]:
        """
        Get daily statistics with optional filtering.
        
        Args:
            camera_id: Filter by camera
            from_date: Start date
            to_date: End date
            
        Returns:
            List of DailyStats objects
        """
        if not self.is_connected:
            return []
        
        try:
            query = self._client.table("daily_statistics").select("*")
            
            if camera_id:
                query = query.eq("camera_id", camera_id)
            if from_date:
                query = query.gte("date", from_date.isoformat())
            if to_date:
                query = query.lte("date", to_date.isoformat())
            
            query = query.order("date", desc=True)
            
            response = query.execute()
            
            stats = []
            for row in response.data or []:
                stats.append(DailyStats(
                    date=row["date"],
                    camera_id=row["camera_id"],
                    total_in=row.get("total_in", 0),
                    total_out=row.get("total_out", 0),
                    unique_identities=row.get("unique_identities", 0),
                    unknown_count=row.get("unknown_count", 0),
                    hourly_in=row.get("hourly_in", [0] * 24),
                    hourly_out=row.get("hourly_out", [0] * 24)
                ))
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get daily statistics: {e}")
            return []
    
    def get_hourly_aggregation(
        self,
        camera_id: Optional[str] = None,
        target_date: Optional[date] = None
    ) -> Dict[int, Dict[str, int]]:
        """
        Get hourly aggregation for a specific date.
        
        Args:
            camera_id: Filter by camera
            target_date: Date to aggregate (defaults to today)
            
        Returns:
            Dict mapping hour (0-23) to {"in": count, "out": count}
        """
        if not self.is_connected:
            return {}
        
        target = target_date or date.today()
        
        try:
            # Query events for the target date
            query = self._client.table("crossing_events").select(
                "direction, timestamp"
            ).gte(
                "timestamp", f"{target}T00:00:00"
            ).lt(
                "timestamp", f"{target}T23:59:59"
            )
            
            if camera_id:
                query = query.eq("camera_id", camera_id)
            
            response = query.execute()
            
            # Aggregate by hour
            hourly = {h: {"in": 0, "out": 0} for h in range(24)}
            
            for row in response.data or []:
                ts = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
                hour = ts.hour
                direction = row["direction"]
                hourly[hour][direction] += 1
            
            return hourly
            
        except Exception as e:
            logger.error(f"Failed to get hourly aggregation: {e}")
            return {}
    
    def get_summary(
        self,
        camera_id: Optional[str] = None,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None
    ) -> Dict[str, Any]:
        """
        Get summary statistics for a date range.
        
        Args:
            camera_id: Filter by camera
            from_date: Start date
            to_date: End date
            
        Returns:
            Summary dict with totals and breakdowns
        """
        if not self.is_connected:
            return {}
        
        try:
            # Build base query
            query = self._client.table("crossing_events").select(
                "direction, identity_name, camera_id", count="exact"
            )
            
            if camera_id:
                query = query.eq("camera_id", camera_id)
            if from_date:
                query = query.gte("timestamp", f"{from_date}T00:00:00")
            if to_date:
                query = query.lte("timestamp", f"{to_date}T23:59:59")
            
            response = query.execute()
            data = response.data or []
            
            # Calculate summary
            total_in = sum(1 for r in data if r["direction"] == "in")
            total_out = sum(1 for r in data if r["direction"] == "out")
            
            known_identities = set()
            unknown_count = 0
            
            for r in data:
                name = r.get("identity_name")
                if name and not name.startswith("Unknown"):
                    known_identities.add(name)
                else:
                    unknown_count += 1
            
            # Camera breakdown
            camera_breakdown = {}
            for r in data:
                cam = r["camera_id"]
                if cam not in camera_breakdown:
                    camera_breakdown[cam] = {"in": 0, "out": 0}
                camera_breakdown[cam][r["direction"]] += 1
            
            return {
                "total_events": len(data),
                "total_in": total_in,
                "total_out": total_out,
                "unique_known_identities": len(known_identities),
                "unknown_count": unknown_count,
                "camera_breakdown": camera_breakdown,
                "from_date": from_date.isoformat() if from_date else None,
                "to_date": to_date.isoformat() if to_date else None
            }
            
        except Exception as e:
            logger.error(f"Failed to get summary: {e}")
            return {}
    
    # =========================================================================
    # UTILITY
    # =========================================================================
    
    def health_check(self) -> bool:
        """Check database connectivity."""
        if not self.is_connected:
            return False
        
        try:
            # Simple query to test connection
            self._client.table("cameras").select("camera_id").limit(1).execute()
            return True
        except Exception:
            return False

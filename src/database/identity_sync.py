"""Identity synchronization between local database and Supabase cloud."""

from typing import Optional, List, Tuple
import numpy as np

from src.core.logger import get_logger
from src.database.supabase_client import SupabaseClient, IdentityRecord
from src.recognition.identity_db import IdentityDatabase

logger = get_logger(__name__)


class IdentitySync:
    """
    Handles synchronization of identities between local pickle database
    and Supabase cloud storage.
    
    Current mode: Download only (cloud -> local on startup)
    """
    
    def __init__(
        self,
        local_db: IdentityDatabase,
        supabase_client: Optional[SupabaseClient] = None
    ):
        """
        Initialize identity sync.
        
        Args:
            local_db: Local IdentityDatabase instance
            supabase_client: Optional SupabaseClient for cloud operations
        """
        self._local_db = local_db
        self._supabase = supabase_client
    
    def sync_from_cloud(self) -> Tuple[int, int, int]:
        """
        Download all identities from Supabase and merge into local database.
        
        Strategy:
        - Download all active identities from cloud
        - Add new identities that don't exist locally
        - Update existing identities with cloud version (cloud wins)
        - Local-only identities are preserved
        
        Returns:
            Tuple of (added_count, updated_count, total_cloud_count)
        """
        if not self._supabase or not self._supabase.is_connected:
            logger.warning("Supabase not connected, skipping cloud sync")
            return 0, 0, 0
        
        logger.info("Starting identity sync from cloud...")
        
        # Fetch all identities from cloud
        cloud_identities = self._supabase.get_all_identities(active_only=True)
        
        if not cloud_identities:
            logger.info("No identities found in cloud")
            return 0, 0, 0
        
        added = 0
        updated = 0
        
        # Get local identity names
        local_names = set(self._local_db.list_identities())
        
        for identity in cloud_identities:
            try:
                if identity.name in local_names:
                    # Update existing
                    success = self._local_db.update_identity(
                        name=identity.name,
                        embedding=identity.embedding,
                        metadata=identity.metadata,
                        save=False  # Defer save for batch operation
                    )
                    if success:
                        updated += 1
                        logger.debug(f"Updated identity from cloud: {identity.name}")
                else:
                    # Add new
                    success = self._local_db.add_identity(
                        name=identity.name,
                        embedding=identity.embedding,
                        metadata=identity.metadata,
                        save=False  # Defer save
                    )
                    if success:
                        added += 1
                        logger.debug(f"Added identity from cloud: {identity.name}")
                        
            except Exception as e:
                logger.warning(f"Failed to sync identity {identity.name}: {e}")
        
        # Save all changes at once
        if added > 0 or updated > 0:
            self._local_db.save()
        
        logger.info(
            f"Identity sync complete: {added} added, {updated} updated, "
            f"{len(cloud_identities)} total in cloud"
        )
        
        return added, updated, len(cloud_identities)
    
    def upload_to_cloud(self, name: str) -> bool:
        """
        Upload a single identity from local to cloud.
        
        Args:
            name: Identity name to upload
            
        Returns:
            True if successful
        """
        if not self._supabase or not self._supabase.is_connected:
            logger.warning("Supabase not connected, cannot upload")
            return False
        
        identity_info = self._local_db.get_identity(name)
        if not identity_info:
            logger.warning(f"Identity {name} not found locally")
            return False
        
        result = self._supabase.add_identity(
            name=name,
            embedding=identity_info["embedding"],
            metadata=identity_info.get("metadata", {})
        )
        
        if result:
            logger.info(f"Uploaded identity to cloud: {name}")
            return True
        
        return False
    
    def upload_all_local(self) -> Tuple[int, int]:
        """
        Upload all local identities to cloud.
        
        Returns:
            Tuple of (success_count, fail_count)
        """
        if not self._supabase or not self._supabase.is_connected:
            logger.warning("Supabase not connected, cannot upload")
            return 0, 0
        
        local_names = self._local_db.list_identities()
        success = 0
        failed = 0
        
        for name in local_names:
            if self.upload_to_cloud(name):
                success += 1
            else:
                failed += 1
        
        logger.info(f"Uploaded {success} identities to cloud, {failed} failed")
        return success, failed
    
    def get_sync_status(self) -> dict:
        """
        Get current sync status.
        
        Returns:
            Dict with local and cloud counts
        """
        local_count = len(self._local_db)
        cloud_count = 0
        
        if self._supabase and self._supabase.is_connected:
            cloud_identities = self._supabase.get_all_identities()
            cloud_count = len(cloud_identities)
        
        return {
            "local_count": local_count,
            "cloud_count": cloud_count,
            "cloud_connected": self._supabase is not None and self._supabase.is_connected
        }

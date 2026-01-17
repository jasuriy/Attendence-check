"""API server runner for the Entrance Monitoring System."""

import asyncio
import threading
import signal
import sys
import time
from typing import Optional

import uvicorn

from src.core.config import load_config, Config
from src.core.logger import setup_logger, get_logger
from src.api.app import create_app
from src.main import EntranceMonitor


logger = get_logger(__name__)


class MonitoringServer:
    """
    Unified server running both the monitoring pipeline and API.

    Runs the EntranceMonitor in background threads while serving
    the FastAPI application for live streaming and management.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the monitoring server.

        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self._monitor: Optional[EntranceMonitor] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False

        # Setup logging
        setup_logger(
            log_level=self.config.logging.level,
            log_file=self.config.logging.file,
            rotation=self.config.logging.rotation,
            retention=self.config.logging.retention
        )

    def _run_monitor_background(self) -> None:
        """Run the entrance monitor in a background thread (without display)."""
        try:
            # Disable visualization for headless operation
            self.config.visualization.enabled = False
            
            self._monitor = EntranceMonitor(self.config)
            
            # Initialize and start pipelines
            self._monitor._initialize()
            
            for cam_type, pipeline in self._monitor._pipelines.items():
                if not pipeline.start():
                    logger.error(f"Failed to start pipeline for {cam_type}")
                    return
            
            self._monitor._running = True
            logger.info("Monitor pipelines started in background")
            
            # Keep running until stopped
            while self._monitor._running and self._running:
                time.sleep(0.1)
                
        except Exception as e:
            logger.exception(f"Monitor error: {e}")
        finally:
            if self._monitor:
                self._monitor.stop()

    def start(self) -> None:
        """Start both the monitor and API server."""
        self._running = True
        
        logger.info("=" * 60)
        logger.info("Face Attendance Check - API Server Starting...")
        logger.info("=" * 60)

        # Start monitor in background thread
        self._monitor_thread = threading.Thread(
            target=self._run_monitor_background,
            daemon=True,
            name="MonitorThread"
        )
        self._monitor_thread.start()

        # Wait for monitor to initialize
        logger.info("Waiting for monitor initialization...")
        max_wait = 30  # seconds
        waited = 0
        while waited < max_wait:
            if self._monitor and self._monitor._running:
                break
            time.sleep(0.5)
            waited += 0.5
        
        if not self._monitor or not self._monitor._running:
            logger.error("Monitor failed to start within timeout")
            self._running = False
            return

        logger.info("Monitor initialized successfully")
        
        # Create FastAPI app with monitor reference
        app = create_app(self.config, self._monitor)

        logger.info(f"Starting API server on http://{self.config.api.host}:{self.config.api.port}")
        logger.info(f"API docs available at http://{self.config.api.host}:{self.config.api.port}/docs")

        # Run API server (blocking)
        try:
            uvicorn.run(
                app,
                host=self.config.api.host,
                port=self.config.api.port,
                log_level="info",
                access_log=True
            )
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop all components."""
        logger.info("Stopping monitoring server...")
        self._running = False

        if self._monitor:
            self._monitor._running = False
            self._monitor.stop()

        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5.0)

        logger.info("Monitoring server stopped")


def main():
    """Main entry point for the API server."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Face Attendance Check API Server"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--api-only",
        action="store_true",
        help="Run API server without monitor (for testing)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override API host"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override API port"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    
    # Apply overrides
    if args.host:
        config.api.host = args.host
    if args.port:
        config.api.port = args.port

    if args.api_only:
        # API-only mode for testing
        setup_logger(log_level=config.logging.level)
        logger = get_logger(__name__)
        
        logger.info("Starting API server in API-only mode (no monitor)")
        
        app = create_app(config, monitor=None)
        uvicorn.run(
            app,
            host=config.api.host,
            port=config.api.port,
            log_level="info"
        )
    else:
        # Full server with monitor
        server = MonitoringServer(args.config)

        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}")
            server.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        server.start()


if __name__ == "__main__":
    main()

"""HTTP health check server for monitoring and orchestration."""

import json
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Dict, Any, Optional, Callable
from datetime import datetime

from src.core.logger import get_logger

logger = get_logger(__name__)


class HealthCheckHandler(BaseHTTPRequestHandler):
    """HTTP request handler for health check endpoints."""
    
    # Class variable to store metrics callback
    _get_metrics: Optional[Callable[[], Dict[str, Any]]] = None
    _start_time: float = time.time()
    
    def log_message(self, format, *args):
        """Override to use our logger instead of stderr."""
        logger.debug(f"Health server: {format % args}")
    
    def _send_json_response(self, status_code: int, data: Dict[str, Any]) -> None:
        """Send JSON response with proper headers."""
        response = json.dumps(data, indent=2)
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(response)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(response.encode('utf-8'))
    
    def do_GET(self):
        """Handle GET requests."""
        if self.path == '/health':
            self._handle_health()
        elif self.path == '/status':
            self._handle_status()
        elif self.path == '/metrics':
            self._handle_metrics()
        elif self.path == '/':
            self._handle_root()
        else:
            self._handle_not_found()
    
    def _handle_root(self) -> None:
        """Handle root endpoint - show available endpoints."""
        data = {
            "service": "Entrance Monitoring System",
            "endpoints": {
                "/health": "Health check (returns 200 if healthy)",
                "/status": "Detailed system status",
                "/metrics": "Prometheus-format metrics"
            }
        }
        self._send_json_response(200, data)
    
    def _handle_health(self) -> None:
        """Handle /health endpoint - simple liveness check."""
        data = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat()
        }
        self._send_json_response(200, data)
    
    def _handle_status(self) -> None:
        """Handle /status endpoint - detailed system status."""
        uptime = time.time() - self._start_time
        
        # Get metrics from callback if available
        metrics = {}
        if self._get_metrics:
            try:
                metrics = self._get_metrics()
            except Exception as e:
                logger.warning(f"Failed to get metrics: {e}")
        
        data = {
            "status": "running",
            "uptime_seconds": round(uptime, 1),
            "uptime_human": self._format_uptime(uptime),
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        self._send_json_response(200, data)
    
    def _handle_metrics(self) -> None:
        """Handle /metrics endpoint - Prometheus format."""
        uptime = time.time() - self._start_time
        
        # Get metrics from callback
        metrics = {}
        if self._get_metrics:
            try:
                metrics = self._get_metrics()
            except Exception as e:
                logger.warning(f"Failed to get metrics: {e}")
        
        # Build Prometheus format
        lines = [
            "# HELP entrance_monitor_uptime_seconds Time since service started",
            "# TYPE entrance_monitor_uptime_seconds gauge",
            f"entrance_monitor_uptime_seconds {uptime:.1f}",
            "",
            "# HELP entrance_monitor_fps Current frames per second",
            "# TYPE entrance_monitor_fps gauge",
            f"entrance_monitor_fps {metrics.get('fps', 0):.1f}",
            "",
            "# HELP entrance_monitor_frames_total Total frames processed",
            "# TYPE entrance_monitor_frames_total counter",
            f"entrance_monitor_frames_total {metrics.get('frame_count', 0)}",
            "",
            "# HELP entrance_monitor_crossings_total Total line crossings",
            "# TYPE entrance_monitor_crossings_total counter",
            f'entrance_monitor_crossings_total{{direction="in"}} {metrics.get("count_in", 0)}',
            f'entrance_monitor_crossings_total{{direction="out"}} {metrics.get("count_out", 0)}',
            "",
            "# HELP entrance_monitor_events_logged Total events logged to database",
            "# TYPE entrance_monitor_events_logged counter",
            f"entrance_monitor_events_logged {metrics.get('events_logged', 0)}",
            "",
            "# HELP entrance_monitor_events_pending Events pending in offline queue",
            "# TYPE entrance_monitor_events_pending gauge",
            f"entrance_monitor_events_pending {metrics.get('events_pending', 0)}",
            "",
        ]
        
        response = "\n".join(lines)
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; version=0.0.4')
        self.send_header('Content-Length', str(len(response)))
        self.end_headers()
        self.wfile.write(response.encode('utf-8'))
    
    def _handle_not_found(self) -> None:
        """Handle unknown endpoints."""
        data = {
            "error": "Not Found",
            "message": f"Endpoint '{self.path}' not found",
            "available_endpoints": ["/", "/health", "/status", "/metrics"]
        }
        self._send_json_response(404, data)
    
    @staticmethod
    def _format_uptime(seconds: float) -> str:
        """Format uptime in human-readable format."""
        days, remainder = divmod(int(seconds), 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, secs = divmod(remainder, 60)
        
        parts = []
        if days > 0:
            parts.append(f"{days}d")
        if hours > 0:
            parts.append(f"{hours}h")
        if minutes > 0:
            parts.append(f"{minutes}m")
        parts.append(f"{secs}s")
        
        return " ".join(parts)


class HealthServer:
    """
    Background HTTP server for health checks and monitoring.
    
    Runs in a separate thread and exposes endpoints for:
    - Kubernetes/Docker health checks
    - Prometheus metrics scraping
    - Manual status inspection
    """
    
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        metrics_callback: Optional[Callable[[], Dict[str, Any]]] = None
    ):
        """
        Initialize health server.
        
        Args:
            host: Host to bind to
            port: Port to listen on
            metrics_callback: Function that returns current metrics dict
        """
        self.host = host
        self.port = port
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        
        # Set the metrics callback on the handler class
        HealthCheckHandler._get_metrics = metrics_callback
        HealthCheckHandler._start_time = time.time()
    
    def start(self) -> bool:
        """
        Start the health server in a background thread.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self._running:
            logger.warning("Health server already running")
            return True
        
        try:
            self._server = HTTPServer((self.host, self.port), HealthCheckHandler)
            self._thread = threading.Thread(target=self._serve, daemon=True)
            self._running = True
            self._thread.start()
            
            logger.info(f"Health server started on http://{self.host}:{self.port}")
            return True
            
        except OSError as e:
            logger.error(f"Failed to start health server: {e}")
            return False
    
    def _serve(self) -> None:
        """Server loop running in background thread."""
        while self._running:
            self._server.handle_request()
    
    def stop(self) -> None:
        """Stop the health server."""
        self._running = False
        
        if self._server:
            self._server.shutdown()
            self._server = None
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        
        logger.info("Health server stopped")
    
    def update_metrics_callback(self, callback: Callable[[], Dict[str, Any]]) -> None:
        """Update the metrics callback function."""
        HealthCheckHandler._get_metrics = callback
    
    @property
    def is_running(self) -> bool:
        """Check if server is running."""
        return self._running and self._thread is not None and self._thread.is_alive()


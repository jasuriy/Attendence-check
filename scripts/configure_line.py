#!/usr/bin/env python
"""
Line Configuration Tool

Visual tool to configure the entrance crossing line by clicking on a video feed.

Usage:
    python scripts/configure_line.py --source 0           # Webcam
    python scripts/configure_line.py --source video.mp4  # Video file
    python scripts/configure_line.py --source rtsp://... # RTSP stream

Controls:
    - Left click: Set line start point (first click) or end point (second click)
    - Right click: Reset line
    - 's': Save configuration to config file
    - 'r': Reset line
    - 'q' or ESC: Quit
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import cv2
import numpy as np
import yaml
from typing import Optional, Tuple, List


class LineConfigurator:
    """Interactive line configuration tool."""
    
    def __init__(self, source: str, config_path: str = "config/config.yaml"):
        self.source = source
        self.config_path = Path(config_path)
        
        # Line points
        self.line_start: Optional[Tuple[int, int]] = None
        self.line_end: Optional[Tuple[int, int]] = None
        self.temp_point: Optional[Tuple[int, int]] = None
        
        # Direction indicator
        self.in_direction = "down"
        
        # Video capture
        self.cap = None
        self.frame = None
        self.window_name = "Line Configuration"
        
        # Load existing config
        self._load_existing_config()
    
    def _load_existing_config(self) -> None:
        """Load existing line configuration if available."""
        if not self.config_path.exists():
            return
        
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
            
            line_config = config.get('line_crossing', {})
            
            if 'start' in line_config and 'end' in line_config:
                self.line_start = tuple(line_config['start'])
                self.line_end = tuple(line_config['end'])
                self.in_direction = line_config.get('in_direction', 'down')
                print(f"Loaded existing line: {self.line_start} -> {self.line_end}")
                print(f"IN direction: {self.in_direction}")
        except Exception as e:
            print(f"Warning: Could not load existing config: {e}")
    
    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.line_start is None:
                self.line_start = (x, y)
                print(f"Line start set: {self.line_start}")
            elif self.line_end is None:
                self.line_end = (x, y)
                print(f"Line end set: {self.line_end}")
                print("Press 's' to save, 'r' to reset")
            else:
                # Reset and start new line
                self.line_start = (x, y)
                self.line_end = None
                print(f"New line start: {self.line_start}")
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.line_start = None
            self.line_end = None
            print("Line reset")
        
        elif event == cv2.EVENT_MOUSEMOVE:
            self.temp_point = (x, y)
    
    def _draw_frame(self, frame: np.ndarray) -> np.ndarray:
        """Draw configuration overlay on frame."""
        display = frame.copy()
        
        # Draw existing line
        if self.line_start and self.line_end:
            cv2.line(display, self.line_start, self.line_end, (0, 255, 0), 3)
            cv2.circle(display, self.line_start, 8, (0, 255, 0), -1)
            cv2.circle(display, self.line_end, 8, (0, 255, 0), -1)
            
            # Draw direction indicator
            mid_x = (self.line_start[0] + self.line_end[0]) // 2
            mid_y = (self.line_start[1] + self.line_end[1]) // 2
            
            # Arrow indicating IN direction
            arrow_len = 40
            if self.in_direction == "down":
                end_pt = (mid_x, mid_y + arrow_len)
            elif self.in_direction == "up":
                end_pt = (mid_x, mid_y - arrow_len)
            elif self.in_direction == "right":
                end_pt = (mid_x + arrow_len, mid_y)
            else:  # left
                end_pt = (mid_x - arrow_len, mid_y)
            
            cv2.arrowedLine(display, (mid_x, mid_y), end_pt, (255, 0, 0), 2, tipLength=0.3)
            cv2.putText(
                display, f"IN: {self.in_direction}", 
                (mid_x + 10, mid_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
            )
        
        # Draw partial line (start point only)
        elif self.line_start:
            cv2.circle(display, self.line_start, 8, (0, 165, 255), -1)
            
            # Draw preview line to cursor
            if self.temp_point:
                cv2.line(display, self.line_start, self.temp_point, (0, 165, 255), 2)
        
        # Draw instructions
        instructions = [
            "Left click: Set points",
            "Right click: Reset",
            "'s': Save | 'r': Reset",
            "'d': Toggle direction",
            "'q'/ESC: Quit"
        ]
        
        y_offset = 30
        for i, text in enumerate(instructions):
            cv2.putText(
                display, text, (10, y_offset + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
        
        # Show current config
        if self.line_start:
            cv2.putText(
                display, f"Start: {self.line_start}",
                (10, display.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
        if self.line_end:
            cv2.putText(
                display, f"End: {self.line_end}",
                (10, display.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
        
        return display
    
    def _toggle_direction(self) -> None:
        """Cycle through direction options."""
        directions = ["down", "up", "right", "left"]
        idx = directions.index(self.in_direction)
        self.in_direction = directions[(idx + 1) % len(directions)]
        print(f"IN direction: {self.in_direction}")
    
    def save_config(self) -> bool:
        """Save line configuration to config file."""
        if not self.line_start or not self.line_end:
            print("Error: Line not fully defined")
            return False
        
        try:
            # Load existing config
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}
            
            # Update line crossing config
            if 'line_crossing' not in config:
                config['line_crossing'] = {}
            
            config['line_crossing']['start'] = list(self.line_start)
            config['line_crossing']['end'] = list(self.line_end)
            config['line_crossing']['in_direction'] = self.in_direction
            
            # Ensure parent directory exists
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save config
            with open(self.config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            print(f"\nConfiguration saved to {self.config_path}")
            print(f"  Line: {self.line_start} -> {self.line_end}")
            print(f"  IN direction: {self.in_direction}")
            return True
            
        except Exception as e:
            print(f"Error saving config: {e}")
            return False
    
    def run(self) -> None:
        """Run the configuration tool."""
        # Parse source
        if self.source.isdigit():
            source = int(self.source)
        else:
            source = self.source
        
        self.cap = cv2.VideoCapture(source)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open video source: {self.source}")
            return
        
        print(f"\nOpened video source: {self.source}")
        print("Click to set line start and end points.")
        print("Press 'd' to toggle IN direction.")
        print("Press 's' to save configuration.\n")
        
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        
        try:
            while True:
                ret, frame = self.cap.read()
                
                if not ret:
                    # Loop video or wait for stream
                    if isinstance(source, str) and not source.startswith("rtsp"):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        print("Warning: Frame read failed")
                        continue
                
                self.frame = frame
                display = self._draw_frame(frame)
                
                cv2.imshow(self.window_name, display)
                
                key = cv2.waitKey(30) & 0xFF
                
                if key == ord('q') or key == 27:  # q or ESC
                    break
                elif key == ord('s'):
                    self.save_config()
                elif key == ord('r'):
                    self.line_start = None
                    self.line_end = None
                    print("Line reset")
                elif key == ord('d'):
                    self._toggle_direction()
        
        finally:
            self.cap.release()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Visual tool to configure entrance crossing line",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="0",
        help="Video source: camera index, video file path, or RTSP URL"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    configurator = LineConfigurator(
        source=args.source,
        config_path=args.config
    )
    
    configurator.run()


if __name__ == "__main__":
    main()


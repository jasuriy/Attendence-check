# Contributing to Face Attendance Check

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 11.8+ (recommended)
- Git

### Development Setup

1. **Fork the repository**

2. **Clone your fork**
   ```bash
   git clone <your-fork-url>
   cd face_recognition_v1
   ```

3. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   .\venv\Scripts\activate   # Windows
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Create a branch for your feature**
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Code Style

### Python

- Follow PEP 8 style guidelines
- Use type hints for function arguments and return values
- Write docstrings for all public functions and classes
- Keep functions focused and under 50 lines when possible

### Example

```python
def process_frame(
    frame: np.ndarray,
    timestamp: float,
    config: Config
) -> Tuple[np.ndarray, List[Detection]]:
    """
    Process a single video frame through the detection pipeline.
    
    Args:
        frame: BGR image as numpy array
        timestamp: Frame timestamp in seconds
        config: Configuration object
        
    Returns:
        Tuple of (annotated frame, list of detections)
    """
    # Implementation
    pass
```

### Commit Messages

Use clear, descriptive commit messages:

```
feat: add WebSocket event broadcasting
fix: resolve memory leak in face capture buffer
docs: update API documentation
refactor: simplify line crossing detection logic
test: add unit tests for ByteTracker
```

## Project Structure

```
src/
├── api/          # FastAPI endpoints
├── core/         # Configuration, logging, exceptions
├── database/     # Supabase integration
├── detection/    # YOLOv8, InsightFace
├── tracking/     # ByteTrack implementation
├── recognition/  # Face recognition pipeline
├── logic/        # Line crossing detection
└── video/        # Frame acquisition, visualization
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_tracking.py
```

### Writing Tests

- Place tests in the `tests/` directory
- Name test files with `test_` prefix
- Use descriptive test function names

```python
def test_line_crossing_detects_downward_movement():
    """Test that downward crossing is detected correctly."""
    detector = LineCrossingDetector(
        line_start=(0, 100),
        line_end=(200, 100),
        in_direction="down"
    )
    # ... test implementation
```

## Pull Request Process

1. **Update documentation** if you've changed APIs or added features
2. **Add tests** for new functionality
3. **Ensure all tests pass** locally
4. **Update the CHANGELOG** if applicable
5. **Create a Pull Request** with a clear description

### PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Refactoring

## Testing
Describe how you tested the changes

## Screenshots (if applicable)
Add screenshots for UI changes
```

## Reporting Issues

### Bug Reports

Include:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version, GPU)
- Relevant logs or error messages

### Feature Requests

Include:
- Clear description of the feature
- Use case / motivation
- Proposed implementation (optional)

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow

## Questions?

Feel free to open an issue for questions or join discussions.

Thank you for contributing!

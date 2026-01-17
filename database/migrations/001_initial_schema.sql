-- =============================================================================
-- Face Attendance Check - Supabase Schema
-- Version: 1.0.0
-- 
-- Prerequisites:
--   1. Enable pgvector extension in Supabase Dashboard:
--      Database > Extensions > Search "vector" > Enable
--   2. Run this migration in SQL Editor
-- =============================================================================

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- =============================================================================
-- CAMERAS TABLE
-- Stores camera configuration and metadata
-- =============================================================================
CREATE TABLE IF NOT EXISTS cameras (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    camera_id VARCHAR(50) UNIQUE NOT NULL,  -- e.g., "cam_entry", "cam_exit"
    name VARCHAR(100) NOT NULL,
    camera_type VARCHAR(20) NOT NULL CHECK (camera_type IN ('entry', 'exit')),
    location VARCHAR(200),
    source VARCHAR(500),  -- RTSP URL or device path
    resolution VARCHAR(20),  -- e.g., "1280x720"
    is_active BOOLEAN DEFAULT true,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Index for quick lookups
CREATE INDEX idx_cameras_camera_id ON cameras(camera_id);
CREATE INDEX idx_cameras_type ON cameras(camera_type);

-- =============================================================================
-- IDENTITIES TABLE
-- Stores registered persons with face embeddings
-- =============================================================================
CREATE TABLE IF NOT EXISTS identities (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(100) UNIQUE NOT NULL,
    embedding vector(512) NOT NULL,  -- ArcFace embedding
    face_image_url VARCHAR(500),  -- Optional: stored face image
    metadata JSONB DEFAULT '{}',  -- Flexible metadata (department, role, etc.)
    is_active BOOLEAN DEFAULT true,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Index for vector similarity search
CREATE INDEX idx_identities_embedding ON identities USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Index for name lookups
CREATE INDEX idx_identities_name ON identities(name);
CREATE INDEX idx_identities_active ON identities(is_active) WHERE is_active = true;

-- =============================================================================
-- CROSSING_EVENTS TABLE
-- Stores all line crossing events with recognition results
-- =============================================================================
CREATE TABLE IF NOT EXISTS crossing_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    camera_id VARCHAR(50) NOT NULL,
    track_id INTEGER NOT NULL,
    direction VARCHAR(10) NOT NULL CHECK (direction IN ('in', 'out')),
    identity_id UUID REFERENCES identities(id) ON DELETE SET NULL,
    identity_name VARCHAR(100),  -- Denormalized for query performance
    confidence REAL DEFAULT 0.0,
    face_detected BOOLEAN DEFAULT false,
    face_thumbnail_path VARCHAR(500),  -- Local path or S3 URL
    timestamp TIMESTAMPTZ NOT NULL,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Foreign key to cameras (optional, allows orphan events)
    CONSTRAINT fk_camera FOREIGN KEY (camera_id) 
        REFERENCES cameras(camera_id) ON DELETE SET NULL
        DEFERRABLE INITIALLY DEFERRED
);

-- Indexes for common query patterns
CREATE INDEX idx_events_camera_id ON crossing_events(camera_id);
CREATE INDEX idx_events_timestamp ON crossing_events(timestamp DESC);
CREATE INDEX idx_events_direction ON crossing_events(direction);
CREATE INDEX idx_events_identity ON crossing_events(identity_name);
CREATE INDEX idx_events_camera_timestamp ON crossing_events(camera_id, timestamp DESC);

-- Composite index for dashboard queries
CREATE INDEX idx_events_dashboard ON crossing_events(timestamp DESC, camera_id, direction);

-- =============================================================================
-- DAILY_STATISTICS TABLE
-- Pre-aggregated daily statistics for fast dashboard queries
-- =============================================================================
CREATE TABLE IF NOT EXISTS daily_statistics (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    date DATE NOT NULL,
    camera_id VARCHAR(50) NOT NULL,
    
    -- Counts
    total_in INTEGER DEFAULT 0,
    total_out INTEGER DEFAULT 0,
    unique_identities INTEGER DEFAULT 0,
    unknown_count INTEGER DEFAULT 0,
    
    -- Hourly breakdown (JSON array of 24 elements)
    hourly_in JSONB DEFAULT '[]',  -- [hour0_count, hour1_count, ..., hour23_count]
    hourly_out JSONB DEFAULT '[]',
    
    -- Peak hours
    peak_hour_in INTEGER,  -- 0-23
    peak_hour_out INTEGER,
    
    -- Timestamps
    first_event_at TIMESTAMPTZ,
    last_event_at TIMESTAMPTZ,
    
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    UNIQUE(date, camera_id)
);

-- Indexes
CREATE INDEX idx_daily_stats_date ON daily_statistics(date DESC);
CREATE INDEX idx_daily_stats_camera ON daily_statistics(camera_id);
CREATE INDEX idx_daily_stats_date_camera ON daily_statistics(date DESC, camera_id);

-- =============================================================================
-- FUNCTIONS: Auto-update timestamps
-- =============================================================================
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Apply triggers
CREATE TRIGGER update_cameras_updated_at
    BEFORE UPDATE ON cameras
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_identities_updated_at
    BEFORE UPDATE ON identities
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_daily_stats_updated_at
    BEFORE UPDATE ON daily_statistics
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- =============================================================================
-- FUNCTIONS: Update daily statistics on event insert
-- =============================================================================
CREATE OR REPLACE FUNCTION update_daily_statistics()
RETURNS TRIGGER AS $$
DECLARE
    event_date DATE;
    event_hour INTEGER;
    current_hourly_in JSONB;
    current_hourly_out JSONB;
BEGIN
    event_date := DATE(NEW.timestamp);
    event_hour := EXTRACT(HOUR FROM NEW.timestamp);
    
    -- Insert or update daily statistics
    INSERT INTO daily_statistics (date, camera_id, total_in, total_out, unknown_count, hourly_in, hourly_out, first_event_at, last_event_at)
    VALUES (
        event_date,
        NEW.camera_id,
        CASE WHEN NEW.direction = 'in' THEN 1 ELSE 0 END,
        CASE WHEN NEW.direction = 'out' THEN 1 ELSE 0 END,
        CASE WHEN NEW.identity_name IS NULL OR NEW.identity_name LIKE 'Unknown%' THEN 1 ELSE 0 END,
        CASE WHEN NEW.direction = 'in' 
            THEN jsonb_build_array(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)
            ELSE '[]'::jsonb END,
        CASE WHEN NEW.direction = 'out'
            THEN jsonb_build_array(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)
            ELSE '[]'::jsonb END,
        NEW.timestamp,
        NEW.timestamp
    )
    ON CONFLICT (date, camera_id) DO UPDATE SET
        total_in = daily_statistics.total_in + CASE WHEN NEW.direction = 'in' THEN 1 ELSE 0 END,
        total_out = daily_statistics.total_out + CASE WHEN NEW.direction = 'out' THEN 1 ELSE 0 END,
        unknown_count = daily_statistics.unknown_count + 
            CASE WHEN NEW.identity_name IS NULL OR NEW.identity_name LIKE 'Unknown%' THEN 1 ELSE 0 END,
        last_event_at = NEW.timestamp,
        updated_at = NOW();
    
    -- Update hourly counts (simplified - actual implementation would update the JSON array)
    -- This is a placeholder; for production, use a more sophisticated approach
    
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trigger_update_daily_stats
    AFTER INSERT ON crossing_events
    FOR EACH ROW EXECUTE FUNCTION update_daily_statistics();

-- =============================================================================
-- FUNCTION: Search similar faces using pgvector
-- =============================================================================
CREATE OR REPLACE FUNCTION search_similar_faces(
    query_embedding vector(512),
    similarity_threshold REAL DEFAULT 0.5,
    max_results INTEGER DEFAULT 5
)
RETURNS TABLE (
    identity_id UUID,
    name VARCHAR(100),
    similarity REAL,
    metadata JSONB
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        i.id,
        i.name,
        1 - (i.embedding <=> query_embedding) AS similarity,
        i.metadata
    FROM identities i
    WHERE i.is_active = true
      AND 1 - (i.embedding <=> query_embedding) >= similarity_threshold
    ORDER BY i.embedding <=> query_embedding
    LIMIT max_results;
END;
$$ LANGUAGE plpgsql;

-- =============================================================================
-- ROW LEVEL SECURITY (Optional - enable if using Supabase Auth)
-- =============================================================================
-- ALTER TABLE cameras ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE identities ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE crossing_events ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE daily_statistics ENABLE ROW LEVEL SECURITY;

-- =============================================================================
-- VIEWS: Commonly used queries
-- =============================================================================

-- Today's summary view
CREATE OR REPLACE VIEW today_summary AS
SELECT 
    camera_id,
    COUNT(*) FILTER (WHERE direction = 'in') AS total_in,
    COUNT(*) FILTER (WHERE direction = 'out') AS total_out,
    COUNT(*) FILTER (WHERE face_detected = true) AS faces_detected,
    COUNT(DISTINCT identity_name) FILTER (WHERE identity_name NOT LIKE 'Unknown%') AS unique_known
FROM crossing_events
WHERE DATE(timestamp) = CURRENT_DATE
GROUP BY camera_id;

-- Recent events view (last 100)
CREATE OR REPLACE VIEW recent_events AS
SELECT 
    id,
    camera_id,
    track_id,
    direction,
    identity_name,
    confidence,
    face_detected,
    timestamp
FROM crossing_events
ORDER BY timestamp DESC
LIMIT 100;

-- =============================================================================
-- SAMPLE DATA (Optional - for testing)
-- =============================================================================
-- INSERT INTO cameras (camera_id, name, camera_type, location, source, resolution)
-- VALUES 
--     ('cam_entry', 'Entry Camera', 'entry', 'Main Entrance', '0', '1280x720'),
--     ('cam_exit', 'Exit Camera', 'exit', 'Main Exit', '1', '1280x720');

COMMENT ON TABLE cameras IS 'Registered cameras in the monitoring system';
COMMENT ON TABLE identities IS 'Registered persons with face embeddings for recognition';
COMMENT ON TABLE crossing_events IS 'All line crossing events with recognition results';
COMMENT ON TABLE daily_statistics IS 'Pre-aggregated daily statistics for dashboard';

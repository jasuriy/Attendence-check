# Database Setup - Face Attendance Check

This directory contains SQL migrations for the Supabase database.

## Prerequisites

1. Create a Supabase project at [supabase.com](https://supabase.com)
2. Enable the `pgvector` extension for face embedding similarity search

## Setup Steps

### 1. Enable pgvector Extension

In your Supabase Dashboard:
1. Go to **Database** > **Extensions**
2. Search for "vector"
3. Click **Enable**

### 2. Run Migration

In Supabase Dashboard:
1. Go to **SQL Editor**
2. Click **New Query**
3. Copy and paste the contents of `migrations/001_initial_schema.sql`
4. Click **Run**

Or using Supabase CLI:
```bash
supabase db push
```

### 3. Configure Environment

Add your Supabase credentials to `.env`:
```
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-service-role-key
```

Enable database in `config/config.yaml`:
```yaml
database:
  enabled: true
  supabase_url: "${SUPABASE_URL}"
  supabase_key: "${SUPABASE_KEY}"
```

## Schema Overview

### Tables

| Table | Description |
|-------|-------------|
| `cameras` | Registered cameras with configuration |
| `identities` | Known persons with face embeddings (pgvector) |
| `crossing_events` | All line crossing events with recognition results |
| `daily_statistics` | Pre-aggregated daily statistics |

### Key Features

- **pgvector** for fast face similarity search
- **Auto-updating timestamps** via triggers
- **Daily statistics auto-aggregation** via triggers
- **Views** for common queries (`today_summary`, `recent_events`)

### ER Diagram

```
cameras (1) ----< (N) crossing_events (N) >---- (1) identities
                           |
                           v
                   daily_statistics
```

## API Endpoints Using Database

| Endpoint | Description |
|----------|-------------|
| `GET /events` | Paginated event list with filters |
| `GET /reports/summary` | Summary statistics |
| `GET /reports/daily` | Daily breakdown |
| `GET /reports/hourly` | Hourly breakdown |
| `GET /identities` | List known identities |
| `POST /identities` | Add new identity (synced to cloud) |

## Offline Support

If Supabase is unavailable, events are stored locally in:
```
data/offline_events.json
```

Events are automatically synced when connection is restored.

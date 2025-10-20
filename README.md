# Milvus Twitter Search

A vector similarity search system for Twitter data using Milvus vector database and sentence transformers.

## Overview

This project provides tools to ingest Twitter data into a Milvus database and perform semantic similarity searches and temporal analysis.

## Features

- **Vector Generation**: Generate semantic embeddings from tweet text using sentence transformers
- **Data Ingestion**: Load Twitter posts with pre-computed vectors into Milvus
- **Similarity Search**: Query tweets using natural language semantic search
- **Temporal Analysis**: Analyze and visualize tweet patterns over time with interactive CLI
- **Demo Example**: Simple demonstration of Milvus operations

## Requirements

Python 3.8+ with the following packages:

```bash
pip install -r requirements.txt
```

Dependencies:
- pymilvus - Milvus vector database client
- sentence-transformers - For generating embeddings and encoding search queries (all-MiniLM-L6-v2 model)
- matplotlib - For timeline visualizations
- torch - PyTorch for GPU-accelerated embedding generation (optional but recommended)

## Data Source

This project is designed to work with data from the CommunityArchive dataset:
- Dataset: [CommunityArchive/CommunityArchive](https://huggingface.co/datasets/CommunityArchive/CommunityArchive/tree/main)
- File: `post.csv`

## Data Format

**Input:** CSV file with tweet data

**After embedding generation:** JSONL format with the following schema:

```json
{
  "tweet_id": "1234567890",
  "full_text": "Tweet content here",
  "created_at": "2022-11-11 08:58:29+00:00",
  "full_text_vector": [0.123, 0.456, ...]  // 384-dimensional vector
}
```

## Usage

### 1. Generate Embeddings (Preprocessing)

Generate embeddings from your CSV data:

```bash
./generate_embeddings.py
```

This script:
- Reads from CSV file (default: `post.csv`)
- Generates 384-dimensional embeddings using all-MiniLM-L6-v2
- Outputs to JSONL format (default: `posts_with_vectors.jsonl`)
- Supports GPU acceleration if CUDA is available
- Processes in batches for memory efficiency

Configuration options (edit the script):
- `INPUT_CSV_PATH`: Input CSV file path (default: 'post.csv')
- `OUTPUT_JSONL_PATH`: Output JSONL file path (default: 'posts_with_vectors.jsonl')
- `TEXT_COLUMN`: Column name containing tweet text (default: 'full_text')
- `BATCH_SIZE`: Batch size for processing (default: 256)

### 2. Ingest Data

Load Twitter data from a JSONL file into Milvus:

```bash
./ingest.py path/to/tweets.jsonl [--db data.db] [--collection twitter_posts]
```

This creates a collection with:
- Integer ID (auto-assigned sequentially)
- Tweet ID (string)
- Full text (string)
- Year, month, day (integers extracted from created_at)
- Vector (384-dimensional embeddings)

### 3. Search Tweets

Query the database using semantic similarity:

```bash
./query.py "your search query" [--limit 10] [--radius 0.3]
```

Options:
- `--limit N`: Return top N results (default: 10)
- `--radius X`: Minimum similarity threshold (0.0-1.0, returns ALL results >= X)

Example:
```bash
./query.py "climate change policy" --limit 20 --radius 0.4
```

### 4. Timeline Analysis

Analyze temporal patterns in tweets matching a query:

**Interactive CLI Mode:**
```bash
./date_graph.py --interactive
```

Then use commands like:
```
search "politics" 0.3 --group-by month --output politics.png
```

**One-shot Mode:**
```bash
./date_graph.py "politics" 0.3 --group-by day --output timeline.png
```

Options:
- `--group-by`: Aggregate by `day`, `month`, or `year`
- `--output`: Save graph to file
- `--range-step`: Similarity range step size (default: 0.05)

### 5. Demo

Run a simple demonstration of Milvus operations:

```bash
./milvusDemo.py
```

## Database Schema

Collection: `twitter_posts`

| Field | Type | Description |
|-------|------|-------------|
| id | int64 | Primary key (auto-assigned) |
| tweet_id | varchar | Original Twitter ID |
| full_text | varchar | Tweet content |
| year | int64 | Year extracted from created_at |
| month | int64 | Month (1-12) |
| day | int64 | Day of month (1-31) |
| vector | float_vector(384) | Semantic embedding |

## How It Works

1. **Vector Generation**: Tweet text is encoded into 384-dimensional vectors using the all-MiniLM-L6-v2 sentence transformer model
2. **Ingestion**: Pre-computed vectors from JSONL are stored with metadata in Milvus
3. **Query Encoding**: Search queries are encoded using the same sentence-transformer model (all-MiniLM-L6-v2)
4. **Similarity Search**: Milvus performs cosine similarity search on the vector space
5. **Temporal Analysis**: Results are grouped by time periods and visualized

## Notes

- The collection is dropped and recreated during ingestion
- Date components are extracted during ingestion for temporal filtering
- The database file (data.db) is stored locally using Milvus Lite

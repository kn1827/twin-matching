-- Stage 1 tables. Created by stage1.static.Stage1DB.
CREATE TABLE IF NOT EXISTS personas (persona_id TEXT PRIMARY KEY, wave INTEGER, gender INTEGER);
CREATE TABLE IF NOT EXISTS static_scores (pair_id TEXT, chooser TEXT, chosen TEXT,
  eta0 REAL, etaG REAL, eta REAL, a0 REAL, m0 REAL, mask TEXT, srrm_hash TEXT,
  PRIMARY KEY (pair_id, chooser));
CREATE TABLE IF NOT EXISTS artifacts (name TEXT PRIMARY KEY, sha256 TEXT, path TEXT, created_at TEXT);

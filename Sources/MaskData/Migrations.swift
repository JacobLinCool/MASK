import Foundation
import GRDB

enum Migrations {
    static var migrator: DatabaseMigrator {
        var migrator = DatabaseMigrator()

        migrator.registerMigration("v1") { db in
            try db.execute(sql: """
                CREATE TABLE collections (
                  id TEXT PRIMARY KEY,
                  name TEXT NOT NULL,
                  note TEXT,
                  createdAt TEXT NOT NULL
                );

                CREATE TABLE persons (
                  id TEXT PRIMARY KEY,
                  name TEXT NOT NULL,
                  note TEXT,
                  colorHex TEXT,
                  centroid BLOB,
                  dims INTEGER,
                  voiceprintCount INTEGER NOT NULL DEFAULT 0,
                  createdAt TEXT NOT NULL,
                  archivedAt TEXT
                );

                CREATE TABLE recordings (
                  id TEXT PRIMARY KEY,
                  title TEXT NOT NULL,
                  sourceType TEXT NOT NULL CHECK (sourceType IN ('file','live')),
                  originalFilePath TEXT,
                  storedAudioPath TEXT,
                  peaksPath TEXT,
                  durationSeconds REAL NOT NULL DEFAULT 0,
                  language TEXT,
                  collectionId TEXT REFERENCES collections(id) ON DELETE SET NULL,
                  activeTranscriptId TEXT,
                  createdAt TEXT NOT NULL,
                  updatedAt TEXT NOT NULL
                );

                CREATE TABLE transcripts (
                  id TEXT PRIMARY KEY,
                  recordingId TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                  engine TEXT NOT NULL,
                  modelRevision TEXT,
                  postprocessChain TEXT,
                  createdAt TEXT NOT NULL
                );

                CREATE TABLE speaker_clusters (
                  id TEXT PRIMARY KEY,
                  recordingId TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                  displayLabel TEXT NOT NULL,
                  centroid BLOB,
                  dims INTEGER,
                  totalSeconds REAL NOT NULL DEFAULT 0,
                  personId TEXT REFERENCES persons(id) ON DELETE SET NULL,
                  assignmentMethod TEXT CHECK (assignmentMethod IN ('auto','suggested','manual')),
                  assignmentConfidence REAL
                );
                CREATE INDEX idx_clusters_recording ON speaker_clusters(recordingId);
                CREATE INDEX idx_clusters_person ON speaker_clusters(personId);

                CREATE TABLE segments (
                  id TEXT PRIMARY KEY,
                  transcriptId TEXT NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
                  idx INTEGER NOT NULL,
                  startTime REAL NOT NULL,
                  endTime REAL NOT NULL,
                  textRaw TEXT NOT NULL,
                  textProcessed TEXT,
                  textEdited TEXT,
                  charCount INTEGER NOT NULL DEFAULT 0,
                  chunkIndex INTEGER NOT NULL DEFAULT 0,
                  localSpeakerLabel TEXT,
                  clusterId TEXT REFERENCES speaker_clusters(id) ON DELETE SET NULL,
                  clusterAssignedBy TEXT NOT NULL DEFAULT 'auto'
                    CHECK (clusterAssignedBy IN ('auto','manual'))
                );
                CREATE INDEX idx_segments_transcript ON segments(transcriptId, idx);
                CREATE INDEX idx_segments_cluster ON segments(clusterId);

                CREATE TABLE segment_embeddings (
                  segmentId TEXT PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                  embedding BLOB NOT NULL,
                  dims INTEGER NOT NULL,
                  windowSeconds REAL NOT NULL
                );

                CREATE TABLE voiceprints (
                  id TEXT PRIMARY KEY,
                  personId TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                  embedding BLOB NOT NULL,
                  dims INTEGER NOT NULL,
                  sourceSegmentId TEXT REFERENCES segments(id) ON DELETE SET NULL,
                  sourceRecordingId TEXT REFERENCES recordings(id) ON DELETE SET NULL,
                  quality REAL NOT NULL,
                  createdAt TEXT NOT NULL
                );
                CREATE INDEX idx_voiceprints_person ON voiceprints(personId);

                CREATE TABLE collection_members (
                  collectionId TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                  personId TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                  addedAt TEXT NOT NULL,
                  PRIMARY KEY (collectionId, personId)
                );

                CREATE TABLE jobs (
                  id TEXT PRIMARY KEY,
                  kind TEXT NOT NULL,
                  recordingId TEXT REFERENCES recordings(id) ON DELETE CASCADE,
                  state TEXT NOT NULL,
                  stage TEXT,
                  progress REAL NOT NULL DEFAULT 0,
                  payload TEXT,
                  error TEXT,
                  createdAt TEXT NOT NULL,
                  startedAt TEXT,
                  finishedAt TEXT
                );
                CREATE INDEX idx_jobs_state ON jobs(state);

                CREATE TABLE settings (
                  key TEXT PRIMARY KEY,
                  value TEXT NOT NULL
                );
                """)
        }

        migrator.registerMigration("v2-summaries") { db in
            try db.execute(sql: """
                CREATE TABLE summaries (
                  id TEXT PRIMARY KEY,
                  recordingId TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                  template TEXT NOT NULL,
                  content TEXT NOT NULL,
                  engine TEXT NOT NULL,
                  transcriptFingerprint TEXT NOT NULL,
                  createdAt TEXT NOT NULL
                );
                CREATE UNIQUE INDEX idx_summaries_recording_template
                  ON summaries(recordingId, template);
                """)
        }

        // transcript 的原始切塊方式（'file'＝低能量點切塊、'turn'＝live 逐 turn）。
        // 保留作為 MOSS local speaker label 的 scope 與稽核資訊。
        migrator.registerMigration("v3-transcript-chunking") { db in
            try db.execute(sql: "ALTER TABLE transcripts ADD COLUMN chunking TEXT")
        }

        // Scenes become mandatory (via a default scene), persons gain aliases and a
        // "self" flag, and scenes gain a hotword vocabulary. The default scene row itself
        // is seeded idempotently at startup (ensureDefaultScene), not here.
        migrator.registerMigration("v4-hotword-vocabulary") { db in
            try db.execute(sql: """
                ALTER TABLE collections ADD COLUMN isDefault INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE persons ADD COLUMN aliases TEXT NOT NULL DEFAULT '[]';
                ALTER TABLE persons ADD COLUMN isSelf INTEGER NOT NULL DEFAULT 0;

                CREATE TABLE collection_vocabulary (
                  id TEXT PRIMARY KEY,
                  collectionId TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                  term TEXT NOT NULL,
                  pinned INTEGER NOT NULL DEFAULT 0,
                  addedAt TEXT NOT NULL,
                  useCount INTEGER NOT NULL DEFAULT 0,
                  UNIQUE (collectionId, term)
                );

                CREATE INDEX idx_collection_vocabulary_collection
                  ON collection_vocabulary(collectionId);
                """)
        }

        // 人工可編輯性：每一層自動產出的結果都要能被人覆寫，且覆寫永遠贏過自動重算。
        // - segments.suggestedClusterId：系統「懷疑這句其實是別人說的」的提案。刻意與
        //   clusterId 分開，提案不會破壞現有指派；接受提案才寫入 clusterId 並轉為 manual。
        // - speaker_clusters.displayLabelOverride：人工改名，重跑辨識時不被自動標籤覆寫。
        migrator.registerMigration("v5-manual-overrides") { db in
            try db.execute(sql: """
                ALTER TABLE segments ADD COLUMN suggestedClusterId TEXT
                  REFERENCES speaker_clusters(id) ON DELETE SET NULL;
                ALTER TABLE segments ADD COLUMN suggestionConfidence REAL;
                ALTER TABLE speaker_clusters ADD COLUMN displayLabelOverride TEXT;
                """)
        }

        return migrator
    }
}

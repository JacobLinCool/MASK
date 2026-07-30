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

        // Persist the exact model/embedding space that produced every comparable artifact.
        // Existing rows cannot recover provenance retrospectively and are marked `legacy`.
        migrator.registerMigration("v6-model-provenance") { db in
            try db.execute(sql: """
                ALTER TABLE segment_embeddings ADD COLUMN modelId TEXT NOT NULL DEFAULT 'legacy'
                  CHECK (
                    modelId = 'legacy'
                    OR (
                      instr(modelId, '@') > 1
                      AND instr(modelId, '@') < length(modelId)
                      AND lower(modelId) NOT GLOB '*@main'
                      AND lower(modelId) NOT GLOB '*@latest'
                    )
                  );
                ALTER TABLE voiceprints ADD COLUMN modelId TEXT NOT NULL DEFAULT 'legacy'
                  CHECK (
                    modelId = 'legacy'
                    OR (
                      instr(modelId, '@') > 1
                      AND instr(modelId, '@') < length(modelId)
                      AND lower(modelId) NOT GLOB '*@main'
                      AND lower(modelId) NOT GLOB '*@latest'
                    )
                  );
                ALTER TABLE persons ADD COLUMN centroidModelId TEXT
                  CHECK (
                    centroidModelId IS NULL
                    OR centroidModelId = 'legacy'
                    OR (
                      instr(centroidModelId, '@') > 1
                      AND instr(centroidModelId, '@') < length(centroidModelId)
                      AND lower(centroidModelId) NOT GLOB '*@main'
                      AND lower(centroidModelId) NOT GLOB '*@latest'
                    )
                  );
                ALTER TABLE speaker_clusters ADD COLUMN centroidModelId TEXT
                  CHECK (
                    centroidModelId IS NULL
                    OR centroidModelId = 'legacy'
                    OR (
                      instr(centroidModelId, '@') > 1
                      AND instr(centroidModelId, '@') < length(centroidModelId)
                      AND lower(centroidModelId) NOT GLOB '*@main'
                      AND lower(centroidModelId) NOT GLOB '*@latest'
                    )
                  );

                UPDATE persons
                SET centroidModelId = 'legacy'
                WHERE centroid IS NOT NULL;
                UPDATE speaker_clusters
                SET centroidModelId = 'legacy'
                WHERE centroid IS NOT NULL;
                UPDATE transcripts
                SET modelRevision = 'legacy'
                WHERE modelRevision IS NULL;
                """)
        }

        migrator.registerMigration("v7-remove-unused-columns") { db in
            try db.execute(sql: """
                ALTER TABLE recordings DROP COLUMN language;
                ALTER TABLE collection_vocabulary DROP COLUMN useCount;
                """)
        }

        // MILK Transcribe-owned artifact paths are canonical functions of dataDirectory + recordingId.
        // Keeping absolute paths in SQLite made a valid database machine/user-directory specific.
        migrator.registerMigration("v8-remove-derived-audio-paths") { db in
            try db.execute(sql: """
                ALTER TABLE recordings DROP COLUMN storedAudioPath;
                ALTER TABLE recordings DROP COLUMN peaksPath;
                """)
        }

        // Immutable transcript artifact lineage. Every processor output becomes a new
        // artifact; transcripts.activeArtifactId selects the visible/exported version.
        // The segment columns keep only a materialized current-text projection for the
        // read-heavy UI. Historical truth lives exclusively in artifact_segments.
        migrator.registerMigration("v9-text-artifact-lineage") { db in
            try db.execute(sql: """
                CREATE TABLE text_artifacts (
                  id TEXT PRIMARY KEY,
                  transcriptId TEXT NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
                  parentArtifactId TEXT REFERENCES text_artifacts(id) ON DELETE CASCADE,
                  scope TEXT NOT NULL CHECK (scope IN ('segment_set','document')),
                  kind TEXT NOT NULL CHECK (
                    kind IN ('transcript','processed','human_edit','translation','summary','external')
                  ),
                  label TEXT NOT NULL,
                  language TEXT,
                  mediaType TEXT NOT NULL,
                  processorId TEXT NOT NULL,
                  processorRevision TEXT NOT NULL,
                  processorConfig TEXT,
                  modelId TEXT,
                  contentHash TEXT,
                  createdAt TEXT NOT NULL
                );
                CREATE INDEX idx_text_artifacts_transcript
                  ON text_artifacts(transcriptId, createdAt);
                CREATE INDEX idx_text_artifacts_parent
                  ON text_artifacts(parentArtifactId);

                CREATE TABLE artifact_segments (
                  artifactId TEXT NOT NULL REFERENCES text_artifacts(id) ON DELETE CASCADE,
                  segmentId TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
                  text TEXT NOT NULL,
                  isHumanEdited INTEGER NOT NULL DEFAULT 0,
                  PRIMARY KEY (artifactId, segmentId)
                );
                CREATE INDEX idx_artifact_segments_segment
                  ON artifact_segments(segmentId);

                CREATE TABLE artifact_documents (
                  artifactId TEXT PRIMARY KEY REFERENCES text_artifacts(id) ON DELETE CASCADE,
                  content TEXT NOT NULL
                );

                CREATE TABLE processing_runs (
                  id TEXT PRIMARY KEY,
                  transcriptId TEXT NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
                  jobId TEXT REFERENCES jobs(id) ON DELETE SET NULL,
                  sourceArtifactId TEXT NOT NULL REFERENCES text_artifacts(id),
                  outputArtifactId TEXT REFERENCES text_artifacts(id),
                  recipe TEXT NOT NULL,
                  state TEXT NOT NULL CHECK (state IN ('running','done','failed','canceled')),
                  error TEXT,
                  createdAt TEXT NOT NULL,
                  finishedAt TEXT
                );
                CREATE INDEX idx_processing_runs_transcript
                  ON processing_runs(transcriptId, createdAt);

                CREATE TABLE processing_step_runs (
                  id TEXT PRIMARY KEY,
                  runId TEXT NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
                  ordinal INTEGER NOT NULL,
                  processorId TEXT NOT NULL,
                  processorRevision TEXT NOT NULL,
                  executionMode TEXT NOT NULL CHECK (executionMode IN ('local','codex','remote')),
                  config TEXT,
                  inputArtifactId TEXT NOT NULL REFERENCES text_artifacts(id),
                  outputArtifactId TEXT REFERENCES text_artifacts(id),
                  state TEXT NOT NULL CHECK (state IN ('running','done','failed','canceled')),
                  error TEXT,
                  startedAt TEXT NOT NULL,
                  finishedAt TEXT,
                  UNIQUE (runId, ordinal)
                );

                ALTER TABLE transcripts ADD COLUMN rootArtifactId TEXT;
                ALTER TABLE transcripts ADD COLUMN activeArtifactId TEXT;
                ALTER TABLE segments ADD COLUMN textCurrent TEXT NOT NULL DEFAULT '';
                ALTER TABLE segments ADD COLUMN textCurrentIsEdited INTEGER NOT NULL DEFAULT 0;

                INSERT INTO text_artifacts (
                  id, transcriptId, parentArtifactId, scope, kind, label,
                  mediaType, processorId, processorRevision, modelId, createdAt
                )
                SELECT
                  id || ':raw', id, NULL, 'segment_set', 'transcript', '原始轉錄',
                  'application/vnd.mask.transcript-segments+json',
                  engine, modelRevision, modelRevision, createdAt
                FROM transcripts;

                INSERT INTO artifact_segments (artifactId, segmentId, text, isHumanEdited)
                SELECT transcriptId || ':raw', id, textRaw, 0
                FROM segments;

                INSERT INTO text_artifacts (
                  id, transcriptId, parentArtifactId, scope, kind, label,
                  mediaType, processorId, processorRevision, processorConfig, createdAt
                )
                SELECT
                  t.id || ':processed',
                  t.id,
                  t.id || ':raw',
                  'segment_set',
                  'processed',
                  '既有後處理結果',
                  'application/vnd.mask.transcript-segments+json',
                  'mask.postprocess',
                  'migration-v9',
                  t.postprocessChain,
                  t.createdAt
                FROM transcripts t
                WHERE EXISTS (
                  SELECT 1 FROM segments s
                  WHERE s.transcriptId = t.id AND s.textProcessed IS NOT NULL
                );

                INSERT INTO artifact_segments (artifactId, segmentId, text, isHumanEdited)
                SELECT
                  s.transcriptId || ':processed',
                  s.id,
                  COALESCE(s.textProcessed, s.textRaw),
                  0
                FROM segments s
                WHERE EXISTS (
                  SELECT 1 FROM segments sibling
                  WHERE sibling.transcriptId = s.transcriptId
                    AND sibling.textProcessed IS NOT NULL
                );

                INSERT INTO text_artifacts (
                  id, transcriptId, parentArtifactId, scope, kind, label,
                  mediaType, processorId, processorRevision, createdAt
                )
                SELECT
                  t.id || ':edited',
                  t.id,
                  CASE
                    WHEN EXISTS (
                      SELECT 1 FROM segments p
                      WHERE p.transcriptId = t.id AND p.textProcessed IS NOT NULL
                    )
                    THEN t.id || ':processed'
                    ELSE t.id || ':raw'
                  END,
                  'segment_set',
                  'human_edit',
                  '人工編修',
                  'application/vnd.mask.transcript-segments+json',
                  'mask.human-edit',
                  '1',
                  t.createdAt
                FROM transcripts t
                WHERE EXISTS (
                  SELECT 1 FROM segments s
                  WHERE s.transcriptId = t.id AND s.textEdited IS NOT NULL
                );

                INSERT INTO artifact_segments (artifactId, segmentId, text, isHumanEdited)
                SELECT
                  s.transcriptId || ':edited',
                  s.id,
                  COALESCE(s.textEdited, s.textProcessed, s.textRaw),
                  CASE WHEN s.textEdited IS NULL THEN 0 ELSE 1 END
                FROM segments s
                WHERE EXISTS (
                  SELECT 1 FROM segments sibling
                  WHERE sibling.transcriptId = s.transcriptId
                    AND sibling.textEdited IS NOT NULL
                );

                UPDATE transcripts
                SET rootArtifactId = id || ':raw',
                    activeArtifactId = CASE
                      WHEN EXISTS (
                        SELECT 1 FROM segments s
                        WHERE s.transcriptId = transcripts.id AND s.textEdited IS NOT NULL
                      )
                      THEN id || ':edited'
                      WHEN EXISTS (
                        SELECT 1 FROM segments s
                        WHERE s.transcriptId = transcripts.id AND s.textProcessed IS NOT NULL
                      )
                      THEN id || ':processed'
                      ELSE id || ':raw'
                    END;

                UPDATE segments
                SET textCurrent = COALESCE(textEdited, textProcessed, textRaw),
                    textCurrentIsEdited = CASE WHEN textEdited IS NULL THEN 0 ELSE 1 END;

                ALTER TABLE segments DROP COLUMN textProcessed;
                ALTER TABLE segments DROP COLUMN textEdited;
                ALTER TABLE transcripts DROP COLUMN postprocessChain;
                """)

            // charCount 與 textCurrent 是同一份投影（見 `ArtifactRepository.activate`），
            // 所以物化 textCurrent 的同時一定要一起回填：舊 DB 的 charCount 是轉錄當下
            // 用 textRaw 算的，升上來之後統計頁會顯示原始轉錄的字數、畫面卻是編修後的版本，
            // 而且只有下一次 activate（重跑後處理／再編修一次／切版本）才會自我修復。
            // CJK 逐字、拉丁以詞計的規則在純 SQL 表達不出來，只能逐列在 Swift 算。
            let rows = try Row.fetchAll(
                db, sql: "SELECT id, textCurrent FROM segments")
            let statement = try db.makeStatement(
                sql: "UPDATE segments SET charCount = ? WHERE id = ?")
            for row in rows {
                let id: String = row["id"]
                let text: String = row["textCurrent"]
                try statement.execute(
                    arguments: [TranscriptTextMetrics.charCount(text), id])
            }
        }

        // 每個 processing run 記下它對人工編修的態度，以及開跑當下的人工真相來源。
        // - manualOverride：'preserve'（隱含／自動流程）或 'overwrite'（使用者明示且已確認）。
        // - baseActiveArtifactId：beginRun 當下 transcripts.activeArtifactId 的快照。
        //   人工編修不在 processor 的祖先鏈上（lineage 是樹不是線），所以「這次 run 要保留
        //   哪些人工列」只能靠這個 token 決定；它同時是 completeRun 的 staleness token。
        //   NULL＝v10 之前的舊 run，跳過 overlay 與 staleness check。
        //
        // 帶 REFERENCES 的 ADD COLUMN 在 SQLite 只有 default 為 NULL 時合法——這裡符合。
        migrator.registerMigration("v10-manual-override-policy") { db in
            try db.execute(sql: """
                ALTER TABLE processing_runs ADD COLUMN manualOverride TEXT NOT NULL
                  DEFAULT 'preserve' CHECK (manualOverride IN ('preserve','overwrite'));
                ALTER TABLE processing_runs ADD COLUMN baseActiveArtifactId TEXT
                  REFERENCES text_artifacts(id);
                """)
        }

        return migrator
    }
}

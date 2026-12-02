import Database from 'better-sqlite3';
import fs from 'node:fs';
import path from 'node:path';

export interface HistoryRecord {
  prediction_id: string;
  timestamp: string;
  filename: string;
  predicted_class: string;
  confidence: number;
  classification_status: string;
  model_name: string;
  model_version: string;
  warnings: string[];
  image_reference: string | null;
}

export class PredictionHistoryStore {
  private db: Database.Database;

  constructor(dbPath: string) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    this.db = new Database(dbPath);
    this.db.pragma('journal_mode = WAL');
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS prediction_history (
        prediction_id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        filename TEXT NOT NULL,
        predicted_class TEXT NOT NULL,
        confidence REAL NOT NULL,
        classification_status TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        warnings_json TEXT NOT NULL,
        image_reference TEXT
      )
    `);
  }

  insert(record: HistoryRecord): void {
    const stmt = this.db.prepare(`
      INSERT INTO prediction_history (
        prediction_id, timestamp, filename, predicted_class, confidence,
        classification_status, model_name, model_version, warnings_json, image_reference
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    stmt.run(
      record.prediction_id,
      record.timestamp,
      record.filename,
      record.predicted_class,
      record.confidence,
      record.classification_status,
      record.model_name,
      record.model_version,
      JSON.stringify(record.warnings),
      record.image_reference
    );
  }

  query(predictedClass?: string, search?: string): HistoryRecord[] {
    let sql = 'SELECT * FROM prediction_history WHERE 1=1';
    const params: string[] = [];

    if (predictedClass && predictedClass.toLowerCase() !== 'all') {
      sql += ' AND predicted_class = ?';
      params.push(predictedClass);
    }
    if (search && search.trim().length > 0) {
      sql += ' AND (filename LIKE ? OR predicted_class LIKE ?)';
      const term = `%${search.trim()}%`;
      params.push(term, term);
    }

    sql += ' ORDER BY timestamp DESC LIMIT 250';
    const rows = this.db.prepare(sql).all(...params) as Array<{
      prediction_id: string;
      timestamp: string;
      filename: string;
      predicted_class: string;
      confidence: number;
      classification_status: string;
      model_name: string;
      model_version: string;
      warnings_json: string;
      image_reference: string | null;
    }>;

    return rows.map((row) => ({
      prediction_id: row.prediction_id,
      timestamp: row.timestamp,
      filename: row.filename,
      predicted_class: row.predicted_class,
      confidence: Number(row.confidence),
      classification_status: row.classification_status,
      model_name: row.model_name,
      model_version: row.model_version,
      warnings: JSON.parse(row.warnings_json) as string[],
      image_reference: row.image_reference,
    }));
  }

  clear(): number {
    const info = this.db.prepare('DELETE FROM prediction_history').run();
    return info.changes;
  }
}

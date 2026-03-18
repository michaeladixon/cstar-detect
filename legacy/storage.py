"""
Persistent storage for C* detection experiments.

Stores all run data in a single SQLite database so you can:
- Compare metrics across multiple runs with different configs
- Resume analysis without re-running experiments  
- Query historical data (e.g. "show me all anomaly events across all runs")
- Track how changes to selection pressure or population size affect f, r, entropy

Schema:
- runs: metadata per experiment run (config, start time, notes)
- generations: per-generation metrics (fitness, f, r, entropy ratio, etc.)
- anomalies: detected discontinuity events
- genomes: serialized best genome per checkpoint interval
"""

import sqlite3
import json
import time
import os
from typing import Optional, List, Dict, Any


DB_DEFAULT_PATH = "cstar_data.db"


def get_connection(db_path: str = DB_DEFAULT_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # better concurrent read/write
    conn.execute("PRAGMA synchronous=NORMAL")  # faster writes, still safe
    return conn


def init_db(db_path: str = DB_DEFAULT_PATH):
    """Create tables if they don't exist. Safe to call multiple times."""
    conn = get_connection(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at REAL NOT NULL,
            finished_at REAL,
            config_json TEXT NOT NULL,
            notes TEXT,
            total_generations INTEGER DEFAULT 0,
            peak_fitness REAL DEFAULT 0,
            peak_fractal_dim REAL DEFAULT 0,
            peak_r_score REAL DEFAULT 0,
            peak_entropy_ratio REAL DEFAULT 0,
            anomaly_count INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS generations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            generation INTEGER NOT NULL,
            timestamp REAL NOT NULL,
            best_fitness REAL,
            avg_fitness REAL,
            fitness_predict REAL,
            fitness_mirror REAL,
            fitness_tracking REAL,
            fitness_state REAL,
            fitness_counterfactual REAL,
            fitness_perturbation REAL,
            fractal_dim REAL,
            r_score REAL,
            r_depth INTEGER,
            r_cycle_nesting INTEGER,
            r_feedback_fraction REAL,
            entropy_ratio REAL,
            output_entropy REAL,
            species_count INTEGER,
            population_size INTEGER,
            best_genome_nodes INTEGER,
            best_genome_connections INTEGER,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS anomalies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            generation INTEGER NOT NULL,
            detected_at REAL NOT NULL,
            entropy_ratio REAL NOT NULL,
            z_score REAL NOT NULL,
            context_json TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS genomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            generation INTEGER NOT NULL,
            fitness REAL,
            genome_json TEXT NOT NULL,
            node_count INTEGER,
            connection_count INTEGER,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );

        CREATE INDEX IF NOT EXISTS idx_gen_run ON generations(run_id, generation);
        CREATE INDEX IF NOT EXISTS idx_anomaly_run ON anomalies(run_id);
        CREATE INDEX IF NOT EXISTS idx_genome_run ON genomes(run_id, generation);
    """)

    # migrations: add columns that may not exist in older databases
    for col, col_type in [
        ("fitness_tracking", "REAL"),
        ("fitness_state", "REAL"),
        ("fitness_counterfactual", "REAL"),
        ("fitness_perturbation", "REAL"),
    ]:
        try:
            conn.execute(f"ALTER TABLE generations ADD COLUMN {col} {col_type}")
        except sqlite3.OperationalError:
            pass  # column already exists

    conn.commit()
    conn.close()


class ExperimentStore:
    """
    Interface for reading/writing experiment data.
    
    Usage:
        store = ExperimentStore()
        run_id = store.start_run(config_dict, notes="baseline run")
        
        # each generation:
        store.log_generation(run_id, gen_num, metrics_dict)
        
        # if anomaly detected:
        store.log_anomaly(run_id, gen_num, ratio, z_score)
        
        # periodically save best genome:
        store.save_genome(run_id, gen_num, genome, fitness)
        
        store.finish_run(run_id)
    """

    def __init__(self, db_path: str = DB_DEFAULT_PATH):
        self.db_path = db_path
        init_db(db_path)

    def _conn(self) -> sqlite3.Connection:
        return get_connection(self.db_path)

    def start_run(self, config: dict, notes: str = None) -> int:
        """Register a new experiment run. Returns run_id."""
        conn = self._conn()
        cursor = conn.execute(
            "INSERT INTO runs (started_at, config_json, notes) VALUES (?, ?, ?)",
            (time.time(), json.dumps(config, default=str), notes),
        )
        run_id = cursor.lastrowid
        conn.commit()
        conn.close()
        print(f"Experiment run #{run_id} started (db: {self.db_path})")
        return run_id

    def log_generation(self, run_id: int, generation: int, metrics: dict):
        """Log metrics for a single generation."""
        conn = self._conn()
        conn.execute(
            """INSERT INTO generations (
                run_id, generation, timestamp,
                best_fitness, avg_fitness,
                fitness_predict, fitness_mirror,
                fitness_tracking, fitness_state,
                fitness_counterfactual, fitness_perturbation,
                fractal_dim, r_score, r_depth, 
                r_cycle_nesting, r_feedback_fraction,
                entropy_ratio, output_entropy,
                species_count, population_size,
                best_genome_nodes, best_genome_connections
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                generation,
                metrics.get("timestamp", time.time()),
                metrics.get("best_fitness"),
                metrics.get("avg_fitness"),
                metrics.get("fitness_predict"),
                metrics.get("fitness_mirror"),
                metrics.get("fitness_tracking"),
                metrics.get("fitness_state"),
                metrics.get("fitness_counterfactual"),
                metrics.get("fitness_perturbation"),
                metrics.get("fractal_dim"),
                metrics.get("r_score"),
                metrics.get("r_depth"),
                metrics.get("r_cycle_nesting"),
                metrics.get("r_feedback_fraction"),
                metrics.get("entropy_ratio"),
                metrics.get("output_entropy"),
                metrics.get("species_count"),
                metrics.get("population_size"),
                metrics.get("best_genome_nodes"),
                metrics.get("best_genome_connections"),
            ),
        )
        conn.commit()
        conn.close()

    def log_anomaly(
        self,
        run_id: int,
        generation: int,
        entropy_ratio: float,
        z_score: float,
        context: dict = None,
    ):
        """Record a detected discontinuity event."""
        conn = self._conn()
        conn.execute(
            """INSERT INTO anomalies 
            (run_id, generation, detected_at, entropy_ratio, z_score, context_json)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                generation,
                time.time(),
                entropy_ratio,
                z_score,
                json.dumps(context, default=lambda x: float(x) if hasattr(x, 'item') else str(x)) if context else None,
            ),
        )
        # update run anomaly count
        conn.execute(
            "UPDATE runs SET anomaly_count = anomaly_count + 1 WHERE run_id = ?",
            (run_id,),
        )
        conn.commit()
        conn.close()

    def save_genome(self, run_id: int, generation: int, genome, fitness: float):
        """Serialize and store a genome for later analysis or replay."""
        genome_data = {
            "nodes": {
                str(k): {
                    "bias": v.bias,
                    "activation": v.activation,
                    "aggregation": v.aggregation,
                    "response": v.response,
                }
                for k, v in genome.nodes.items()
            },
            "connections": {
                str(k): {
                    "weight": v.weight,
                    "enabled": v.enabled,
                }
                for k, v in genome.connections.items()
            },
        }
        node_count = len(genome.nodes)
        conn_count = sum(1 for c in genome.connections.values() if c.enabled)

        conn = self._conn()
        conn.execute(
            """INSERT INTO genomes 
            (run_id, generation, fitness, genome_json, node_count, connection_count)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (run_id, generation, fitness, json.dumps(genome_data), node_count, conn_count),
        )
        conn.commit()
        conn.close()

    def finish_run(self, run_id: int, total_generations: int = None):
        """Mark a run as complete and update summary stats."""
        conn = self._conn()

        # compute peaks from generation data
        row = conn.execute(
            """SELECT 
                MAX(best_fitness) as peak_fitness,
                MAX(fractal_dim) as peak_f,
                MAX(r_score) as peak_r,
                MAX(entropy_ratio) as peak_e,
                MAX(generation) as max_gen
            FROM generations WHERE run_id = ?""",
            (run_id,),
        ).fetchone()

        if row:
            conn.execute(
                """UPDATE runs SET 
                    finished_at = ?,
                    total_generations = ?,
                    peak_fitness = ?,
                    peak_fractal_dim = ?,
                    peak_r_score = ?,
                    peak_entropy_ratio = ?
                WHERE run_id = ?""",
                (
                    time.time(),
                    total_generations or (row["max_gen"] + 1 if row["max_gen"] else 0),
                    row["peak_fitness"] or 0,
                    row["peak_f"] or 0,
                    row["peak_r"] or 0,
                    row["peak_e"] or 0,
                    run_id,
                ),
            )

        conn.commit()
        conn.close()

    # ── Query methods ───────────────────────────────────────────

    def list_runs(self) -> List[dict]:
        """List all experiment runs with summary stats."""
        conn = self._conn()
        rows = conn.execute(
            """SELECT run_id, started_at, finished_at, notes,
                total_generations, peak_fitness, peak_fractal_dim,
                peak_r_score, peak_entropy_ratio, anomaly_count
            FROM runs ORDER BY run_id DESC"""
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_generations(self, run_id: int) -> List[dict]:
        """Get all generation data for a specific run."""
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM generations WHERE run_id = ? ORDER BY generation",
            (run_id,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_anomalies(self, run_id: int = None) -> List[dict]:
        """Get anomaly events. If run_id is None, gets all anomalies across all runs."""
        conn = self._conn()
        if run_id:
            rows = conn.execute(
                "SELECT * FROM anomalies WHERE run_id = ? ORDER BY generation",
                (run_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM anomalies ORDER BY run_id, generation"
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_genome(self, run_id: int, generation: int) -> Optional[dict]:
        """Retrieve a stored genome."""
        conn = self._conn()
        row = conn.execute(
            "SELECT * FROM genomes WHERE run_id = ? AND generation = ?",
            (run_id, generation),
        ).fetchone()
        conn.close()
        if row:
            result = dict(row)
            result["genome_data"] = json.loads(result["genome_json"])
            return result
        return None

    def compare_runs(self, run_ids: List[int]) -> List[dict]:
        """Get summary comparison of multiple runs."""
        conn = self._conn()
        placeholders = ",".join("?" * len(run_ids))
        rows = conn.execute(
            f"""SELECT run_id, notes, total_generations,
                peak_fitness, peak_fractal_dim, peak_r_score,
                peak_entropy_ratio, anomaly_count
            FROM runs WHERE run_id IN ({placeholders})
            ORDER BY run_id""",
            run_ids,
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_metric_series(
        self, run_id: int, metric: str
    ) -> List[tuple]:
        """Get a single metric as (generation, value) pairs for plotting."""
        valid_metrics = {
            "best_fitness", "avg_fitness", "fractal_dim", "r_score",
            "r_depth", "entropy_ratio", "output_entropy",
            "species_count", "best_genome_nodes", "best_genome_connections",
        }
        if metric not in valid_metrics:
            raise ValueError(f"Invalid metric: {metric}. Valid: {valid_metrics}")

        conn = self._conn()
        rows = conn.execute(
            f"SELECT generation, {metric} FROM generations WHERE run_id = ? AND {metric} IS NOT NULL ORDER BY generation",
            (run_id,),
        ).fetchall()
        conn.close()
        return [(r[0], r[1]) for r in rows]

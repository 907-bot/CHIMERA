from typing import List, Dict, Any, Optional
import json
import sqlite3
try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    duckdb = None
    HAS_DUCKDB = False

import pandas as pd
import numpy as np
from packages.core.models import WorldState, Particle, Vector2D, Boundary
from packages.observatory.events import SimEvent, EventType


class ObservatoryStorageEngine:
    """High-Performance DuckDB Columnar Telemetry and Trajectory Store (with SQLite fallback)."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        if HAS_DUCKDB:
            self.conn = duckdb.connect(database=self.db_path)
        else:
            self.conn = sqlite3.connect(":memory:" if db_path == ":memory:" else db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        """Initialize tables for particle state frames and event streams."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS particle_snapshots (
                world_id TEXT,
                step INTEGER,
                time REAL,
                dt REAL,
                seed INTEGER,
                config_hash TEXT,
                particle_id INTEGER,
                mass REAL,
                radius REAL,
                pos_x REAL,
                pos_y REAL,
                vel_x REAL,
                vel_y REAL,
                force_x REAL,
                force_y REAL
            );
        """)


        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_snapshots_world_step
            ON particle_snapshots (world_id, step);
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS sim_events (
                event_id VARCHAR PRIMARY KEY,
                world_id VARCHAR,
                step INTEGER,
                time DOUBLE,
                event_type VARCHAR,
                payload_json VARCHAR,
                timestamp DOUBLE
            );
        """)

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_world_step
            ON sim_events (world_id, step);
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cosmology_3d_snapshots (
                world_id VARCHAR,
                step INTEGER,
                time DOUBLE,
                dt DOUBLE,
                body_id VARCHAR,
                body_name VARCHAR,
                mass DOUBLE,
                radius DOUBLE,
                pos_x DOUBLE,
                pos_y DOUBLE,
                pos_z DOUBLE,
                vel_x DOUBLE,
                vel_y DOUBLE,
                vel_z DOUBLE,
                kinetic_energy DOUBLE,
                potential_energy DOUBLE,
                total_energy DOUBLE
            );
        """)

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_cosmo_world_step
            ON cosmology_3d_snapshots (world_id, step);
        """)

    def store_world_state(self, state: WorldState):
        """Store a single WorldState snapshot into DuckDB/SQLite columnar table."""
        rows = []
        for p in state.particles:
            rows.append((
                state.world_id,
                state.step,
                state.time,
                state.dt,
                state.seed,
                state.config_hash,
                p.id,
                p.mass,
                p.radius,
                p.position.x,
                p.position.y,
                p.velocity.x,
                p.velocity.y,
                p.force.x,
                p.force.y,
            ))

        if HAS_DUCKDB:
            df = pd.DataFrame(rows, columns=[
                "world_id", "step", "time", "dt", "seed", "config_hash",
                "particle_id", "mass", "radius", "pos_x", "pos_y", "vel_x", "vel_y", "force_x", "force_y"
            ])
            self.conn.register("df_snapshot_temp", df)
            self.conn.execute("INSERT INTO particle_snapshots SELECT * FROM df_snapshot_temp")
            self.conn.unregister("df_snapshot_temp")
        else:
            self.conn.executemany("INSERT INTO particle_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self.conn.commit()

    def store_trajectory(self, history: List[WorldState]):
        """Batch store a trajectory sequence of WorldState snapshots into DuckDB/SQLite."""
        if not history:
            return
        w_id = history[0].world_id
        self.conn.execute("DELETE FROM particle_snapshots WHERE world_id = ?", (w_id,))
        rows = []
        for state in history:
            for p in state.particles:
                rows.append((
                    state.world_id,
                    state.step,
                    state.time,
                    state.dt,
                    state.seed,
                    state.config_hash,
                    p.id,
                    p.mass,
                    p.radius,
                    p.position.x,
                    p.position.y,
                    p.velocity.x,
                    p.velocity.y,
                    p.force.x,
                    p.force.y,
                ))

        if not rows:
            return

        if HAS_DUCKDB:
            df = pd.DataFrame(rows, columns=[
                "world_id", "step", "time", "dt", "seed", "config_hash",
                "particle_id", "mass", "radius", "pos_x", "pos_y", "vel_x", "vel_y", "force_x", "force_y"
            ])
            self.conn.register("df_trajectory_temp", df)
            self.conn.execute("INSERT INTO particle_snapshots SELECT * FROM df_trajectory_temp")
            self.conn.unregister("df_trajectory_temp")
        else:
            self.conn.executemany("INSERT INTO particle_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self.conn.commit()


    def store_event(self, event: SimEvent):
        """Store a simulation event into DuckDB/SQLite event stream table."""
        self.conn.execute(
            """
            INSERT INTO sim_events VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.world_id,
                event.step,
                event.time,
                event.event_type.value if isinstance(event.event_type, EventType) else str(event.event_type),
                json.dumps(event.payload),
                event.timestamp,
            ),
        )
        if not HAS_DUCKDB:
            self.conn.commit()

    def query_trajectory_slice(
        self,
        world_id: str,
        start_step: int = 0,
        end_step: Optional[int] = None
    ) -> List[WorldState]:
        """Query trajectory slice in range [start_step, end_step] with sub-10ms latency."""
        query = """
            SELECT world_id, step, time, dt, seed, config_hash,
                   particle_id, mass, radius, pos_x, pos_y, vel_x, vel_y, force_x, force_y
            FROM particle_snapshots
            WHERE world_id = ? AND step >= ?
        """
        params = [world_id, start_step]

        if end_step is not None:
            query += " AND step <= ?"
            params.append(end_step)

        query += " ORDER BY step ASC, particle_id ASC"

        rows = self.conn.execute(query, params).fetchall()
        if not rows:
            return []

        # High-performance tuple unpacking group-by loop
        states_dict: Dict[int, Dict[str, Any]] = {}
        for r in rows:
            w_id, step_val, t, dt, seed, cfg_hash, p_id, mass, radius, px, py, vx, vy, fx, fy = r
            if step_val not in states_dict:
                states_dict[step_val] = {
                    "world_id": w_id,
                    "step": step_val,
                    "time": t,
                    "dt": dt,
                    "seed": seed,
                    "config_hash": cfg_hash,
                    "particles": [],
                }

            p = Particle.model_construct(
                id=p_id,
                mass=mass,
                radius=radius,
                position=Vector2D.model_construct(x=px, y=py),
                velocity=Vector2D.model_construct(x=vx, y=vy),
                force=Vector2D.model_construct(x=fx, y=fy),
            )
            states_dict[step_val]["particles"].append(p)

        states = []
        for step_key in sorted(states_dict.keys()):
            data = states_dict[step_key]
            state = WorldState.model_construct(
                world_id=data["world_id"],
                step=data["step"],
                time=data["time"],
                dt=data["dt"],
                particles=data["particles"],
                boundary=Boundary(),
                seed=data["seed"],
                config_hash=data["config_hash"],
            )
            states.append(state)

        return states

    def query_events(
        self,
        world_id: str,
        event_type: Optional[str] = None,
        start_step: int = 0,
        end_step: Optional[int] = None,
    ) -> List[SimEvent]:
        """Query simulation events matching filters."""
        query = "SELECT event_id, world_id, step, time, event_type, payload_json, timestamp FROM sim_events WHERE world_id = ? AND step >= ?"
        params = [world_id, start_step]

        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)

        if end_step is not None:
            query += " AND step <= ?"
            params.append(end_step)

        query += " ORDER BY step ASC"

        rows = self.conn.execute(query, params).fetchall()
        events = []
        for row in rows:
            ev = SimEvent(
                event_id=str(row[0]),
                world_id=str(row[1]),
                step=int(row[2]),
                time=float(row[3]),
                event_type=EventType(row[4]),
                payload=json.loads(row[5]),
                timestamp=float(row[6]),
            )
            events.append(ev)
        return events


    def store_cosmology_trajectory(self, world_id: str, dt: float, trajectory: List[Dict[str, Any]]):
        """Batch store a 3D cosmological N-body trajectory into DuckDB/SQLite."""
        if not trajectory:
            return
        self.conn.execute("DELETE FROM cosmology_3d_snapshots WHERE world_id = ?", (world_id,))
        rows = []
        for frame in trajectory:
            step = frame["step"]
            time_val = frame["time"]
            ke = frame.get("kinetic_energy", 0.0)
            pe = frame.get("potential_energy", 0.0)
            te = frame.get("total_energy", 0.0)
            for b in frame["bodies"]:
                pos = b["position"]
                vel = b["velocity"]
                rows.append((
                    world_id, step, time_val, dt,
                    b["id"], b["name"], b["mass"], b.get("radius", 1.0),
                    pos[0], pos[1], pos[2],
                    vel[0], vel[1], vel[2],
                    ke, pe, te
                ))

        if HAS_DUCKDB:
            df = pd.DataFrame(rows, columns=[
                "world_id", "step", "time", "dt", "body_id", "body_name", "mass", "radius",
                "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
                "kinetic_energy", "potential_energy", "total_energy"
            ])
            self.conn.register("df_cosmo_temp", df)
            self.conn.execute("INSERT INTO cosmology_3d_snapshots SELECT * FROM df_cosmo_temp")
            self.conn.unregister("df_cosmo_temp")
        else:
            self.conn.executemany("INSERT INTO cosmology_3d_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self.conn.commit()

    def query_cosmology_trajectory(
        self,
        world_id: str,
        start_step: int = 0,
        end_step: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Query 3D cosmological trajectory frames from DuckDB/SQLite."""
        query = """
            SELECT step, time, dt, body_id, body_name, mass, radius,
                   pos_x, pos_y, pos_z, vel_x, vel_y, vel_z,
                   kinetic_energy, potential_energy, total_energy
            FROM cosmology_3d_snapshots
            WHERE world_id = ? AND step >= ?
        """
        params = [world_id, start_step]
        if end_step is not None:
            query += " AND step <= ?"
            params.append(end_step)
        query += " ORDER BY step ASC, body_id ASC"

        rows = self.conn.execute(query, params).fetchall()
        from collections import defaultdict
        frames_dict = defaultdict(lambda: {"bodies": [], "step": 0, "time": 0.0, "dt": 0.0, "kinetic_energy": 0.0, "potential_energy": 0.0, "total_energy": 0.0})
        for r in rows:
            step = int(r[0])
            frames_dict[step]["step"] = step
            frames_dict[step]["time"] = float(r[1])
            frames_dict[step]["dt"] = float(r[2])
            frames_dict[step]["bodies"].append({
                "id": str(r[3]),
                "name": str(r[4]),
                "mass": float(r[5]),
                "radius": float(r[6]),
                "position": [float(r[7]), float(r[8]), float(r[9])],
                "velocity": [float(r[10]), float(r[11]), float(r[12])],
            })
            frames_dict[step]["kinetic_energy"] = float(r[13])
            frames_dict[step]["potential_energy"] = float(r[14])
            frames_dict[step]["total_energy"] = float(r[15])

        return [frames_dict[s] for s in sorted(frames_dict.keys())]

    def count_recorded_steps(self, world_id: str) -> int:
        """Count unique steps recorded for a world."""
        res = self.conn.execute(
            "SELECT COUNT(DISTINCT step) FROM particle_snapshots WHERE world_id = ?",
            [world_id],
        ).fetchone()
        return res[0] if res else 0

    def close(self):
        """Close DuckDB connection."""
        self.conn.close()

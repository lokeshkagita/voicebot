"""
Microsoft SQL Server persistence for call records and transcripts.
Uses aioodbc for async MSSQL connectivity.

Features:
- Comprehensive API call logging with timestamps
- Connection pooling
- Graceful fallback when MSSQL unavailable
"""
from __future__ import annotations
import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager

from app.config import settings
from app.utils.logging import get_logger, APICallTracker

logger = get_logger(__name__)

# Try to import aioodbc, fall back gracefully
try:
    import aioodbc
    MSSQL_AVAILABLE = True
except ImportError:
    MSSQL_AVAILABLE = False
    logger.warning("aioodbc not installed - MSSQL persistence disabled")


class MSSQLStore:
    """Microsoft SQL Server persistence layer with comprehensive logging."""
    
    def __init__(self):
        self._pool = None
        self._connection_string = self._build_connection_string()
        logger.info("MSSQL store initialized", 
                   connection_configured=bool(self._connection_string))
    
    def _build_connection_string(self) -> str:
        """Build ODBC connection string from DATABASE_URL."""
        # Expected format: mssql://user:pass@host:port/database
        # Or: mssql+pyodbc://user:pass@host:port/database?driver=ODBC+Driver+17+for+SQL+Server
        
        url = settings.mssql_url
        
        if not url:
            return ""
        
        # If it's already an ODBC string, use it directly
        if "DRIVER=" in url.upper():
            return url
        
        # Parse URL format
        # mssql://user:password@host:1433/voiceagent
        import re
        match = re.match(
            r'mssql(?:\+pyodbc)?://([^:]+):([^@]+)@([^:]+):?(\d+)?/(.+?)(?:\?.*)?$',
            url
        )
        
        if match:
            user, password, host, port, database = match.groups()
            port = port or "1433"
            
            return (
                f"DRIVER={{ODBC Driver 18 for SQL Server}};"
                f"SERVER={host},{port};"
                f"DATABASE={database};"
                f"UID={user};"
                f"PWD={password};"
                f"TrustServerCertificate=yes;"
            )
        
        # Fallback - assume it's already a connection string
        return url
    
    async def connect(self) -> None:
        """Connect to MSSQL."""
        if not MSSQL_AVAILABLE:
            logger.error("MSSQL connection failed - aioodbc not available")
            return
        
        async with APICallTracker(logger, "MSSQL", endpoint="/connect") as tracker:
            try:
                self._pool = await aioodbc.create_pool(
                    dsn=self._connection_string,
                    minsize=2,
                    maxsize=10,
                    autocommit=True
                )
                tracker.add_metric("pool_minsize", 2)
                tracker.add_metric("pool_maxsize", 10)
                logger.info("MSSQL connected successfully")
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("MSSQL connection failed", 
                            error=str(e),
                            error_type=type(e).__name__)
                raise
    
    async def disconnect(self) -> None:
        """Disconnect from MSSQL."""
        if self._pool:
            async with APICallTracker(logger, "MSSQL", endpoint="/disconnect") as tracker:
                try:
                    self._pool.close()
                    await self._pool.wait_closed()
                    self._pool = None
                    logger.info("MSSQL disconnected")
                except Exception as e:
                    tracker.set_error(str(e), type(e).__name__)
                    logger.error("MSSQL disconnect error", error=str(e))
    
    @asynccontextmanager
    async def cursor(self):
        """Get a database cursor."""
        if not self._pool:
            await self.connect()
        
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                yield cur
    
    async def save_call(self, state) -> None:
        """Save or update a call record."""
        async with APICallTracker(logger, "MSSQL", endpoint="/save_call") as tracker:
            tracker.add_metric("call_id", state.call_id)
            
            try:
                async with self.cursor() as cur:
                    # Check if exists
                    await cur.execute(
                        "SELECT call_id FROM call_records WHERE call_id = ?",
                        (state.call_id,)
                    )
                    exists = await cur.fetchone()
                    
                    # Handle both old (turns) and new (messages) attribute names
                    if hasattr(state, 'messages'):
                        transcript_json = json.dumps(state.messages)
                    elif hasattr(state, 'turns'):
                        transcript_json = json.dumps([{"role": r, "text": t} for r, t in state.turns])
                    else:
                        transcript_json = "[]"
                    
                    slots_json = json.dumps(state.slots) if hasattr(state, 'slots') else "{}"
                    
                    if exists:
                        tracker.add_metric("operation", "update")
                        # Update
                        await cur.execute("""
                            UPDATE call_records SET
                                twilio_call_sid = ?,
                                direction = ?,
                                to_number = ?,
                                from_number = ?,
                                customer_name = ?,
                                zip_code = ?,
                                status = ?,
                                goal_reached = ?,
                                turn_count = ?,
                                transcript = ?,
                                slots = ?,
                                dnc_requested = ?,
                                handoff_requested = ?,
                                answered_at = ?,
                                ended_at = ?,
                                duration_sec = ?,
                                avg_latency_ms = ?
                            WHERE call_id = ?
                        """, (
                            getattr(state, 'twilio_call_sid', None),
                            getattr(state, 'direction', 'outbound'),
                            getattr(state, 'to_number', None),
                            getattr(state, 'from_number', None),
                            getattr(state, 'customer_name', None),
                            getattr(state, 'zip_code', None),
                            getattr(state, 'status', 'active'),
                            getattr(state, 'goal', None),
                            getattr(state, 'turn_count', 0),
                            transcript_json,
                            slots_json,
                            1 if getattr(state, 'dnc_requested', False) else 0,
                            1 if getattr(state, 'handoff_requested', False) else 0,
                            datetime.fromtimestamp(state.answered_at) if getattr(state, 'answered_at', None) else None,
                            datetime.fromtimestamp(state.ended_at) if getattr(state, 'ended_at', None) else None,
                            getattr(state, 'duration_sec', None) if getattr(state, 'ended_at', None) else None,
                            getattr(state, 'total_latency_ms', 0) / getattr(state, 'turn_count', 1) if getattr(state, 'turn_count', 0) > 0 and hasattr(state, 'total_latency_ms') else None,
                            state.call_id
                        ))
                    else:
                        tracker.add_metric("operation", "insert")
                        # Insert
                        await cur.execute("""
                            INSERT INTO call_records (
                                call_id, twilio_call_sid, direction, to_number, from_number,
                                customer_name, zip_code, status, goal_reached, turn_count,
                                transcript, slots, dnc_requested, handoff_requested,
                                created_at, answered_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, GETUTCDATE(), ?)
                        """, (
                            state.call_id,
                            getattr(state, 'twilio_call_sid', None),
                            getattr(state, 'direction', 'outbound'),
                            getattr(state, 'to_number', None),
                            getattr(state, 'from_number', None),
                            getattr(state, 'customer_name', None),
                            getattr(state, 'zip_code', None),
                            getattr(state, 'status', 'active'),
                            getattr(state, 'goal', None),
                            getattr(state, 'turn_count', 0),
                            transcript_json,
                            slots_json,
                            1 if getattr(state, 'dnc_requested', False) else 0,
                            1 if getattr(state, 'handoff_requested', False) else 0,
                            datetime.fromtimestamp(state.answered_at) if getattr(state, 'answered_at', None) else None
                        ))
                    
                    logger.debug("Call saved to MSSQL", call_id=state.call_id)
                    
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("Failed to save call to MSSQL", 
                            call_id=state.call_id,
                            error=str(e),
                            error_type=type(e).__name__)
    
    async def finalize_call(
        self,
        call_id: str,
        outcome: str,
        transcript: str = None,
        recording_url: Optional[str] = None
    ) -> None:
        """Finalize a call record with outcome."""
        ended_at = time.time()
        
        async with APICallTracker(logger, "MSSQL", endpoint="/finalize_call") as tracker:
            tracker.add_metric("call_id", call_id)
            tracker.add_metric("outcome", outcome)
            
            try:
                async with self.cursor() as cur:
                    await cur.execute("""
                        UPDATE call_records SET
                            status = 'completed',
                            outcome = ?,
                            ended_at = ?,
                            transcript = ?,
                            recording_url = ?
                        WHERE call_id = ?
                    """, (
                        outcome,
                        datetime.fromtimestamp(ended_at),
                        transcript,
                        recording_url,
                        call_id
                    ))
                    
                logger.info("Call finalized in MSSQL", 
                           call_id=call_id, 
                           outcome=outcome)
                
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("Failed to finalize call in MSSQL", 
                            call_id=call_id,
                            error=str(e))
    
    async def add_to_dnc(
        self,
        phone_number: str,
        reason: str = "user_request",
        call_id: Optional[str] = None
    ) -> None:
        """Add a phone number to the DNC list."""
        async with APICallTracker(logger, "MSSQL", endpoint="/add_to_dnc") as tracker:
            tracker.add_metric("phone_number", phone_number[-4:] if phone_number else "")  # Only last 4 digits for privacy
            tracker.add_metric("reason", reason)
            
            try:
                async with self.cursor() as cur:
                    # Check if exists
                    await cur.execute(
                        "SELECT phone_number FROM dnc_list WHERE phone_number = ?",
                        (phone_number,)
                    )
                    exists = await cur.fetchone()
                    
                    if not exists:
                        await cur.execute("""
                            INSERT INTO dnc_list (phone_number, reason, call_id, created_at)
                            VALUES (?, ?, ?, GETUTCDATE())
                        """, (phone_number, reason, call_id))
                        tracker.add_metric("added", True)
                        logger.info("Added to DNC list", 
                                   phone_last4=phone_number[-4:] if phone_number else "",
                                   reason=reason)
                    else:
                        tracker.add_metric("added", False)
                        tracker.add_metric("already_exists", True)
                        
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("Failed to add to DNC", error=str(e))
    
    async def is_dnc(self, phone_number: str) -> bool:
        """Check if a phone number is on the DNC list."""
        async with APICallTracker(logger, "MSSQL", endpoint="/check_dnc") as tracker:
            tracker.add_metric("phone_last4", phone_number[-4:] if phone_number else "")
            
            try:
                async with self.cursor() as cur:
                    await cur.execute(
                        "SELECT 1 FROM dnc_list WHERE phone_number = ?",
                        (phone_number,)
                    )
                    result = await cur.fetchone() is not None
                    tracker.add_metric("is_dnc", result)
                    return result
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("DNC check failed", error=str(e))
                return False
    
    async def add_transcript_entry(
        self,
        call_id: str,
        sequence: int,
        role: str,
        text: str,
        intent: Optional[str] = None,
        goal: Optional[str] = None,
        latency_ms: Optional[float] = None
    ) -> None:
        """Add a transcript entry."""
        async with APICallTracker(logger, "MSSQL", endpoint="/add_transcript") as tracker:
            tracker.add_metric("call_id", call_id)
            tracker.add_metric("sequence", sequence)
            tracker.add_metric("role", role)
            tracker.add_metric("text_length", len(text))
            
            try:
                async with self.cursor() as cur:
                    await cur.execute("""
                        INSERT INTO call_transcripts 
                        (call_id, sequence, role, text, intent, goal, latency_ms, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, GETUTCDATE())
                    """, (call_id, sequence, role, text, intent, goal, latency_ms))
                    
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("Failed to add transcript entry", 
                            call_id=call_id,
                            error=str(e))
    
    async def get_call_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get call statistics for the last N hours."""
        async with APICallTracker(logger, "MSSQL", endpoint="/get_stats") as tracker:
            tracker.add_metric("hours", hours)
            
            try:
                async with self.cursor() as cur:
                    # Total calls
                    await cur.execute("""
                        SELECT COUNT(*) FROM call_records 
                        WHERE created_at >= DATEADD(hour, ?, GETUTCDATE())
                    """, (-hours,))
                    row = await cur.fetchone()
                    total_count = row[0] if row else 0
                    
                    # By outcome
                    await cur.execute("""
                        SELECT outcome, COUNT(*) FROM call_records
                        WHERE created_at >= DATEADD(hour, ?, GETUTCDATE())
                        GROUP BY outcome
                    """, (-hours,))
                    rows = await cur.fetchall()
                    outcome_counts = {r[0] or "unknown": r[1] for r in rows}
                    
                    # Average duration
                    await cur.execute("""
                        SELECT AVG(duration_sec) FROM call_records
                        WHERE created_at >= DATEADD(hour, ?, GETUTCDATE())
                        AND duration_sec IS NOT NULL
                    """, (-hours,))
                    row = await cur.fetchone()
                    avg_duration = row[0] if row and row[0] else 0
                    
                    stats = {
                        "period_hours": hours,
                        "total_calls": total_count,
                        "outcomes": outcome_counts,
                        "avg_duration_sec": round(float(avg_duration), 1)
                    }
                    
                    tracker.add_metric("total_calls", total_count)
                    
                    return stats
                    
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("Stats query failed", error=str(e))
                return {"error": str(e)}


class NullMSSQLStore:
    """Null implementation when MSSQL is not configured."""
    
    async def connect(self) -> None:
        logger.warning("MSSQL not configured - call records will not be persisted")
    
    async def disconnect(self) -> None:
        pass
    
    async def save_call(self, state) -> None:
        pass
    
    async def finalize_call(self, call_id: str, outcome: str, transcript: str = None, recording_url: Optional[str] = None) -> None:
        pass
    
    async def add_to_dnc(self, phone_number: str, reason: str = "user_request", call_id: Optional[str] = None) -> None:
        pass
    
    async def is_dnc(self, phone_number: str) -> bool:
        return False
    
    async def add_transcript_entry(self, *args, **kwargs) -> None:
        pass
    
    async def get_call_stats(self, hours: int = 24) -> Dict[str, Any]:
        return {"error": "MSSQL not configured"}


async def get_mssql_store():
    """Get MSSQL store based on configuration."""
    if settings.mssql_url:
        store = MSSQLStore()
        try:
            await store.connect()
            return store
        except Exception as e:
            logger.error("MSSQL connection failed, using null store", error=str(e))
    
    return NullMSSQLStore()

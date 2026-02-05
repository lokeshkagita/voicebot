-- Voice Agent Database Schema for Microsoft SQL Server
-- Run this against your 'voiceagent' database

USE voiceagent;
GO

-- Call Records Table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'call_records')
BEGIN
    CREATE TABLE call_records (
        call_id VARCHAR(36) PRIMARY KEY,
        twilio_call_sid VARCHAR(64) NULL,
        direction VARCHAR(16) NOT NULL,
        to_number VARCHAR(20) NULL,
        from_number VARCHAR(20) NULL,
        customer_name NVARCHAR(128) NULL,
        zip_code VARCHAR(10) NULL,
        status VARCHAR(32) NOT NULL DEFAULT 'active',
        outcome VARCHAR(32) NULL,
        goal_reached VARCHAR(32) NULL,
        turn_count INT DEFAULT 0,
        transcript NVARCHAR(MAX) NULL,  -- JSON stored as string
        slots NVARCHAR(MAX) NULL,       -- JSON stored as string
        dnc_requested BIT DEFAULT 0,
        handoff_requested BIT DEFAULT 0,
        created_at DATETIME2 DEFAULT GETUTCDATE(),
        answered_at DATETIME2 NULL,
        ended_at DATETIME2 NULL,
        duration_sec FLOAT NULL,
        avg_latency_ms FLOAT NULL,
        recording_url VARCHAR(512) NULL
    );
END
GO

-- Indexes for call_records
IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_call_records_twilio_sid')
    CREATE INDEX idx_call_records_twilio_sid ON call_records(twilio_call_sid);
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_call_records_to_number')
    CREATE INDEX idx_call_records_to_number ON call_records(to_number);
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_call_records_created_at')
    CREATE INDEX idx_call_records_created_at ON call_records(created_at);
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_call_records_status_created')
    CREATE INDEX idx_call_records_status_created ON call_records(status, created_at);
GO

-- DNC List Table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'dnc_list')
BEGIN
    CREATE TABLE dnc_list (
        phone_number VARCHAR(20) PRIMARY KEY,
        reason VARCHAR(64) NULL,
        call_id VARCHAR(36) NULL,
        created_at DATETIME2 DEFAULT GETUTCDATE()
    );
END
GO

-- Call Transcripts Table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'call_transcripts')
BEGIN
    CREATE TABLE call_transcripts (
        id INT IDENTITY(1,1) PRIMARY KEY,
        call_id VARCHAR(36) NOT NULL,
        sequence INT NOT NULL,
        role VARCHAR(16) NOT NULL,
        text NVARCHAR(MAX) NOT NULL,
        intent VARCHAR(32) NULL,
        goal VARCHAR(32) NULL,
        latency_ms FLOAT NULL,
        created_at DATETIME2 DEFAULT GETUTCDATE()
    );
END
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_transcripts_call_seq')
    CREATE INDEX idx_transcripts_call_seq ON call_transcripts(call_id, sequence);
GO

-- Verify tables
SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_TYPE = 'BASE TABLE';
GO

PRINT 'Schema created successfully!';
GO

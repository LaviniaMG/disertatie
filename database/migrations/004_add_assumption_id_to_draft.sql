-- ============================================================================
-- Migration 004 — Add assumption_id to ForecastDraft
-- Allows precise scoping: DELETE/INSERT only rows belonging to one assumption.
-- Idempotent: safe to re-run.
-- Target: SQL Server 2019
-- ============================================================================

SET NOCOUNT ON;

IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.ForecastDraft') AND name = 'assumption_id'
)
    ALTER TABLE dbo.ForecastDraft
        ADD assumption_id INT NULL;
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = 'ix_draft_assumption' AND object_id = OBJECT_ID('dbo.ForecastDraft')
)
    CREATE INDEX ix_draft_assumption ON dbo.ForecastDraft (assumption_id);
GO

PRINT 'Migration 004 applied successfully.';

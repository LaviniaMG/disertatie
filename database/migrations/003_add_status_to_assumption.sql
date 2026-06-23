-- ============================================================================
-- Migration 003 — Add status column to ForecastAssumption
-- Idempotent: safe to re-run.
-- Target: SQL Server 2019
-- ============================================================================

SET NOCOUNT ON;

-- Add status column (nullable, default 'draft') to ForecastAssumption
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.ForecastAssumption') AND name = 'status'
)
    ALTER TABLE dbo.ForecastAssumption
        ADD status NVARCHAR(50) NULL DEFAULT 'draft';
GO

-- Back-fill existing rows so ISNULL(status,'draft') queries are consistent
UPDATE dbo.ForecastAssumption
SET status = 'draft'
WHERE status IS NULL;
GO

PRINT 'Migration 003 applied successfully.';

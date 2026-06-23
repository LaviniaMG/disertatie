-- ============================================================================
-- Migration 005 — Add assumption tracking columns to FinanceFact
-- Allows tracing which manual adjustment last touched each fact row.
-- Idempotent: safe to re-run.
-- Target: SQL Server 2019
-- ============================================================================

SET NOCOUNT ON;

-- assumption_id: which ForecastAssumption last updated this row (nullable)
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.FinanceFact') AND name = 'assumption_id'
)
    ALTER TABLE dbo.FinanceFact
        ADD assumption_id INT NULL;
GO

-- updated_at: timestamp of last manual adjustment
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.FinanceFact') AND name = 'updated_at'
)
    ALTER TABLE dbo.FinanceFact
        ADD updated_at DATETIME2 NULL;
GO

-- Index for tracing rows by assumption
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = 'ix_ff_assumption' AND object_id = OBJECT_ID('dbo.FinanceFact')
)
    CREATE INDEX ix_ff_assumption ON dbo.FinanceFact (assumption_id)
    WHERE assumption_id IS NOT NULL;
GO

PRINT 'Migration 005 applied successfully.';

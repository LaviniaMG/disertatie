-- ============================================================================
-- Migration 006 — Add scenario_code index to FinanceFact
-- Speeds up DELETE and SELECT operations filtered by scenario_code,
-- which are the bottleneck during forecast publish (promote_to_finance_fact).
-- Idempotent: safe to re-run.
-- Target: SQL Server 2019
-- ============================================================================

SET NOCOUNT ON;

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = 'ix_ff_scenario' AND object_id = OBJECT_ID('dbo.FinanceFact')
)
    CREATE INDEX ix_ff_scenario ON dbo.FinanceFact (scenario_code);
GO

PRINT 'Migration 006 applied successfully.';

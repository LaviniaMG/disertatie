-- ============================================================================
-- Migration 002 — Add product_id dimension to ForecastAssumption & ForecastDraft
-- Idempotent: safe to re-run.
-- Target: SQL Server 2019
-- ============================================================================

SET NOCOUNT ON;

-- ─────────────────────────────────────────────────────────────────────────────
-- 1. ForecastAssumption — add product_id (nullable, no FK to keep it flexible)
-- ─────────────────────────────────────────────────────────────────────────────
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.ForecastAssumption') AND name = 'product_id'
)
    ALTER TABLE dbo.ForecastAssumption ADD product_id INT NULL;
GO

-- ─────────────────────────────────────────────────────────────────────────────
-- 2. ForecastDraft — add product_id (nullable, consistent with segment_id)
-- ─────────────────────────────────────────────────────────────────────────────
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.ForecastDraft') AND name = 'product_id'
)
    ALTER TABLE dbo.ForecastDraft ADD product_id INT NULL;
GO

-- ─────────────────────────────────────────────────────────────────────────────
-- 3. Index on ForecastDraft for product_id lookups
-- ─────────────────────────────────────────────────────────────────────────────
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = 'ix_draft_product' AND object_id = OBJECT_ID('dbo.ForecastDraft')
)
    CREATE INDEX ix_draft_product ON dbo.ForecastDraft (product_id);
GO

PRINT 'Migration 002 applied successfully.';

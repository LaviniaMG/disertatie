-- ============================================================
-- Migration 004 — Widen ForecastAssumption.assumption_value
--
-- DECIMAL(18,6) overflows for large banking amounts (>999 billion AED).
-- DECIMAL(28,6) supports up to 9.9 * 10^21 — sufficient for any balance.
-- Run once against the FinPlan database.
-- ============================================================

IF EXISTS (
    SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'dbo'
      AND TABLE_NAME   = 'ForecastAssumption'
      AND COLUMN_NAME  = 'assumption_value'
      AND NUMERIC_PRECISION = 18
)
BEGIN
    ALTER TABLE dbo.ForecastAssumption
        ALTER COLUMN assumption_value DECIMAL(28, 6) NOT NULL;
    PRINT 'ForecastAssumption.assumption_value widened to DECIMAL(28,6)';
END
ELSE
    PRINT 'ForecastAssumption.assumption_value already DECIMAL(28,6) or wider — skipped';
GO

PRINT '=== Migration 004 complete ===';

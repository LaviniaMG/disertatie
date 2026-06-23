-- ============================================================
-- Migration 001: DimScenario enterprise columns + FinanceFact data_origin
-- Safe to run multiple times (idempotent via IF NOT EXISTS checks).
--
-- Columns NOT added (derivable from scenario_code via naming convention):
--   scenario_year  -> parse from RF09_2025 / BDG_2026
--   scenario_month -> parse from RF09_2025
-- ============================================================

-- ── DimScenario: is_official ──────────────────────────────────────────────────
-- Marks the canonical/published version of a scenario type for a given period.
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'is_official'
)
    ALTER TABLE dbo.DimScenario ADD is_official BIT NOT NULL DEFAULT 0;
GO

-- ── DimScenario: base_scenario_code ──────────────────────────────────────────
-- The scenario this one was derived from (lineage / parent).
-- e.g. RF09_2025.base_scenario_code = 'RF08_2025'
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'base_scenario_code'
)
    ALTER TABLE dbo.DimScenario ADD base_scenario_code NVARCHAR(50) NULL;
GO

-- ── DimScenario: reference_scenario_code ─────────────────────────────────────
-- Default compare-against scenario shown in dashboards/variance reports.
-- e.g. RF09_2025.reference_scenario_code = 'BDG_2026'
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'reference_scenario_code'
)
    ALTER TABLE dbo.DimScenario ADD reference_scenario_code NVARCHAR(50) NULL;
GO

-- ── DimScenario: actuals_through_period_id ────────────────────────────────────
-- For hybrid RF scenarios: the last period (1-12) for which actuals are locked.
-- Periods <= this value use data_origin='ACT'; periods > this value use 'RF'.
-- Year context comes from the scenario_code (e.g. RF09_2025 -> year 2025).
-- FK to DimPeriod(period_id).
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'actuals_through_period_id'
)
    ALTER TABLE dbo.DimScenario ADD actuals_through_period_id INT NULL
        REFERENCES dbo.DimPeriod(period_id);
GO

-- ── DimScenario: frozen_flag ──────────────────────────────────────────────────
-- Hard lock: prevents any further edits or workflow transitions.
-- Distinct from workflow 'Approved' — a scenario can be Approved but not yet frozen.
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'frozen_flag'
)
    ALTER TABLE dbo.DimScenario ADD frozen_flag BIT NOT NULL DEFAULT 0;
GO

-- ── DimScenario: created_by ───────────────────────────────────────────────────
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'created_by'
)
    ALTER TABLE dbo.DimScenario ADD created_by NVARCHAR(100) NULL;
GO

-- ── DimScenario: created_at ───────────────────────────────────────────────────
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.DimScenario') AND name = 'created_at'
)
    ALTER TABLE dbo.DimScenario ADD created_at DATETIME NULL DEFAULT GETDATE();
GO

-- ── FinanceFact: data_origin ──────────────────────────────────────────────────
-- Tags each row with its data source for hybrid scenario support.
-- Values: 'ACT' | 'RF' | 'ML_FORECAST' | 'MANUAL_ADJ' | 'BUDGET_BASE'
IF NOT EXISTS (
    SELECT 1 FROM sys.columns
    WHERE object_id = OBJECT_ID('dbo.FinanceFact') AND name = 'data_origin'
)
    ALTER TABLE dbo.FinanceFact ADD data_origin NVARCHAR(20) NULL;
GO

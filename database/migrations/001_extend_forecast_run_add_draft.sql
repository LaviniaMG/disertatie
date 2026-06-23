-- ============================================================================
-- Migration 001 — Forecast Operating System
-- Extends ForecastRun for run lifecycle tracking + creates ForecastDraft sandbox.
-- Idempotent: safe to re-run.
-- Target: MSSQL Server 2019
-- ============================================================================

SET NOCOUNT ON;

-- ─────────────────────────────────────────────────────────────────────────────
-- 1. Extend dbo.ForecastRun with lifecycle, policy, and metadata columns
--    (existing columns preserved: forecast_run_id, scenario_code, model_name,
--     amount_basis, mode, years_ahead_for_rf, budget_months, created_at)
-- ─────────────────────────────────────────────────────────────────────────────

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'version')
    ALTER TABLE dbo.ForecastRun ADD version INT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'policy_key')
    ALTER TABLE dbo.ForecastRun ADD policy_key VARCHAR(50) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'policy_config_json')
    ALTER TABLE dbo.ForecastRun ADD policy_config_json NVARCHAR(MAX) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'source_act_codes')
    ALTER TABLE dbo.ForecastRun ADD source_act_codes VARCHAR(500) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'baseline_rf_code')
    ALTER TABLE dbo.ForecastRun ADD baseline_rf_code VARCHAR(50) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'write_mode')
    ALTER TABLE dbo.ForecastRun ADD write_mode VARCHAR(50) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'status')
    ALTER TABLE dbo.ForecastRun ADD status VARCHAR(30) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'current_step')
    ALTER TABLE dbo.ForecastRun ADD current_step VARCHAR(50) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'progress_pct')
    ALTER TABLE dbo.ForecastRun ADD progress_pct INT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'completed_at')
    ALTER TABLE dbo.ForecastRun ADD completed_at DATETIME2 NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'published_at')
    ALTER TABLE dbo.ForecastRun ADD published_at DATETIME2 NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'started_by')
    ALTER TABLE dbo.ForecastRun ADD started_by VARCHAR(100) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'n_series_impacted')
    ALTER TABLE dbo.ForecastRun ADD n_series_impacted INT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.columns WHERE object_id = OBJECT_ID('dbo.ForecastRun') AND name = 'error_message')
    ALTER TABLE dbo.ForecastRun ADD error_message NVARCHAR(MAX) NULL;
GO

-- Indexes on ForecastRun
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_run_target_version' AND object_id = OBJECT_ID('dbo.ForecastRun'))
    CREATE INDEX ix_run_target_version ON dbo.ForecastRun (scenario_code, version DESC);
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_run_status' AND object_id = OBJECT_ID('dbo.ForecastRun'))
    CREATE INDEX ix_run_status ON dbo.ForecastRun (status);
GO

-- ─────────────────────────────────────────────────────────────────────────────
-- 2. Create dbo.ForecastDraft — sandbox for forecast rows pending approval
--    Supports RF and BDG scenarios (and any other type via scenario_type).
-- ─────────────────────────────────────────────────────────────────────────────

IF NOT EXISTS (SELECT 1 FROM sys.tables WHERE name = 'ForecastDraft' AND schema_id = SCHEMA_ID('dbo'))
BEGIN
    CREATE TABLE dbo.ForecastDraft (
        draft_id            BIGINT IDENTITY(1,1) PRIMARY KEY,
        forecast_run_id     INT           NOT NULL,
        scenario_code       VARCHAR(50)   NOT NULL,
        scenario_type       VARCHAR(10)   NOT NULL,   -- RF | BDG | SP | OTHER
        version             INT           NOT NULL,
        entity_id           INT           NULL,
        coverage_id         INT           NULL,
        department_id       INT           NULL,
        segment_id          INT           NULL,
        account_id          INT           NOT NULL,
        fiscal_year         INT           NOT NULL,
        period_id           INT           NOT NULL,
        statement_type      VARCHAR(10)   NOT NULL,
        mtd_lcl_amount      DECIMAL(18,4) NULL,
        mtd_ccy_amount      DECIMAL(18,4) NULL,
        mtd_rpt_amount      DECIMAL(18,4) NULL,
        ytd_lcl_amount      DECIMAL(18,4) NULL,
        ytd_ccy_amount      DECIMAL(18,4) NULL,
        ytd_rpt_amount      DECIMAL(18,4) NULL,
        confidence_low      DECIMAL(18,4) NULL,
        confidence_high     DECIMAL(18,4) NULL,
        created_at          DATETIME2     NOT NULL DEFAULT GETDATE(),
        CONSTRAINT FK_ForecastDraft_ForecastRun
            FOREIGN KEY (forecast_run_id) REFERENCES dbo.ForecastRun(forecast_run_id)
    );
END
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_draft_run' AND object_id = OBJECT_ID('dbo.ForecastDraft'))
    CREATE INDEX ix_draft_run ON dbo.ForecastDraft (forecast_run_id);
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_draft_target' AND object_id = OBJECT_ID('dbo.ForecastDraft'))
    CREATE INDEX ix_draft_target ON dbo.ForecastDraft (scenario_code, version);
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_draft_period' AND object_id = OBJECT_ID('dbo.ForecastDraft'))
    CREATE INDEX ix_draft_period ON dbo.ForecastDraft (fiscal_year, period_id);
GO

PRINT 'Migration 001 applied successfully.';

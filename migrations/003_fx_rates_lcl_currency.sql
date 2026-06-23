-- ============================================================
-- Migration 003 — FX Rates & Entity Local Currency
-- Run once against the FinPlan database.
-- ============================================================

-- ────────────────────────────────────────────────────────────
-- 1.  Add lcl_currency to DimEntity
--     LCL = local (functional) currency of each entity.
--     CCY and RPT are always AED (group consolidation currency).
-- ────────────────────────────────────────────────────────────
IF NOT EXISTS (
    SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'dbo'
      AND TABLE_NAME   = 'DimEntity'
      AND COLUMN_NAME  = 'lcl_currency'
)
BEGIN
    ALTER TABLE dbo.DimEntity
        ADD lcl_currency VARCHAR(3) NULL;

    PRINT 'Added DimEntity.lcl_currency';
END
ELSE
    PRINT 'DimEntity.lcl_currency already exists — skipped';
GO

-- ────────────────────────────────────────────────────────────
-- 2.  Default AED for entities that have no LCL set
--     (entities operating purely in AED need no FX conversion)
-- ────────────────────────────────────────────────────────────
UPDATE dbo.DimEntity
SET    lcl_currency = 'AED'
WHERE  lcl_currency IS NULL;
GO

-- ────────────────────────────────────────────────────────────
-- 3.  Extend FXRates table — add missing columns if needed
--
--     Expected minimum schema:
--       fx_rate_id    INT IDENTITY PK
--       from_currency VARCHAR(3)  NOT NULL   -- LCL currency (e.g. EUR)
--       to_currency   VARCHAR(3)  NOT NULL   -- always AED
--       period_id     TINYINT     NOT NULL   -- 1-12 (calendar month)
--       fiscal_year   SMALLINT    NOT NULL
--       rate_avg      DECIMAL(18,6) NOT NULL -- monthly average  (used for P&L)
--       rate_eop      DECIMAL(18,6) NULL     -- end-of-period    (used for BS)
--       created_at    DATETIME    DEFAULT GETDATE()
--       updated_at    DATETIME    NULL
-- ────────────────────────────────────────────────────────────

-- 3a.  Create the table if it does not exist at all
IF NOT EXISTS (
    SELECT 1 FROM INFORMATION_SCHEMA.TABLES
    WHERE TABLE_SCHEMA = 'dbo' AND TABLE_NAME = 'FXRates'
)
BEGIN
    CREATE TABLE dbo.FXRates (
        fx_rate_id    INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_FXRates PRIMARY KEY,
        from_currency VARCHAR(3)        NOT NULL,
        to_currency   VARCHAR(3)        NOT NULL CONSTRAINT DF_FXRates_to_currency DEFAULT 'AED',
        period_id     TINYINT           NOT NULL,
        fiscal_year   SMALLINT          NOT NULL,
        rate_avg      DECIMAL(18, 6)    NOT NULL,
        rate_eop      DECIMAL(18, 6)    NULL,
        created_at    DATETIME          NOT NULL CONSTRAINT DF_FXRates_created_at DEFAULT GETDATE(),
        updated_at    DATETIME          NULL,
        CONSTRAINT UQ_FXRates UNIQUE (from_currency, to_currency, period_id, fiscal_year)
    );
    PRINT 'Created dbo.FXRates';
END
ELSE
BEGIN
    PRINT 'dbo.FXRates already exists — checking columns...';

    -- 3b.  to_currency
    IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates' AND COLUMN_NAME='to_currency')
    BEGIN
        ALTER TABLE dbo.FXRates ADD to_currency VARCHAR(3) NOT NULL
            CONSTRAINT DF_FXRates_to_currency DEFAULT 'AED';
        PRINT '  Added FXRates.to_currency';
    END

    -- 3c.  rate_avg
    IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates' AND COLUMN_NAME='rate_avg')
    BEGIN
        -- If a column named 'rate' exists, rename it; otherwise add fresh
        IF EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates' AND COLUMN_NAME='rate')
        BEGIN
            EXEC sp_rename 'dbo.FXRates.rate', 'rate_avg', 'COLUMN';
            PRINT '  Renamed FXRates.rate → rate_avg';
        END
        ELSE
        BEGIN
            ALTER TABLE dbo.FXRates ADD rate_avg DECIMAL(18,6) NOT NULL
                CONSTRAINT DF_FXRates_rate_avg DEFAULT 1.0;
            PRINT '  Added FXRates.rate_avg';
        END
    END

    -- 3d.  rate_eop
    IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates' AND COLUMN_NAME='rate_eop')
    BEGIN
        ALTER TABLE dbo.FXRates ADD rate_eop DECIMAL(18,6) NULL;
        PRINT '  Added FXRates.rate_eop';
    END

    -- 3e.  created_at
    IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates' AND COLUMN_NAME='created_at')
    BEGIN
        ALTER TABLE dbo.FXRates ADD created_at DATETIME NOT NULL
            CONSTRAINT DF_FXRates_created_at DEFAULT GETDATE();
        PRINT '  Added FXRates.created_at';
    END

    -- 3f.  updated_at
    IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates' AND COLUMN_NAME='updated_at')
    BEGIN
        ALTER TABLE dbo.FXRates ADD updated_at DATETIME NULL;
        PRINT '  Added FXRates.updated_at';
    END

    -- 3g.  Unique constraint (if missing)
    IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS
                   WHERE TABLE_SCHEMA='dbo' AND TABLE_NAME='FXRates'
                     AND CONSTRAINT_NAME='UQ_FXRates')
    BEGIN
        -- Only add if no duplicate rows exist
        IF NOT EXISTS (
            SELECT from_currency, to_currency, period_id, fiscal_year
            FROM   dbo.FXRates
            GROUP  BY from_currency, to_currency, period_id, fiscal_year
            HAVING COUNT(*) > 1
        )
        BEGIN
            ALTER TABLE dbo.FXRates
                ADD CONSTRAINT UQ_FXRates
                UNIQUE (from_currency, to_currency, period_id, fiscal_year);
            PRINT '  Added UQ_FXRates unique constraint';
        END
        ELSE
            PRINT '  WARNING: duplicate rows exist — UQ_FXRates not added. Clean duplicates first.';
    END
END
GO

-- ────────────────────────────────────────────────────────────
-- 4.  Populate to_currency = 'AED' for existing rows (if added above)
-- ────────────────────────────────────────────────────────────
UPDATE dbo.FXRates SET to_currency = 'AED' WHERE to_currency IS NULL OR to_currency = '';
GO

PRINT '=== Migration 003 complete ===';

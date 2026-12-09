-- CompactIQ Oracle schema.
--
-- Targets Oracle 19c+ (including Autonomous Database and 23ai Free). Apply it with
--     python db.py init
-- which also installs plsql/*.sql. Re-running is safe: "already exists" errors are skipped.
-- Statements end with a semicolon at the end of a line, so keep comments free of that.
--
-- Table roles:
--   PACKAGES          one row per tested (package, version, python, platform): the curated
--                     data.json dataset, plus rows promoted from crowd observations
--   PREDICTIONS       an audit log of every /api/predict answer
--   OBSERVATIONS      raw crowd-submitted install results (the observations.jsonl equivalent)
--   DEVICE_REPUTATION per-device trust score used by promote_observations (the
--                     reputation_store.json equivalent)
--
-- Oracle stores an empty string as NULL, so data.json's "" error_log_snippet is NULL here.
-- All timestamps written by this layer are UTC.

CREATE TABLE observations (
    observation_id        VARCHAR2(36 CHAR)   NOT NULL,
    name                  VARCHAR2(200 CHAR)  NOT NULL,
    name_canon            VARCHAR2(200 CHAR)  NOT NULL,
    version               VARCHAR2(64 CHAR)   NOT NULL,
    python_version        VARCHAR2(8 CHAR)    NOT NULL,
    os_name               VARCHAR2(32 CHAR),
    arch                  VARCHAR2(32 CHAR),
    platform_key          VARCHAR2(32 CHAR),
    outcome               VARCHAR2(7 CHAR)    NOT NULL,
    error_type            VARCHAR2(32 CHAR),
    device_id_hash        VARCHAR2(128 CHAR)  NOT NULL,
    observed_via          VARCHAR2(16 CHAR)   NOT NULL,
    received_at           TIMESTAMP           NOT NULL,
    live_exists           NUMBER(1),
    live_build_available  NUMBER(1),
    live_note             VARCHAR2(400 CHAR),
    live_checked_at       TIMESTAMP,
    promoted              NUMBER(1)           DEFAULT 0 NOT NULL,
    promoted_at           TIMESTAMP,
    skip_reason           VARCHAR2(400 CHAR),
    CONSTRAINT pk_observations PRIMARY KEY (observation_id),
    CONSTRAINT ck_obs_outcome CHECK (outcome IN ('success', 'fail')),
    CONSTRAINT ck_obs_promoted CHECK (promoted IN (0, 1)),
    CONSTRAINT ck_obs_live_exists CHECK (live_exists IN (0, 1)),
    CONSTRAINT ck_obs_live_build CHECK (live_build_available IN (0, 1))
);

COMMENT ON COLUMN observations.platform_key IS 'NULL when (os_name, arch) does not map to a platform the model was trained on, so such rows can never be promoted';
COMMENT ON COLUMN observations.live_exists IS 'PyPI says package==version exists: 1 yes, 0 no, NULL not checked or the check failed';
COMMENT ON COLUMN observations.live_build_available IS '1 when PyPI publishes a matching wheel or an sdist for the platform';
COMMENT ON COLUMN observations.skip_reason IS 'Why the last promote_observations run left this row unpromoted';

CREATE INDEX ix_obs_pending ON observations (promoted, received_at);

CREATE INDEX ix_obs_combo ON observations (name_canon, version, python_version, platform_key, outcome);

CREATE INDEX ix_obs_device ON observations (device_id_hash, received_at);

CREATE TABLE device_reputation (
    device_id_hash  VARCHAR2(128 CHAR)  NOT NULL,
    score           NUMBER(10)          DEFAULT 0 NOT NULL,
    updated_at      TIMESTAMP           DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP) NOT NULL,
    CONSTRAINT pk_device_reputation PRIMARY KEY (device_id_hash)
);

CREATE TABLE packages (
    package_id         NUMBER              GENERATED ALWAYS AS IDENTITY,
    row_key            VARCHAR2(400 CHAR)  NOT NULL,
    name               VARCHAR2(200 CHAR)  NOT NULL,
    name_canon         VARCHAR2(200 CHAR)  NOT NULL,
    version            VARCHAR2(64 CHAR)   NOT NULL,
    python_version     VARCHAR2(8 CHAR)    NOT NULL,
    platform_key       VARCHAR2(32 CHAR)   NOT NULL,
    install_success    NUMBER(1)           NOT NULL,
    import_success     NUMBER(1)           NOT NULL,
    is_compatible      NUMBER(1)           GENERATED ALWAYS AS (install_success * import_success) VIRTUAL,
    error_type         VARCHAR2(32 CHAR)   NOT NULL,
    error_log_snippet  VARCHAR2(1000 CHAR),
    observed_at        TIMESTAMP,
    source             VARCHAR2(8 CHAR)    DEFAULT 'curated' NOT NULL,
    observation_id     VARCHAR2(36 CHAR),
    CONSTRAINT pk_packages PRIMARY KEY (package_id),
    CONSTRAINT uq_packages_row_key UNIQUE (row_key),
    CONSTRAINT ck_pkg_install CHECK (install_success IN (0, 1)),
    CONSTRAINT ck_pkg_import CHECK (import_success IN (0, 1)),
    CONSTRAINT ck_pkg_import_needs_install CHECK (import_success <= install_success),
    CONSTRAINT ck_pkg_source CHECK (source IN ('curated', 'crowd')),
    CONSTRAINT fk_pkg_observation FOREIGN KEY (observation_id) REFERENCES observations (observation_id)
);

COMMENT ON COLUMN packages.row_key IS 'Natural key: name_canon|version|python_version|platform_key for curated rows, obs:<observation_id> for promoted ones';
COMMENT ON COLUMN packages.is_compatible IS '1 only when both the install and the import succeeded (the training label)';

CREATE INDEX ix_pkg_name ON packages (name_canon);

CREATE INDEX ix_pkg_error ON packages (error_type, name_canon);

CREATE INDEX ix_pkg_observation ON packages (observation_id);

CREATE TABLE predictions (
    prediction_id         NUMBER              GENERATED ALWAYS AS IDENTITY,
    created_at            TIMESTAMP           DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP) NOT NULL,
    name                  VARCHAR2(200 CHAR)  NOT NULL,
    name_canon            VARCHAR2(200 CHAR)  NOT NULL,
    version               VARCHAR2(64 CHAR)   NOT NULL,
    python_version        VARCHAR2(8 CHAR)    NOT NULL,
    platform_key          VARCHAR2(32 CHAR)   NOT NULL,
    is_compatible         NUMBER(1)           NOT NULL,
    confidence            NUMBER(5, 4)        NOT NULL,
    predicted_error_type  VARCHAR2(32 CHAR),
    is_known_package      NUMBER(1),
    is_known_platform     NUMBER(1),
    is_known_version      NUMBER(1),
    reliability           VARCHAR2(8 CHAR),
    model_version         VARCHAR2(32 CHAR),
    CONSTRAINT pk_predictions PRIMARY KEY (prediction_id),
    CONSTRAINT ck_pred_compat CHECK (is_compatible IN (0, 1)),
    CONSTRAINT ck_pred_conf CHECK (confidence BETWEEN 0 AND 1)
);

CREATE INDEX ix_pred_created ON predictions (created_at);

CREATE INDEX ix_pred_name ON predictions (name_canon, created_at);

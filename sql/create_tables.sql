CREATE TABLE complaints (
    complaint_id    BIGINT PRIMARY KEY,
    date_received   DATE NOT NULL,
    date_sent       DATE,
    product         TEXT,
    sub_product     TEXT,
    issue           TEXT,
    sub_issue       TEXT,
    narrative       TEXT NOT NULL,
    narrative_len   INT,
    company         TEXT,
    state           TEXT,
    zip_code        TEXT,
    tags            TEXT,
    submitted_via   TEXT,
    public_response TEXT,
    company_response TEXT,
    timely_response TEXT,
    got_relief      SMALLINT
);

CREATE TABLE predictions (
    complaint_id       BIGINT PRIMARY KEY REFERENCES complaints(complaint_id),
    predicted_category TEXT,
    confidence         REAL,
    risk_score         REAL
);

CREATE TABLE daily_counts (
    date        DATE,
    product     TEXT,
    actual      INT,
    forecast    REAL,
    upper_bound REAL,
    is_spike    BOOLEAN,
    PRIMARY KEY (date, product)
);

CREATE INDEX idx_complaints_date ON complaints(date_received);
CREATE INDEX idx_complaints_product ON complaints(product);
CREATE INDEX idx_complaints_company ON complaints(company);
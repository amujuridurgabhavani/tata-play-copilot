-- ============================================================================
-- Tata Play Subscriber Retention & Support Copilot — Part A SQL Queries
-- All queries use only successful recharges (status = 'success') unless noted.
-- ============================================================================

-- Q1: Revenue by plan (sum, average, distinct subscribers, ordered by revenue)
-- name: q1_revenue_by_plan
SELECT
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2: Subscribers who never had a successful recharge (LEFT JOIN, key IS NULL)
-- name: q2_never_recharged
SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months,
    s.churned
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Ranking subscribers within each city by total successful recharge
-- RANK, DENSE_RANK, and ROW_NUMBER side by side (tie-break ROW_NUMBER by subscriber_id)
-- name: q3_city_ranking
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        ROUND(SUM(r.amount_inr), 2) AS total_recharge_inr
    FROM recharges r
    INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_recharge_inr,
    RANK() OVER (PARTITION BY city ORDER BY total_recharge_inr DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_recharge_inr DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_recharge_inr DESC, subscriber_id ASC) AS row_num
FROM subscriber_totals
ORDER BY city, row_num;


-- Q4: Running total of successful recharges for subscriber TP00010
-- name: q4_running_total_tp00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    ROUND(
        SUM(amount_inr) OVER (
            PARTITION BY subscriber_id
            ORDER BY recharge_date ASC, recharge_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        2
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;

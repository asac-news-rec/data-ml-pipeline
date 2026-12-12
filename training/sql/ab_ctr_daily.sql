-- [파이프라인 구간: 학습·평가] 모델 버전별 하루 CTR(클릭률). 온라인 A/B 비교용 표다.
-- 노출·클릭·제외 기준은 training/build_training_set.py QUERY와 같다.
--   노출(impression) = clean.served 1행. 클릭 = 같은 impression_id의 article_open action이 있다.
--   빼는 행: 가상 독자(model_version='simulator'), 수집기가 아닌 clean.excluded_readers 독자(부하 시험 등).
--           학습과 달리 @include_simulator 스위치는 없다. 가상 독자 행은 항상 뺀다.
--   segment: 수집기 독자는 'collector', 나머지는 'real'로 나눠 센다. 수집기 독자는 학습에서는 빼지만
--           실제 모델이 점수를 매긴 노출을 받으므로, 실제 독자가 적을 때 A/B 동작을 보는 데 쓴다.
--           수집기 독자 = 아래 둘 중 하나. excluded_readers에 있어도 collector로 센다(README 절차상 수집 전에 등록하므로).
--             (1) actions source='simulator'인 독자(served model_version이 simulator인 행은 위에서 이미 빠진다)
--             (2) excluded_readers의 reason이 '수집기'로 시작하는 독자(action이 아직 없는 등록 독자도 잡는다)
-- {이름}은 training/ab_report.py가 표 경로로 바꾼다. @이름은 쿼리 매개변수다.
--   @first_date, @last_date  집계할 served_date 범위(KST 날짜, served 파티션)
--   @action_last_date        클릭을 볼 마지막 event_date(KST). 기본은 @last_date 다음 날이다.
--                            로깅 서버는 받은 시각 앞 24시간~뒤 5분 안의 event_time만 받는다(frontend logging_service/schema.py
--                            timestamp()). 노출 시각 기준 제한은 없다. 그래서 clicks는 '노출 날짜 다음 날까지 일어난 클릭'이다.
--                            @action_last_date 다음 날이 끝나고 clean_events가 따라잡으면(+ 몇 시간) 그 범위의 clicks는 더 바뀌지 않는다.
-- 결과: date(KST), segment, arm, in_experiment, model_version, impressions, clicks, ctr, readers.
--   model_version NULL = 그 행을 남긴 backend가 model_version을 보내지 않았다(최신순·인기순 화면, backend app/services/feed.py는
--   sort_by=recommended일 때만 추론 서버를 부르고 model_version을 넣는다). A/B 판정에는 model_version이 있는 추천순 노출만 쓴다.
--
-- [A/B arm] clean.served에는 ab_arm 열이 없다(backend app/services/feed.py가 model_version만 저장한다). 그래서 추론 서버
--   serving/ab.py bucket()과 같은 식으로 arm을 다시 계산한다(12/11 결정, 로그 스키마는 그대로).
--     bucket = sha256(salt + ':' + reader_id)의 앞 8바이트를 부호 없는 big-endian 정수로 읽은 값 % 100
--   BigQuery INT64는 부호가 있어 8바이트를 한 번에 못 읽는다. 앞 4바이트(hi)·뒤 4바이트(lo)로 나눠
--     (hi * 2^32 + lo) % 100 = ((hi % 100) * 96 + lo % 100) % 100   (2^32 % 100 = 96)
--   으로 계산한다. 운영 clean.served 12/11~12/12 독자 299명에서 Python bucket()과 모두 같았다(2026-12-12 확인).
--   ab_salt·ab_arms 자리(중괄호)는 training/ab_report.py가 serving/ab.yaml 값으로 채운다. ab_arms는 arm마다 bucket [lo, hi) 범위다.
--   arm은 model_version이 있는 행에만 붙인다. 다시 계산한 arm은 "실험이 켜져 있었다면 받았을 arm"이다.
--   in_experiment = 그 노출을 점수 낸 모델(model_version의 @ 앞 이름)이 arm의 모델(ab.yaml)과 같은가. A/B 판정은 TRUE 행만 쓴다.
--     FALSE가 되는 경우:
--     (1) 추론 서버가 실험을 끈 시간(이미지 교체 전, treatment 모델 없음): 모든 독자가 control 모델을 받아 treatment arm 행이 pctr@N이다.
--         이때 control arm 독자는 실험 중과 같은 control 모델을 받으므로 control 행은 TRUE로 남아도 섞이는 노출이 없다.
--     (2) MODEL_URI 버전 고정 롤백: model_version이 models:/pctr/5처럼 @가 없어 두 arm 모두 FALSE다.
--     (3) 리포트 기간에 지금 ab.yaml과 다른 salt로 돌던 기간이 있다: 그 기간 arm은 실제 arm과 무관하게 다시 섞인다.
--         그 기간은 --ab-config로 그때의 ab.yaml을 주어 따로 돌린다(training/README.md 「A/B arm」).
--   CLI와 Looker Studio가 같은 기준을 쓰도록 이 판정은 SQL에서 한다.

WITH ab_arms AS (
  {ab_arms}
),
reader_buckets AS (
  SELECT reader_id,
         MOD(MOD(CAST(CONCAT('0x', TO_HEX(SUBSTR(digest, 1, 4))) AS INT64), 100) * 96
             + MOD(CAST(CONCAT('0x', TO_HEX(SUBSTR(digest, 5, 4))) AS INT64), 100), 100) AS bucket
  FROM (
    SELECT DISTINCT reader_id, SHA256(CONCAT({ab_salt}, ':', reader_id)) AS digest
    FROM `{clean_served}`
    WHERE served_date BETWEEN @first_date AND @last_date AND reader_id IS NOT NULL
  )
),
reader_arms AS (
  SELECT b.reader_id, a.arm, a.model FROM reader_buckets AS b
  JOIN ab_arms AS a ON b.bucket >= a.lo AND b.bucket < a.hi
),
collector_readers AS (
  -- event_date 하한을 두지 않는다. 수집기 여부는 날짜가 아니라 독자 단위로 정한다.
  -- @first_date로 좁히면 범위 전에 수집기였고 범위 안에서는 action이 없는(노출만 받은) 독자가 'real'로 섞인다.
  -- 읽는 열은 reader_id·source·event_date뿐이다. dry run 바이트는 training/README.md에 적었다.
  SELECT DISTINCT reader_id FROM `{clean_actions}`
  WHERE event_date <= @action_last_date AND source = 'simulator'
    AND reader_id IS NOT NULL
),
excluded AS (
  SELECT reader_id, LOGICAL_OR(STARTS_WITH(reason, '수집기')) AS collector
  FROM `{clean_excluded_readers}`
  WHERE reader_id IS NOT NULL
  GROUP BY reader_id
),
opens AS (
  SELECT DISTINCT impression_id FROM `{clean_actions}`
  WHERE event_date BETWEEN @first_date AND @action_last_date
    AND event_type = 'article_open'
)
SELECT s.served_date AS date,
       IF(c.reader_id IS NOT NULL OR COALESCE(e.collector, FALSE), 'collector', 'real') AS segment,
       IF(s.model_version IS NULL, NULL, ra.arm) AS arm,
       IF(s.model_version IS NULL OR ra.arm IS NULL, NULL,
          COALESCE(REGEXP_EXTRACT(s.model_version, '^([^@]+)@') = ra.model, FALSE)) AS in_experiment,
       s.model_version,
       COUNT(*) AS impressions,
       COUNTIF(o.impression_id IS NOT NULL) AS clicks,
       SAFE_DIVIDE(COUNTIF(o.impression_id IS NOT NULL), COUNT(*)) AS ctr,
       COUNT(DISTINCT s.reader_id) AS readers
FROM `{clean_served}` AS s
LEFT JOIN opens AS o USING (impression_id)
LEFT JOIN collector_readers AS c ON c.reader_id = s.reader_id
LEFT JOIN excluded AS e ON e.reader_id = s.reader_id
LEFT JOIN reader_arms AS ra ON ra.reader_id = s.reader_id
WHERE s.served_date BETWEEN @first_date AND @last_date
  AND COALESCE(s.model_version, '') != 'simulator'
  -- excluded_readers 독자는 수집기일 때만 남긴다(collector segment)
  AND (e.reader_id IS NULL OR c.reader_id IS NOT NULL OR e.collector)
GROUP BY date, segment, arm, in_experiment, model_version
ORDER BY date, segment, arm, in_experiment, model_version

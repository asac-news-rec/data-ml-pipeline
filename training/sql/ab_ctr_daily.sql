-- [파이프라인 구간: 학습·평가] 모델 버전별 하루 CTR(클릭률). 온라인 A/B 비교용 표다.
-- 노출·클릭·제외 기준은 training/build_training_set.py QUERY와 같다.
--   노출(impression) = clean.served 1행. 클릭 = 같은 impression_id의 article_open action이 있다.
--   빼는 행: 가상 독자(model_version='simulator'), clean.excluded_readers 독자.
--           학습과 달리 @include_simulator 스위치는 없다. 가상 독자 행은 항상 뺀다.
--   segment: 수집기 독자(actions source='simulator'인데 served model_version이 simulator가 아닌 독자,
--           학습에서는 빼는 독자)는 'collector', 나머지는 'real'로 나눠 센다.
--           수집기 독자는 실제 모델이 점수를 매긴 노출을 받으므로, 실제 독자가 적을 때 A/B 동작을 보는 데 쓴다.
-- {이름}은 training/ab_report.py가 표 경로로 바꾼다. @이름은 쿼리 매개변수다.
--   @first_date, @last_date  집계할 served_date 범위(KST 날짜, served 파티션)
--   @action_last_date        클릭을 볼 마지막 event_date(KST). 기본은 @last_date 다음 날이다.
--                            로깅 서버는 노출 뒤 24시간 안의 action만 받는다(frontend logging_service/schema.py).
-- 결과: date(KST), segment, model_version, impressions, clicks, ctr, readers.
--   model_version NULL = 그 행을 남긴 backend가 model_version을 보내지 않았다(backend #30 머지 전 등).
--
-- [A/B arm 자리] clean.served에 ab_arm 열이 생기면(로그 담당 쪽 작업, 추론 서버 응답에는 data-ml-pipeline #85로 이미 있다)
--   아래 SELECT와 GROUP BY·ORDER BY에 `s.ab_arm`을 segment 뒤, model_version 앞에 넣는다. 그 전 행은 ab_arm이 NULL이다.

WITH collector_readers AS (
  SELECT DISTINCT reader_id FROM `{clean_actions}`
  WHERE event_date <= @action_last_date AND source = 'simulator'
    AND reader_id IS NOT NULL   -- NULL이 있으면 IN이 NULL을 내서 모든 행이 빠진다
),
opens AS (
  SELECT DISTINCT impression_id FROM `{clean_actions}`
  WHERE event_date BETWEEN @first_date AND @action_last_date
    AND event_type = 'article_open'
)
SELECT s.served_date AS date,
       IF(c.reader_id IS NULL, 'real', 'collector') AS segment,
       s.model_version,
       COUNT(*) AS impressions,
       COUNTIF(o.impression_id IS NOT NULL) AS clicks,
       SAFE_DIVIDE(COUNTIF(o.impression_id IS NOT NULL), COUNT(*)) AS ctr,
       COUNT(DISTINCT s.reader_id) AS readers
FROM `{clean_served}` AS s
LEFT JOIN opens AS o USING (impression_id)
LEFT JOIN collector_readers AS c ON c.reader_id = s.reader_id
WHERE s.served_date BETWEEN @first_date AND @last_date
  AND COALESCE(s.model_version, '') != 'simulator'
  AND COALESCE(s.reader_id, '') NOT IN (SELECT reader_id FROM `{clean_excluded_readers}` WHERE reader_id IS NOT NULL)
GROUP BY date, segment, model_version
ORDER BY date, segment, model_version

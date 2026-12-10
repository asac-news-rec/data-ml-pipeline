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
-- 결과: date(KST), segment, model_version, impressions, clicks, ctr, readers.
--   model_version NULL = 그 행을 남긴 backend가 model_version을 보내지 않았다(backend #30 머지 전 등).
--
-- [A/B arm 자리] clean.served에 ab_arm 열이 생기면(로그 담당 쪽 작업. 추론 서버 응답의 ab_arm은 data-ml-pipeline #85에서 추가 중이고 아직 머지 전이다)
--   아래 SELECT와 GROUP BY·ORDER BY에 `s.ab_arm`을 segment 뒤, model_version 앞에 넣는다. 그 전 행은 ab_arm이 NULL이다.
--   지금 backend main app/recommendation.py는 served 기록에 model_version만 넣고 ab_arm은 넣지 않는다.
--   그래서 실험이 꺼진 기간(ab_arm null)과 control arm 노출은 같은 model_version 행에 섞인다.

WITH collector_readers AS (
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
       s.model_version,
       COUNT(*) AS impressions,
       COUNTIF(o.impression_id IS NOT NULL) AS clicks,
       SAFE_DIVIDE(COUNTIF(o.impression_id IS NOT NULL), COUNT(*)) AS ctr,
       COUNT(DISTINCT s.reader_id) AS readers
FROM `{clean_served}` AS s
LEFT JOIN opens AS o USING (impression_id)
LEFT JOIN collector_readers AS c ON c.reader_id = s.reader_id
LEFT JOIN excluded AS e ON e.reader_id = s.reader_id
WHERE s.served_date BETWEEN @first_date AND @last_date
  AND COALESCE(s.model_version, '') != 'simulator'
  -- excluded_readers 독자는 수집기일 때만 남긴다(collector segment)
  AND (e.reader_id IS NULL OR c.reader_id IS NOT NULL OR e.collector)
GROUP BY date, segment, model_version
ORDER BY date, segment, model_version

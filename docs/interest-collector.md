# 관심사 독자 서버 수집

[현재] 수동 DAG와 Pod 템플릿을 구현했습니다. 클러스터 배포·실행은 아직 하지 않았습니다.
frontend PR #75의 Node+k6 이미지가 필요합니다. 기존 `simulate_readers` DAG와 별개이며 이를 끄거나 학습 정책을 변경하지 않습니다.

## 합성 데이터의 포함·구분 정책

이 DAG는 [임시] 개인화 검증용 합성 데이터 수집입니다. 기존 100명의 행동을 production export → raw → clean → Feast 및 학습 대상으로 포함하는 것이 의도입니다. API 경유 actions의 `source=browser`와 실제 서빙 모델 버전을 사용하므로 `simulate_readers`의 `model_version='simulator'` 필터와 다릅니다. `train_include_simulator=false`도 이 독자들을 제외하지 않습니다. 학습 스키마는 변경하지 않지만 학습 데이터 구성, 공통 모델 및 기사 집계는 영향을 받을 수 있습니다. 실제 사용자만의 지표로 해석하지 않습니다.

배포 전 운영자(세호)가 기존 100명 목록을 전용 PVC `/collection/cohort/readers.json`에 보관합니다. 기존 수집의 최신 `*-state-summary.json`에서 `run_id`, `configured_readers`, `readers[].reader_slot`, `readers[].reader_id`를 추출하고 `purpose=interest_synthetic`, 생성 시각을 붙입니다. null 없는 고유 ID 100명·slot 0~99를 확인한 뒤 원본 상태와 함께 이전합니다. 쿠키·암호화 키는 목록에 넣지 않습니다. 목록 미준비 또는 대조 실패 시 수집을 시작하지 않습니다. 이 절차는 운영자 사전 점검이며 DAG의 자동 검증은 아닙니다.

각 실행의 `/collection/reports/*-state-summary.json`은 누적 동일 독자 목록, `*-audit.jsonl`은 reader_binding 및 event_id/impression_id 추적 근거입니다. 시작 전과 종료 후 cohort와 대조하고 ID 변경 시 중단합니다. 강제 종료로 이번 summary가 없어도 사전 cohort와 이전 summary로 대상을 식별할 수 있습니다. 목록·보고서는 관련 합성 데이터를 분석·학습에 사용하는 동안 보존하고, PVC 제거 전에 접근 제한된 별도 저장소에 백업해야 합니다. 현재 GCS 자동 백업은 없습니다. 원본 ID 목록을 Git·공개 PR에 첨부하지 않습니다.

나중에 분리할 때 ML 담당자에게 이 목록을 제한된 경로로 전달해 `reader_id` JOIN/NOT EXISTS로 raw/clean의 해당 독자 및 학습 입력을 구분합니다. 공유 시 실행 구간과 event_id 목록도 함께 전달합니다. raw/clean 원본을 삭제하지 않으며, 자동 제외 쿼리·플래그는 이번 PR에 추가하지 않습니다. 이미 학습된 모델·집계는 목록만 등록해도 소급 복원되지 않으므로 필요하면 제외 정책 적용 후 피처 재계산·materialize·재학습을 별도로 수행해야 합니다.

## 인프라 리소스

- namespace `airflow`, 전용 Kubernetes ServiceAccount `behavior-collector`. 수집기는 HTTPS API만 호출하므로 GCP·Kubernetes API 권한이 필요하지 않습니다. 이미지 pull 권한은 노드 측에서 확인합니다.
- PVC `behavior-collector-state`: 최소 2Gi, POSIX flock을 지원하는 GKE persistent disk. GCS FUSE는 사용하지 않습니다. RWO 자체는 단일 실행 보장이 아니며 이미지의 flock이 이를 담당합니다.
- Secret `behavior-collector-key`, 키 이름 `state.key`: 기존 32바이트 키의 base64 문자열을 그대로 담습니다. 새로운 키를 만들면 기존 상태를 복호화할 수 없습니다. 값은 Git/Slack에 올리지 않습니다.
- PVC `/collection/inputs/{patterns,mapping}.json`, `/collection/state/*.enc`: PC 수집을 중단하고 원본 파일 바이트와 암호화 상태를 그대로 이전합니다. `writer.lock`은 이전하지 않습니다. 실제로 다른 프로세스가 없는지 먼저 확인해야 합니다.
- UID/GID 1000 쓰기 권한, HTTPS DNS/egress, 비선점 노드 배치 또는 중단 복구 검증, Airflow 실패 알림을 준비합니다. 템플릿은 Spot toleration을 추가하지 않습니다.
- Airflow Variables: `interest_collector_image`는 검증된 `registry/image@sha256:...`, `interest_collector_base_url`은 기존 수집 때 사용한 HTTPS origin. 원본과 URL/100명/LIKE_EVERY=3이 달라지면 fingerprint 불일치로 중단됩니다.

## 실행과 확인

1. 준비 후 DAG를 수동으로 `duration_seconds=3600` 실행합니다. 자동 일정 없음, 최초 일시정지, 동시 run 1개, 재시도 0입니다. 24시간 실행은 검증 후 `86400`으로 수동 요청합니다.
2. SIGTERM/Pod 교체 후 같은 PVC로 재실행하여 기존 reader_id·쿠키·미완료 event_id가 유지되는지 확인합니다. 노드 강제 삭제로 볼륨 fencing을 우회하지 않습니다. 종료되지 않은 이전 Pod를 남겨 놓고 강제 재실행하지 않습니다.
3. `reports/collection-<UTC>-<UUID>-{audit.jsonl,summary.json,state-summary.json,verification.json}`을 확인합니다. 보고서는 PVC에 남고 Pod 로그는 Airflow 기존 remote logging 설정을 따릅니다. **보고서의 GCS 자동 업로드는 구현하지 않았습니다.** 필요하면 별도 권한·보존 기간을 정한 업로드 작업을 추가합니다.
4. 자동 검증은 동일 독자 재접속/추천 API/이벤트 ACK 확인입니다. `needs_review` 또는 검증 오류면 task가 실패합니다. 성공도 개인화 품질·피처 반영을 입증하지는 않습니다. ML 담당자에게 event_id 목록과 실행 구간을 전달해 raw→clean→profile/materialize를 확인합니다.
5. 1시간 수집과 재시작 검증 후 24시간 실행합니다. 기존 독자 수는 늘리지 않으며 방문 간격 25~35분, KST 야간 3배 간격입니다. 실행 간 밀린 방문을 몰아서 보내지 않습니다.

중단은 Airflow task 종료로 Pod에 SIGTERM을 보냅니다. 강제 종료에서도 암호화 체크포인트는 PVC에 남습니다. `collector.flock` 파일은 삭제하지 않습니다. 내용과 무관하게 커널이 inode에 잠금을 유지합니다. 모든 실행·복구는 컨테이너 ENTRYPOINT를 사용해야 합니다.

## 배포 전 검증

### 재시작·남은 Pod 처리

`reattach_on_restart=True`는 KPO가 다시 실행될 때 동일 task instance의 라벨(dag_id/task_id/run_id 등)에 맞는 미완료 Pod를 찾아 재사용하는 옵션입니다. worker 프로세스가 사라져 heartbeat timeout으로 task가 실패하고 `retries=0`이면 자동 재실행·재연결은 없습니다. 정상 종료 경로에서 Pod 삭제를 시도하지만 worker 강제 종료·API 장애라면 Pod가 남을 수 있습니다. scheduler 재시작만으로 항상 task/Pod가 종료되는 것도 아닙니다.

새 수동 DAG run은 다른 run_id이므로 이전 run의 Pod에 자동 연결되지 않습니다. `max_active_runs=1`은 Airflow의 활성 run 수만 제한하고, 실패 run에서 남은 Pod까지 막지 않습니다. RWO는 노드 단위 마운트 제약이며 같은 노드의 두 Pod를 막지 않습니다. 두 프로세스가 같은 디스크에 접근하면 이미지의 flock이 실제 단일 writer를 보장하며 경쟁자는 코드 75로 실패합니다.

다른 노드로 배치되면 디스크 multi-attach/재부착 대기로 Pending에 머물 수 있습니다. 스케줄 전 대기는 `schedule_timeout_seconds=600`, 스케줄된 뒤 컨테이너 시작 대기는 `startup_timeout_seconds=600`으로 별도 제한합니다. 시작 실패 시 KPO는 예외로 task를 실패시키고 새 Pod 삭제를 시도하며 자동 재시도하지 않습니다. 이것이 기존 Pod를 종료하거나 볼륨을 강제 분리한다는 의미는 아닙니다.

운영자는 실패 시 기존 run의 Pod·노드 상태와 프로세스 종료를 확인하고 남은 Pod를 정상 종료한 뒤 볼륨 재부착을 확인합니다. `collector.flock` 삭제나 강제 detach로 우회하지 않습니다. 그 후 같은 PVC·키·입력으로 새 run을 시작하고 cohort 및 pending event를 대조합니다. 실제 GKE worker 장애·재부착 실험은 아직 미실행입니다.

### 시간 제한과 결과 해석

24시간 설정에서 k6의 86400초는 수집 시나리오 길이이며 Node의 후속 검증까지 제한하지 않습니다. 정상적으로는 수집 종료 → summary 작성 → API 검증 순서입니다. Pod 제한 93000초(25시간 50분)는 Pod startTime, task 제한 93600초(26시간)는 task 실행 시작을 기준으로 하므로 서로 기산점이 다릅니다. Pod가 빨리 시작하면 Pod 제한이 앞서지만 시작 지연·재연결에 따라 task 제한이 먼저 도달할 수 있어 숫자만으로 순서를 보장하지 않습니다.

Pod deadline 초과는 Failed/DeadlineExceeded 종료이며 정상적인 kubelet 종료 경로에서는 SIGTERM과 Pod에 설정한 60초 유예 후 잔여 프로세스에 SIGKILL을 적용합니다. task timeout은 AirflowTaskTimeout으로 task 실패와 KPO 종료/Pod 삭제를 시도합니다. 강제 삭제·노드 장애는 60초 graceful cleanup을 보장하지 않습니다. 어느 쪽도 성공으로 간주하지 않으며 retries=0이므로 자동 재시도하지 않습니다.

마지막으로 fsync된 암호화 체크포인트와 기존 보고서는 PVC에 남습니다. ACK를 받기 직전에 끊기면 같은 pending event_id로 재확인합니다. 종료 위치에 따라 이번 state-summary가 없거나 실패 exit_code일 수 있고, verification.json도 없거나 작성 도중의 부분 결과일 수 있습니다. 보고서 파일의 존재만으로 성공 판단하지 않습니다. task 성공·정상 수집 종료·verification 최종 status·ID 목록/미확인 이벤트를 함께 확인하며, deadline이나 강제 종료 실행은 수동 대조 대상으로 남깁니다.

종료 동작 참고: [Kubernetes Pod 종료 절차](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/). KPO 동작은 로컬 Airflow 3.2.2 이미지의 provider 코드로 확인했으며 배포 이미지의 provider 버전과 실제 GKE 동작은 배포 전에 재확인합니다.

로컬에서 DAG import와 Pod 객체 설정을 검사하고, 실제 클러스터에서는 PVC/Secret 권한·노드 종료·볼륨 재부착·실패 알림을 추가 검증합니다. 이 문서와 YAML은 리소스가 생성되었다는 증거가 아닙니다.

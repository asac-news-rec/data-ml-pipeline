# 관심사 독자 서버 수집

[현재] 수동 DAG와 Pod 템플릿을 구현했습니다. 클러스터 배포·실행은 아직 하지 않았습니다.
frontend PR #75의 Node+k6 이미지가 필요합니다. 기존 `simulate_readers` DAG와 별개이며 이를 끄거나 학습 정책을 변경하지 않습니다.

## 인프라 준비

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

로컬에서 DAG import와 Pod 객체 설정을 검사하고, 실제 클러스터에서는 PVC/Secret 권한·노드 종료·볼륨 재부착·실패 알림을 추가 검증합니다. 이 문서와 YAML은 리소스가 생성되었다는 증거가 아닙니다.

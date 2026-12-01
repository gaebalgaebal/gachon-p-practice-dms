# 공개 저장소와 배포 구성

Git 저장소에는 소스·테스트·익명 집계·개발 및 검증 문서·사용자/관리자 안내·빌드 스크립트·제한사항을 둔다. 설치본, 원본 영상·데이터셋, 개인정보 포함 보고서와 팀 시험 결과는 Git에 넣지 않는다.

GitHub Release에는 다음 파일을 게시한다.

```text
GachonDMS-Setup-0.5.0.exe
SHA256SUMS.txt
TEST_GUIDE_PUBLIC.txt
THIRD_PARTY_NOTICES.txt
GachonDMS-v0.5.0-Windows.zip
```

공개 ZIP은 앞의 네 파일을 담는다. SHA256SUMS.txt는 설치본의 해시와 상대 파일명 한 줄로 구성한다. 자체 해시나 ZIP 해시를 내부 manifest에 넣어 순환 참조하지 않는다.

팀 내부 RESULT_FORM.txt는 공개 배포에서 제외한다. 내부 결과 공유 시 이름 대신 익명 시험 ID를 사용하고 PC 이름·계정명·얼굴 영상은 수집하지 않는다. 과거 공개 Git 이력은 현재 트리 정리와 별개이며 이 작업에서는 이력을 재작성하지 않는다.

세부 시험 결과와 재측정 항목은 [최종 검증 기록](FINAL_VALIDATION.md), 빌드는 [배포 빌드](RELEASE_BUILD.md)를 따른다.

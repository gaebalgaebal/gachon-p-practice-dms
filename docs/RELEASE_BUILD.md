# Windows 오프라인 배포 빌드

## 빌드 환경

Windows x64, Python 3.10~3.12 x64, Inno Setup과 얼굴·눈·3D gaze 모델 4개 파일이 필요하다. 모델은 `configs/model_manifest.json`의 해시와 일치해야 한다.

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e '.[vision,eye,desktop,build]'
./build_release.ps1 -InnoCompiler '<Inno Setup 설치 폴더>/ISCC.exe'
```

별도 빌드용 Python이 있으면 `-Python '<가상환경>/Scripts/python.exe'`를 지정한다. 전체 unittest, PyInstaller, 배포 파일 감사, Inno Setup, manifest 생성 순으로 실행한다. `-SkipInstaller`는 앱 폴더까지만 만든다.

설치본은 `release/GachonDMS-Setup-0.5.0.exe`에 생성된다. 공개 ZIP은 다음 명령으로 만든다.

```powershell
./.venv/Scripts/python.exe scripts/prepare_public_release.py release/GachonDMS-Setup-0.5.0.exe --output public-release
```

공개 패키지에는 설치본·상대 파일명 SHA-256·공개 시험 안내·제3자 고지만 포함한다. `RESULT_FORM.txt`, 로컬 절대경로, 세션 원시 로그는 넣지 않는다. 내부 ZIP을 수정해 덮어쓰지 않고 별도 공개 ZIP을 생성한다.

프로그램 메타데이터를 바꿔 재빌드하면 설치본 해시도 달라진다. 기존 시험본 해시를 재사용하지 않는다. 빌드 성공은 최종 카메라 동작·오프라인 설치·장시간 안정성 확인을 대체하지 않는다.

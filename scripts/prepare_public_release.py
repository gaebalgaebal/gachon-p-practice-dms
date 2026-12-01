"""Create a public installer bundle using an explicit four-file allowlist."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dms import __version__


GUIDE = """GachonDMS Windows 공개 시험 안내

1. 설치본의 SHA-256을 SHA256SUMS.txt와 비교합니다.
   PowerShell: Get-FileHash ./GachonDMS-Setup-{version}.exe -Algorithm SHA256
2. 해시가 일치하면 일반 사용자 권한으로 설치합니다.
3. 웹캠을 선택하고 정면을 바라보며 보정을 완료합니다.
4. 정면 주시, 눈 감김, 하품, 고개 좌우·아래 움직임을 시험합니다.
5. 카메라 선택·재연결과 세션 결과 CSV·JSON 내보내기를 확인합니다.
6. 눈동자만 움직이는 시선 시험, 고개 위쪽의 경고음은 추가 검증 대상입니다.
7. 30분 이상 실행하며 중단·FPS 저하·메모리 사용량을 확인합니다.

기본 설정에서는 얼굴 영상과 카메라 프레임을 저장하지 않습니다.
휴대폰 감지는 시험 기능이며 운영 경고·안전 판정에 포함하지 않습니다.
본 프로그램은 연구·교육용 PoC이며 차량 안전장치를 대체하지 않습니다.

결과 공유 시 익명 시험 ID를 사용하십시오. 이름·학번·이메일·PC 이름·
사용자 계정명·로컬 경로·얼굴 영상은 공개 이슈에 첨부하지 마십시오.
세션 원시 로그와 진단 리포트는 개인정보 확인 후 제한된 경로로 공유합니다.
"""


def create(installer: Path, output: Path) -> dict:
    installer = installer.resolve()
    expected = f"GachonDMS-Setup-{__version__}.exe"
    if not installer.is_file() or installer.name != expected:
        raise ValueError(f"Expected installer filename: {expected}")
    with installer.open("rb") as handle:
        if handle.read(2) != b"MZ":
            raise ValueError("Installer is not a Windows executable")
    names = [expected, "SHA256SUMS.txt", "TEST_GUIDE_PUBLIC.txt", "THIRD_PARTY_NOTICES.txt"]
    archive_name = f"GachonDMS-v{__version__}-Windows.zip"
    output = output.resolve()
    if output.exists() and any(p.name not in names + [archive_name] for p in output.iterdir()):
        raise ValueError("Output contains files outside the public allowlist")
    if installer.parent == output:
        raise ValueError("Use a separate output directory to preserve the input installer")
    output.mkdir(parents=True, exist_ok=True)
    value = sha256()
    with installer.open("rb") as src, (output / expected).open("wb") as dst:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            value.update(chunk)
            dst.write(chunk)
    checksum = value.hexdigest()
    (output / "SHA256SUMS.txt").write_text(f"{checksum}  {expected}\n", encoding="utf-8", newline="\n")
    (output / "TEST_GUIDE_PUBLIC.txt").write_text(GUIDE.format(version=__version__), encoding="utf-8")
    (output / "THIRD_PARTY_NOTICES.txt").write_bytes((ROOT / "docs/THIRD_PARTY_NOTICES.md").read_bytes())
    archive = output / archive_name
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        for name in names:
            info = ZipInfo(name, date_time=(2026, 12, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            with (output / name).open("rb") as src, handle.open(info, "w") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(chunk)
    return {"version": __version__, "installer_sha256": checksum, "archive": archive.name,
            "files": names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installer", type=Path)
    parser.add_argument("--output", type=Path, default=Path("public-release"))
    args = parser.parse_args()
    try:
        result = create(args.installer, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Public bundle: {result['archive']}")
    print(f"SHA-256: {result['installer_sha256']}")


if __name__ == "__main__":
    main()

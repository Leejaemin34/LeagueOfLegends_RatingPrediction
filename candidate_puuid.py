import csv, time, os, urllib.parse, requests
from collections import deque
import os
print("▶ Working dir:", os.getcwd())

############################
#  설정
############################
API_KEY = "RGAPI-9d28a749-9e44-4f66-b51c-02b79ea6fb35"   # ← 본인 키
CANDIDATES_CSV = "selenium\weekly_tracking\candidates_streamer.csv"                        # 파일 경로
BACKUP_CSV     = "candidates_backup.csv"                 # 덮어쓰기 전 백업

ACCOUNT_API_URL = ("https://asia.api.riotgames.com/riot/account/v1/"
                   "accounts/by-riot-id/{encoded_name}/{tag}?api_key={api_key}")

############################
#  공통 – 간단한 rate-limit 제어
############################
_req_hist = deque()               # 각 요청의 time.time() 저장

def _wait_if_needed():
    now = time.time()
    # 120초 넘어간 히스토리 삭제
    while _req_hist and now - _req_hist[0] > 120:
        _req_hist.popleft()

    # Riot 정책: 2 분 100 회, 1 초 20 회
    if len(_req_hist) >= 100:
        time.sleep(120 - (now - _req_hist[0]) + 0.1)     # 여유 0.1 초
    elif sum(now - t < 1 for t in _req_hist) >= 20:
        time.sleep(1 - (now - _req_hist[-20]) + 0.05)

def _rl_get(url: str) -> requests.Response:
    _wait_if_needed()
    resp = requests.get(url, timeout=10)
    _req_hist.append(time.time())
    return resp

def get_puuid(riot_id: str) -> str | None:
    """'gamename#tag' → puuid (실패 시 None)"""
    try:
        name, tag = riot_id.split("#")
    except ValueError:
        print(f"[형식 오류] {riot_id} 은(는) '게임이름#태그' 형식이 아닙니다.")
        return None

    url = ACCOUNT_API_URL.format(
        encoded_name=urllib.parse.quote(name),
        tag=tag,
        api_key=API_KEY
    )
    r = _rl_get(url)
    if r.status_code == 200:
        return r.json().get("puuid")
    elif r.status_code == 404:
        print(f"[존재하지 않는 계정] {riot_id}")
    else:
        print(f"[API 오류] {riot_id} → {r.status_code}")
    return None

############################
#  CSV 갱신 로직
############################
def update_csv_with_puuid(csv_path: str):

    updated_rows: list[list[str]] = []
    updated = 0

    # 헤더 유무 판단
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = list(csv.reader(f))
    if reader and ("#" in reader[0][0] and len(reader[0]) == 1):
        header = None         # 헤더 없는 순수 데이터
        rows   = reader
    else:
        header = reader[0]
        rows   = reader[1:]

    for row in rows:
        # 최소 riot_id는 있어야 함
        if not row:
            continue
        riot_id = row[0].strip()

        # 두 번째 칼럼(puuid) 존재 여부 확인
        if len(row) >= 2 and row[1].strip():
            updated_rows.append(row)   # 이미 puuid 있음
            continue

        puuid = get_puuid(riot_id)
        if puuid:
            if len(row) >= 2:
                row[1] = puuid
            else:
                row.append(puuid)
            updated += 1
        updated_rows.append(row)

    # 새 CSV 저장
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        writer.writerows(updated_rows)

    print(f"\n⟫ puuid 새로 채운 행: {updated}개")
    print(f"⟫ 완료! 수정된 파일: {csv_path}")

############################
if __name__ == "__main__":
    update_csv_with_puuid(CANDIDATES_CSV)

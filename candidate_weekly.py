import requests
import csv
import time as tm
import os
import json
import urllib.parse
from collections import deque
from datetime import date, datetime, time, timedelta, timezone

# Riot API 키 (본인의 API 키로 변경)
API_KEY = "RGAPI-9d28a749-9e44-4f66-b51c-02b79ea6fb35"

# API 엔드포인트 템플릿
ACCOUNT_API_URL = (
    "https://asia.api.riotgames.com/riot/account/v1/accounts/by-riot-id/"
    "{encoded_name}/{tag}?api_key={api_key}"
)
SUMMONER_BY_PUUID_URL = (
    "https://kr.api.riotgames.com/lol/summoner/v4/summoners/by-puuid/"
    "{puuid}?api_key={api_key}"
)
LEAGUE_API_URL = (
    "https://kr.api.riotgames.com/lol/league/v4/entries/by-puuid/"
    "{puuid}?api_key={api_key}"
)
MATCH_IDS_API_URL = (
    "https://asia.api.riotgames.com"
    "/lol/match/v5/matches/by-puuid/{puuid}/ids"
    "?start=0&count=100&api_key={api_key}"
)
MATCH_DETAIL_API_URL = (
    "https://asia.api.riotgames.com/lol/match/v5/matches/"
    "{matchId}?api_key={api_key}"
)

# 요청 이력 저장 (rate limit 관리)
request_history = deque()

def wait_if_necessary():
    current_time = tm.time()
    # 2분(120초) 이전 요청은 제거
    while request_history and current_time - request_history[0] > 120:
        request_history.popleft()
    # 2분 내 100건 이상이면 대기
    if len(request_history) >= 100:
        sleep_time = 120 - (current_time - request_history[0])
        print(f"[Rate Limit] 2분 제한 도달: {sleep_time:.2f}초 대기합니다.")
        tm.sleep(sleep_time)
        current_time = tm.time()
        while request_history and current_time - request_history[0] > 120:
            request_history.popleft()
    # 1초 내 20건 이상이면 대기
    one_sec_requests = [ts for ts in request_history if current_time - ts < 1]
    if len(one_sec_requests) >= 20:
        sleep_time = 1 - (current_time - one_sec_requests[0])
        print(f"[Rate Limit] 1초 제한 도달: {sleep_time:.2f}초 대기합니다.")
        tm.sleep(sleep_time)


def rate_limited_get(url):
    wait_if_necessary()
    resp = requests.get(url)
    request_history.append(tm.time())
    return resp


def get_summoner_info_by_puuid(puuid):
    url = SUMMONER_BY_PUUID_URL.format(puuid=puuid, api_key=API_KEY)
    print(f"[DEBUG] >> get_summoner_info_by_puuid 호출")
    r = rate_limited_get(url)
    if r.status_code != 200:
        print(f"[ERROR] 소환사 조회 실패: status={r.status_code}")
        return None
    return r.json()


def get_league_info(puuid):
    url = LEAGUE_API_URL.format(puuid=puuid, api_key=API_KEY)
    print(f"[DEBUG] >> get_league_info 호출 (puuid={puuid})")
    r = rate_limited_get(url)
    if r.status_code != 200:
        print(f"[ERROR] 리그 정보 조회 실패: status={r.status_code}")
        return []
    return r.json()


# ------------------------------------------------------------------
# 1) 지난주 월~일 구간 계산 -----------------------------------------
# ------------------------------------------------------------------
KST = timezone(timedelta(hours=9))

def last_week_window():
    """
    지난주 월요일 00:00 ~ 일요일 23:59:59 (KST), 그리고 ISO 주차 문자열 반환
    """
    today = datetime.now(KST).date()                  # 실행일, 예: 2025-07-08 (화)
    this_mon = today - timedelta(days=today.weekday())# 이번 주 월요일: 2025-07-07
    last_mon = this_mon - timedelta(days=7)           # 지난주 월요일: 2025-06-30
    start_dt = datetime.combine(last_mon, datetime.min.time(), KST)
    end_dt   = start_dt + timedelta(days=6, hours=23, minutes=59, seconds=59)
    iso_year, iso_week, _ = last_mon.isocalendar()    # (2025, 27, 1)
    week_str = f"{iso_year}_W{iso_week:02d}"
    return int(start_dt.timestamp()), int(end_dt.timestamp()), week_str

def get_match_ids(puuid):
    url = MATCH_IDS_API_URL.format(puuid=puuid, api_key=API_KEY)
    r = rate_limited_get(url)
    if r.status_code == 200:
        return r.json()
    else:
        print(f"[Error] match IDs 요청 실패: {r.status_code}")
        return []



def get_match_detail(match_id):
    url = MATCH_DETAIL_API_URL.format(matchId=match_id, api_key=API_KEY)
    r = rate_limited_get(url)
    return r.json() if r.status_code == 200 else None

# JSON 저장 함수 (주차/유저별 폴더 생성)

def save_json_to_folder(data, base_folder, week_str, user_folder, filename):
    folder = os.path.join(base_folder, week_str, user_folder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    if os.path.exists(path):
        print(f"[Skip] 존재함: {path}")
        return
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"Saved: {path}")

# 메인 로직
def main():
    import os, csv, json
    from datetime import datetime

    # 0) 환경 설정
    script_dir      = os.path.dirname(os.path.realpath(__file__))
    base_folder     = os.path.join(script_dir, "match_data")
    candidate_files = [
        os.path.join(script_dir, fn)
        for fn in [
            # "candidates_GOLD.csv",
            # "candidates_SILVER.csv",
            # "candidates_BRONZE.csv",
            # "candidates_IRON.csv",
            "candidates_streamer.csv"
        ]
    ]

    # 1) 지난주 구간 계산
    start_ts, end_ts, week_str = last_week_window()
    print(f"▶ 스냅숏 대상 주차: {week_str}  "
          f"({datetime.fromtimestamp(start_ts, KST):%m/%d}~"
          f"{datetime.fromtimestamp(end_ts,   KST):%m/%d})")

    # 2) 주차 폴더 및 그룹 폴더들 미리 생성
    week_folder = os.path.join(base_folder, week_str)
    os.makedirs(week_folder, exist_ok=True)
    groups = [os.path.splitext(os.path.basename(f))[0] for f in candidate_files]
    for grp in groups:
        os.makedirs(os.path.join(week_folder, grp), exist_ok=True)

    # 3) CSV 파일 하나씩 순회
    for candidates_file in candidate_files:
        csv_group = os.path.splitext(os.path.basename(candidates_file))[0]
        print(f"\n==> 처리 시작: {csv_group}.csv")

        # 3-1) CSV 읽기 & 헤더 준비
        with open(candidates_file, encoding='utf-8-sig') as f:
            reader = csv.DictReader(f, skipinitialspace=True)
            print(f"[DEBUG] {os.path.basename(candidates_file)} 헤더:", reader.fieldnames)
            reader.fieldnames = [h.lstrip('\ufeff').strip() for h in reader.fieldnames]
            fieldnames = reader.fieldnames.copy()
            if week_str not in fieldnames:
                fieldnames.append(week_str)

            rows = []
            for raw in reader:
                row = {k.lstrip('\ufeff').strip(): (v.strip() if isinstance(v, str) else "") for k, v in raw.items()}
                name = row.get("유저 명", "")
                puid = row.get("PUUID", "")
                if not name or not puid:
                    continue
                row[week_str] = ""
                rows.append(row)

        # 3-2) 유저별 티어 조회 + 매치 수집
        puuid_to_tier = {}
        for r in rows:
            user_name = r["유저 명"]
            puuid     = r["PUUID"]
            print(f"-- {user_name} ({puuid}) 처리 중 --")

            # ─── PUUID 기반 바로 티어 조회 ───
            league = get_league_info(puuid)
            entry = next((e for e in league if e.get("queueType")=="RANKED_SOLO_5x5"), None)
            if not entry:
                print("   [Skip] 솔로 랭크 기록 없음")
                continue

            tier = entry.get("tier")
            division = entry.get("rank")
            tier_div = f"{tier}{division}"
            puuid_to_tier[puuid] = tier_div
            print(f"   Tier = {tier_div}")

            # ─── 매치 ID → 상세 → 주간 필터 → 저장 ───
            for match_id in get_match_ids(puuid):
                detail = get_match_detail(match_id)
                if not detail:
                    continue
                ts = detail.get("info", {}).get("gameStartTimestamp")
                if ts is None or ts < start_ts*1000 or ts > end_ts*1000:
                    continue

                save_dir = os.path.join(week_folder, csv_group, user_name)
                os.makedirs(save_dir, exist_ok=True)
                fp = os.path.join(save_dir, f"{match_id}.json")
                if not os.path.exists(fp):
                    with open(fp, "w", encoding="utf-8-sig") as fw:
                        json.dump(detail, fw, ensure_ascii=False, indent=2)
                    print(f"   Saved: {fp}")

        # 3-3) CSV에 주차 컬럼 채우고 덮어쓰기
        for r in rows:
            p = r["PUUID"]
            if p in puuid_to_tier:
                r[week_str] = puuid_to_tier[p]

        with open(candidates_file, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"▶ {os.path.basename(candidates_file)} 업데이트 완료")

    print("\n모든 CSV 파일 처리가 완료되었습니다.")

if __name__ == "__main__":
    main()
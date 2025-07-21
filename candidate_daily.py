import os
import csv
import json
import time
import tempfile
import requests
from collections import deque
from datetime import datetime, timedelta, timezone

# ───────────────────────────────────────────────────────────────────────────────
# 설정
# ───────────────────────────────────────────────────────────────────────────────
API_KEY     = "RGAPI-fec35739-8e4e-4367-81f4-0e75b3517b48"
KST         = timezone(timedelta(hours=9))
STATE_FILE  = "selenium\daily_tracking\last_run.json"
MATCH_DATA_DIR = "match_data"

# Riot API 엔드포인트
MATCH_IDS_URL    = "https://asia.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids?start=0&count=40&api_key={api_key}"
MATCH_DETAIL_URL = "https://asia.api.riotgames.com/lol/match/v5/matches/{matchId}?api_key={api_key}"
LEAGUE_API_URL   = "https://kr.api.riotgames.com/lol/league/v4/entries/by-puuid/{puuid}?api_key={api_key}"

# 티어·디비전 → 순번 계산
TIER_ORDER     = ["IRON","BRONZE","SILVER","GOLD","PLATINUM","EMERALD","DIAMOND"]
DIVISION_ORDER = {"IV":0,"III":1,"II":2,"I":3}

# ───────────────────────────────────────────────────────────────────────────────
# 유틸리티: Rate Limit 제어 (120초에 100회)
# ───────────────────────────────────────────────────────────────────────────────
request_history = deque()

def wait_if_necessary():
    current_time = time.time()
    # 2분(120초) 이전 요청은 제거
    while request_history and current_time - request_history[0] > 120:
        request_history.popleft()
    # 2분 내 100건 이상이면 대기
    if len(request_history) >= 100:
        sleep_time = 120 - (current_time - request_history[0])
        print(f"[Rate Limit] 2분 제한 도달: {sleep_time:.2f}초 대기합니다.")
        time.sleep(sleep_time)
        current_time = time.time()
        while request_history and current_time - request_history[0] > 120:
            request_history.popleft()
    # 1초 내 20건 이상이면 대기
    one_sec_requests = [ts for ts in request_history if current_time - ts < 1]
    if len(one_sec_requests) >= 20:
        sleep_time = 1 - (current_time - one_sec_requests[0])
        print(f"[Rate Limit] 1초 제한 도달: {sleep_time:.2f}초 대기합니다.")
        time.sleep(sleep_time)

def rate_limited_get(url):
    wait_if_necessary()
    response = requests.get(url)
    request_history.append(time.time())
    return response

# ───────────────────────────────────────────────────────────────────────────────
# Riot API 호출 래퍼
# ───────────────────────────────────────────────────────────────────────────────
def get_match_ids(puuid):
    url = MATCH_IDS_URL.format(puuid=puuid, api_key=API_KEY)
    return rate_limited_get(url).json()

def get_match_detail(match_id):
    url = MATCH_DETAIL_URL.format(matchId=match_id, api_key=API_KEY)
    return rate_limited_get(url).json()

def get_league_info(puuid):
    url = LEAGUE_API_URL.format(puuid=puuid, api_key=API_KEY)
    return rate_limited_get(url).json()

# ───────────────────────────────────────────────────────────────────────────────
# 티어+디비전을 점수로 환산
# ───────────────────────────────────────────────────────────────────────────────
def tier_div_to_score(tier, division, lp):
    """
    예: Bronze III, 50LP → 
    Iron(0)*4 + III(1) = 1 promotions → 100 
    + LP(50) = 150
    """
    tier_index = TIER_ORDER.index(tier)
    div_offset = DIVISION_ORDER.get(division, 0)
    promotions = tier_index * 4 + div_offset
    return promotions * 100 + lp

# ───────────────────────────────────────────────────────────────────────────────
# 슬라이딩 윈도우: 마지막 실행 시각 로드/저장
# ───────────────────────────────────────────────────────────────────────────────
def load_last_run():
    """
    last_run.json에서 last_run 타임스탬프를 읽어오며,
    파일이 없거나 비어있거나 깨졌으면
    (now - 24h) 로 초기화하여 파일에 기록한 뒤 반환합니다.
    """
    default_ts = int(time.time()) - 24 * 3600
    # 파일이 없거나 용량이 0이면 초기값 저장
    if not os.path.exists(STATE_FILE) or os.path.getsize(STATE_FILE) == 0:
        with open(STATE_FILE, "w") as f:
            json.dump({"last_run": default_ts}, f)
        return default_ts

    # 파일이 있는데, JSON decode 에러나 키 에러 시 복구
    try:
        with open(STATE_FILE, "r") as f:
            data = json.load(f)
        return int(data.get("last_run", default_ts))
    except (json.JSONDecodeError, ValueError, KeyError):
        # 깨진 파일이면 덮어쓰기
        with open(STATE_FILE, "w") as f:
            json.dump({"last_run": default_ts}, f)
        return default_ts

def save_last_run(ts):
    with open(STATE_FILE, "w") as f:
        json.dump({"last_run": ts}, f)

# match_processing.py

import os
import json

def save_solo_rank_matches(
    puuid: str,
    user_name: str,
    csv_group: str,
    last_run: int,
    now_ts: int,
    match_root: str,
    get_match_ids,
    get_match_detail
):
    """
    PUUID로 매치 ID를 조회한 뒤,
    - queueId == 420 (솔로 랭크)만
    - last_run ~ now_ts 기간 내 경기는
    match_root/csv_group/user_name/{matchId}.json
    형태로 저장합니다.
    """
    ids = get_match_ids(puuid)
    print(f"      - 매치 ID 조회: {len(ids)}개")
    for mid in ids:
        print(f"         · 상세 조회: {mid}")
        detail = get_match_detail(mid)
        info   = detail.get("info", {})

        # 1) 솔로 랭크 필터
        if info.get("queueId") != 420:
            print("           - 솔로랭크 아님, 스킵")
            continue

        # 2) 슬라이딩 윈도우 필터
        ts_ms = info.get("gameStartTimestamp")
        if ts_ms is None or ts_ms < last_run * 1000 or ts_ms > now_ts * 1000:
            print("           - 기간 외 매치, 스킵")
            break

        # 3) 저장
        save_dir = os.path.join(match_root, csv_group, user_name)
        os.makedirs(save_dir, exist_ok=True)
        fp = os.path.join(save_dir, f"{mid}.json")
        if not os.path.exists(fp):
            with open(fp, "w", encoding="utf-8-sig") as fw:
                json.dump(detail, fw, ensure_ascii=False, indent=2)
            print(f"           - 저장 완료: {fp}")
        else:
            print("           - 이미 존재, 스킵")


# ───────────────────────────────────────────────────────────────────────────────
# CSV 끝 컬럼 안전하게 추가하기 (스트리밍 + 임시파일 방식을 이용한 atomic replace)
# ───────────────────────────────────────────────────────────────────────────────
def append_column_to_csv(path, new_col_name, puuid_to_score):
    dir_, fname = os.path.split(path)
    fd, tmp = tempfile.mkstemp(prefix=fname, dir=dir_)
    os.close(fd)
    try:
        with open(path, 'r', encoding='utf-8-sig', newline='') as rf, \
             open(tmp, 'w', encoding='utf-8-sig', newline='') as wf:

            reader = csv.reader(rf)
            writer = csv.writer(wf)

            # 헤더 정리 & 컬럼 추가
            header = next(reader)
            header = [h.lstrip('\ufeff').strip() for h in header]
            if new_col_name not in header:
                header.append(new_col_name)
            writer.writerow(header)

            # PUUID 컬럼 인덱스
            try:
                puid_idx = header.index("PUUID")
            except ValueError:
                raise RuntimeError("CSV 헤더에 'PUUID' 컬럼이 없습니다.")

            # 각 행에 score 추가
            for row in reader:
                if len(row) < len(header) - 1:
                    row += [''] * (len(header) - 1 - len(row))
                puid = row[puid_idx]
                score = puuid_to_score.get(puid, "")
                row.append(str(score))
                writer.writerow(row)

        os.replace(tmp, path)

    except Exception:
        os.remove(tmp)
        raise

# ───────────────────────────────────────────────────────────────────────────────
# 메인: 슬라이딩 윈도우 + daily batch + CSV append mode
# ───────────────────────────────────────────────────────────────────────────────
def main():
    script_dir = os.path.dirname(os.path.realpath(__file__))

    # 대상 CSV
    candidate_files = [
        "candidates_GOLD.csv",
        "candidates_SILVER.csv",
        "candidates_BRONZE.csv",
        "candidates_IRON.csv",
        "candidates_streamer.csv"
    ]
    candidate_files = [os.path.join(script_dir, fn) for fn in candidate_files]

    # 윈도우
    last_run = load_last_run()
    now_ts   = int(time.time())
    print(f"▶ 수집 윈도우: {datetime.fromtimestamp(last_run, KST)} ~ {datetime.fromtimestamp(now_ts, KST)}")

    # snapshot 폴더 이름 (날짜+시간, : 피하기 위해 HHMM)
    snap_name = datetime.fromtimestamp(now_ts, KST).strftime("%Y-%m-%d_%H%M")
    match_root = os.path.join(script_dir, MATCH_DATA_DIR, snap_name)
    os.makedirs(match_root, exist_ok=True)

    # 각 CSV 처리
    for csv_path in candidate_files:
        csv_group = os.path.splitext(os.path.basename(csv_path))[0]
        print(f"\n==> 처리: {csv_group}.csv")
        # 1) CSV에서 (name, puuid) 리스트
        users = []
        with open(csv_path, encoding='utf-8-sig') as f:
            rdr = csv.DictReader(f, skipinitialspace=True)
            rdr.fieldnames = [h.lstrip('\ufeff').strip() for h in rdr.fieldnames]
            for raw in rdr:
                row = {k.lstrip('\ufeff').strip(): (v.strip() if isinstance(v, str) else "") for k,v in raw.items()}
                name = row.get("유저 명","")
                puid = row.get("PUUID","")
                if name and puid:
                    users.append((name, puid))
        print(f"   - CSV에서 읽은 유저 수: {len(users)}명")

        # 2) 유저별 티어/점수 조회 & 매치 저장
        puuid_to_score = {}
        for name, puid in users:
            # 티어 조회
            print(f"   → [{name}] 처리 시작 (PUUID={puid})")
            league = get_league_info(puid)
            entry = next((e for e in league if e.get("queueType")=="RANKED_SOLO_5x5"), None)
            if not entry:
                print(f"      [Skip] 솔로 랭크 기록 없음")
                continue
            tier     = entry.get("tier","")
            division = entry.get("rank","")
            lp       = entry.get("leaguePoints",0)
            score    = tier_div_to_score(tier, division, lp)
            puuid_to_score[puid] = score

            # 매치 ID
            save_solo_rank_matches(puid, name, csv_group, last_run, now_ts, match_root, get_match_ids, get_match_detail)

        # 3) CSV 끝 컬럼 추가
        print(f"  CSV에 '{snap_name}' 컬럼 추가 중…")
        append_column_to_csv(csv_path, snap_name, puuid_to_score)
        print(f"  CSV에 '{snap_name}' 컬럼 추가 완료")

    # state 갱신
    save_last_run(now_ts)
    print("\n 완료: last_run 갱신 및 모든 처리 끝")

if __name__ == "__main__":
    main()
